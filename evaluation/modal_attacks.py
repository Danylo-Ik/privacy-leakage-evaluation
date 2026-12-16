"""Run the attacks on a Modal GPU: vLLM and the attack runner in one container.

Usage (needs the Modal CLI, `uv tool install modal`, and `modal setup` once):
    modal run evaluation/modal_attacks.py::main --limit 3 --conditions stanza       # pilot
    modal run --detach evaluation/modal_attacks.py::main                          # everything missing
    modal run --detach evaluation/modal_attacks.py::main --tasks reid,attr --conditions stanza,ner13
    modal run evaluation/modal_attacks.py::fetch                              # volume -> data/full/attacks
    modal run --detach evaluation/modal_attacks.py::main --model RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic \
        --conditions gold_full,rule                                           # second attacker
    modal run evaluation/modal_attacks.py::fetch --model RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic

The container serves the attacker with vLLM on localhost (same version and settings as the
reported runs) and runs evaluation/run_attacks.py against it, so no endpoint is exposed and no
API key is needed. Results go to the Modal volume `attack-results`: on the first run each
attack file is seeded from the local DIR/attacks, later runs continue the volume copy, which
is ahead of the local one until `fetch` copies it back. The LLM cache is kept in the volume too.
Each attacker writes to its own folder (DIR/attacks for the main one, see MODELS), so that
score.py reads one model at a time: `score.py DIR --attacks DIR/attacks_llama --out DIR/results_llama`.
"""
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
VLLM = "0.33.0"
MODELS = {  # model -> GPU, extra vLLM arguments, folder for its attack files
    "openai/gpt-oss-120b": {"gpu": "H100", "args": ["--reasoning-parser", "openai_gptoss"],
                            "attacks": "attacks"},
    "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic": {"gpu": "H200", "args": [],
                                                    "attacks": "attacks_llama"},
}
DEFAULT_MODEL = "openai/gpt-oss-120b"
TASKS = ("reid", "nodoc", "attr")
VOL = Path("/vol")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(f"vllm=={VLLM}", "huggingface_hub[hf_xet]")
    .env({"HF_HUB_CACHE": "/hf", "PYTHONUTF8": "1"})
    .add_local_dir(ROOT, "/repo", ignore=[
        ".git", ".venv", ".cache", ".env", "**/.env", "data/cache", "data/real", "data_drive",
        "**/__pycache__", "**/*.pdf", "**/*.png", "CLAUDE.md"])
)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
results = modal.Volume.from_name("attack-results", create_if_missing=True)
app = modal.App("privacy-attacks", image=image)


def start_vllm(model):
    cmd = ["vllm", "serve", model, "--host", "127.0.0.1", "--port", "8000",
           "--max-model-len", "16384", "--gpu-memory-utilization", "0.92", *MODELS[model]["args"]]
    proc = subprocess.Popen(cmd)
    for _ in range(60 * 60 // 5):  # the first start downloads the weights
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {proc.returncode}")
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
            return proc
        except OSError:
            time.sleep(5)
    proc.kill()
    raise RuntimeError("vLLM did not start within an hour")


@app.function(gpu="H100", timeout=24 * 60 * 60,
              volumes={"/hf": hf_cache, str(VOL): results})
def attack(data_dir="data/full", tasks=TASKS, conditions="", limit=0, workers=48,
           model=DEFAULT_MODEL):
    repo = Path("/repo")
    folder = MODELS[model]["attacks"]
    out = VOL / Path(data_dir).name / folder
    out.mkdir(parents=True, exist_ok=True)
    for task in tasks:  # first run: start from the committed results
        local = repo / data_dir / folder / f"{task}.jsonl"
        if not (out / f"{task}.jsonl").exists() and local.exists():
            shutil.copy(local, out / f"{task}.jsonl")
    cache = repo / "data" / "cache"
    (VOL / "cache").mkdir(exist_ok=True)
    if not cache.exists():
        cache.symlink_to(VOL / "cache")
    results.commit()

    vllm = start_vllm(model)
    hf_cache.commit()
    env = {"LLM_BASE_URL": "http://127.0.0.1:8000/v1", "LLM_MODEL": model,
           "LLM_API_KEY": "local", "LLM_MAX_TOKENS": "8000"}
    ok = True
    try:
        for task in tasks:
            cmd = [sys.executable, "-u", "evaluation/run_attacks.py", data_dir, "--task", task,
                   "--out", str(out), "--workers", str(workers)]
            if conditions:
                cmd += ["--conditions", conditions]
            if limit:
                cmd += ["--limit", str(limit)]
            print("$", " ".join(cmd), flush=True)
            ok &= subprocess.run(cmd, cwd=repo, env={**os.environ, **env}).returncode == 0
            results.commit()
    finally:
        vllm.terminate()
        results.commit()
    return ok


@app.local_entrypoint()
def main(tasks: str = ",".join(TASKS), conditions: str = "", limit: int = 0, workers: int = 48,
         model: str = DEFAULT_MODEL, data_dir: str = "data/full"):
    run = attack.with_options(gpu=MODELS[model]["gpu"])
    ok = run.remote(data_dir, tuple(tasks.split(",")), conditions, limit, workers, model)
    print("complete" if ok else "some jobs are missing or failed; run again to continue")
    copy_back(data_dir, model)


@app.local_entrypoint()
def fetch(data_dir: str = "data/full", model: str = DEFAULT_MODEL):
    """Copy the model's attack files from the volume over the local ones."""
    copy_back(data_dir, model)


def copy_back(data_dir, model):
    folder = MODELS[model]["attacks"]
    for task in TASKS:
        name = f"{Path(data_dir).name}/{folder}/{task}.jsonl"
        try:
            data = b"".join(results.read_file(name))
        except FileNotFoundError:
            continue
        path = ROOT / data_dir / folder / f"{task}.jsonl"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
        print(f"{path}: {data.count(bytes([10]))} rows")
