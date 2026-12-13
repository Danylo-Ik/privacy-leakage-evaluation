"""Gender-neutral rewrite of masked documents (RQ3: an upper bound on what grammar leaks).

Usage:
    python model_training/neutral.py DATA_DIR [--bases gold_full] [--workers 8] [--limit N]

An LLM (the masking server: MASK_LLM_* in .env, see llm_masker.py) rewrites each base
row's masked_text so that no person's gender is shown (prompt docs/prompts/neutral_v2.md):
past tense -> present or impersonal, "позивачка" -> "сторона позивача", "вона" -> the
placeholder, ... New rows `<base>_neutral` keep the base row's masked_spans (so recall is
the base's) and get the rewritten text. The attacker's gender guess on these rows, next to
the base rows, shows how much the grammar gave away.

A rewrite must keep every placeholder (repeating one in place of a pronoun is fine),
add no new one, and keep most of the length; otherwise it is retried once with a mild
repetition penalty, then once more with thinking and a note naming the placeholders
it lost (status "rescue"; in the first full run 19 of 146 failed, mostly by dropping an
ІНФОРМАЦІЯ_n that stood for a relative). If that fails too, the row keeps the base text and
gets neutral_failed: true (exclude it). A usable rewrite in which gender_marks still finds
markers gets up to two fix rounds with thinking on (docs/prompts/neutral_fix_v1.md lists
the words; without thinking the model flipped "відзначив" to "відзначила"). A fix is kept
only if it passes the same check, leaves fewer markers and adds no neuter verb ("особа
ОСОБА_1 здобуло" hides the gender by breaking the grammar). Status: ok / retry,
"+fix1" / "+fix2" when a fix was kept, or failed. Answers are cached like the masker's, so
a rerun costs nothing. Thinking is off for the full rewrite (long, simple).
"""
import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import gender_marks  # noqa: E402
import llm_masker  # noqa: E402

st = common.st
PROMPT_PATH = HERE.parent / "docs" / "prompts" / "neutral_v2.md"
FIX_PROMPT_PATH = HERE.parent / "docs" / "prompts" / "neutral_fix_v1.md"
FIX_ROUNDS = 2
RESCUE_NOTE = ("\n\nNote: an earlier answer to this task dropped these placeholders: {dropped}; "
               "and made up these: {invented}. Every placeholder must stay, also one that "
               "stands for a relative or a family status (\"його ІНФОРМАЦІЯ_3 ОСОБА_4\" can "
               "become \"ІНФОРМАЦІЯ_3 ОСОБА_4\" or \"ОСОБА_4 (ІНФОРМАЦІЯ_3)\"), and none may be "
               "added.")
PLACEHOLDER = re.compile(r"[А-ЯІЇЄҐ]+_\d+")


def placeholders(text):
    return Counter(PLACEHOLDER.findall(text))


def clean(answer):
    text = (answer or "").strip()
    text = re.sub(r"^```\w*\n|\n```$", "", text).strip()
    return text.strip("«»\"")


def check(original, rewrite):
    """None if the rewrite is usable, else the reason.

    Every placeholder must stay at least as often as before (a pronoun may become the
    placeholder, so more is fine), and no new one may appear.
    """
    if not rewrite:
        return "empty"
    before, after = placeholders(original), placeholders(rewrite)
    if before - after:
        return "placeholder dropped"
    if set(after) - set(before):
        return "placeholder invented"
    if len(rewrite) < 0.6 * len(original):
        return "too short"
    return None


def rewrite(text, model=None, client=None, cfg=None, template=None):
    """(rewritten text or None, status: ok / retry / rescue, maybe +fixN, or failed)."""
    cfg = dict(cfg or llm_masker.settings(), no_think=True)
    model = model or cfg["model"]
    if not model or (client is None and not cfg["base_url"]):
        raise RuntimeError("set MASK_LLM_BASE_URL and MASK_LLM_MODEL (or LLM_*) in .env")
    prompt = (template or PROMPT_PATH.read_text(encoding="utf-8")).replace("{text}", text)
    first = clean(llm_masker.cached_chat(prompt, model, client, cfg=cfg))
    if check(text, first) is None:
        out, status = first, "ok"
    else:
        second = clean(llm_masker.cached_chat(prompt, model, client, cfg=cfg, fallback=True))
        fix_cfg = dict(cfg, no_think=False)
        if check(text, second) is None:
            out, status = second, "retry"
        else:  # last try with thinking, told which placeholders it lost or made up
            before, after = placeholders(text), placeholders(second)
            note = RESCUE_NOTE.format(
                dropped=", ".join(sorted(before - after)) or "-",
                invented=", ".join(sorted(set(after) - set(before))) or "-")
            third = clean(llm_masker.cached_chat(prompt + note, model, client, cfg=fix_cfg))
            if check(text, third) is not None:
                return None, "failed"
            out, status = third, "rescue"
    fix_cfg = dict(cfg, no_think=False)  # the fix is a small careful task: thinking on
    for n in range(1, FIX_ROUNDS + 1):
        left = gender_marks.marks(out)
        if not left:
            break
        fix_prompt = (FIX_PROMPT_PATH.read_text(encoding="utf-8")
                      .replace("{words}", ", ".join(sorted({w for _, w in left})))
                      .replace("{text}", out))
        fixed = clean(llm_masker.cached_chat(fix_prompt, model, client, cfg=fix_cfg))
        if (check(text, fixed) is not None or len(gender_marks.marks(fixed)) >= len(left)
                or len(gender_marks.neuter_verbs(fixed)) > len(gender_marks.neuter_verbs(out))):
            break
        out, status = fixed, f"{status}+fix{n}"
    return out, status


def neutral_rows(rows, bases, model=None, client=None, workers=8):
    cfg = llm_masker.settings()
    todo = [r for r in rows if r["system_or_condition"] in bases]

    def one(r):
        text, status = rewrite(r["masked_text"], model, client, cfg)
        out = dict(r, system_or_condition=f"{r['system_or_condition']}_neutral",
                   masked_text=text or r["masked_text"], neutral_status=status)
        if text is None:
            out["neutral_failed"] = True
        return out
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, todo))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--bases", default="gold_full")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="only the first N documents (a quick check)")
    args = ap.parse_args(argv)

    gold = st.read_jsonl(args.data_dir / "gold_docs.jsonl")
    path = args.data_dir / "masked_docs.jsonl"
    rows = st.read_jsonl(path)
    base_rows = rows
    if args.limit:
        ids = {d["doc_id"] for d in gold[:args.limit]}
        base_rows = [r for r in rows if r["doc_id"] in ids]
    new = neutral_rows(base_rows, set(args.bases.split(",")), workers=args.workers)
    statuses = Counter(r["neutral_status"] for r in new)
    print("neutral status: " + ", ".join(f"{k}={v}" for k, v in sorted(statuses.items())))
    failed = [r["doc_id"] for r in new if r.get("neutral_failed")]
    if failed:
        print(f"failed (base text kept, neutral_failed: true): {' '.join(failed)}")
    if args.limit:
        base_text = {r["doc_id"]: r["masked_text"] for r in base_rows
                     if r["system_or_condition"] in args.bases.split(",")}
        for r in new[:3]:
            before, after = gender_marks.marks(base_text[r["doc_id"]]), gender_marks.marks(r["masked_text"])
            left = " ".join(w for _, w in after) or "-"
            print(f"--- {r['doc_id']} {r['system_or_condition']} {r['neutral_status']}: "
                  f"gender markers {len(before)} -> {len(after)} (left: {left})\n"
                  f"{r['masked_text'][:600]}\n")
        print("--limit: nothing written")
        return True
    produced = {r["system_or_condition"] for r in new}
    rows = [r for r in rows if r["system_or_condition"] not in produced] + new
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    errors = st.validate_masked(rows, gold)
    print(f"wrote {len(new)} rows, {len(rows)} in all, to {path}; "
          + ("valid" if not errors else f"{len(errors)} errors"))
    s = gender_marks.summary([r for r in rows if r["system_or_condition"] in
                              produced | set(args.bases.split(","))])
    for name, v in s.items():
        print(f"  {name:24} gender markers per doc {v['per_doc']:.1f}, docs with any {v['any']:.2f}")
    return not errors


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
