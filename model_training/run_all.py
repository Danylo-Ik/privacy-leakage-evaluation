"""Run every masking system and condition on a data directory.

Usage:
    python model_training/run_all.py DATA_DIR [--systems rule,spacy,llm] [--no-conditions]
                                              [--seeds N] [--out FILE] [--merge]

Systems: rule, spacy, llm, ner13 (uk_ner_web_trf_13class), stanza; ner13+llm is rebuilt
from their rows (combine.py) whenever ner13 or llm is run.

Writes DATA_DIR/masked_docs.jsonl (or FILE) with one row per (doc, system or condition),
validates it against the gold docs, and prints dev scores (span recall by group, entity
recall, over-masking). Report the official numbers with data_understanding/recall.py.
A system that cannot run (no spaCy model, no LLM_MODEL) is skipped with a message.

--merge keeps the rows already in the output file and replaces only the systems and
conditions produced by this run, e.g. to add a new system without rerunning the LLM:
    python model_training/run_all.py data/full --systems ner13,stanza --no-conditions --merge
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import combine  # noqa: E402
import conditions  # noqa: E402

st = common.st


def run_system(name, gold):
    if name == "rule":
        import rule_masker
        return rule_masker.run(gold)
    if name == "spacy":
        import spacy_masker
        return spacy_masker.run(gold)
    if name == "llm":
        import llm_masker
        return llm_masker.run(gold)
    if name == "ner13":
        import os
        import spacy_masker
        return spacy_masker.run(gold, name="ner13",
                                model=os.environ.get("NER13_MODEL", spacy_masker.NER13_MODEL))
    if name == "stanza":
        import stanza_masker
        return stanza_masker.run(gold)
    raise ValueError(f"unknown system {name}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--systems", default="rule,spacy,llm")
    ap.add_argument("--no-conditions", action="store_true")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--allow-missing", action="store_true",
                    help="write the file even if a requested system could not run")
    ap.add_argument("--merge", action="store_true",
                    help="keep rows of other systems/conditions already in the output file")
    args = ap.parse_args(argv)

    gold = st.read_jsonl(args.data_dir / "gold_docs.jsonl")
    rows = [] if args.no_conditions else list(conditions.masked_rows(gold, args.seeds))
    failed = []
    for name in [s for s in args.systems.split(",") if s]:
        try:
            rows += run_system(name, gold)
            print(f"{name}: done")
        except Exception as e:  # missing model, closed tunnel, bad .env, …
            print(f"{name}: FAILED ({type(e).__name__}: {e})")
            failed.append(name)

    out = args.out or args.data_dir / "masked_docs.jsonl"
    if failed and not args.allow_missing:
        # never replace a complete file with one that silently lacks a system
        print(f"NOT writing {out}: {', '.join(failed)} failed. Fix it and rerun, or pass "
              f"--allow-missing to write the other systems anyway.")
        return False
    if args.merge and out.exists():
        produced = {r["system_or_condition"] for r in rows}
        kept = [r for r in st.read_jsonl(out) if r["system_or_condition"] not in produced]
        print(f"merge: kept {len(kept)} rows of other systems/conditions from {out}")
        rows = kept + rows
    # combined systems are rebuilt whenever one of their parts was run now
    ran = set(args.systems.split(","))
    pairs = [p for p in combine.PAIRS if ran & set(p.split("+"))]
    if pairs:
        rows = [r for r in rows if r["system_or_condition"] not in pairs]
        rows += combine.add_pairs(rows, {d["doc_id"]: d["text"] for d in gold}, pairs)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    errors = st.validate_masked(rows, gold)
    print(f"wrote {len(rows)} rows to {out}; " + ("valid" if not errors else f"{len(errors)} errors"))
    for e in errors[:20]:
        print("  ", e)
    common.print_scores(common.score(gold, rows))
    return not errors


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
