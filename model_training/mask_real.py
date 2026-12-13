"""Run maskers on any file of texts, e.g. the 240 real test decisions (RQ4, real data).

Usage:
    python model_training/mask_real.py INPUT.jsonl [--out data/real]
        [--systems rule,spacy,stanza,ner13,llm] [--pairs ner13+llm] [--merge]
        [--id-field FIELD] [--text-field FIELD] [--limit N]

Needs only the texts: gold annotations are not read here (scoring is separate), so the run
does not wait for the test set's conversion. The id and text fields are guessed (doc_id,
id, ... and text, ...; else the longest string field) and printed; pass --id-field /
--text-field if the guess is wrong.

Writes OUT/texts.jsonl (doc_id, text) and OUT/masked_docs.jsonl in our usual row format.
data/real/ is in .gitignore: real decisions and their masked versions are never committed.
With --merge, rows of systems not run now are kept. A failed system does not stop the
others; its name is printed at the end and the command exits with an error.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import combine  # noqa: E402
import common  # noqa: E402
from run_all import run_system  # noqa: E402

st = common.st
ID_FIELDS = ("doc_id", "id", "case_id", "decision_id", "doc_num", "uid")
TEXT_FIELDS = ("text", "doc_text", "decision_text", "content", "body", "full_text")


def guess_fields(record):
    """(id field or None, text field) for one input record."""
    id_field = next((f for f in ID_FIELDS if f in record), None)
    text_field = next((f for f in TEXT_FIELDS if isinstance(record.get(f), str)), None)
    if text_field is None:
        strings = [(len(v), k) for k, v in record.items() if isinstance(v, str)]
        if not strings:
            raise ValueError(f"no text field among {sorted(record)}")
        text_field = max(strings)[1]
    return id_field, text_field


def read_texts(path, id_field=None, text_field=None, limit=None):
    records = st.read_jsonl(path)
    if not records:
        raise ValueError(f"{path} is empty")
    g_id, g_text = guess_fields(records[0])
    id_field, text_field = id_field or g_id, text_field or g_text
    print(f"{path}: {len(records)} records; id field: {id_field or '(line number)'}, "
          f"text field: {text_field}; other fields: "
          f"{', '.join(k for k in records[0] if k not in (id_field, text_field))}")
    docs, seen = [], set()
    for i, r in enumerate(records[:limit] if limit else records):
        doc_id = str(r[id_field]) if id_field else f"R{i:04d}"
        if doc_id in seen:
            raise ValueError(f"duplicate id {doc_id}; pass --id-field")
        seen.add(doc_id)
        docs.append({"doc_id": doc_id, "text": st.normalize(r[text_field])})
    lens = sorted(len(d["text"]) for d in docs)
    print(f"text length in characters: median {lens[len(lens) // 2]}, max {lens[-1]}")
    return docs


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("input", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/real"))
    ap.add_argument("--systems", default="rule,spacy,stanza,ner13,llm")
    ap.add_argument("--pairs", default="ner13+llm")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--id-field")
    ap.add_argument("--text-field")
    ap.add_argument("--limit", type=int, help="only the first N texts (a quick check)")
    args = ap.parse_args(argv)

    docs = read_texts(args.input, args.id_field, args.text_field, args.limit)
    write_jsonl(args.out / "texts.jsonl", docs)
    rows, failed = [], []
    for name in [s for s in args.systems.split(",") if s]:
        try:
            rows += run_system(name, docs)
            print(f"{name}: done")
        except Exception as e:  # missing model, closed tunnel, bad .env, …
            print(f"{name}: FAILED ({type(e).__name__}: {e})")
            failed.append(name)
    path = args.out / "masked_docs.jsonl"
    if args.merge and path.exists():
        produced = {r["system_or_condition"] for r in rows}
        rows = [r for r in st.read_jsonl(path) if r["system_or_condition"] not in produced] + rows
    pairs = [p for p in args.pairs.split(",") if p]
    rows = [r for r in rows if r["system_or_condition"] not in pairs]
    rows += combine.add_pairs(rows, {d["doc_id"]: d["text"] for d in docs}, pairs)
    write_jsonl(path, rows)
    errors = st.validate_masked(rows, docs)
    counts = {}
    for r in rows:
        counts[r["system_or_condition"]] = counts.get(r["system_or_condition"], 0) + 1
    print(f"wrote {len(rows)} rows to {path} ({', '.join(f'{k} {v}' for k, v in counts.items())}); "
          + ("valid" if not errors else f"{len(errors)} errors"))
    for e in errors[:20]:
        print("  ", e)
    if failed:
        print(f"FAILED: {', '.join(failed)} (rerun those with --systems ... --merge)")
    return not errors and not failed


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
