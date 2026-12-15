"""Hand check of surrogate names in context (RQ3, real data).

Usage:
    python model_training/surrogate_check.py sample data/real [--base ner13+llm] [--n 30]
    python model_training/surrogate_check.py score data/real/surrogate_check.csv

`sample` picks N person mentions, one per document, from the gender-aware surrogate rows of
BASE (`<base>_sur_aware`) and writes them to DATA_DIR/surrogate_check.csv: the surrogate name
in its context, marked [[like this]], with the same mention from the naive row next to it.
Only surrogate text is written, never the original name; the rest of the context is the
decision's own text, so for data/real the file stays in the gitignored data/real/.
Open the CSV in a spreadsheet and fill, for the aware surrogate:
    ok          y or n: the name agrees with its context (case, gender of verbs and adjectives)
    error       if n: case, gender, not_a_name (the masker took something else for a person),
                or other
    note        anything else
`score` prints the counts only.
"""
import argparse
import csv
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

st = common.st
WINDOW = 120
FIELDS = ["item", "doc_id", "person", "aware_context", "naive_context", "ok", "error", "note"]
ERRORS = ("case", "gender", "not_a_name", "other")


def placed(row):
    """Spans of a surrogate row with their offsets in masked_text: (start, end, span)."""
    out, shift = [], 0
    for m in sorted(row["masked_spans"], key=lambda m: m["start"]):
        s = m["start"] + shift
        out.append((s, s + len(m["placeholder"]), m))
        shift += len(m["placeholder"]) - (m["end"] - m["start"])
    return out


def context(text, start, end, window=WINDOW):
    """The surrogate marked [[...]] with up to `window` characters around it, within its paragraph."""
    left = text[max(0, start - window):start]
    right = text[end:end + window]
    left = left.rsplit("\n", 1)[-1]
    right = right.split("\n", 1)[0]
    pre = "…" if start - len(left) > 0 and not text[start - len(left) - 1] == "\n" else ""
    post = "…" if end + len(right) < len(text) and text[end + len(right)] != "\n" else ""
    return f"{pre}{left}[[{text[start:end]}]]{right}{post}".replace("\n", " ")


def person_mentions(base_row):
    """Original offsets and placeholder of every ОСОБА span of a base (placeholder) row."""
    return [(m["start"], m["end"], m["placeholder"]) for m in base_row["masked_spans"]
            if m["placeholder"].startswith("ОСОБА_")]


def sample(rows, base, n, seed=0):
    by = {}
    for r in rows:
        by.setdefault(r["system_or_condition"], {})[r["doc_id"]] = r
    for name in (base, f"{base}_sur_aware", f"{base}_sur_naive"):
        if name not in by:
            raise SystemExit(f"no rows for {name}; run surrogates.py with --bases {base} first")
    rng = random.Random(seed)
    docs = sorted(d for d, r in by[base].items() if person_mentions(r) and not r.get("llm_failed"))
    rng.shuffle(docs)
    items = []
    for doc in docs[:n]:
        start, end, person = rng.choice(person_mentions(by[base][doc]))
        cell = {}
        for mode in ("aware", "naive"):
            row = by[f"{base}_sur_{mode}"][doc]
            s, e, _ = next(p for p in placed(row) if (p[2]["start"], p[2]["end"]) == (start, end))
            cell[mode] = context(row["masked_text"], s, e)
        items.append({"item": len(items) + 1, "doc_id": doc, "person": person,
                      "aware_context": cell["aware"], "naive_context": cell["naive"],
                      "ok": "", "error": "", "note": ""})
    return items


def wilson(k, n, z=1.96):
    if not n:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def score(items):
    """Counts from a filled sheet: checked, ok, errors by type, 95% Wilson interval for ok."""
    done = [i for i in items if i["ok"].strip().lower() in ("y", "n")]
    ok = sum(i["ok"].strip().lower() == "y" for i in done)
    errors = {e: 0 for e in ERRORS}
    for i in done:
        if i["ok"].strip().lower() == "n":
            e = i["error"].strip().lower()
            errors[e if e in errors else "other"] += 1
    lo, hi = wilson(ok, len(done))
    return {"items": len(items), "checked": len(done), "ok": ok, "ok_lo": lo, "ok_hi": hi,
            **errors}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("data_dir", type=Path)
    s.add_argument("--base", default="ner13+llm")
    s.add_argument("--n", type=int, default=30)
    s.add_argument("--out", type=Path)
    s.add_argument("--force", action="store_true", help="overwrite an existing sheet")
    c = sub.add_parser("score")
    c.add_argument("sheet", type=Path)
    args = ap.parse_args(argv)

    if args.cmd == "sample":
        out = args.out or args.data_dir / "surrogate_check.csv"
        if out.exists() and not args.force:
            raise SystemExit(f"{out} exists (it may hold your answers); use --force to overwrite")
        items = sample(st.read_jsonl(args.data_dir / "masked_docs.jsonl"), args.base, args.n)
        with open(out, "w", newline="", encoding="utf-8-sig") as f:  # BOM: Excel reads UTF-8
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(items)
        print(f"wrote {len(items)} items from {args.base}_sur_aware to {out}; "
              "fill ok (y/n), error, note")
        return True

    with open(args.sheet, newline="", encoding="utf-8-sig") as f:
        items = list(csv.DictReader(f))
    r = score(items)
    print(f"checked {r['checked']} of {r['items']}; agree {r['ok']} "
          f"({100 * r['ok'] / r['checked'] if r['checked'] else float('nan'):.0f}%, "
          f"95% interval {100 * r['ok_lo']:.0f}–{100 * r['ok_hi']:.0f}%)")
    print("errors: " + ", ".join(f"{e} {r[e]}" for e in ERRORS))
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
