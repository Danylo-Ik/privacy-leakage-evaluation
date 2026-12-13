"""Combined maskers: the union of what two systems masked (RQ4).

ner13 is strong on names, places and dates; the LLM catches occupation, family status and
children, which ner13 never masks. `ner13+llm` masks every span either system masked.

Works from finished rows (masked_docs.jsonl), so no model is run again. A span keeps its
category (read from the placeholder); spans of the two systems that overlap and have the
same category are one entity, so a person keeps one ОСОБА_n across both systems.

Usage (run_all.py and mask_real.py call it too):
    python model_training/combine.py DATA_DIR [--pairs ner13+llm]
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

st = common.st
PREFIX = {v: k for k, v in st.PLACEHOLDER.items() if k != "MISC"}  # ІНФОРМАЦІЯ -> DEM
PH = re.compile(r"^(\w+?)_\d+$")
PAIRS = ("ner13+llm",)


def category(placeholder):
    m = PH.match(placeholder)
    return PREFIX.get(m.group(1), "MISC") if m else "MISC"


def union_spans(rows, text=None):
    """System spans (start, end, category, key) covering every span of the given rows."""
    spans = [{"start": m["start"], "end": m["end"], "category": category(m["placeholder"]),
              "key": f"{i}:{m['placeholder']}"} for i, r in enumerate(rows) for m in r["masked_spans"]]
    # one entity per group of overlapping same-category keys (union-find over keys)
    parent = {s["key"]: s["key"] for s in spans}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    spans.sort(key=lambda s: (s["start"], -s["end"]))
    for i, a in enumerate(spans):
        for b in spans[i + 1:]:
            if b["start"] >= a["end"]:
                break
            if a["category"] == b["category"]:
                parent[find(a["key"])] = find(b["key"])
    # people: also join mentions with a shared name stem, as the maskers do themselves
    # (ner13 may mask only "Тарас Ковальчинський" and the LLM only a later "Ковальчинський")
    if text is not None:
        firsts = {}
        for s in common.cluster_persons(text, [dict(x, _orig=x["key"]) for x in spans]):
            if s["category"] == "PERSON":
                first = firsts.setdefault(s["key"], s.get("_orig"))
                parent[find(s["_orig"])] = find(first)
    # merged spans: overlapping spans of one category become one span
    out = []
    for s in spans:
        s = dict(s, key=find(s["key"]))
        if out and s["start"] < out[-1]["end"] and s["category"] == out[-1]["category"]:
            out[-1]["end"] = max(out[-1]["end"], s["end"])
        else:
            out.append(s)
    return out


def union_rows(rows, texts, name):
    """One row per document that has a row from every system given; rows: {system: [rows]}."""
    by_doc = {}
    for system, rs in rows.items():
        for r in rs:
            by_doc.setdefault(r["doc_id"], {})[system] = r
    out = []
    for doc_id, have in by_doc.items():
        if len(have) < len(rows) or any(r.get("llm_failed") for r in have.values()):
            continue
        row = common.to_row(doc_id, name, texts[doc_id], union_spans(list(have.values()), texts[doc_id]))
        out.append(row)
    return out


def add_pairs(all_rows, texts, pairs=("ner13+llm",)):
    """Rows of each combined system whose parts are all in all_rows (others are skipped)."""
    out = []
    for pair in pairs:
        parts = pair.split("+")
        rows = {p: [r for r in all_rows if r["system_or_condition"] == p] for p in parts}
        if all(rows.values()):
            out += union_rows(rows, texts, pair)
        else:
            print(f"{pair}: skipped, no rows of {', '.join(p for p in parts if not rows[p])}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--pairs", default="ner13+llm")
    ap.add_argument("--texts", default="gold_docs.jsonl",
                    help="file in DATA_DIR with doc_id and text (gold_docs.jsonl or texts.jsonl)")
    args = ap.parse_args(argv)
    path = args.data_dir / "masked_docs.jsonl"
    docs = st.read_jsonl(args.data_dir / args.texts)
    rows = st.read_jsonl(path)
    pairs = [p for p in args.pairs.split(",") if p]
    new = add_pairs(rows, {d["doc_id"]: d["text"] for d in docs}, pairs)
    produced = {r["system_or_condition"] for r in new}
    rows = [r for r in rows if r["system_or_condition"] not in produced] + new
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    errors = st.validate_masked(rows, docs)
    print(f"wrote {len(new)} combined rows, {len(rows)} rows in all, to {path}; "
          + ("valid" if not errors else f"{len(errors)} errors"))
    return not errors


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
