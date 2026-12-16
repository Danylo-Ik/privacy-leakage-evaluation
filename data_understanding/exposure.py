"""Estimate how many real persons a masker leaves exposed, from its miss rate per name mention.
Usage: python data_understanding/exposure.py [--test FILE] [--scores FILE]; prints counts only."""
import argparse
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import seed_tools as st  # noqa: E402

DEFAULT_TEST = ROOT / "data_drive" / "test" / "court_cases.jsonl"
DEFAULT_SCORES = ROOT / "data" / "real" / "scores.csv"
RQ4_TABLE = {"rule": (98.9, 98.6), "spacy": (98.1, 94.1), "stanza": (98.8, 96.5),
             "ner13": (97.4, 92.5), "llm": (98.4, 96.2), "ner13+llm": (100.0, 99.9)}


def real_mentions(path):
    """Count the mentions of every person in the test decisions."""
    counts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            c = Counter(a["pseudonym"].strip() for a in r["annotations"]
                        if a["pseudonym"].strip().startswith("ОСОБА_"))
            counts += c.values()
    return counts


def synthetic_mentions(gold_docs):
    """Count the mentions of every person in the synthetic documents."""
    counts = []
    for d in gold_docs:
        people = [s for s in d["spans"] if s["category"] == "PERSON"]
        for ent in {s["entity_id"] for s in people}:
            counts.append(len(st.mentions(d["text"], people, ent)))
    return counts


def expected_exposed(miss, counts):
    """Expected share of people with at least one mention missed."""
    return statistics.fmean(1 - (1 - miss) ** n for n in counts)


def real_rates(scores):
    """Read each masker's miss rate and measured exposure on real data."""
    if scores and scores.exists():
        out = {}
        with open(scores, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                out[r["system"]] = (1 - float(r["ОСОБА"]), 1 - float(r["persons"]))
        return out, str(scores)
    return ({k: (1 - a / 100, 1 - b / 100) for k, (a, b) in RQ4_TABLE.items()},
            "the RQ4 table (data/real/scores.csv not found)")


def synthetic_rates(data_dir, systems):
    """Get each masker's miss rate and measured exposure on synthetic data."""
    import recall
    gold = list(st.read_jsonl(data_dir / "gold_docs.jsonl"))
    rows = [r for r in st.read_jsonl(data_dir / "masked_docs.jsonl")
            if r["system_or_condition"] in systems]
    results, _, _ = recall.evaluate(gold, rows, boot=0)
    return gold, {s: (1 - r["metrics"]["mention_recall|cat=PERSON"], 1 - r["metrics"]["entity_recall"])
                  for s, r in results.items()}


def main(argv=None):
    """Print and save the estimates."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--test", type=Path, default=DEFAULT_TEST)
    ap.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "full")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "exposure.csv")
    args = ap.parse_args(argv)

    real = real_mentions(args.test)
    rates, source = real_rates(args.scores)
    gold, syn = synthetic_rates(args.data, set(rates))
    syn_counts = synthetic_mentions(gold)
    print(f"mentions per person: real {statistics.fmean(real):.2f} ({len(real)} persons), "
          f"synthetic {statistics.fmean(syn_counts):.2f} ({len(syn_counts)} persons)")
    print(f"real miss rates from {source}\n")
    print(f"{'system':12}{'miss/mention':>14}{'expected':>10}{'measured':>10}"
          f"{'synthetic miss':>16}{'→ on real':>11}{'measured syn.':>15}")
    rows = []
    for system, (m, measured) in rates.items():
        exp = expected_exposed(m, real)
        sm, smeas = syn.get(system, (None, None))
        sexp = expected_exposed(sm, real) if sm is not None else None
        rows.append({"system": system, "real_miss_per_mention": round(m, 4),
                     "real_expected_exposed": round(exp, 4), "real_measured_exposed": round(measured, 4),
                     "synthetic_miss_per_mention": None if sm is None else round(sm, 4),
                     "synthetic_rate_on_real_people": None if sexp is None else round(sexp, 4),
                     "synthetic_measured_exposed": None if smeas is None else round(smeas, 4)})
        fmt = lambda v: "-" if v is None else f"{v:.1%}"  # noqa: E731
        print(f"{system:12}{m:>14.1%}{exp:>10.1%}{measured:>10.1%}"
              f"{fmt(sm):>16}{fmt(sexp):>11}{fmt(smeas):>15}")
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
