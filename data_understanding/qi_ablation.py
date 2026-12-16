"""Which quasi-identifier type identifies people when it is the only thing left visible.
Usage: python data_understanding/qi_ablation.py [DIR]"""
import argparse
import csv
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import seed_tools as st
import uniqueness as uq

DEFAULT_DIR = HERE.parent / "data" / "full"
QI_TYPES = ("occupation", "event", "settlement", "oblast", "birth_year", "family_status",
            "children")
BOOT = 1000


def has_type(doc, attr):
    """Check that a document mentions a fact of this type about the target."""
    return any(s["attr"] == attr and s.get("owner") == doc["target_entity_id"]
               for s in doc["spans"])


def interval(values, seed=0, n=BOOT):
    """95% bootstrap interval of a mean."""
    if not values:
        return None, None
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def read_ranks(path):
    """Read the attack ranks from the results file."""
    if not path.exists():
        return {}
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["doc_id"], r["system_or_condition"]] = {
                n: int(r[f"rank_balanced_{n}"]) if r.get(f"rank_balanced_{n}") not in (None, "") else None
                for n in ("100", "10")}
    return out


def analyse(gold_docs, population, masked_rows, ranks=None):
    """k and top-1 for each type left visible."""
    ranks = ranks or {}
    wanted = {"gold_full"} | {f"gold_keep_{t}" for t in QI_TYPES}
    rows = [r for r in masked_rows if r["system_or_condition"] in wanted]
    k = {(x["doc_id"], x["system_or_condition"]): x["k"]
         for x in uq.score(population, gold_docs, rows)}
    out = []
    for attr in QI_TYPES:
        cond = f"gold_keep_{attr}"
        docs = [d["doc_id"] for d in gold_docs if has_type(d, attr) and (d["doc_id"], cond) in k]
        if not docs:
            continue
        ks = [k[i, cond] for i in docs]
        unique = [int(x == 1) for x in ks]
        row = {"qi_type": attr, "docs": len(docs),
               "k1_share": statistics.fmean(unique),
               "median_k": statistics.median(ks),
               "k_shrink": statistics.median(k[i, "gold_full"] / k[i, cond] for i in docs)}
        row["k1_lo"], row["k1_hi"] = interval(unique)
        for n in ("100", "10"):
            hit = [int(ranks[i, cond][n] == 1) for i in docs
                   if ranks.get((i, cond), {}).get(n) is not None]
            base = [int(ranks[i, "gold_full"][n] == 1) for i in docs
                    if ranks.get((i, "gold_full"), {}).get(n) is not None]
            if hit:
                row[f"top1_{n}"] = statistics.fmean(hit)
                row[f"top1_{n}_lo"], row[f"top1_{n}_hi"] = interval(hit)
                row[f"top1_{n}_full"] = statistics.fmean(base) if base else None
        out.append(row)
    return sorted(out, key=lambda r: (r["median_k"], -r["k1_share"]))


COLUMNS = ["qi_type", "docs", "k1_share", "k1_lo", "k1_hi", "median_k", "k_shrink",
           "top1_100", "top1_100_lo", "top1_100_hi", "top1_100_full",
           "top1_10", "top1_10_lo", "top1_10_hi", "top1_10_full"]


def main(argv=None):
    """Print and save the table."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data_dir", nargs="?", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    d = args.data_dir
    gold = list(st.read_jsonl(d / "gold_docs.jsonl"))
    rows = analyse(gold, st.load_population(d / "population.csv"),
                   st.read_jsonl(d / "masked_docs.jsonl"), read_ranks(d / "results" / "by_doc.csv"))
    if not rows:
        print("no gold_keep_<type> rows; run model_training/run_all.py DIR --systems '' --merge")
        return
    attack = any("top1_100" in r for r in rows)
    head = f"{'QI left visible':16}{'docs':>6}{'k=1':>16}{'median k':>10}{'k smaller by':>14}"
    if attack:
        head += f"{'top-1 N=100':>20}{'all masked':>12}"
    print(head)
    for r in rows:
        line = (f"{r['qi_type']:16}{r['docs']:>6}"
                f"{r['k1_share']:>6.0%} [{r['k1_lo']:.0%}–{r['k1_hi']:.0%}]"
                f"{r['median_k']:>10.0f}{r['k_shrink']:>13.0f}×")
        if attack and "top1_100" in r:
            line += (f"{r['top1_100']:>8.0%} [{r['top1_100_lo']:.0%}–{r['top1_100_hi']:.0%}]"
                     f"{r['top1_100_full']:>12.0%}")
        print(line)
    if not attack:
        print("\nno attack results for these conditions yet (GPU round 2)")
    out = args.out or d / "qi_ablation.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: (round(v, 4) if isinstance(v, float) else v) for c, v in r.items()})
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
