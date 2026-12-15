"""How much of the text each masked version keeps (RQ4, the utility side).

Usage:
    python model_training/utility.py data/full
    python model_training/utility.py data/real --gold data_drive/test/240-deanonymized-court-decisions_pii-test.jsonl

Three numbers per version, each with a 95% interval over documents (bootstrap):
- chrF: character n-gram F-score (n = 1..6, beta = 2, spaces ignored, as in sacreBLEU) of
  the masked text against the original. 100 = unchanged text. Every masked span costs
  something, so the fully masked gold text is the reference point for "masked exactly what
  had to be masked"; a lower score means more text lost, a higher one more left open.
  Surrogates and the gender-neutral rewrite are scored the same way, so their extra edits count.
- masked: share of the original characters inside masked spans.
- over-masking: share of the letters and digits outside gold spans that were masked anyway, i.e.
  text that did not need hiding. Needs gold spans (data/full: gold_docs.jsonl; real data:
  --gold). Gold on the real decisions leaves public names (judges, courts) open, so part of
  this is a masker hiding public information.

`unmasked` (the original text) is added as a reference row. Rows with `llm_failed` or
`neutral_failed` are left out, as in the attacks. Prints and writes numbers only, so it can
run on the real decisions: no text is shown or written.
"""
import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

st = common.st
N = 6
BETA = 2
BOOT = 1000


def ngrams(text, n):
    s = "".join(text.split())
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


def chrf_stats(hyp, ref):
    """Per order n: (matched, hyp n-grams, ref n-grams); summed over documents for corpus chrF."""
    out = []
    for n in range(1, N + 1):
        h, r = ngrams(hyp, n), ngrams(ref, n)
        out.append((sum((h & r).values()), sum(h.values()), sum(r.values())))
    return out


def chrf(stats):
    """chrF from summed stats: average precision and recall over orders, then F-beta."""
    ps, rs = [], []
    for m, h, r in stats:
        if h and r:
            ps.append(m / h)
            rs.append(m / r)
    if not ps:
        return 0.0
    p, r = sum(ps) / len(ps), sum(rs) / len(rs)
    if p + r == 0:
        return 0.0
    return 100 * (1 + BETA ** 2) * p * r / (BETA ** 2 * p + r)


def doc_counts(text, row, gold_spans=None):
    covered = [False] * len(text)
    for m in row["masked_spans"]:
        for i in range(max(m["start"], 0), min(m["end"], len(text))):
            covered[i] = True
    c = {"chars": len(text), "masked": sum(covered),
         "chrf": chrf_stats(row["masked_text"], text)}
    if gold_spans is not None:
        gold = [False] * len(text)
        for s in gold_spans:
            for i in range(s["start"], s["end"]):
                gold[i] = True
        # letters and digits only: gold marks name parts separately, so the spaces between
        # them would otherwise count as over-masking
        free = [i for i, ch in enumerate(text) if ch.isalnum() and not gold[i]]
        c["free"] = len(free)
        c["over"] = sum(1 for i in free if covered[i])
    return c


def metrics(per):
    stats = [[0, 0, 0] for _ in range(N)]
    t = Counter()
    for c in per:
        for k, (m, h, r) in enumerate(c["chrf"]):
            stats[k][0] += m
            stats[k][1] += h
            stats[k][2] += r
        for k in ("chars", "masked", "free", "over"):
            t[k] += c.get(k, 0)
    out = {"chrf": chrf(stats), "masked": t["masked"] / t["chars"] if t["chars"] else float("nan")}
    out["over_masking"] = t["over"] / t["free"] if t["free"] else float("nan")
    return out


def evaluate(texts, rows, gold=None, boot=BOOT):
    """texts: doc_id -> original; gold: doc_id -> spans or None. Returns name -> metrics."""
    systems = {}
    for r in rows:
        if r["doc_id"] in texts and not r.get("llm_failed") and not r.get("neutral_failed"):
            systems.setdefault(r["system_or_condition"], []).append(r)
    systems["unmasked"] = [{"doc_id": d, "masked_text": t, "masked_spans": []}
                           for d, t in texts.items()]
    results = {}
    for name, rs in systems.items():
        per = [doc_counts(texts[r["doc_id"]], r, gold.get(r["doc_id"]) if gold else None)
               for r in rs]
        m = metrics(per)
        rng = random.Random(0)
        samples = [metrics(rng.choices(per, k=len(per))) for _ in range(boot)]
        for k in ("chrf", "masked", "over_masking"):
            v = sorted(s[k] for s in samples)
            m[f"{k}_lo"], m[f"{k}_hi"] = v[int(0.025 * boot)], v[int(0.975 * boot) - 1]
        results[name] = {"n": len(rs), **m}
    return results


def load(data_dir, gold_path=None):
    """Original texts and gold spans: data/full from gold_docs.jsonl, real data from
    texts.jsonl plus the test file's annotations (via score_real)."""
    gold_docs = data_dir / "gold_docs.jsonl"
    if gold_docs.exists():
        docs = st.read_jsonl(gold_docs)
        return ({d["doc_id"]: d["text"] for d in docs},
                {d["doc_id"]: d["spans"] for d in docs})
    texts = {str(d["doc_id"]): d["text"] for d in st.read_jsonl(data_dir / "texts.jsonl")}
    if gold_path is None:
        return texts, None
    import score_real
    docs = score_real.read_gold(gold_path)
    for d in docs:
        if d["doc_id"] in texts and texts[d["doc_id"]] != d["text"]:
            raise SystemExit(f"text of {d['doc_id']} differs between texts.jsonl and the gold file")
    return texts, {d["doc_id"]: d["spans"] for d in docs}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--gold", type=Path, help="real data: the test file with annotations")
    ap.add_argument("--out", type=Path, help="default: DATA_DIR/utility.csv")
    ap.add_argument("--boot", type=int, default=BOOT)
    args = ap.parse_args(argv)
    texts, gold = load(args.data_dir, args.gold)
    rows = st.read_jsonl(args.data_dir / "masked_docs.jsonl")
    results = evaluate(texts, rows, gold, args.boot)
    print(f"{len(texts)} documents; 95% intervals over documents")
    print(f"{'version':24} {'n':>4} {'chrF':>18} {'masked':>18} {'over-masking':>18}")

    def cell(r, k, scale):
        return f"{scale * r[k]:5.1f} [{scale * r[k + '_lo']:.1f}–{scale * r[k + '_hi']:.1f}]"
    for name, r in sorted(results.items(), key=lambda x: -x[1]["chrf"]):
        print(f"{name:24} {r['n']:4} {cell(r, 'chrf', 1):>18} {cell(r, 'masked', 100):>18} "
              f"{cell(r, 'over_masking', 100) if gold else '':>18}")
    out = args.out or args.data_dir / "utility.csv"
    keys = ["n", "chrf", "chrf_lo", "chrf_hi", "masked", "masked_lo", "masked_hi",
            "over_masking", "over_masking_lo", "over_masking_hi"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["system_or_condition", *keys])
        for name, r in results.items():
            w.writerow([name, *[r[k] for k in keys]])
    print(f"wrote {out}")
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
