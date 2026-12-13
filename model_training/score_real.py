"""Score maskers on the real test decisions against their gold annotations (RQ4, real data).

Usage:
    python model_training/score_real.py GOLD.jsonl [--masked data/real/masked_docs.jsonl]
                                                   [--out data/real/scores.csv]

GOLD is the task's test file (240-deanonymized-court-decisions_pii-test.jsonl): `original`
text and `annotations` (start, end, entity, pseudonym) with pseudonyms ОСОБА_n, АДРЕСА_n,
НОМЕР_n, ІНФОРМАЦІЯ_n. Uses the project's official rule: a mention is open if any of its
words is less than half masked.

Reports per system, with 95% intervals over decisions (bootstrap):
- mention recall, overall and by type (ОСОБА, АДРЕСА, НОМЕР, ІНФОРМАЦІЯ);
- name mentions in the nominative vs other cases (case read with pymorphy3);
- persons protected: share of people (ОСОБА_n) none of whose mentions is open, and the
  share of decisions in which every person is protected;
- over-masking: share of masked characters outside gold spans. Gold leaves public names
  (judges, courts) unmasked, so part of this is the masker hiding public information.

Prints only numbers: no text of a decision is shown or written.
"""
import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

st = common.st
TYPES = ("ОСОБА", "АДРЕСА", "НОМЕР", "ІНФОРМАЦІЯ")
BOOT = 1000


def read_gold(path):
    docs = []
    for r in st.read_jsonl(path):
        spans = []
        for a in r["annotations"]:
            ph = a["pseudonym"].strip()
            kind = re.sub(r"_\d+$", "", ph)
            spans.append({"start": a["start"], "end": a["end"], "type": kind, "entity": ph})
        docs.append({"doc_id": str(r["id"]), "text": st.normalize(r["original"]), "spans": spans})
    return docs


def mention_case(text, s):
    """'nom', 'oblique' or None for a person mention (None: initials only / unknown)."""
    import surrogates
    words = [t for t in surrogates.read_span(text[s["start"]:s["end"]]) if t["kind"] == "word"]
    if not words:
        return None
    surrogates.resolve_cases(words, surrogates.vote_gender(words) or "M")
    return "nom" if words[0]["case"] == "nom" else "oblique"


def score_doc(doc, row):
    text = doc["text"]
    covered = [False] * len(text)
    for m in row["masked_spans"]:
        for i in range(m["start"], m["end"]):
            covered[i] = True
    gold = [False] * len(text)
    c = {}

    def add(k, v=1):
        c[k] = c.get(k, 0) + v
    people = {}
    for s in doc["spans"]:
        for i in range(s["start"], s["end"]):
            gold[i] = True
        op = common.span_open(text, s, covered)
        groups = ["all", s["type"]]
        if s["type"] == "ОСОБА":
            people[s["entity"]] = people.get(s["entity"], False) or op
            case = s.setdefault("case", mention_case(text, s))
            if case:
                groups.append(f"case={case}")
        for g in groups:
            add(f"n:{g}")
            add(f"closed:{g}", not op)
    add("persons", len(people))
    add("persons_safe", sum(not v for v in people.values()))
    add("docs", 1)
    add("docs_safe", int(people != {} and not any(people.values())))
    add("masked_chars", sum(covered))
    add("over_chars", sum(1 for i, x in enumerate(covered) if x and not gold[i]))
    return c


def metrics(c):
    def r(a, b):
        return c.get(a, 0) / c[b] if c.get(b) else float("nan")
    out = {"mention": r("closed:all", "n:all")}
    for t in TYPES:
        out[t] = r(f"closed:{t}", f"n:{t}")
    out["nom"] = r("closed:case=nom", "n:case=nom")
    out["oblique"] = r("closed:case=oblique", "n:case=oblique")
    out["persons"] = r("persons_safe", "persons")
    out["all_persons_doc"] = r("docs_safe", "docs")
    out["over"] = r("over_chars", "masked_chars")
    return out


def total(counts):
    t = {}
    for c in counts:
        for k, v in c.items():
            t[k] = t.get(k, 0) + v
    return t


def evaluate(docs, rows, boot=BOOT):
    by_doc = {d["doc_id"]: d for d in docs}
    systems = {}
    for r in rows:
        if r["doc_id"] in by_doc and not r.get("llm_failed"):
            systems.setdefault(r["system_or_condition"], []).append(r)
    results = {}
    for name, rs in systems.items():
        per = [score_doc(by_doc[r["doc_id"]], r) for r in rs]
        m = metrics(total(per))
        rng = random.Random(0)
        samples = [metrics(total(rng.choices(per, k=len(per)))) for _ in range(boot)]
        ci = {}
        for k in ("mention", "persons", "all_persons_doc"):
            v = sorted(s[k] for s in samples)
            ci[k] = (v[int(0.025 * boot)], v[int(0.975 * boot) - 1])
        results[name] = {"n": len(rs), **m, "ci": ci}
    return results


def print_table(results):
    cols = ["mention", *TYPES, "nom", "oblique", "persons", "all_persons_doc", "over"]
    heads = ["mention", "ОСОБА", "АДРЕСА", "НОМЕР", "ІНФО", "nom", "oblique", "persons",
             "all-pers", "over"]
    print(f"{'system':12} {'n':>4} " + " ".join(f"{h:>8}" for h in heads))
    for name, r in results.items():
        print(f"{name:12} {r['n']:4} " + " ".join(f"{r[c]:8.2f}" for c in cols))
    print("\n95% intervals (decisions resampled):")
    print(f"{'system':12} {'mention':>14} {'persons':>14} {'all persons':>14}")
    for name, r in results.items():
        print(f"{name:12} " + " ".join(f"{r['ci'][k][0]:.2f}–{r['ci'][k][1]:.2f}".rjust(14)
                                       for k in ("mention", "persons", "all_persons_doc")))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("gold", type=Path)
    ap.add_argument("--masked", type=Path, default=Path("data/real/masked_docs.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/real/scores.csv"))
    ap.add_argument("--boot", type=int, default=BOOT)
    args = ap.parse_args(argv)
    docs = read_gold(args.gold)
    rows = st.read_jsonl(args.masked)
    n_mentions = sum(len(d["spans"]) for d in docs)
    n_people = sum(len({s["entity"] for s in d["spans"] if s["type"] == "ОСОБА"}) for d in docs)
    print(f"{len(docs)} decisions, {n_mentions} gold mentions, {n_people} persons")
    results = evaluate(docs, rows, args.boot)
    print_table(results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        keys = [k for k in next(iter(results.values())) if k != "ci"]
        w.writerow(["system", *keys, "mention_lo", "mention_hi", "persons_lo", "persons_hi"])
        for name, r in results.items():
            w.writerow([name, *[r[k] for k in keys], *r["ci"]["mention"], *r["ci"]["persons"]])
    print(f"wrote {args.out}")
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
