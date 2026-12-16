"""Count quasi-identifiers next to ОСОБА_n in the registry decisions; prints counts only.
Usage: python data_understanding/registry_qi.py [PARQUET] [--window N] | --check [DIR]"""
import argparse
import bisect
import csv
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

ROOT = HERE.parent
DEFAULT_PARQUET = ROOT / "data_drive" / "train" / "2024-court-decisions.parquet"
WINDOW = 200
PERSON = re.compile(r"ОСОБА_(\d+)")
B, E = r"(?<![\w’])", r"(?![\w’])"
CAP = r"[А-ЯІЇЄҐ][а-яіїєґ’'-]+"

PATTERNS = {
    "birth_year": [r"\d{1,2}\.\d{1,2}\.(?:19|20)\d{2}\s*(?:року\s*|р\.\s*)?народження",
                   r"(?:19|20)\d{2}\s*(?:року|р\.)\s*народження",
                   r"(?:19|20)\d{2}\s*р\.\s*н\.", r"народи(?:вся|лася)\s+[^.]{0,30}?(?:19|20)\d{2}"],
    "age": [r"\d{1,3}[- ]?(?:річн|літн)\w*", r"(?:у віці|віком)\s+\d{1,3}",
            B + r"(?:мені|йому|їй|виповнилося|виповнився)\s+\d{1,3}\s+(?:рік|роки|років)" + E],
    "settlement": [B + r"(?:с\.|смт\.?|м\.|селищ[еіа]|сел[оіа]|[Мм]іст[оіа])\s*" + CAP],
    "oblast": [CAP + r"(?:[сцз]ьк)(?:ій|ої|а|у)\s+област\w*",
               B + r"(?:Київщин|Львівщин|Одещин|Харківщин|Полтавщин|Вінниччин|Чернігівщин)\w*"],
    "occupation": [r"на\s+посад[іу]\s+" + r"[а-яіїєґ’-]{3,}",
                   B + r"працю(?:є|ючи|юча|ючого|ючої|вав|вала)\s+(?:на\s+посаді\s+)?[а-яіїєґ’-]{4,}",
                   r"за\s+професією", B + r"(?:не\s+працює|не\s+працевлаштован\w*|безробітн\w*)",
                   B + r"пенсіонер\w*", r"фізичн\w+\s+особ\w+[- ]підприєм\w+", B + r"ФОП" + E,
                   B + r"студент\w*",
                   B + r"(?:вчител|вчительк|лікар|фермер|воді|бухгалтер|інженер|кухар|слюсар|агроном|"
                       r"тракторист|листонош|охоронц|охоронець|продав|продавчин|програміст|менеджер|"
                       r"будівельник|електрик|механік|сторож|медичн\w*\s+сестр|медсестр)\w*" + E],
    "family_status": [B + r"(?:не)?одружен\w*", B + r"(?:не)?заміжн\w*", B + r"розлучен\w*",
                      B + r"вдов(?:а|ою|ець|ця|ці|ий)" + E, r"(?:перебува\w+|перебував\w*)\s+у\s+(?:зареєстрованому\s+)?шлюбі",
                      B + r"(?:мій|моя|його|її|свого|своєї|своєю|своїм)\s+(?:чоловік\w*|дружин\w*)" + E,
                      B + r"(?:чоловік\w*|дружин\w*)\s+ОСОБА_\d+", r"розірван\w+\s+шлюбу",
                      B + r"вдів(?:ець|ця|цем)" + E, r"після\s+смерті\s+(?:чоловіка|дружини)"],
    "children": [r"(?:неповнолітн|малолітн)\w*\s+(?:дит\w*|дітей|син\w*|доч\w*|донь\w*)",
                 r"на\s+утриманні\s+(?:\w+\s+){0,3}?(?:дит\w*|дітей|син\w*|доч\w*|донь\w*|неповнолітн\w*|малолітн\w*)",
                 B + r"(?:має|мають|мала|мав)\s+(?:\w+\s+){0,2}?(?:дит\w*|дітей|сина|синів|доньк\w*|дочк\w*)",
                 B + r"(?:одну|одного|двох|трьох|чотирьох|п’ятьох|двоє|троє|четверо|п’ятеро)\s+"
                     r"(?:\w+\s+)?(?:дітей|дитину|дитини|синів|доньок|дочок)" + E,
                 r"(?:не\s+має|без)\s+дітей"],
    "disability": [B + r"інвалідн\w+", r"з\s+інвалідністю", r"груп\w+\s+інвалідності"],
    "military": [B + r"військовослужбов\w+", r"військов\w+\s+частин\w*"],
    "prior_conviction": [r"раніше\s+(?:не\s+)?судим\w*", B + r"судимост\w+", B + r"неодноразово\s+судим\w*"],
    "education": [r"(?:вищ\w+|середн\w+|базов\w+|професійно[- ]технічн\w+)\s+(?:спеціальн\w+\s+)?освіт\w+"],
}
COMPILED = {t: re.compile("|".join(f"(?:{p})" for p in ps)) for t, ps in PATTERNS.items()}
INSTITUTION = re.compile(r"(?:суд|прокуратур|поліці|ГУНП|управлінн|відділ|департамент|служб|"
                         r"центр|установ|колоні|ТЦК|адміністраці|інспекці|рад[аиіу])\w*"
                         r"[^.;\n]{0,40}$", re.I)
PLACES = {"settlement", "oblast"}


def institutional(text, start):
    """Check whether a place belongs to a court or office name."""
    return bool(INSTITUTION.search(text[max(0, start - 60):start]))
SYNTHETIC = {"birth_year": "birth_year", "age": "birth_year", "settlement": "settlement",
             "oblast": "oblast", "occupation": "occupation", "family_status": "family_status",
             "children": "children"}


def paragraphs(text):
    """Find where each paragraph starts."""
    return [0] + [m.end() for m in re.finditer(r"\n\s*\n|\n", text)]


def scan(text, window=WINDOW):
    """Find which quasi-identifiers appear next to which masked person."""
    people = [(m.start(), m.end(), m.group(1)) for m in PERSON.finditer(text)]
    found = {}
    if not people:
        return found, set()
    starts = [p[0] for p in people]
    paras = paragraphs(text)
    for qi, rx in COMPILED.items():
        for m in rx.finditer(text):
            if qi in PLACES and institutional(text, m.start()):
                continue
            para = paras[bisect.bisect_right(paras, m.start()) - 1]
            nxt = bisect.bisect_right(paras, m.start())
            para_end = paras[nxt] if nxt < len(paras) else len(text)
            lo = bisect.bisect_left(starts, max(para, m.start() - window))
            for s, e, pid in people[lo:]:
                if s > min(para_end, m.end() + window):
                    break
                found.setdefault(qi, set()).add(pid)
    return found, {p[2] for p in people}


def count(texts, window=WINDOW):
    """Add up the counts over all decisions."""
    docs = with_person = persons = 0
    per_type, per_type_anywhere = Counter(), Counter()
    types_per_person = Counter()
    for text in texts:
        docs += 1
        found, ids = scan(text, window)
        if not ids:
            continue
        with_person += 1
        persons += len(ids)
        for qi in found:
            per_type[qi] += 1
        for qi, rx in COMPILED.items():
            if rx.search(text):
                per_type_anywhere[qi] += 1
        for pid in ids:
            n = sum(pid in who for who in found.values())
            types_per_person[min(n, 4)] += 1
    return {"decisions": docs, "with_person": with_person, "persons": persons,
            "per_type": per_type, "per_type_anywhere": per_type_anywhere,
            "types_per_person": types_per_person}


def read_parquet(path, batch=2000):
    """Read the decision texts from the parquet file."""
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path)
    for b in f.iter_batches(batch_size=batch, columns=["text"]):
        for t in b.column(0).to_pylist():
            if t:
                yield t


def report(res, window, out=None):
    """Print and save the counts."""
    n = res["with_person"]
    print(f"{res['decisions']} decisions, {n} with a masked person (ОСОБА_n), "
          f"{res['persons']} masked persons; window {window} characters\n")
    print(f"{'quasi-identifier':18}{'next to ОСОБА_n':>18}{'anywhere':>12}")
    rows = []
    for qi in sorted(COMPILED, key=lambda q: -res["per_type"][q]):
        near, anywhere = res["per_type"][qi], res["per_type_anywhere"][qi]
        print(f"{qi:18}{near:>9} {near / n:>7.1%}{anywhere / n:>12.1%}")
        rows.append({"qi_type": qi, "decisions": n, "near_person": near,
                     "near_share": round(near / n, 4), "anywhere_share": round(anywhere / n, 4)})
    tp = res["types_per_person"]
    total = sum(tp.values())
    print("\nquasi-identifier types next to one masked person:")
    for k in range(5):
        label = f"{k}+" if k == 4 else str(k)
        print(f"  {label:>3}: {tp[k] / total:6.1%}")
    if out:
        with open(out, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
            for k in range(5):
                f.write(f"types_per_person_{k}{'+' if k == 4 else ''},{total},{tp[k]},"
                        f"{round(tp[k] / total, 4)},\n")
        print(f"\nwrote {out}")


def check(data_dir, window=WINDOW):
    """Test the patterns on synthetic documents with known answers."""
    import seed_tools as st
    import uniqueness as uq
    gold = {d["doc_id"]: d for d in st.read_jsonl(data_dir / "gold_docs.jsonl")}
    rows = [r for r in st.read_jsonl(data_dir / "masked_docs.jsonl")
            if r["system_or_condition"] == "gold_edrsr_policy"]
    tp, fp, fn = Counter(), Counter(), Counter()
    for r in rows:
        d = gold[r["doc_id"]]
        truth = {s["attr"] for s in uq.exposed_spans(d, r)
                 if s["attr"] and s.get("owner") == d["target_entity_id"]}
        found, _ = scan(r["masked_text"], window)
        said = {SYNTHETIC[q] for q in found if q in SYNTHETIC}
        for attr in set(SYNTHETIC.values()):
            if attr in said and attr in truth:
                tp[attr] += 1
            elif attr in said:
                fp[attr] += 1
            elif attr in truth:
                fn[attr] += 1
    print(f"patterns on {len(rows)} synthetic docs, registry-style masking "
          f"(document level, any person):")
    print(f"{'type':16}{'precision':>11}{'recall':>9}{'docs with it':>14}")
    for attr in sorted(set(SYNTHETIC.values())):
        p = tp[attr] / (tp[attr] + fp[attr]) if tp[attr] + fp[attr] else float("nan")
        rc = tp[attr] / (tp[attr] + fn[attr]) if tp[attr] + fn[attr] else float("nan")
        print(f"{attr:16}{p:>11.0%}{rc:>9.0%}{tp[attr] + fn[attr]:>14}")


def main(argv=None):
    """Run the counts or the check."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("path", nargs="?", type=Path)
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--check", action="store_true", help="test the patterns on synthetic data")
    ap.add_argument("--limit", type=int, help="only the first N decisions")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "registry_qi.csv")
    args = ap.parse_args(argv)
    if args.check:
        check(args.path or ROOT / "data" / "full", args.window)
        return
    texts = read_parquet(args.path or DEFAULT_PARQUET)
    if args.limit:
        texts = (t for i, t in zip(range(args.limit), texts))
    report(count(texts, args.window), args.window, args.out)


if __name__ == "__main__":
    main()
