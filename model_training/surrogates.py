"""Surrogate names instead of ОСОБА_n placeholders (RQ3).

Usage:
    python model_training/surrogates.py DATA_DIR [--bases gold_full,rule,spacy,llm,stanza,ner13]
                                                 [--modes naive,aware] [--out FILE]
    python model_training/surrogates.py data/real --texts texts.jsonl --bases ner13 --modes aware

Takes existing rows of DATA_DIR/masked_docs.jsonl (the "bases") and replaces every ОСОБА_n
span with a made-up name. Other placeholders (МІСЦЕ_n, КОД_n, ...) stay. New rows are
named `<base>_sur_<mode>` and merged into the file: rows with those names are replaced,
everything else is kept. masked_spans keep the same offsets as the base row, so recall is
the same as the base; only what the attacker reads changes.

Modes:
- naive: one random name per person, any gender, always in the nominative
  ("Суд заслухав Кирило Ткачук"). Plan mechanism (d): wrong gender or case can signal
  what was replaced.
- aware: same gender as the original person, same surname class (-енко, -чук, -ський,
  -ишин) and every word inflected to the case of the word it replaces
  ("Суд заслухав Кирила Ткачука").

How a span is read: each capitalised word is analysed with pymorphy3 (Name / Patr / Surn
tags give the name part and its possible cases and genders); initials map to the first
name, then the patronymic. A person's gender is voted over all their mentions (first names
and patronymics first). Each mention then gets one case: the one most of its words can
take for that gender. Surrogates are generated with the declension tables below, not with
pymorphy3, so the output is predictable.

Surrogate names are chosen outside the synthetic population: the pools below avoid every
name in data_understanding/population.py, and names found in DATA_DIR/population.csv are
dropped at load time, so a surrogate can never be a candidate in the attack.
"""
import argparse
import csv
import json
import random
import re
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

st = common.st
CASES = ("nom", "gen", "dat", "acc", "ins", "loc", "voc")
PYMORPHY_CASE = {"nomn": "nom", "gent": "gen", "datv": "dat", "accs": "acc", "ablt": "ins",
                 "loct": "loc", "voct": "voc"}

# ---------- pools (none of these names is in data_understanding/population.py) ----------

MALE_FIRST = ("Леонід Борис Арсен Ростислав Мирослав Святослав Станіслав Руслан Едуард "
              "Валентин Тимофій Аркадій Валерій Геннадій Матвій Кирило Данило").split()
FEMALE_FIRST = ("Зінаїда Раїса Антоніна Маргарита Поліна Злата Аліна Ярослава Мирослава "
                "Василина Ангеліна Єлизавета Стефанія Таїсія Євгенія Валерія Анастасія").split()
SURNAMES = {
    "enko": "Лавриненко Шаповаленко Чумаченко Діденко Гайдаренко Филипенко Костенко Фоменко "
            "Лещенко Осадченко".split(),
    "chuk": "Ткачук Гнатюк Микитюк Кирилюк Тарасюк Головчук Сорочук Мазурчук".split(),
    "skyi": "Соколовський Лисовський Березовський Висоцький Корчинський Гнатківський".split(),
    "yshyn": "Гаврилишин Лесишин Мартинишин Стасишин".split(),
}

# ---------- declension (endings per case: nom gen dat acc ins loc voc) ----------

HARD_M = ("", "а", "ові", "а", "ом", "ові", "е")          # Леонід, Ткачук (masc)
IY_M = ("й", "я", "єві", "я", "єм", "єві", "ю")           # Тимофій (stem Тимофі)
O_M = ("о", "а", "ові", "а", "ом", "ові", "е")            # Кирило (stem Кирил)
A_F = ("а", "и", "і", "у", "ою", "і", "о")                # Зінаїда (stem Зінаїд)
IYA_F = ("я", "ї", "ї", "ю", "єю", "ї", "є")              # Стефанія (stem Стефані)
ENKO_M = ("о", "а", "ові", "а", "ом", "ові", "у")         # Лавриненко (stem Лавриненк)
CHUK_M = ("", "а", "ові", "а", "ом", "ові", "у")          # Ткачук, Гаврилишин
ADJ_M = ("ий", "ого", "ому", "ого", "им", "ому", "ий")    # Соколовський (stem Соколовськ)
ADJ_F = ("а", "ої", "ій", "у", "ою", "ій", "а")
PATR_M = ("", "а", "у", "а", "ем", "у", "у")              # Леонідович
PATR_F = ("а", "и", "і", "у", "ою", "і", "о")             # Леонідівна (stem Леонідівн)


def decline(stem, endings, case):
    return stem + endings[CASES.index(case)]


def first_name(name, case, gender):
    if gender == "F":
        if name.endswith("ія"):
            return decline(name[:-1], IYA_F, case)
        return decline(name[:-1], A_F, case)
    if name.endswith("ій"):
        return decline(name[:-1], IY_M, case)
    if name.endswith("о"):
        return decline(name[:-1], O_M, case)
    return decline(name, HARD_M, case)


def patronymic(father, case, gender):
    """Patronymic from the father's first name, e.g. Тимофій -> Тимофійович / Тимофіївна."""
    if father.endswith("ій"):
        m, f = father[:-1] + "йович", father[:-1] + "ївна"
    elif father.endswith("о"):
        m, f = father[:-1] + "ович", father[:-1] + "івна"
    else:
        m, f = father + "ович", father + "івна"
    return decline(f[:-1], PATR_F, case) if gender == "F" else decline(m, PATR_M, case)


def surname(name, case, gender):
    kind = surname_class(name)
    if kind == "skyi":
        return decline(name[:-2], ADJ_F if gender == "F" else ADJ_M, case)
    if gender == "F":  # -енко, -чук, -ишин do not decline for women
        return name
    if kind == "enko":
        return decline(name[:-1], ENKO_M, case)
    return decline(name, CHUK_M, case)


def surname_class(word):
    """Declension class from any form of a surname (None if unclear)."""
    w = word.lower()
    if re.search(r"[еє]нк[оауі]", w):
        return "enko"
    if re.search(r"(?:ськ|цьк)", w):
        return "skyi"
    if re.search(r"ишин", w):
        return "yshyn"
    if re.search(r"(?:чук|юк|ук)(?:а|ові|у|ом|е)?$", w):
        return "chuk"
    return None


# ---------- reading the original span ----------

TOKEN = re.compile(r"[A-ZА-ЯІЇЄҐ]\.|[\w’'-]+")


@lru_cache(maxsize=1)
def morph():
    import pymorphy3
    return pymorphy3.MorphAnalyzer(lang="uk")


CASE_ORDER = ("nom", "gen", "acc", "dat", "ins", "loc", "voc")  # tie-break: commonest first


@lru_cache(maxsize=1)
def gazetteer():
    """Every case form of the masker's first-name list (resources/first_names_uk.txt) ->
    {(case, gender)}. Forms come from pymorphy3 where it knows the name, else from the
    declension tables above (pymorphy3 has no Name entry for e.g. Володимир, Богдан)."""
    gender, forms = None, {}
    lines = (HERE / "resources" / "first_names_uk.txt").read_text(encoding="utf-8").splitlines()
    for line in lines:
        if line.startswith("#"):
            gender = {"# male": "M", "# female": "F"}.get(line.strip(), None)
            continue
        for name in line.split():
            hits = [p for p in morph().parse(name) if "Name" in p.tag]
            if hits:
                for p in hits:
                    for f in p.lexeme:
                        c = PYMORPHY_CASE.get(f.tag.case)
                        if c and "plur" not in f.tag:
                            g = {"masc": "M", "femn": "F"}.get(f.tag.gender, gender)
                            forms.setdefault(f.word.lower(), set()).add((c, gender or g))
            elif gender:
                for c in CASES:
                    forms.setdefault(first_name(name, c, gender).lower(), set()).add((c, gender))
            else:
                forms.setdefault(name.lower(), set()).add(("nom", None))
    return forms


@lru_cache(maxsize=4096)
def analyse(word):
    """(part, options) of a capitalised name word: options = [(case, gender)], best first.

    Order: a form of a known first name; a word shaped like a surname (-енко, -чук,
    -ський, -ишин), which pymorphy3 sometimes guesses to be a first name; then the first
    pymorphy3 tag found among Patr, Name, Surn; else a surname (or a patronymic by its
    suffix) with the cases of its noun or adjective parses.
    """
    gaz = gazetteer().get(word.lower())
    if gaz:
        return "first", tuple(sorted(gaz, key=lambda o: CASE_ORDER.index(o[0])))
    parses = morph().parse(word)
    gender_of = {"masc": "M", "femn": "F"}

    def opts(ps):
        return tuple((PYMORPHY_CASE[p.tag.case], gender_of.get(p.tag.gender)) for p in ps
                     if p.tag.case in PYMORPHY_CASE and "plur" not in p.tag)

    if surname_class(word):
        surn = [p for p in parses if "Surn" in p.tag]
        return "surname", opts(surn or [p for p in parses if {"NOUN", "ADJF"} & set(p.tag.grammemes)])
    for tag, part in (("Patr", "patronymic"), ("Name", "first"), ("Surn", "surname")):
        hits = [p for p in parses if tag in p.tag]
        if hits and opts(hits):
            return part, opts(hits)
    if common.PATRONYMIC.search(word.lower()):
        return "patronymic", ((None, "F" if re.search(r"[іи]вн", word.lower()) else "M"),)
    return "surname", opts([p for p in parses if {"NOUN", "ADJF"} & set(p.tag.grammemes)])


def read_span(text):
    """Tokens of a name span: dicts with kind (initial/word/other), text, part, options."""
    out, last, n_init = [], 0, 0
    for m in TOKEN.finditer(text):
        if m.start() > last:
            out.append({"kind": "other", "text": text[last:m.start()]})
        w = m.group(0)
        if w.endswith("."):
            out.append({"kind": "initial", "text": w, "part": ("first", "patronymic")[min(n_init, 1)]})
            n_init += 1
        elif w[0].isupper():
            part, options = analyse(w)
            out.append({"kind": "word", "text": w, "part": part, "options": options})
        else:
            out.append({"kind": "other", "text": w})
        last = m.end()
    if last < len(text):
        out.append({"kind": "other", "text": text[last:]})
    return out


def vote_gender(tokens):
    """A person's gender from all their name words: unambiguous first names and
    patronymics count first, then surnames; None if nothing decides it."""
    for parts in (("first", "patronymic"), ("surname",)):
        votes = []
        for t in tokens:
            if t["kind"] == "word" and t["part"] in parts:
                genders = {g for _, g in t["options"] if g}
                if len(genders) == 1:
                    votes += genders
        if votes:
            return max(("M", "F"), key=votes.count)
    return None


def resolve_cases(tokens, gender):
    """One case per mention: the case most words can take (given the gender), commonest
    first on ties. A word that cannot take it keeps its own best reading."""
    possible = []
    for t in tokens:
        if t["kind"] != "word":
            continue
        opts = [c for c, g in t["options"] if c and (gender is None or g in (gender, None))]
        opts = opts or [c for c, _ in t["options"] if c]
        possible.append((t, opts))
    counts = {c: sum(c in o for _, o in possible) for c in CASES}
    best = max(CASE_ORDER, key=lambda c: (counts[c], -CASE_ORDER.index(c)))
    if counts[best] == 0:
        best = "nom"
    for t, opts in possible:
        t["case"] = best if (best in opts or not opts) else opts[0]
    return tokens


# ---------- choosing and rendering surrogates ----------

@lru_cache(maxsize=8)
def pools(exclude=frozenset()):
    ok = lambda names: [n for n in names if n not in exclude]  # noqa: E731
    return {"M": ok(MALE_FIRST), "F": ok(FEMALE_FIRST), "father": ok(MALE_FIRST),
            "surname": {k: ok(v) for k, v in SURNAMES.items()}}


def population_names(data_dir):
    path = Path(data_dir) / "population.csv"
    if not path.exists():
        return frozenset()
    names = set()
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            names |= {row.get("first_name"), row.get("patronymic"), row.get("surname")}
    return frozenset(n for n in names if n)


def choose_identity(rng, gender, kind, used, exclude):
    p = pools(exclude)
    kind = kind if kind in p["surname"] and p["surname"][kind] else rng.choice(sorted(p["surname"]))
    first = [n for n in p[gender] if n not in used] or p[gender]
    sur = [n for n in p["surname"][kind] if n not in used] or p["surname"][kind]
    ident = {"gender": gender, "first": rng.choice(first), "father": rng.choice(p["father"]),
             "surname": rng.choice(sur)}
    used |= {ident["first"], ident["surname"]}
    return ident


def render_word(part, case, ident):
    g = ident["gender"]
    if part == "patronymic":
        return patronymic(ident["father"], case, g)
    if part == "surname":
        return surname(ident["surname"], case, g)
    return first_name(ident["first"], case, g)


def render(tokens, ident, mode):
    out = []
    for t in tokens:
        if t["kind"] == "other":
            out.append(t["text"])
        elif t["kind"] == "initial":
            name = ident["first"] if t["part"] == "first" else ident["father"]
            out.append(name[0] + ".")
        else:
            case = t["case"] if mode == "aware" else "nom"
            w = render_word(t["part"], case, ident)
            out.append(w.upper() if t["text"].isupper() and len(t["text"]) > 1 else w)
    return "".join(out)


def surrogate_row(base, text, mode, exclude=frozenset()):
    """A copy of a masked_docs row with ОСОБА_n spans replaced by surrogate names."""
    spans = sorted(base["masked_spans"], key=lambda m: m["start"])
    read = {}
    for m in spans:
        if m["placeholder"].startswith("ОСОБА_"):
            read[(m["start"], m["end"])] = read_span(text[m["start"]:m["end"]])
    # one identity per person (placeholder), gender voted over all their mentions
    rng = random.Random(f"{base['doc_id']}:{base['system_or_condition']}:{mode}")
    used, idents = set(), {}
    for m in spans:
        ph = m["placeholder"]
        if not ph.startswith("ОСОБА_") or ph in idents:
            continue
        toks = [t for m2 in spans if m2["placeholder"] == ph for t in read[(m2["start"], m2["end"])]]
        found = vote_gender(toks)
        for m2 in spans:  # cases are read with the person's gender in mind
            if m2["placeholder"] == ph:  # unknown gender: read as a man, like the surrogate
                resolve_cases(read[(m2["start"], m2["end"])], found or "M")
        kinds = [surname_class(t["text"]) for t in toks if t.get("part") == "surname"]
        if mode == "aware":
            gender = found or "M"
            kind = next((k for k in kinds if k), None)
        else:
            gender, kind = rng.choice(("M", "F")), None
        idents[ph] = choose_identity(rng, gender, kind, used, exclude)
    pieces, new_spans, last = [], [], 0
    for m in spans:
        pieces.append(text[last:m["start"]])
        if m["placeholder"].startswith("ОСОБА_"):
            rep = render(read[(m["start"], m["end"])], idents[m["placeholder"]], mode)
        else:
            rep = m["placeholder"]
        pieces.append(rep)
        new_spans.append({"start": m["start"], "end": m["end"], "placeholder": rep})
        last = m["end"]
    pieces.append(text[last:])
    row = {k: v for k, v in base.items() if k not in ("masked_text", "masked_spans")}
    row.update(system_or_condition=f"{base['system_or_condition']}_sur_{mode}",
               masked_text="".join(pieces), masked_spans=new_spans)
    return row


def surrogate_rows(gold_docs, rows, bases, modes, exclude=frozenset()):
    text = {d["doc_id"]: d["text"] for d in gold_docs}
    return [surrogate_row(r, text[r["doc_id"]], mode, exclude)
            for mode in modes for r in rows if r["system_or_condition"] in bases]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--bases", default="gold_full,rule,spacy,llm,stanza,ner13")
    ap.add_argument("--modes", default="naive,aware")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--texts", default="gold_docs.jsonl",
                    help="file in DATA_DIR with doc_id and text (texts.jsonl for data/real)")
    args = ap.parse_args(argv)

    gold = st.read_jsonl(args.data_dir / args.texts)
    path = args.data_dir / "masked_docs.jsonl"
    rows = st.read_jsonl(path)
    bases = [b for b in args.bases.split(",") if b]
    missing = set(bases) - {r["system_or_condition"] for r in rows}
    if missing:
        print(f"not in {path}: {', '.join(sorted(missing))} (skipped)")
    new = surrogate_rows(gold, rows, set(bases), [m for m in args.modes.split(",") if m],
                         population_names(args.data_dir))
    produced = {r["system_or_condition"] for r in new}
    rows = [r for r in rows if r["system_or_condition"] not in produced] + new
    out = args.out or path
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    errors = st.validate_masked(rows, gold)
    print(f"wrote {len(new)} surrogate rows ({len(produced)} variants), {len(rows)} rows in all, "
          f"to {out}; " + ("valid" if not errors else f"{len(errors)} errors"))
    for e in errors[:20]:
        print("  ", e)
    return not errors


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
