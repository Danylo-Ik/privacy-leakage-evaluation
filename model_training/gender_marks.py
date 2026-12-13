"""Grammatical gender markers next to masked people (RQ3), rules only.

Counts words in a masked text that show a person's gender although the name is hidden:
past-tense verbs in the singular ("звернулася"), feminine role nouns ("позивачка",
"вдова") and personal pronouns ("вона", "він"). Masculine role nouns ("відповідача") are
not counted: legal Ukrainian uses them for women too, so they show nothing. Only sentences that mention a masked
person (a placeholder ОСОБА_n) or a first-person narrator ("я", "мене", ...) are read. A
feminine word within five words of «особа» or «сторона» is not counted: it agrees with that
noun, whatever the person's gender ("особа ОСОБА_1 звернулася", the neutral rewrite's device).

Used to check the gender-neutral rewrite, and for totals over the registry decisions
(totals only, no decision is kept or shown).

Usage:
    python model_training/gender_marks.py DATA_DIR [--systems gold_full,gold_full_neutral]
"""
import argparse
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

st = common.st
SENTENCE = re.compile(r"[^.!?\n]+[.!?]?")
WORD = re.compile(r"[А-Яа-яІіЇїЄєҐґ’'-]+")
PERSON_PH = re.compile(r"ОСОБА_\d+")
ANY_PH = re.compile(r"[А-ЯІЇЄҐ]+_\d+")
FIRST_PERSON = {"я", "мене", "мені", "мною"}
NEUTRAL_HEADS = {"особа", "сторона"}  # feminine nouns used for anyone
NEAR = 5
PRONOUNS = {"він": "M", "нього": "M", "ним": "M", "йому": "M",
            "вона": "F", "неї": "F", "нею": "F", "їй": "F"}
# role nouns by their nominative singular (lemma) -> gender; feminine and masculine pairs
ROLES = {}
for m, f in [("позивач", "позивачка"), ("відповідач", "відповідачка"),
             ("заявник", "заявниця"), ("громадянин", "громадянка"),
             ("свідок", "свідкиня"), ("представник", "представниця"),
             ("потерпілий", "потерпіла"), ("обвинувачений", "обвинувачена"),
             ("засуджений", "засуджена"), ("підозрюваний", "підозрювана"),
             ("вдівець", "вдова"), ("пенсіонер", "пенсіонерка"),
             ("працівник", "працівниця"), ("вчитель", "вчителька"),
             ("скаржник", "скаржниця"), ("боржник", "боржниця"),
             ("стягувач", "стягувачка"), ("власник", "власниця")]:
    ROLES[f] = "F"  # masculine forms are generic in legal style
ROLES["вдівець"] = "M"


@lru_cache(maxsize=1)
def morph():
    import pymorphy3
    return pymorphy3.MorphAnalyzer(lang="uk")


@lru_cache(maxsize=20000)
def word_gender(word):
    """'M', 'F' or None for one lower-case word."""
    if word in PRONOUNS:
        return PRONOUNS[word]
    parses = morph().parse(word)
    for p in parses:
        if p.normal_form in ROLES and "NOUN" in p.tag and "plur" not in p.tag:
            return ROLES[p.normal_form]
    if any("NOUN" in p.tag and "plur" in p.tag for p in parses):
        return None  # "героїв" is a plural noun, not a verb
    verbs = {p.tag.gender for p in parses if "VERB" in p.tag and "past" in p.tag}
    if len(verbs) == 1 and verbs <= {"masc", "femn"}:  # "було" (neuter) and plurals are not counted
        return {"masc": "M", "femn": "F"}[verbs.pop()]
    return None


def marks(text):
    """[(gender, word)] in the sentences that mention a masked person or a narrator."""
    out = []
    for s in SENTENCE.findall(text):
        words = [w.lower() for w in WORD.findall(ANY_PH.sub(" ", s))]  # "ОСОБА_1" is no word
        if not (PERSON_PH.search(s) or FIRST_PERSON & set(words)):
            continue
        for i, w in enumerate(words):
            g = word_gender(w)
            if g == "F" and NEUTRAL_HEADS & set(words[max(0, i - NEAR):i + NEAR + 1]):
                continue
            if g:
                out.append((g, w))
    return out


def neuter_verbs(text):
    """Neuter past-tense verbs other than "було" in sentences about a masked person.

    The neutral rewrite must not make these: "особа ОСОБА_1 здобуло" hides the gender only
    by breaking the grammar."""
    out = []
    for s in SENTENCE.findall(text):
        if not PERSON_PH.search(s):
            continue
        for w in WORD.findall(ANY_PH.sub(" ", s)):
            w = w.lower()
            if w != "було" and any("VERB" in p.tag and "past" in p.tag and "neut" in p.tag
                                   for p in morph().parse(w)):
                out.append(w)
    return out


def summary(rows):
    """Per system: documents, share with any marker, markers per document, top words."""
    by = {}
    for r in rows:
        by.setdefault(r["system_or_condition"], []).append(marks(r["masked_text"]))
    out = {}
    for name, docs in by.items():
        words = Counter(w for d in docs for _, w in d)
        out[name] = {"n": len(docs), "any": sum(bool(d) for d in docs) / len(docs),
                     "per_doc": sum(len(d) for d in docs) / len(docs),
                     "top": words.most_common(8)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--systems", default="gold_full,gold_full_neutral")
    args = ap.parse_args(argv)
    keep = set(args.systems.split(","))
    rows = [r for r in st.read_jsonl(args.data_dir / "masked_docs.jsonl")
            if r["system_or_condition"] in keep]
    print(f"{'system':28} {'docs':>5} {'any marker':>11} {'per doc':>8}  most common")
    for name, s in summary(rows).items():
        top = ", ".join(f"{w} {n}" for w, n in s["top"])
        print(f"{name:28} {s['n']:5} {s['any']:11.2f} {s['per_doc']:8.1f}  {top}")
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
