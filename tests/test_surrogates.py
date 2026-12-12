import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model_training"))
sys.path.insert(0, str(ROOT / "data_understanding"))

import conditions as cd  # noqa: E402
import population  # noqa: E402
import seed_tools as st  # noqa: E402
import surrogates as sg  # noqa: E402

ALL_FIRST = set(sg.MALE_FIRST) | set(sg.FEMALE_FIRST)


@pytest.mark.parametrize("args,expected", [
    ((sg.first_name, "Леонід", "voc", "M"), "Леоніде"),
    ((sg.first_name, "Тимофій", "ins", "M"), "Тимофієм"),
    ((sg.first_name, "Кирило", "gen", "M"), "Кирила"),
    ((sg.first_name, "Зінаїда", "ins", "F"), "Зінаїдою"),
    ((sg.first_name, "Стефанія", "acc", "F"), "Стефанію"),
    ((sg.patronymic, "Леонід", "dat", "M"), "Леонідовичу"),
    ((sg.patronymic, "Тимофій", "gen", "F"), "Тимофіївни"),
    ((sg.patronymic, "Кирило", "nom", "F"), "Кирилівна"),
    ((sg.surname, "Ткачук", "gen", "M"), "Ткачука"),
    ((sg.surname, "Ткачук", "gen", "F"), "Ткачук"),
    ((sg.surname, "Лавриненко", "ins", "M"), "Лавриненком"),
    ((sg.surname, "Соколовський", "ins", "F"), "Соколовською"),
    ((sg.surname, "Соколовський", "dat", "M"), "Соколовському"),
    ((sg.surname, "Гаврилишин", "loc", "M"), "Гаврилишинові"),
])
def test_declension(args, expected):
    f, *rest = args
    assert f(*rest) == expected


def test_pools_avoid_population_names():
    pop_first = set(population.MALE) | set(population.FEMALE)
    pop_patr = {p for m, f, _ in population.MALE.values() for p in (m, f)}
    pop_sur = set(population.REAL_SURNAMES) | set(population.constructed_surnames())
    pool_sur = {s for v in sg.SURNAMES.values() for s in v}
    assert not ALL_FIRST & pop_first
    assert not pool_sur & pop_sur
    pool_patr = {sg.patronymic(f, "nom", g) for f in sg.MALE_FIRST for g in "MF"}
    assert not pool_patr & pop_patr


def test_pools_drop_excluded_names():
    p = sg.pools(frozenset({"Ткачук", "Леонід"}))
    assert "Ткачук" not in p["surname"]["chuk"] and "Леонід" not in p["M"]


def row_for(text, mentions):
    spans = []
    for surface, ph in mentions:
        i = text.index(surface, spans[-1]["end"] if spans else 0)
        spans.append({"start": i, "end": i + len(surface), "placeholder": ph})
    return {"doc_id": "X", "system_or_condition": "gold_full", "masked_text": "",
            "masked_spans": spans}


def reps(row):
    return [m["placeholder"] for m in row["masked_spans"]]


def test_aware_follows_case_gender_and_class():
    text = "Суд заслухав Тараса Петровича Ковальчинського. Тарас Ковальчинський пояснив."
    row = sg.surrogate_row(row_for(text, [("Тараса Петровича Ковальчинського", "ОСОБА_1"),
                                          ("Тарас Ковальчинський", "ОСОБА_1")]), text, "aware")
    (f1, p1, s1), (f2, s2) = (r.split() for r in reps(row))
    assert f2 in sg.MALE_FIRST and f1 != f2 and f1[:3] == f2[:3]
    assert p1.endswith("ича") and s1.endswith("ого") and s2.endswith("ий")
    assert "Тарас" not in row["masked_text"] and "Ковальчинськ" not in row["masked_text"]


def test_aware_female_accusative_and_invariant_surname():
    text = "Позивачка Оксана Миколаївна Вигаданчук звернулася. Суд вислухав Оксану Миколаївну."
    row = sg.surrogate_row(row_for(text, [("Оксана Миколаївна Вигаданчук", "ОСОБА_1"),
                                          ("Оксану Миколаївну", "ОСОБА_1")]), text, "aware")
    (f1, p1, s1), (f2, p2) = (r.split() for r in reps(row))
    assert f1 in sg.FEMALE_FIRST and p1.endswith(("івна", "ївна"))  # Геннадіївна
    assert s1 in sg.SURNAMES["chuk"]
    assert f2.endswith(("у", "ю")) and p2.endswith(("івну", "ївну"))


def test_naive_is_nominative_and_consistent():
    text = "Суд заслухав Тараса Петровича. Тарас Петрович пояснив."
    row = sg.surrogate_row(row_for(text, [("Тараса Петровича", "ОСОБА_1"),
                                          ("Тарас Петрович", "ОСОБА_1")]), text, "naive")
    a, b = reps(row)
    assert a == b and a.split()[0] in ALL_FIRST


def test_initials_and_other_placeholders():
    text = "Ковальчинський Т. П. з міста Харків"
    base = row_for(text, [("Ковальчинський Т. П.", "ОСОБА_1"), ("Харків", "МІСЦЕ_1")])
    row = sg.surrogate_row(base, text, "aware")
    person, place = reps(row)
    sur, i1, i2 = person.split()
    assert len(i1) == len(i2) == 2 and i1.endswith(".") and place == "МІСЦЕ_1"
    assert row["masked_text"].endswith("з міста МІСЦЕ_1")


def test_two_people_get_different_names():
    text = "Іван Петренко та Оксана Шевчук."
    row = sg.surrogate_row(row_for(text, [("Іван Петренко", "ОСОБА_1"),
                                          ("Оксана Шевчук", "ОСОБА_2")]), text, "aware")
    a, b = reps(row)
    assert a.split()[0] in sg.MALE_FIRST and b.split()[0] in sg.FEMALE_FIRST
    assert a.split()[1] != b.split()[1]


def test_main_on_seed(tmp_path):
    st.build(tmp_path)
    cd.main([str(tmp_path)])
    assert sg.main([str(tmp_path), "--bases", "gold_full,gold_drop_p20"])
    rows = st.read_jsonl(tmp_path / "masked_docs.jsonl")
    names = {r["system_or_condition"] for r in rows}
    assert {"gold_full_sur_naive", "gold_full_sur_aware", "gold_drop_p20_sur_aware",
            "gold_full", "gold_keep_patronymic"} <= names
    for r in rows:
        if r["system_or_condition"] == "gold_full_sur_aware":
            assert "ОСОБА_" not in r["masked_text"]
    # rerunning replaces the surrogate rows instead of adding a second copy
    n = len(rows)
    assert sg.main([str(tmp_path), "--bases", "gold_full,gold_drop_p20"])
    assert len(st.read_jsonl(tmp_path / "masked_docs.jsonl")) == n


def test_reading_uses_name_list_and_surname_shape():
    # pymorphy3 has no Name entry for Володимир and guesses Name for unknown -енко words
    part, opts = sg.analyse("Володимира")
    assert part == "first" and ("gen", "M") in opts
    assert sg.analyse("Лук’яненко")[0] == "surname"


def test_gender_decides_ambiguous_forms():
    # Мар’яна: a woman (nom) or Мар’ян (gen); the patronymic settles it
    text = "Мар’яна Іванівна прийшла."
    row = sg.surrogate_row(row_for(text, [("Мар’яна Іванівна", "ОСОБА_1")]), text, "aware")
    first, patr = reps(row)[0].split()
    assert first in sg.FEMALE_FIRST and patr.endswith(("івна", "ївна"))
