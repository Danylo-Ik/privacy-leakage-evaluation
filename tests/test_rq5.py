import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data_understanding"))

import exposure  # noqa: E402
import registry_qi as rq  # noqa: E402


def test_scan_finds_types_next_to_a_person():
    text = ("Обвинувачений ОСОБА_1, 1985 року народження, уродженець с. Гракове, "
            "раніше не судимий, одружений, має на утриманні двох малолітніх дітей, "
            "працює водієм.")
    found, ids = rq.scan(text)
    assert ids == {"1"}
    for qi in ("birth_year", "settlement", "prior_conviction", "family_status", "children",
               "occupation"):
        assert found.get(qi) == {"1"}, qi


def test_place_of_a_court_or_far_away_does_not_count():
    text = "Шевченківський районний суд м. Києва розглянув справу щодо ОСОБА_1."
    found, _ = rq.scan(text)
    assert "settlement" not in found
    far = "ОСОБА_1 подав позов." + " Суд вирішив." * 40 + " Він одружений."
    assert "family_status" not in rq.scan(far)[0]
    other_paragraph = "ОСОБА_1 подав позов.\n\nВін одружений."
    assert "family_status" not in rq.scan(other_paragraph)[0]


def test_count_gives_totals_only():
    texts = ["ОСОБА_1, 1990 р. н., одружений.", "Текст без осіб.", "ОСОБА_2 і ОСОБА_3."]
    res = rq.count(texts)
    assert (res["decisions"], res["with_person"], res["persons"]) == (3, 2, 3)
    assert res["per_type"]["family_status"] == 1
    assert res["types_per_person"][2] == 1 and res["types_per_person"][0] == 2


def test_expected_exposure():
    assert exposure.expected_exposed(0.0, [1, 5]) == 0
    assert exposure.expected_exposed(1.0, [1, 5]) == 1
    assert exposure.expected_exposed(0.5, [1, 2]) == pytest.approx((0.5 + 0.75) / 2)
