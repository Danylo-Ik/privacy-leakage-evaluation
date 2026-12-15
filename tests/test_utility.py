"""Utility of masked versions: chrF against the original, masked share, over-masking."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))

import utility  # noqa: E402

TEXT = "Позивач Іван Петренко мешкає у місті Львів."
NAME = (8, 21)   # "Іван Петренко"
CITY = (31, 42)  # "місті Львів"


def row(system, masked_text, spans, **extra):
    return {"doc_id": "D1", "system_or_condition": system, "masked_text": masked_text,
            "masked_spans": [{"start": a, "end": b, "placeholder": "X"} for a, b in spans],
            **extra}


def test_chrf_identity_and_ignores_spaces():
    assert utility.chrf(utility.chrf_stats(TEXT, TEXT)) == 100
    assert utility.chrf(utility.chrf_stats(TEXT.replace(" ", "  "), TEXT)) == 100
    assert utility.chrf(utility.chrf_stats("", TEXT)) == 0


def test_more_masking_lowers_chrf():
    one = TEXT.replace("Іван Петренко", "ОСОБА_1")
    two = one.replace("місті Львів", "МІСЦЕ_1")
    s1, s2 = (utility.chrf(utility.chrf_stats(t, TEXT)) for t in (one, two))
    assert 100 > s1 > s2 > 0


def test_masked_share_and_over_masking():
    gold = {"D1": [{"start": NAME[0], "end": NAME[1]}]}
    rows = [row("exact", "Позивач ОСОБА_1 мешкає у місті Львів.", [NAME]),
            row("over", "Позивач ОСОБА_1 мешкає у МІСЦЕ_1.", [NAME, CITY]),
            row("llm", "x", [], llm_failed=True),
            row("gold_full_neutral", "x", [], neutral_failed=True)]
    res = utility.evaluate({"D1": TEXT}, rows, gold, boot=10)
    assert set(res) == {"exact", "over", "unmasked"}
    assert res["exact"]["over_masking"] == 0
    free = sum(ch.isalnum() for ch in TEXT) - sum(ch.isalnum() for ch in TEXT[NAME[0]:NAME[1]])
    city = sum(ch.isalnum() for ch in TEXT[CITY[0]:CITY[1]])
    assert res["over"]["over_masking"] == city / free
    assert res["over"]["masked"] == (NAME[1] - NAME[0] + CITY[1] - CITY[0]) / len(TEXT)
    assert res["unmasked"]["chrf"] == 100 and res["unmasked"]["masked"] == 0
    assert res["unmasked"]["chrf"] > res["exact"]["chrf"] > res["over"]["chrf"]


def test_runs_on_real_layout_without_gold(tmp_path):
    (tmp_path / "texts.jsonl").write_text(json.dumps({"doc_id": "D1", "text": TEXT},
                                                     ensure_ascii=False) + "\n", encoding="utf-8")
    (tmp_path / "masked_docs.jsonl").write_text(
        json.dumps(row("rule", "Позивач ОСОБА_1 мешкає у місті Львів.", [NAME]),
                   ensure_ascii=False) + "\n", encoding="utf-8")
    assert utility.main([str(tmp_path), "--boot", "5"])
    lines = (tmp_path / "utility.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("system_or_condition,n,chrf")
    assert {ln.split(",")[0] for ln in lines[1:]} == {"rule", "unmasked"}
