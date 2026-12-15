"""Hand-check sheet for surrogates: positions, sampling, scoring."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))

import surrogate_check as sc  # noqa: E402

st = sc.st

FULL = ROOT / "data" / "full" / "masked_docs.jsonl"


def test_placed_finds_every_surrogate_in_the_text():
    rows = [r for r in st.read_jsonl(FULL) if "_sur_" in r["system_or_condition"]]
    assert rows
    for r in rows:
        for s, e, m in sc.placed(r):
            assert r["masked_text"][s:e] == m["placeholder"]


def test_context_marks_and_stays_in_paragraph():
    text = "Перший абзац.\nСуд заслухав Кирила Ткачука, який підтримав позов.\nІнший."
    s = text.index("Кирила")
    e = s + len("Кирила Ткачука")
    c = sc.context(text, s, e, window=200)
    assert c == "Суд заслухав [[Кирила Ткачука]], який підтримав позов."
    assert sc.context(text, s, e, window=5) == "…ухав [[Кирила Ткачука]], яки…"


def test_sample_one_mention_per_doc_without_original_names(tmp_path):
    rows = st.read_jsonl(FULL)
    items = sc.sample(rows, "llm", 10)
    assert len(items) == 10 and len({i["doc_id"] for i in items}) == 10
    gold = {d["doc_id"]: d for d in st.read_jsonl(ROOT / "data" / "full" / "gold_docs.jsonl")}
    for i in items:
        assert "[[" in i["aware_context"] and "[[" in i["naive_context"]
        marked = i["aware_context"].split("[[")[1].split("]]")[0]
        names = {s["text"] for s in gold[i["doc_id"]]["spans"] if s["category"] == "PERSON"}
        assert marked not in names
    assert sc.sample(rows, "llm", 10) == items  # same seed, same sheet


def test_score_counts_and_refuses_to_overwrite(tmp_path):
    items = [dict(item=1, ok="y", error=""), dict(item=2, ok="N", error="case"),
             dict(item=3, ok="n", error="typo?"), dict(item=4, ok="", error="")]
    r = sc.score(items)
    assert (r["checked"], r["ok"], r["case"], r["other"]) == (3, 1, 1, 1)
    assert 0 < r["ok_lo"] < 1 / 3 < r["ok_hi"] < 1
    (tmp_path / "masked_docs.jsonl").write_text(FULL.read_text(encoding="utf-8"), encoding="utf-8")
    assert sc.main(["sample", str(tmp_path), "--base", "llm", "--n", "3"])
    with open(tmp_path / "surrogate_check.csv", newline="", encoding="utf-8-sig") as f:
        assert next(csv.reader(f))[:3] == ["item", "doc_id", "person"]
    try:
        sc.main(["sample", str(tmp_path), "--base", "llm"])
        raise AssertionError("overwrote the sheet")
    except SystemExit as e:
        assert "exists" in str(e)
