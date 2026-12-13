"""Long-text chunking, combined maskers, the text-file runner, gender markers, neutral rewrite."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model_training"))
sys.path.insert(0, str(ROOT / "tests"))

import combine  # noqa: E402
import common  # noqa: E402
import conditions as cd  # noqa: E402
import gender_marks as gm  # noqa: E402
import llm_masker  # noqa: E402
import mask_real  # noqa: E402
import neutral  # noqa: E402
import seed_tools as st  # noqa: E402
from test_maskers import FakeClient, fake_answer  # noqa: E402


# ---------- chunking ----------

def test_short_text_is_one_piece():
    assert llm_masker.chunks("Абзац.\nЩе один.", 6000) == ["Абзац.\nЩе один."]


def test_long_text_cut_at_paragraphs_and_kept_whole():
    text = "".join(f"Абзац номер {i}. " * 20 + "\n" for i in range(40))
    pieces = llm_masker.chunks(text, 2000)
    assert "".join(pieces) == text and len(pieces) > 1
    assert all(len(p) <= 2000 for p in pieces) and all(p.endswith("\n") for p in pieces[:-1])


def test_very_long_paragraph_cut_at_sentence_end():
    text = "Речення про справу. " * 500
    pieces = llm_masker.chunks(text, 1000)
    assert "".join(pieces) == text and all(len(p) <= 1000 for p in pieces)
    assert all(p.endswith(". ") for p in pieces[:-1])


def test_pieces_join_one_person(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_masker, "CACHE_DIR", tmp_path)
    part1 = "Позивач Тарас Ковальчинський звернувся до суду.\n" + "Текст. " * 40 + "\n"
    part2 = "Суд вислухав Ковальчинського Тараса.\n" + "Текст. " * 40 + "\n"
    text = part1 + part2
    answers = [fake_answer([{"category": "PERSON", "mentions": ["Тарас Ковальчинський"]}]),
               fake_answer([{"category": "PERSON", "mentions": ["Ковальчинського Тараса"]}])]
    client = FakeClient(answers)
    cfg = dict(llm_masker.settings(), chunk_chars=len(part1) + 5)
    spans, missing, status = llm_masker.mask_doc({"doc_id": "X", "text": text}, model="fake",
                                                 client=client, cfg=cfg)
    assert client.calls == 2 and status == "ok" and not missing
    row = common.to_row("X", "llm", text, spans)
    assert "Ковальчинськ" not in row["masked_text"]
    assert {m["placeholder"] for m in row["masked_spans"]} == {"ОСОБА_1"}


def test_partial_status_when_one_piece_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_masker, "CACHE_DIR", tmp_path)
    part = "Позивач Тарас Ковальчинський звернувся.\n" + "Текст. " * 40 + "\n"
    good = fake_answer([{"category": "PERSON", "mentions": ["Тарас Ковальчинський"]}])
    client = FakeClient([good, "", ""])  # piece 1 ok; piece 2 empty, retry empty
    cfg = dict(llm_masker.settings(), chunk_chars=len(part) + 5)
    _, _, status = llm_masker.mask_doc({"doc_id": "X", "text": part + part.replace("Тарас", "Іван")},
                                       model="fake", client=client, cfg=cfg)
    assert status == "partial"


# ---------- combined maskers ----------

def row(text, spans, system):
    """spans: (surface, category, entity[, 'last']) - 'last' takes the last occurrence."""
    groups = []
    for s, c, e, *where in spans:
        i = text.rindex(s) if where else text.index(s)
        groups.append({"start": i, "end": i + len(s), "category": c, "entity_id": e})
    masked, mspans = st.apply_masking(text, groups)
    return {"doc_id": "X", "system_or_condition": system, "masked_text": masked,
            "masked_spans": mspans}


def test_union_keeps_one_placeholder_per_person():
    text = "Тарас Ковальчинський, вчитель, з Харкова. Ковальчинський звернувся."
    a = row(text, [("Тарас Ковальчинський", "PERSON", "p"), ("Харкова", "LOC", "l")], "ner13")
    b = row(text, [("Ковальчинський", "PERSON", "p", "last"), ("вчитель", "DEM", "d")], "llm")
    out = combine.union_rows({"ner13": [a], "llm": [b]}, {"X": text}, "ner13+llm")[0]
    assert out["masked_text"] == "ОСОБА_1, ІНФОРМАЦІЯ_1, з МІСЦЕ_1. ОСОБА_1 звернувся."


def test_union_skips_failed_llm_rows():
    text = "Тарас прийшов."
    a = row(text, [("Тарас", "PERSON", "p")], "ner13")
    b = dict(row(text, [], "llm"), llm_failed=True)
    assert combine.union_rows({"ner13": [a], "llm": [b]}, {"X": text}, "ner13+llm") == []


def test_union_on_seed_masks_everything_either_masked(tmp_path):
    st.build(tmp_path)
    gold = st.read_jsonl(tmp_path / "gold_docs.jsonl")
    rows = list(cd.masked_rows(gold, 1))
    a = [dict(r, system_or_condition="ner13") for r in rows if r["system_or_condition"] == "gold_di_only"]
    b = [dict(r, system_or_condition="llm") for r in rows if r["system_or_condition"] == "gold_full"]
    out = combine.add_pairs(a + b, {d["doc_id"]: d["text"] for d in gold})
    assert not st.validate_masked(out, gold)
    full = common.score(gold, b)["llm"]["span_recall"]["all"]
    assert common.score(gold, out)["ner13+llm"]["span_recall"]["all"] >= full


# ---------- running maskers on a text file ----------

def test_guess_fields():
    assert mask_real.guess_fields({"id": 3, "text": "x", "court": "y"}) == ("id", "text")
    assert mask_real.guess_fields({"court": "y", "body2": "довгий текст рішення"}) == \
        (None, "body2")


def test_mask_real_runs_rule_on_unknown_format(tmp_path):
    src = tmp_path / "in.jsonl"
    texts = ["Позивачка Оксана Миколаївна Вигаданчук звернулася до суду.",
             "Відповідач Тарас Петрович Ковальчинський не з’явився."]
    src.write_text("".join(json.dumps({"case_no": i, "decision": t}, ensure_ascii=False) + "\n"
                           for i, t in enumerate(texts)), encoding="utf-8")
    assert mask_real.main([str(src), "--out", str(tmp_path / "real"), "--systems", "rule"])
    rows = st.read_jsonl(tmp_path / "real" / "masked_docs.jsonl")
    assert [r["doc_id"] for r in rows] == ["R0000", "R0001"]
    assert all("ОСОБА_1" in r["masked_text"] for r in rows)
    assert "Вигаданчук" not in rows[0]["masked_text"]


# ---------- gender markers ----------

def test_gender_marks():
    found = gm.marks("Позивачка ОСОБА_1 звернулася до суду. Суд розглянув справу. "
                     "Я працював там. ОСОБА_2, відповідач, не прийшов, бо він хворів.")
    words = {w: g for g, w in found}
    assert words["позивачка"] == "F" and words["звернулася"] == "F"
    assert words["працював"] == "M" and words["він"] == "M" and "відповідач" not in words
    assert "розглянув" not in words  # sentence about the court, no person


# ---------- neutral rewrite ----------

def test_neutral_check_and_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_masker, "CACHE_DIR", tmp_path)
    text = "Позивачка ОСОБА_1 звернулася до суду в МІСЦЕ_1."
    good = "Сторона позивача ОСОБА_1 звертається до суду в МІСЦЕ_1."
    client = FakeClient(["ОСОБА_1 звертається.", good])  # first answer lost МІСЦЕ_1
    out, status = neutral.rewrite(text, model="fake", client=client)
    assert out == good and status == "retry"
    assert client.requests[0]["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}


def test_gender_marks_skip_agreement_with_osoba():
    assert gm.marks("Особа ОСОБА_1 звернулася до суду.") == []
    assert gm.marks("Сторона позивача ОСОБА_1 звернулася.") == []
    assert gm.marks("ОСОБА_2 додала, що згодна.") == [("F", "додала")]


def test_neutral_fix_round_keeps_only_improvements(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_masker, "CACHE_DIR", tmp_path)
    text = "ОСОБА_1 звернулася. ОСОБА_2 додала."
    leaky = "Особа ОСОБА_1 звертається. ОСОБА_2 додала."
    fixed = "Особа ОСОБА_1 звертається. Особа ОСОБА_2 додала."
    client = FakeClient([leaky, fixed])
    out, status = neutral.rewrite(text, model="fake", client=client)
    assert out == fixed and status == "ok+fix1"
    assert "додала" in client.requests[1]["messages"][0]["content"].split("Document:")[0]
    # a fix that drops a placeholder is not kept
    monkeypatch.setattr(llm_masker, "CACHE_DIR", tmp_path / "b")
    out, status = neutral.rewrite(text, model="fake", client=FakeClient([leaky, "Особа додала."]))
    assert out == leaky and status == "ok"
    # nor one that hides the gender with an ungrammatical neuter verb
    monkeypatch.setattr(llm_masker, "CACHE_DIR", tmp_path / "c")
    broken = "Особа ОСОБА_1 звертається. ОСОБА_2 додало."
    out, status = neutral.rewrite(text, model="fake", client=FakeClient([leaky, broken]))
    assert out == leaky and status == "ok"
    assert gm.word_gender("героїв") is None and gm.word_gender("стала") == "F"


def test_neutral_rescue_names_the_lost_placeholder(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_masker, "CACHE_DIR", tmp_path)
    text = "ОСОБА_1 живе з ІНФОРМАЦІЯ_2 ОСОБА_3 у МІСЦЕ_1."
    lost = "ОСОБА_1 живе з ОСОБА_3 у МІСЦЕ_1."
    client = FakeClient([lost, lost, text])
    out, status = neutral.rewrite(text, model="fake", client=client)
    assert out == text and status == "rescue"
    last = client.requests[2]
    assert "ІНФОРМАЦІЯ_2" in last["messages"][0]["content"].split("Note:")[1]
    assert "extra_body" not in last  # thinking on


def test_neutral_check_allows_repeated_but_not_new_placeholders():
    text = "ОСОБА_1 звернулася до ОСОБА_2. Вона пояснила."
    assert neutral.check(text, "ОСОБА_1 звертається до ОСОБА_2. ОСОБА_1 пояснює.") is None
    assert neutral.check(text, "ОСОБА_1 звертається до суду. Особа пояснює.") == "placeholder dropped"
    assert neutral.check(text, "ОСОБА_1 звертається до ОСОБА_2 та ОСОБА_3.") == "placeholder invented"


def test_neutral_rows_keep_spans_and_flag_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_masker, "CACHE_DIR", tmp_path)
    base = {"doc_id": "X", "system_or_condition": "gold_full",
            "masked_text": "ОСОБА_1 звернулася.", "masked_spans": [{"start": 0, "end": 5,
                                                                   "placeholder": "ОСОБА_1"}]}
    [r] = neutral.neutral_rows([base], {"gold_full"}, model="fake", client=FakeClient(""))
    assert r["system_or_condition"] == "gold_full_neutral" and r["neutral_failed"]
    assert r["masked_text"] == base["masked_text"] and r["masked_spans"] == base["masked_spans"]


# ---------- scoring on the real test format ----------

def test_score_real_on_task_format(tmp_path):
    import score_real
    text = "Позивач Іваненко Петро звернувся. Іваненка Петра повідомлено. Адреса: вул. Садова, 5."
    i, j, k = text.index("Іваненко Петро"), text.index("Іваненка Петра"), text.index("вул. Садова, 5")
    ann = [{"start": i, "end": i + 14, "entity": "Іваненко Петро", "pseudonym": "ОСОБА_1 "},
           {"start": j, "end": j + 14, "entity": "Іваненка Петра", "pseudonym": "ОСОБА_1"},
           {"start": k, "end": k + 14, "entity": "вул. Садова, 5", "pseudonym": "АДРЕСА_1"}]
    gold = tmp_path / "gold.jsonl"
    gold.write_text(json.dumps({"id": 7, "original": text, "annotations": ann}, ensure_ascii=False)
                    + "\n", encoding="utf-8")
    only_first = {"doc_id": "7", "system_or_condition": "x", "masked_text": "",
                  "masked_spans": [{"start": i, "end": i + 14, "placeholder": "ОСОБА_1"}]}
    docs = score_real.read_gold(gold)
    r = score_real.evaluate(docs, [only_first], boot=10)["x"]
    assert r["ОСОБА"] == 0.5 and r["АДРЕСА"] == 0 and r["persons"] == 0
    assert r["nom"] == 1 and r["oblique"] == 0 and r["over"] == 0
