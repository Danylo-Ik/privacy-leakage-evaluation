import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data_understanding"))
sys.path.insert(0, str(ROOT / "model_training"))

import conditions as cd  # noqa: E402
import seed_tools as st  # noqa: E402
import uniqueness as uq  # noqa: E402


@pytest.fixture(scope="module")
def seed(tmp_path_factory):
    d = tmp_path_factory.mktemp("seed")
    st.build(d)
    cd.main([str(d), "--seeds", "2"])
    return (st.load_population(d / "population.csv"), st.read_jsonl(d / "gold_docs.jsonl"),
            st.read_jsonl(d / "masked_docs.jsonl"))


def unmasked(doc, to_mask):
    keep = {id(s) for s in to_mask}
    return {(s["start"], s["end"]) for s in doc["spans"] if id(s) not in keep}


def test_all_conditions_validate(seed):
    pop, gold, masked = seed
    assert st.validate_masked(masked, gold) == []
    names = {r["system_or_condition"] for r in masked}
    for n in ("gold_full", "gold_di_only", "gold_edrsr_policy", "gold_miss_one_oblique",
              "gold_drop_p05", "gold_drop_p10", "gold_drop_p20", "gold_drop_p40",
              "gold_drop_p05_s1", "gold_keep_patronymic", "gold_nominative_only",
              "gold_keep_diminutive"):
        assert n in names


def test_drop_out_is_nested_and_deterministic(seed):
    _, gold, _ = seed
    for d in gold:
        holes = [unmasked(d, cd.drop_out(d, r)) for r in cd.DROP_RATES]
        assert all(a <= b for a, b in zip(holes, holes[1:]))
        assert unmasked(d, cd.drop_out(d, 0.2)) == holes[2]
        assert unmasked(d, cd.drop_out(d, 0.0)) == set()
        assert unmasked(d, cd.drop_out(d, 1.0)) == {(s["start"], s["end"]) for s in d["spans"]}


def test_drop_out_drops_whole_mentions(seed):
    _, gold, _ = seed
    for d in gold:
        holes = unmasked(d, cd.drop_out(d, 0.4))
        for m in cd.all_mentions(d["text"], d["spans"]):
            parts = {(s["start"], s["end"]) for s in m}
            assert parts <= holes or not (parts & holes)


def test_drop_rate_is_roughly_right(seed):
    _, gold, _ = seed
    n = sum(len(cd.all_mentions(d["text"], d["spans"])) for d in gold)
    dropped = 0
    for d in gold:
        holes = unmasked(d, cd.drop_out(d, 0.4))
        dropped += sum(1 for m in cd.all_mentions(d["text"], d["spans"])
                       if (m[0]["start"], m[0]["end"]) in holes)
    assert 0.25 < dropped / n < 0.55


def test_seeds_differ(seed):
    _, gold, _ = seed
    assert any(unmasked(d, cd.drop_out(d, 0.4, 0)) != unmasked(d, cd.drop_out(d, 0.4, 1))
               for d in gold)


def test_keep_patronymic(seed):
    pop, gold, masked = seed
    rows = {(r["doc_id"], r["system_or_condition"]): r for r in masked}
    r = rows[("D001", "gold_keep_patronymic")]
    assert "ОСОБА_1 Миколаївна" in r["masked_text"]
    d2 = rows[("D002", "gold_keep_patronymic")]["masked_text"]
    assert "Петровича" in d2 and "Ковальчинськ" not in d2 and "Тараса" not in d2
    k = {(x["doc_id"], x["system_or_condition"]): x["k"] for x in uq.score(pop, gold, masked)}
    for d in gold:
        assert k[(d["doc_id"], "gold_keep_patronymic")] <= k[(d["doc_id"], "gold_full")]


def test_placeholders_stable_across_conditions(seed):
    _, _, masked = seed
    rows = {(r["doc_id"], r["system_or_condition"]): r for r in masked}
    full = {(m["start"], m["end"]): m["placeholder"]
            for m in rows[("D002", "gold_full")]["masked_spans"]}
    for m in rows[("D002", "gold_drop_p40")]["masked_spans"]:
        assert full[(m["start"], m["end"])] == m["placeholder"]


def test_nominative_only_leaves_every_oblique_name_open(seed):
    _, gold, masked = seed
    rows = {(r["doc_id"], r["system_or_condition"]): r for r in masked}
    for d in gold:
        holes = unmasked(d, cd.nominative_only(d))
        oblique = {(s["start"], s["end"]) for s in d["spans"]
                   if s["category"] == "PERSON" and s["case"] in cd.OBLIQUE}
        assert holes == oblique
    d2 = rows[("D002", "gold_nominative_only")]["masked_text"]
    assert "Ковальчинського" in d2 or "Тараса" in d2


def test_keep_diminutive_leaves_only_diminutives(seed):
    _, gold, masked = seed
    for d in gold:
        holes = unmasked(d, cd.keep_diminutive(d))
        assert holes == {(s["start"], s["end"]) for s in d["spans"]
                         if s["category"] == "PERSON" and s["name_part"] == "diminutive"}
    assert any(unmasked(d, cd.keep_diminutive(d)) for d in gold)


def test_qi_ablation_leaves_one_type_of_the_target(seed):
    pop, gold, masked = seed
    rows = {(r["doc_id"], r["system_or_condition"]): r for r in masked}
    k = {(x["doc_id"], x["system_or_condition"]): x for x in uq.score(pop, gold, masked)}
    seen = set()
    for d in gold:
        for attr in cd.QI_TYPES:
            open_spans = unmasked(d, cd.keep_qi(d, attr))
            expected = {(s["start"], s["end"]) for s in d["spans"]
                        if s["attr"] == attr and s.get("owner") == d["target_entity_id"]}
            assert open_spans == expected
            assert rows[(d["doc_id"], f"gold_keep_{attr}")]["n_unmasked_gold"] == len(expected)
            exposed = set(k[(d["doc_id"], f"gold_keep_{attr}")]["exposed"]) - {"gender"}
            assert not any(c in exposed for c in ("surname", "first_name", "patronymic"))
            if expected:
                seen.add(attr)
    assert len(seen) >= 3


def test_qi_ablation_analysis(seed):
    import qi_ablation as qa
    pop, gold, masked = seed
    ranks = {(d["doc_id"], c): {"100": 1, "10": 1} for d in gold
             for c in ["gold_full"] + [f"gold_keep_{t}" for t in cd.QI_TYPES]}
    rows = qa.analyse(gold, pop, masked, ranks)
    assert rows and all(r["docs"] == sum(qa.has_type(d, r["qi_type"]) for d in gold) for r in rows)
    assert all(r["k_shrink"] >= 1 and r["top1_100"] == 1.0 for r in rows)
    assert [r["median_k"] for r in rows] == sorted(r["median_k"] for r in rows)
    assert qa.QI_TYPES == cd.QI_TYPES
