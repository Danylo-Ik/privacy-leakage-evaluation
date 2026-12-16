import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))

import compare_attackers as ca  # noqa: E402


def row(cond, top1, n=100, design="balanced"):
    return {"design": design, "n": str(n), "condition": cond, "docs": "146", "top1": str(top1),
            "top1_low": str(top1 - 0.05), "top1_high": str(top1 + 0.05)}


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    head = list(rows[0])
    path.write_text("\n".join([",".join(head)] + [",".join(r[h] for h in head) for r in rows]) + "\n",
                    encoding="utf-8")


def test_ranks_share_ties():
    assert ca.ranks([0.3, 0.1, 0.3]) == [2.5, 1, 2.5]


def test_spearman_on_known_orders():
    assert ca.spearman([1, 2, 3], [10, 20, 30]) == 1
    assert ca.spearman([1, 2, 3], [3, 2, 1]) == -1
    assert ca.spearman([1, 1], [1, 2]) is None


def test_only_conditions_attacked_by_both_are_compared(tmp_path):
    write(tmp_path / "results" / "reid.csv",
          [row("gold_full", 0.1), row("rule", 0.6), row("llm", 0.4), row("rule", 0.9, n=10)])
    write(tmp_path / "results_llama" / "reid.csv", [row("gold_full", 0.05), row("rule", 0.5)])
    rows, rho = ca.main([str(tmp_path)])
    assert [r["condition"] for r in rows] == ["gold_full", "rule"]
    assert abs(rows[1]["difference"] + 0.1) < 1e-9 and rho == 1
    assert (tmp_path / "results_llama" / "attackers_n100.csv").exists()
