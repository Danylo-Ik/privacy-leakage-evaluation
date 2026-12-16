"""Compare two attacker models on the conditions both have attacked.

Usage: python evaluation/compare_attackers.py DIR [--other results_llama] [--n 100]

Reads DIR/results/reid.csv (the main attacker) and DIR/<other>/reid.csv (written by
`score.py DIR --attacks DIR/attacks_llama --out DIR/results_llama`), and writes
DIR/<other>/attackers.csv and DIR/<other>/figures/attackers.png/.pdf: top-1 of both models per
condition, the difference, and the rank correlation of the conditions. Needs the `evaluation`
group for the figure.
"""
import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def read_top1(path, n, design="balanced"):
    with open(path, encoding="utf-8", newline="") as f:
        return {r["condition"]: r for r in csv.DictReader(f)
                if r["design"] == design and int(r["n"]) == n and r["top1"] not in ("", None)}


def ranks(values):
    """Average ranks, ties shared."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(xs, ys):
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    var = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return cov / var if var else None


def compare(main, other):
    rows = []
    for cond in main:
        if cond in other:
            a, b = main[cond], other[cond]
            rows.append({"condition": cond, "main": float(a["top1"]), "main_low": float(a["top1_low"]),
                         "main_high": float(a["top1_high"]), "other": float(b["top1"]),
                         "other_low": float(b["top1_low"]), "other_high": float(b["top1_high"]),
                         "difference": float(b["top1"]) - float(a["top1"]), "docs": int(b["docs"])})
    return sorted(rows, key=lambda r: r["main"])


def figure(rows, rho, n, labels):
    """One row per condition, sorted by the main attacker: a filled dot for it, a ring for the other."""
    import plots as pl
    rows = sorted(rows, key=lambda r: r["main"])
    fig, ax = pl.plt.subplots(figsize=(7.2, 0.3 * len(rows) + 1.4))
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        a, b = 100 * r["main"], 100 * r["other"]
        ax.plot([a, b], [y, y], color=pl.LEADER, lw=2, solid_capstyle="round", zorder=2)
        ax.plot([b], [y], "o", ms=7.5, mfc=pl.SURFACE, mec=pl.BLUE, mew=1.8, zorder=3)
        pl.dot(ax, a, y, pl.BLUE)
    ax.set_yticks(range(len(rows)), [pl.name(r["condition"]) for r in reversed(rows)])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="y", visible=False)
    pl.percent_axis(ax, "x", f"Target ranked first, N = {n}")
    handles = [pl.plt.Line2D([], [], marker="o", ls="", ms=7, color=pl.BLUE, mec=pl.SURFACE, label=labels[0]),
               pl.plt.Line2D([], [], marker="o", ls="", ms=7, mfc=pl.SURFACE, mec=pl.BLUE, mew=1.8,
                             label=labels[1])]
    ax.legend(handles=handles, fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncols=2)
    title = "Two attackers, one ordering"
    fig.suptitle(f"{title} (Spearman {rho:.2f})" if rho is not None else title, x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--other", default="results_llama")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--labels", default="gpt-oss-120b,Llama 3.3 70B")
    args = ap.parse_args(argv)
    other_dir = args.data_dir / args.other
    rows = compare(read_top1(args.data_dir / "results" / "reid.csv", args.n),
                   read_top1(other_dir / "reid.csv", args.n))
    if len(rows) < 2:
        sys.exit("fewer than two conditions attacked by both models")
    rho = spearman([r["main"] for r in rows], [r["other"] for r in rows])
    labels = args.labels.split(",")
    print(f"{'condition':26}{labels[0]:>16}{labels[1]:>16}{'difference':>12}")
    for r in rows:
        print(f"{r['condition']:26}{r['main']:>16.1%}{r['other']:>16.1%}{r['difference']:>+12.1%}")
    print(f"Spearman rank correlation over {len(rows)} conditions: {rho:.2f}")
    with open(other_dir / f"attackers_n{args.n}.csv", "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    try:
        fig = figure(rows, rho, args.n, labels)
    except ImportError:
        print("matplotlib missing; no figure (uv sync --group evaluation)")
        return rows, rho
    out = other_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"attackers_n{args.n}.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {other_dir / f'attackers_n{args.n}.csv'} and figures/attackers_n{args.n}")
    return rows, rho


if __name__ == "__main__":
    main()
