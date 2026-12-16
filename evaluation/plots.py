"""Figures and the main table from the scoring results.

Usage: python evaluation/plots.py DIR [--results DIR/results] [--out RESULTS/figures]

Reads the CSV files written by score.py, DIR/qi_ablation.csv (data_understanding/qi_ablation.py)
and the registry counts in DIR/../registry_qi.csv (data_understanding/registry_qi.py) and writes PNG and PDF figures plus main_table.md:

- headline                      per masker: name mentions masked against targets not found, both attackers
- headline_n100, headline_n10   masking recall against re-identification, one point per condition
- reid                          top-1 per condition with the no-document baseline
- dropout                       top-1 and k = 1 against the share of mentions left open
- k_buckets                     top-1 by k where the target's name is fully masked
- surrogates                    top-1 and gender with placeholders against surrogate names
- gender                        gender accuracy per condition, and per genre when all is masked
- qi_types                      top-1 when one quasi-identifier type is left visible, and how often
                                that type stands next to a masked person in the registry
- lists                         what the two list designs give away without the document

A figure whose data is missing is skipped with a message. Needs the `evaluation` group.
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, QUIET, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8f8d86", "#e4e3dd", "#ffffff"
LEADER = "#bdbcb5"
SYSTEMS = ("rule", "spacy", "llm", "stanza", "ner13", "ner13+llm")
SURROGATE_BASES = ("gold_full", "rule", "spacy", "llm", "stanza", "ner13")
SURROGATES = ("naive", "aware")
REWRITTEN = tuple(f"_sur_{kind}" for kind in SURROGATES) + ("_neutral",)
NAMES = {"no_document": "no document", "gold_full": "all masked", "gold_di_only": "DI only",
         "gold_edrsr_policy": "registry policy", "gold_miss_one_oblique": "one oblique name left",
         "gold_keep_patronymic": "patronymic left", "gold_drop_p05": "5% left open",
         "gold_drop_p10": "10% left open", "gold_drop_p20": "20% left open",
         "gold_drop_p40": "40% left open", "rule": "rule-based", "spacy": "spaCy NER",
         "llm": "LLM masker", "unmasked": "unmasked text", "stanza": "Stanza NER",
         "ner13": "NER-UK 13-class", "ner13+llm": "NER-UK 13 + LLM",
         "gold_nominative_only": "only nominative masked",
         "gold_keep_diminutive": "diminutives left", "gold_full_neutral": "all masked, gender-neutral"}
QI_TYPES = {"event": "event", "settlement": "settlement", "occupation": "occupation",
            "birth_year": "birth year or age", "oblast": "oblast", "children": "children",
            "family_status": "family status"}
REGISTRY_TYPES = {"birth_year": ("birth_year", "age")}  # registry types counted for one synthetic type
ABLATION = tuple(f"gold_keep_{t}" for t in QI_TYPES)
NAMES.update({f"gold_keep_{t}": f"only {label} left" for t, label in QI_TYPES.items()})
NAMES.update({f"{base}_sur_{kind}": f"{NAMES[base]}, surrogates ({kind})"
              for base in SURROGATE_BASES for kind in SURROGATES})
DROPS = {"gold_full": 0, "gold_drop_p05": 5, "gold_drop_p10": 10, "gold_drop_p20": 20,
         "gold_drop_p40": 40}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": QUIET, "xtick.color": QUIET, "ytick.color": QUIET,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "legend.frameon": False,
    "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42})


# ---------- data ----------

def number(text):
    try:
        return float(text)
    except ValueError:
        return text or None


def read(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return [{k: number(v) for k, v in row.items()} for row in csv.DictReader(f)]


def load(results, data_dir=None):
    data = {name: read(Path(results) / f"{name}.csv")
            for name in ("summary", "reid", "attributes", "gender", "k_buckets")}
    if data_dir:
        data["qi_ablation"] = read(Path(data_dir) / "qi_ablation.csv")
        data["registry"] = read(Path(data_dir).parent / "registry_qi.csv")
        data["reid_second"] = read(Path(data_dir) / "results_llama" / "reid.csv")
    return data


def registry_share(registry, qi_type):
    """Share of registry decisions with this type next to a masked person; None if not counted.
    Where two registry types make one synthetic type, the shares are added (an upper bound)."""
    shares = {r["qi_type"]: r["near_share"] for r in registry}
    parts = [shares.get(t) for t in REGISTRY_TYPES.get(qi_type, (qi_type,))]
    return sum(parts) if parts and None not in parts else None


def reid(data, design, n):
    return {r["condition"]: r for r in data["reid"] if (r["design"], r["n"]) == (design, n)}


def name(condition):
    return NAMES.get(condition, condition)


def pct(value):
    return 100 * value


def rewritten(condition):
    """Surrogate names, gender-neutral text or one QI type left: shown in their own figures."""
    return condition.endswith(REWRITTEN) or condition in ABLATION


def color(condition):
    return BLUE if condition in SYSTEMS else MUTED if condition == "no_document" else ORANGE


# ---------- drawing helpers ----------

def percent_axis(ax, which="y", label=None, pad=3):
    getattr(ax, f"set_{which}lim")(-pad, 100 + pad)
    getattr(ax, f"set_{which}ticks")([0, 25, 50, 75, 100])
    getattr(ax, f"set_{which}ticklabels")(["0%", "25%", "50%", "75%", "100%"])
    if label:
        getattr(ax, f"set_{which}label")(label)


def dot(ax, x, y, c, **kw):
    ax.plot([x], [y], "o", ms=7, color=c, mec=SURFACE, mew=1.5, zorder=4, **kw)


def spread(values, gap, low, high):
    """Label positions close to `values` (ascending), at least `gap` apart, inside low-high."""
    out = []
    for v in values:
        out.append(max(v, out[-1] + gap) if out else max(v, low))
    over = out[-1] - high if out else 0
    if over > 0:
        out[-1] = high
        for i in range(len(out) - 2, -1, -1):
            out[i] = min(out[i], out[i + 1] - gap)
    return out


def label_free(ax, points, fontsize=6.5):
    """Name each point next to it, trying four sides and keeping the first that clears the
    labels already placed. Points are (x, y, text) in data units of a 0-100 by 0-100 plot."""
    placed = [(x - 1.2, y - 1.2, x + 1.2, y + 1.2) for x, y, _ in points]  # keep labels off the dots
    for x, y, text in sorted(points, key=lambda p: (-p[1], p[0])):
        w, h = 1.3 * len(text) * fontsize / 6.5, 3.0
        for dx, dy, ha in ((2.2, 0, "left"), (-2.2, 0, "right"), (1.5, -3.4, "left"), (1.5, 3.4, "left"),
                           (-1.5, -3.4, "right"), (-1.5, 3.4, "right")):
            x0 = x + dx if ha == "left" else x + dx - w
            box = (x0, y + dy - h / 2, x0 + w, y + dy + h / 2)
            if all(box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3] for b in placed):
                break
        placed.append(box)
        ax.text(x + dx, y + dy, text, ha=ha, va="center", fontsize=fontsize, color=QUIET, zorder=5)


def label_points(ax, points, xmin, xmax):
    """Names in a column at the left of the points, tied to them by thin lines."""
    points = sorted(points, key=lambda p: p[1])
    places = spread([p[1] for p in points], 6.6, -2, 104)
    x_text = xmin + 0.015 * (xmax - xmin)
    for (x, y, text), y_text in zip(points, places):
        ax.annotate(text, (x, y), (x_text, y_text), va="center", ha="left", fontsize=7.5, color=QUIET,
                    arrowprops={"arrowstyle": "-", "color": LEADER, "lw": 0.6, "shrinkA": 2, "shrinkB": 4},
                    zorder=2)


def interval_rows(ax, rows, colors, value="top1", low="top1_low", high="top1_high", order=None):
    """Horizontal dots with intervals, first condition on top, the value at the right.
    `order` lists the conditions to leave room for; those without a row stay empty."""
    order = order or [r["condition"] for r in rows]
    for r in rows:
        i, c = len(order) - 1 - order.index(r["condition"]), colors(r["condition"])
        ax.plot([pct(r[low]), pct(r[high])], [i, i], color=c, lw=2, alpha=0.45, zorder=3,
                solid_capstyle="round")
        dot(ax, pct(r[value]), i, c)
        ax.text(103, i, f"{pct(r[value]):.0f}%", va="center", ha="left", fontsize=8, color=INK)
    ax.set_yticks(range(len(order)), [name(c) for c in reversed(order)])
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.grid(axis="y", visible=False)
    percent_axis(ax, "x")


def kind_legend(ax, **kw):
    handles = [plt.Line2D([], [], marker="o", ls="", ms=7, color=c, mec=SURFACE, label=t)
               for c, t in ((BLUE, "masking system"), (ORANGE, "controlled condition"))]
    ax.legend(handles=handles, fontsize=8, **kw)


# ---------- figures ----------

HEADLINE_REFERENCES = ("gold_di_only", "gold_edrsr_policy", "gold_full")
SECOND_ATTACKER = "Llama 3.3 70B"


def recall_gap(data):
    """What recall promises against who stays hidden: one row per masker and reference."""
    rows, summary = reid(data, "balanced", 100), {r["condition"]: r for r in data["summary"]}
    second = {r["condition"]: r for r in data.get("reid_second", [])
              if (r["design"], r["n"]) == ("balanced", 100)}
    systems = sorted((c for c in SYSTEMS if c in rows and c in summary), key=lambda c: rows[c]["top1"])
    refs = [c for c in HEADLINE_REFERENCES if c in rows and c in summary]
    if not systems:
        return None
    groups = [("Masking systems", systems), ("Gold masking for reference", refs)]
    fig, ax = plt.subplots(figsize=(8, 0.42 * (len(systems) + len(refs)) + 2.0))
    y, ticks, labels = 0, [], []
    for title, conds in groups:
        if not conds:
            continue
        ax.text(-1, y - 0.15, title, fontsize=8.5, fontweight="bold", color=INK, ha="left", va="bottom",
                transform=ax.transData)
        y += 0.75
        for c in conds:
            recall, hidden = pct(summary[c]["mention_recall"]), 100 - pct(rows[c]["top1"])
            ax.plot([hidden, recall], [y, y], color=LEADER, lw=2, solid_capstyle="round", zorder=2)
            ax.plot([100 - pct(rows[c]["top1_high"]), 100 - pct(rows[c]["top1_low"])], [y, y],
                    color=BLUE, lw=6, alpha=0.18, solid_capstyle="round", zorder=2)
            dot(ax, recall, y, MUTED)
            if c in second:
                ax.plot([100 - pct(second[c]["top1"])], [y], "o", ms=8, mfc=SURFACE, mec=BLUE, mew=1.8,
                        zorder=3)
            dot(ax, hidden, y, BLUE)
            ax.text(100 - pct(rows[c]["top1_high"]) - 1.5, y, f"{hidden:.0f}%", ha="right", va="center",
                    fontsize=8, color=INK)
            ticks.append(y)
            labels.append(name(c))
            y += 1
        y += 0.35
    ax.set_yticks(ticks, labels)
    ax.set_ylim(y - 0.6, -0.6)
    ax.grid(axis="y", visible=False)
    percent_axis(ax, "x")
    ax.set_xlabel("Name mentions masked, or documents whose target is not ranked first among 100 candidates")
    handles = [plt.Line2D([], [], marker="o", ls="", ms=7, color=MUTED, mec=SURFACE, label="name mentions masked"),
               plt.Line2D([], [], marker="o", ls="", ms=7, color=BLUE, mec=SURFACE,
                          label="target not found: gpt-oss-120b"),
               plt.Line2D([], [], marker="o", ls="", ms=7, mfc=SURFACE, mec=BLUE, mew=1.8,
                          label=f"target not found: {SECOND_ATTACKER}")]
    ax.legend(handles=handles, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3)
    fig.suptitle("The names are masked, the person is not", x=0.01, ha="left", fontsize=11,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.text(0.01, 0.005, "Pale band: 95% interval over 146 documents (gpt-oss-120b).", fontsize=7.5,
             color=QUIET, ha="left", va="bottom")
    return fig

def headline(data, n):
    rows, summary = reid(data, "balanced", n), {r["condition"]: r for r in data["summary"]}
    conds = [c for c in rows if c in summary and c != "unmasked" and not rewritten(c)]
    if not conds:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9), sharey=True)
    for ax, col, title in ((axes[0], "mention_recall", "Name mentions masked"),
                           (axes[1], "entity_recall", "Persons with every mention masked")):
        xs = [pct(summary[c][col]) for c in conds]
        span = 100 - min(xs)
        xmin = min(xs) - 0.62 * max(span, 20)
        for c, x in zip(conds, xs):
            r = rows[c]
            ax.plot([x, x], [pct(r["top1_low"]), pct(r["top1_high"])], color=color(c), lw=2, alpha=0.35,
                    zorder=3, solid_capstyle="round")
            dot(ax, x, pct(r["top1"]), color(c))
        label_points(ax, [(x, pct(rows[c]["top1"]), name(c)) for c, x in zip(conds, xs)], xmin, 100)
        ax.set_xlim(xmin, 100 + 0.04 * (100 - xmin))
        ticks = [t for t in range(0, 101, 10) if t >= min(xs) - 5]
        ax.set_xticks(ticks, [f"{t}%" for t in ticks])
        ax.set_xlabel(title)
        ax.grid(axis="x", visible=False)
        percent_axis(ax)
        if "no_document" in rows:
            y = pct(rows["no_document"]["top1"])
            ax.axhline(y, color=MUTED, lw=1.2, zorder=1)
            ax.text(100 + 0.04 * (100 - xmin), y + 1.2, f"no document {y:.0f}%", ha="right", va="bottom",
                    fontsize=7.5, color=QUIET)
    axes[0].set_ylabel(f"Target ranked first, N = {n}")
    kind_legend(axes[1], loc="upper right", bbox_to_anchor=(1.0, 1.12), ncols=2)
    fig.suptitle("High recall does not mean that the person is safe", x=0.01, ha="left", fontsize=11,
                 fontweight="bold")
    fig.tight_layout()
    return fig


def reid_figure(data):
    sizes = [n for n in (100, 10) if reid(data, "balanced", n)]
    if not sizes:
        return None
    first = {c: r for c, r in reid(data, "balanced", sizes[0]).items() if not rewritten(c)}
    order = sorted(first, key=lambda c: (c != "no_document", first[c]["top1"]))
    fig, axes = plt.subplots(1, len(sizes), figsize=(5.2 * len(sizes), 0.34 * len(order) + 1.5),
                             sharey=True, squeeze=False)
    for ax, n in zip(axes[0], sizes):
        rows = reid(data, "balanced", n)
        interval_rows(ax, [rows[c] for c in order if c in rows], color, order=order)
        ax.set_title(f"N = {n}")
        ax.set_xlabel("Target ranked first (95% interval)")
    kind_legend(axes[0][-1], loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=2)
    fig.tight_layout()
    return fig


def dropout(data):
    rows, summary = reid(data, "balanced", 100), {r["condition"]: r for r in data["summary"]}
    conds = [c for c in DROPS if c in rows and c in summary]
    if len(conds) < 2:
        return None
    others = sorted((c for c in ("gold_full", "gold_keep_diminutive", "gold_keep_patronymic",
                                 "gold_nominative_only", "gold_miss_one_oblique") if c in rows),
                    key=lambda c: rows[c]["top1"])
    fig, (ax, right) = plt.subplots(1, 2, figsize=(10, 3.8), width_ratios=(1.5, 1))
    xs = [DROPS[c] for c in conds]
    ax.fill_between(xs, [pct(rows[c]["top1_low"]) for c in conds],
                    [pct(rows[c]["top1_high"]) for c in conds], color=BLUE, alpha=0.12, lw=0)
    series = ((BLUE, "attack: target ranked first, N = 100", [pct(rows[c]["top1"]) for c in conds]),
              (ORANGE, "k = 1: only one person matches", [pct(summary[c]["pct_k1"]) for c in conds]))
    for c, text, ys in series:
        ax.plot(xs, ys, color=c, lw=2, marker="o", ms=7, mec=SURFACE, mew=1.5, label=text, zorder=3)
    ends = sorted(ys[-1] for _, _, ys in series)
    for y, place in zip(ends, spread(ends, 6, 0, 104)):
        ax.text(xs[-1] + 0.8, place, f"{y:.0f}%", va="center", fontsize=8)
    ax.set_xticks(xs, [f"{x}%" for x in xs])
    ax.set_xlim(-1, xs[-1] + 4)
    ax.set_xlabel("Mentions left open at random")
    ax.grid(axis="x", visible=False)
    percent_axis(ax, label="Documents")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Risk against incomplete masking")
    interval_rows(right, [rows[c] for c in others], lambda c: BLUE)
    right.set_title("One kind of name left open")
    right.set_xlabel("Target ranked first, N = 100")
    fig.tight_layout()
    return fig


def k_buckets(data):
    rows = [r for r in data["k_buckets"] if r["top1"] is not None]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(6, 3.6))
    labels = list(dict.fromkeys(str(r["k"]).replace(".0", "") for r in data["k_buckets"]))
    for shift, c, n in ((-0.12, BLUE, 100), (0.12, ORANGE, 10)):
        part = [r for r in rows if r["n"] == n]
        for r in part:
            x = labels.index(str(r["k"]).replace(".0", "")) + shift
            ax.plot([x, x], [pct(r["low"]), pct(r["high"])], color=c, lw=2, alpha=0.45,
                    solid_capstyle="round", zorder=3)
            dot(ax, x, pct(r["top1"]), c)
        if part:
            ax.plot([], [], "o", ms=7, color=c, label=f"N = {n}")
    counts = {str(r["k"]).replace(".0", ""): int(r["rows"]) for r in rows if r["n"] == 100} or \
             {str(r["k"]).replace(".0", ""): int(r["rows"]) for r in rows}
    ax.set_xticks(range(len(labels)), [f"{v.replace('-', '–')}\n({counts.get(v, 0)} texts)" for v in labels])
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.set_xlabel("k: people who match what the text still shows")
    ax.grid(axis="x", visible=False)
    percent_axis(ax, label="Target ranked first")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Does k predict the attack? (target's name fully masked)")
    fig.tight_layout()
    return fig


def gender(data):
    if not data["gender"]:
        return None
    order = sorted((r for r in data["gender"] if not rewritten(r["condition"])
                    or r["condition"].endswith("_neutral")), key=lambda r: r["all"])
    full = next((r for r in data["gender"] if r["condition"] == "gold_full"), None)
    majority = next((r["majority"] for r in data["attributes"] if r["attribute"] == "gender"), None)
    fig, axes = plt.subplots(1, 2, figsize=(10, max(2.6, 0.32 * len(order) + 1.3)), width_ratios=(1.4, 1))
    interval_rows(axes[0], order, color, "all", "all_low", "all_high")
    axes[0].set_title("Gender guessed correctly")
    if full:
        genres = [{"condition": g, "v": full[g], "lo": full[f"{g}_low"], "hi": full[f"{g}_high"]}
                  for g in ("court", "news", "forum") if full[g] is not None]
        interval_rows(axes[1], genres, lambda c: ORANGE, "v", "lo", "hi")
    axes[1].set_title("Everything masked, by genre")
    for ax in axes:
        ax.set_xlabel("Documents (95% interval)")
        if majority is not None:
            ax.axvline(pct(majority), color=MUTED, lw=1.2, zorder=1)
            ax.text(pct(majority) - 1.5, -0.5, "commonest\nvalue", fontsize=7.5, color=QUIET, va="bottom",
                    ha="right")
    fig.tight_layout()
    return fig


def surrogates(data):
    """Per masker: placeholders, naive and gender-aware surrogates; top-1 and gender accuracy."""
    rows = reid(data, "balanced", 100)
    genders = {r["condition"]: r for r in data["gender"]}
    bases = [b for b in SURROGATE_BASES if b in rows and any(f"{b}_sur_{k}" in rows for k in SURROGATES)]
    if not bases:
        return None
    kinds = (("", "placeholders", QUIET), ("_sur_naive", "surrogates, naive", BLUE),
             ("_sur_aware", "surrogates, gender kept", ORANGE))
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.55 * len(bases) + 1.4), sharey=True)
    panels = ((axes[0], rows, ("top1", "top1_low", "top1_high"), "Target ranked first, N = 100"),
              (axes[1], genders, ("all", "all_low", "all_high"), "Gender guessed correctly"))
    for ax, source, (value, low, high), title in panels:
        for i, base in enumerate(reversed(bases)):
            for shift, (suffix, label, c) in zip((0.22, 0, -0.22), kinds):
                r = source.get(base + suffix)
                if r is None or r[value] is None:
                    continue
                y = i + shift
                ax.plot([pct(r[low]), pct(r[high])], [y, y], color=c, lw=2, alpha=0.45, zorder=3,
                        solid_capstyle="round")
                dot(ax, pct(r[value]), y, c, label=label if i == 0 else None)
        ax.set_yticks(range(len(bases)), [name(b) for b in reversed(bases)])
        ax.set_ylim(-0.6, len(bases) - 0.4)
        ax.grid(axis="y", visible=False)
        percent_axis(ax, "x")
        ax.set_xlabel("Documents (95% interval)")
        ax.set_title(title)
    axes[1].legend(fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 1.06), ncols=3)
    fig.tight_layout()
    return fig


def qi_types(data):
    rows = [r for r in data.get("qi_ablation", []) if r.get("top1_100") is not None]
    if not rows:
        return None
    rows = sorted(rows, key=lambda r: -r["top1_100"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6), width_ratios=(1.2, 1))
    order = [r["qi_type"] for r in rows]
    for i, r in enumerate(reversed(rows)):
        left.plot([pct(r["top1_100_lo"]), pct(r["top1_100_hi"])], [i, i], color=ORANGE, lw=2,
                  alpha=0.45, zorder=3, solid_capstyle="round")
        dot(left, pct(r["top1_100"]), i, ORANGE)
        left.plot([pct(r["top1_100_full"])], [i], "|", ms=11, mew=2, color=QUIET, zorder=4)
        left.text(103, i, f"{pct(r['top1_100']):.0f}%", va="center", ha="left", fontsize=8)
    left.set_yticks(range(len(order)), [f"{QI_TYPES.get(t, t)} ({int(r['docs'])})"
                                        for t, r in zip(reversed(order), reversed(rows))])
    left.set_ylim(-0.6, len(order) - 0.4)
    left.grid(axis="y", visible=False)
    percent_axis(left, "x")
    left.set_xlabel("Target ranked first, N = 100 (95% interval)")
    left.set_title("Only one type left visible")
    left.plot([], [], "|", ms=11, mew=2, color=QUIET, label="all masked, same documents")
    left.legend(fontsize=8, loc="lower right")
    points = [(registry_share(data.get("registry", []), r["qi_type"]), pct(r["top1_100"]), r["qi_type"])
              for r in rows]
    points = [(pct(x), y, t) for x, y, t in points if x is not None]
    if points:
        for x, y, t in points:
            dot(right, x, y, BLUE)
            right.annotate(QI_TYPES.get(t, t), (x, y), (5, 3), textcoords="offset points", fontsize=7.5,
                           color=QUIET)
        right.set_xlim(0, max(x for x, _, _ in points) * 1.25 + 2)
        right.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
        percent_axis(right, label="Target ranked first, N = 100")
        right.set_xlabel("Registry decisions with it next to ОСОБА_n")
        right.set_title("Risk against frequency in the registry")
    else:
        right.set_visible(False)
    fig.tight_layout()
    return fig


def lists(data):
    cells = [(design, n, reid(data, design, n).get("no_document")) for n in (10, 100)
             for design in ("random", "balanced")]
    if any(r is None for _, _, r in cells):
        return None
    fig, ax = plt.subplots(figsize=(6, 3.4))
    xs = [0, 1, 2.5, 3.5]
    for x, (design, n, r) in zip(xs, cells):
        for shift, c, v in ((-0.19, BLUE, r["top1"]), (0.19, ORANGE, r["rule_without_document"])):
            ax.bar(x + shift, pct(v), 0.34, color=c, zorder=3)
            ax.text(x + shift, pct(v) + 1.5, f"{pct(v):.0f}%", ha="center", fontsize=8)
    ax.bar([0], [0], color=BLUE, label="LLM attacker")
    ax.bar([0], [0], color=ORANGE, label="simple rule: event, look-alikes, genre")
    ax.set_xticks(xs, [f"{design}\nN = {n}" for design, n, _ in cells])
    ax.grid(axis="x", visible=False)
    percent_axis(ax, label="Target found", pad=0)
    ax.set_ylim(0, 108)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Found without reading the document")
    fig.tight_layout()
    return fig


# ---------- table ----------

def main_table(data):
    """Markdown table, one row per condition."""
    head = ["condition", "mentions", "persons", "QI", "k = 1", "median k", "top-1 N=100", "top-5 N=100",
            "top-1 N=10", "gender"]
    cols = ["mention_recall", "entity_recall", "qi_recall", "pct_k1", "median_k", "top1_n100", "top5_n100",
            "top1_n10", "gender_accuracy"]

    def cell(col, v):
        return "–" if v is None else f"{v:.0f}" if col == "median_k" else f"{pct(v):.1f}"
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for r in data["summary"]:
        lines.append("| " + " | ".join([name(r["condition"])] + [cell(c, r[c]) for c in cols]) + " |")
    base = {n: reid(data, "balanced", n).get("no_document") for n in (10, 100)}
    row = dict.fromkeys(cols)
    if base[100]:
        row.update(top1_n100=base[100]["top1"], top5_n100=base[100]["top5"])
    if base[10]:
        row["top1_n10"] = base[10]["top1"]
    lines.append("| " + " | ".join(["no document"] + [cell(c, row[c]) for c in cols]) + " |")
    return "\n".join(lines) + "\n"


FIGURES = {"headline": recall_gap, "headline_n100": lambda d: headline(d, 100), "headline_n10": lambda d: headline(d, 10),
           "reid": reid_figure, "dropout": dropout, "k_buckets": k_buckets, "surrogates": surrogates,
           "gender": gender, "qi_types": qi_types,
           "lists": lists}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--results", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    results = args.results or args.data_dir / "results"
    out = args.out or results / "figures"
    data = load(results, args.data_dir)
    if not data["summary"]:
        sys.exit(f"No results in {results}; run score.py first.")
    out.mkdir(parents=True, exist_ok=True)
    made = []
    for key, draw in FIGURES.items():
        fig = draw(data)
        if fig is None:
            print(f"{key}: skipped, no data yet")
            continue
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{key}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
        made.append(key)
    with open(out / "main_table.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(main_table(data))
    print(f"wrote {', '.join(made)} and main_table.md to {out}")
    return made


if __name__ == "__main__":
    main()
