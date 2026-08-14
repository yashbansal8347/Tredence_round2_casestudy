"""Figures for Part 4, rendered from the committed results JSON.

    python -m train.plots

Reads `results/*.json` and writes `results/*.png`.  Nothing is recomputed here:
the plots are a view of the same numbers committed as CSV, so a reader can check
any point on any curve against the raw file.

Chart conventions
-----------------
* Two-panel layouts instead of a second y-axis.  Loss and accuracy have
  different units; putting them on twin axes lets the author choose the visual
  crossover point by picking scales, which is the most common way a chart lies.
* Mean over seeds as a line, +-1 sd as a band.  The band is the honest object
  here -- the whole Part 4 question is whether a gap exceeds run-to-run noise,
  so the noise has to be drawn.
* Categorical hues in fixed order (blue, orange, aqua) from the reference
  palette's first three slots, which are validated for colour-vision deficiency
  across all pairs.  Series are also distinguished by marker shape, so identity
  never rests on colour alone, and every series is directly labelled.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

# Reference categorical palette, slots 1-3 (validated all-pairs, light mode).
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_2, INK_3 = "#0b0b0b", "#52514e", "#8a8880"
GRID = "#e4e3df"

SERIES = {
    "fisher": {"color": BLUE, "marker": "o", "label": "Fisher saliency (ours)"},
    "magnitude": {"color": ORANGE, "marker": "s", "label": "Magnitude (baseline)"},
    "taylor": {"color": AQUA, "marker": "^", "label": "First-order Taylor"},
    "movement": {"color": INK_3, "marker": "D", "label": "Movement"},
}


def _style(ax, xlabel: str = "", ylabel: str = "", title: str = ""):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_2, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_2, fontsize=10)
    if title:
        ax.set_title(title, color=INK, fontsize=12, fontweight="bold", loc="left", pad=10)


def _load(path: str) -> Optional[Dict]:
    if not os.path.exists(path):
        print(f"  (skipping, not found: {os.path.basename(path)})")
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ------------------------------------------------------------------- Pareto


def plot_pareto(sweep: Dict, out: str) -> None:
    """Accuracy vs achieved sparsity, one line per criterion, +-1 sd band."""
    runs = [r for r in sweep["runs"] if not r["tag"]]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))
    fig.patch.set_facecolor("white")

    dense = [r["test_acc"] for r in runs if r["target_sparsity"] == 0.0]
    dense_mean = float(np.mean(dense)) if dense else None

    for crit in ("magnitude", "fisher"):
        pts = {}
        for r in runs:
            if r["criterion"] != crit or r["target_sparsity"] == 0.0:
                continue
            pts.setdefault(r["target_sparsity"], []).append(
                (r["achieved_prunable_sparsity"], r["test_acc"], r["flop_reduction"]))
        if not pts:
            continue
        xs, ys, sds, fl = [], [], [], []
        for s in sorted(pts):
            arr = np.array(pts[s])
            xs.append(arr[:, 0].mean() * 100)
            ys.append(arr[:, 1].mean() * 100)
            sds.append(arr[:, 1].std(ddof=1) * 100 if len(arr) > 1 else 0.0)
            fl.append(arr[:, 2].mean())
        # Anchor both criteria at the shared dense point: at 0% sparsity they
        # are by definition the same model, and showing the curves diverging
        # from a common origin is what makes the gap legible.
        if dense_mean is not None:
            xs, ys, sds = [0.0] + xs, [dense_mean * 100] + ys, [float(np.std(dense, ddof=1) * 100)] + sds
            fl = [1.0] + fl
        st = SERIES[crit]
        xs, ys, sds = np.array(xs), np.array(ys), np.array(sds)
        ax.fill_between(xs, ys - sds, ys + sds, color=st["color"], alpha=0.16, linewidth=0)
        ax.plot(xs, ys, color=st["color"], linewidth=2.0, marker=st["marker"],
                markersize=7, markeredgecolor="white", markeredgewidth=1.2,
                label=st["label"], zorder=3)
        ax2.fill_between(fl, ys - sds, ys + sds, color=st["color"], alpha=0.16, linewidth=0)
        ax2.plot(fl, ys, color=st["color"], linewidth=2.0, marker=st["marker"],
                 markersize=7, markeredgecolor="white", markeredgewidth=1.2,
                 label=st["label"], zorder=3)
        # Direct label at the sparse end of each curve.
        ax.annotate(st["label"], xy=(xs[-1], ys[-1]), xytext=(-6, -16),
                    textcoords="offset points", color=st["color"], fontsize=9,
                    fontweight="bold", ha="right")

    if dense_mean is not None:
        for a in (ax, ax2):
            a.axhline(dense_mean * 100, color=INK_3, linewidth=1.2, linestyle=(0, (4, 3)),
                      zorder=1)
        ax.annotate(f"dense baseline  {dense_mean * 100:.2f}%",
                    xy=(0.02, dense_mean * 100), xycoords=("axes fraction", "data"),
                    xytext=(0, 6), textcoords="offset points", color=INK_2, fontsize=9)

    _style(ax, "sparsity of prunable weights (%)", "test accuracy (%)",
           "Accuracy vs sparsity")
    _style(ax2, "FLOP reduction vs dense (x, log scale)", "test accuracy (%)",
           "Accuracy vs inference cost")
    ax2.set_xscale("log")
    ax2.set_xticks([1, 2, 4, 10, 20, 50])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    leg = ax.legend(frameon=False, fontsize=9, loc="lower left")
    for t in leg.get_texts():
        t.set_color(INK_2)
    # tight_layout must reserve the strip the suptitle sits in, or the caption is
    # clipped off the bottom of the canvas.
    fig.suptitle("Fashion-MNIST 784-256-128-10  |  mean ±1 sd over "
                 f"{len(sweep['meta']['seeds'])} seeds",
                 color=INK_2, fontsize=10, y=0.015)
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"  wrote {out}")


# ---------------------------------------------------------- learning curves


def plot_learning_curves(dense: Optional[Dict], sparse: Optional[Dict], out: str) -> None:
    """Loss, accuracy and the sparsity ramp -- three panels, never twin axes."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    fig.patch.set_facecolor("white")
    ax_loss, ax_acc, ax_sp = axes

    for res, color, label, marker in (
        (dense, AQUA, "dense", "o"),
        (sparse, BLUE, "self-pruning to 90%", "s"),
    ):
        if res is None:
            continue
        h = res["history"]
        ep = [r["epoch"] + 1 for r in h]
        ax_loss.plot(ep, [r["train_loss"] for r in h], color=color, linewidth=2.0,
                     label=f"{label} (train)")
        if "val_acc" in h[0]:
            ax_acc.plot(ep, [r["val_acc"] * 100 for r in h], color=color, linewidth=2.0,
                        marker=marker, markersize=5, markevery=max(len(ep) // 10, 1),
                        markeredgecolor="white", markeredgewidth=1.0, label=f"{label} (val)")
        ax_sp.plot(ep, [r["sparsity"] * 100 for r in h], color=color, linewidth=2.0,
                   label=label)

    _style(ax_loss, "epoch", "training cross-entropy (nats)", "Loss")
    _style(ax_acc, "epoch", "validation accuracy (%)", "Accuracy")
    _style(ax_sp, "epoch", "sparsity of prunable weights (%)", "Sparsity schedule")
    ax_sp.set_ylim(-3, 100)
    for a in axes:
        leg = a.legend(frameon=False, fontsize=9)
        for t in leg.get_texts():
            t.set_color(INK_2)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"  wrote {out}")


# --------------------------------------------------------------- ablation


def plot_ablation(sweep: Dict, out: str) -> None:
    """Every 90% variant as a dot plot: mean, +-1 sd, and each individual seed.

    Deliberately dots rather than bars.  The whole range here spans about 1
    accuracy point on an 89% base, so a zero-based bar chart would compress
    every difference into invisibility -- and a bar chart with a truncated axis
    is worse, because bar *length* is the encoding and truncating it makes a
    0.25 pp gap look like a factor of two.  A dot encodes position only, so a
    non-zero axis is honest.
    """
    runs = [r for r in sweep["runs"] if r["target_sparsity"] == 0.9]
    if not runs:
        return
    groups: Dict[str, List[float]] = {}
    for r in runs:
        name = r["criterion"] + (f" ({r['tag']})" if r["tag"] else "")
        groups.setdefault(name, []).append(r["test_acc"] * 100)
    # Best at the top of the chart.
    order = sorted(groups, key=lambda k: np.mean(groups[k]))

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    fig.patch.set_facecolor("white")
    rng = np.random.default_rng(0)
    for i, name in enumerate(order):
        vals = np.array(groups[name])
        base = name.split(" ")[0]
        color = SERIES.get(base, {}).get("color", INK_3)
        sd = vals.std(ddof=1) if len(vals) > 1 else 0.0
        # Individual seeds first, behind the summary: with n=5 the reader should
        # see the real spread, not a summary that could hide one outlier.
        ax.scatter(vals, i + rng.uniform(-0.11, 0.11, len(vals)), s=22, color=color,
                   alpha=0.45, edgecolor="none", zorder=2)
        ax.errorbar(vals.mean(), i, xerr=sd, color=color, capsize=4,
                    linewidth=2.0, zorder=3)
        ax.scatter([vals.mean()], [i], s=64, color=color, edgecolor="white",
                   linewidth=1.4, zorder=4)
        ax.annotate(f"{vals.mean():.2f}", xy=(vals.mean(), i), xytext=(0, 11),
                    textcoords="offset points", ha="center", fontsize=9,
                    fontweight="bold", color=INK)

    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=9.5, color=INK_2)
    ax.set_ylim(-0.7, len(order) - 0.3)
    _style(ax, "test accuracy (%)  —  mean, ±1 sd, and each of 5 seeds", "",
           "Criterion and schedule ablation at 90% sparsity")
    lo = min(min(v) for v in groups.values())
    hi = max(max(v) for v in groups.values())
    pad = 0.12 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"  wrote {out}")


# ------------------------------------------------------------------- main


def main() -> None:
    print("rendering figures from results/ ...")
    sweep = _load(os.path.join(RESULTS, "part4_sweep.json"))
    if sweep:
        plot_pareto(sweep, os.path.join(RESULTS, "pareto.png"))
        plot_ablation(sweep, os.path.join(RESULTS, "ablation_90.png"))
    dense = _load(os.path.join(RESULTS, "part2_dense.json"))
    sparse = _load(os.path.join(RESULTS, "part3_fisher_s90.json"))
    if dense or sparse:
        plot_learning_curves(dense, sparse, os.path.join(RESULTS, "learning_curves.png"))


if __name__ == "__main__":
    main()
