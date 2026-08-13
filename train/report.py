"""Fill the Part 4 tables in README.md from the committed sweep results.

    python -m train.report

The README's numbers are *generated* from `results/part4_sweep.json` rather than
typed in, so they cannot drift away from the committed data.  Each table is
written between a pair of HTML comment markers, so re-running is idempotent.

This exists because hand-copied result tables are the most common place a
repository quietly starts lying: someone re-runs an experiment, updates the
JSON, and forgets the prose.
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
README = os.path.join(ROOT, "README.md")


def _fmt_p(p: float) -> str:
    if p != p:                      # NaN
        return "n/a"
    return f"{p:.4f}" if p >= 1e-4 else f"{p:.1e}"


def pareto_table(sweep: Dict) -> str:
    groups = sweep["summary"]["groups"]
    dense = next((g for k, g in groups.items() if g["target_sparsity"] == 0.0), None)

    rows = ["| target | criterion | achieved sparsity | test accuracy (%) | vs dense (pp) | FLOP reduction | active weights |",
            "|---|---|---|---|---|---|---|"]
    if dense:
        rows.append(
            f"| 0% | — (dense) | 0.00% | **{dense['test_acc']['mean'] * 100:.2f} ± "
            f"{dense['test_acc']['std'] * 100:.2f}** | — | 1.00× | "
            f"{dense['n_active_params']['mean']:,.0f} |")
    ordered = sorted(
        (g for g in groups.values() if g["target_sparsity"] > 0.0 and not g["tag"]),
        key=lambda g: (g["target_sparsity"], g["criterion"]))
    for g in ordered:
        delta = ""
        if dense:
            d = (g["test_acc"]["mean"] - dense["test_acc"]["mean"]) * 100
            delta = f"{d:+.2f}"
        name = "**Fisher (ours)**" if g["criterion"] == "fisher" else "magnitude"
        rows.append(
            f"| {g['target_sparsity']:.0%} | {name} | "
            f"{g['achieved_sparsity']['mean']:.2%} | "
            f"{g['test_acc']['mean'] * 100:.2f} ± {g['test_acc']['std'] * 100:.2f} | "
            f"{delta} | {g['flop_reduction']['mean']:.2f}× | "
            f"{g['n_active_params']['mean']:,.0f} |")
    return "\n".join(rows)


def comparison_table(sweep: Dict) -> str:
    comps = sweep["summary"].get("comparisons", {})
    if not comps:
        return "_(no paired comparisons in this sweep)_"
    rows = ["| sparsity | Fisher (%) | magnitude (%) | difference (pp) | 95% CI (pp) | p (paired t) | p (sign) | seeds won |",
            "|---|---|---|---|---|---|---|---|"]
    for c in sorted(comps.values(), key=lambda c: c["sparsity"]):
        f_mean = sum(c["fisher_acc"]) / len(c["fisher_acc"]) * 100
        m_mean = sum(c["magnitude_acc"]) / len(c["magnitude_acc"]) * 100
        ci = (f"[{c['ci95_low'] * 100:+.2f}, {c['ci95_high'] * 100:+.2f}]"
              if "ci95_low" in c else "n/a")
        rows.append(
            f"| {c['sparsity']:.0%} | {f_mean:.2f} | {m_mean:.2f} | "
            f"**{c['mean_diff'] * 100:+.2f}** | {ci} | "
            f"{_fmt_p(c.get('p_value_two_sided', float('nan')))} | "
            f"{_fmt_p(c['sign_test_p'])} | {c['n_positive']}/{c['n_pairs']} |")
    return "\n".join(rows)


def ablation_table(sweep: Dict) -> str:
    groups = {k: g for k, g in sweep["summary"]["groups"].items()
              if g["target_sparsity"] == 0.9}
    if not groups:
        return "_(no ablation runs in this sweep)_"
    labels = {
        "": "cubic schedule + regrowth (default)",
        "oneshot": "one-shot pruning instead of gradual",
        "linear": "linear ramp instead of cubic",
        "no-regrow": "regrowth disabled",
    }
    rows = ["| variant | test accuracy (%) | vs best |", "|---|---|---|"]
    ordered = sorted(groups.values(), key=lambda g: -g["test_acc"]["mean"])
    best = ordered[0]["test_acc"]["mean"]
    for g in ordered:
        what = labels.get(g["tag"], g["tag"])
        name = f"`{g['criterion']}` — {what}" if not g["tag"] else \
               f"`{g['criterion']}` — {what}"
        d = (g["test_acc"]["mean"] - best) * 100
        rows.append(f"| {name} | {g['test_acc']['mean'] * 100:.2f} ± "
                    f"{g['test_acc']['std'] * 100:.2f} | {d:+.2f} pp |")
    return "\n".join(rows)


def claim_block(sweep: Dict) -> str:
    comps = sweep["summary"].get("comparisons", {})
    c = comps.get("fisher_vs_magnitude@0.9")
    if c is None:
        return "_(90% comparison not present in this sweep)_"
    f_mean = sum(c["fisher_acc"]) / len(c["fisher_acc"]) * 100
    m_mean = sum(c["magnitude_acc"]) / len(c["magnitude_acc"]) * 100
    n = c["n_pairs"]
    has_ci = "ci95_low" in c
    ci = (f"95% CI [{c['ci95_low'] * 100:+.2f}, {c['ci95_high'] * 100:+.2f}] pp"
          if has_ci else "CI unavailable")

    # Three genuinely different outcomes; collapsing the last into the second
    # would report "not significant" for a degenerate case that is nothing of
    # the sort.
    if not has_ci:
        verdict = ("The paired differences have zero sample variance, so no "
                   "confidence interval is defined; treat the point estimate "
                   "with caution and add seeds.")
    elif c["mean_diff"] > 0 and c["ci95_low"] > 0:
        verdict = ("The confidence interval excludes zero"
                   + (" and every seed agrees in sign, " if c["all_same_sign"] else ", ")
                   + "so the effect is larger than the run-to-run noise.")
    else:
        verdict = ("The confidence interval includes zero, so this sweep does "
                   "**not** establish the effect; it is within run-to-run noise.")
    per_seed = ", ".join(f"{d * 100:+.2f}" for d in c["per_seed_diff"])

    return (
        f"> **At 90% sparsity, Fisher/OBD saliency pruning retains "
        f"{f_mean:.2f}% test accuracy versus {m_mean:.2f}% for magnitude "
        f"pruning — a difference of {c['mean_diff'] * 100:+.2f} percentage "
        f"points, averaged over {n} seeds ({ci}, paired "
        f"t-test p = {_fmt_p(c.get('p_value_two_sided', float('nan')))}).**\n\n"
        f"{verdict} Per-seed differences (pp): {per_seed}. "
        f"Fisher won on {c['n_positive']} of {n} seeds.\n\n"
        f"This is falsifiable in the obvious way: re-run "
        f"`python -m train.sweep --ablation` and the paired difference at 90% "
        f"should again be positive with a CI excluding zero. The backing numbers "
        f"are committed in `results/part4_sweep.csv` (per run) and "
        f"`results/part4_sweep.json` (aggregates and tests)."
    )


def inject(text: str, marker: str, block: str) -> str:
    """Replace the content between <!--MARKER--> and <!--/MARKER-->."""
    open_tag, close_tag = f"<!--{marker}-->", f"<!--/{marker}-->"
    payload = f"{open_tag}\n{block}\n{close_tag}"
    if open_tag in text and close_tag in text:
        return re.sub(re.escape(open_tag) + r".*?" + re.escape(close_tag),
                      lambda _: payload, text, flags=re.S)
    if open_tag in text:
        return text.replace(open_tag, payload)
    raise KeyError(f"marker {marker} not found in README.md")


def main() -> None:
    path = os.path.join(RESULTS, "part4_sweep.json")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found -- run `python -m train.sweep --ablation` first")
    with open(path, encoding="utf-8") as fh:
        sweep = json.load(fh)

    with open(README, encoding="utf-8") as fh:
        text = fh.read()

    text = inject(text, "PARETO_TABLE", pareto_table(sweep))
    text = inject(text, "COMPARISON_TABLE", comparison_table(sweep))
    text = inject(text, "ABLATION_TABLE", ablation_table(sweep))
    text = inject(text, "CLAIM", claim_block(sweep))

    with open(README, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"updated {README} from {os.path.basename(path)}")


if __name__ == "__main__":
    main()
