"""Part 4: the sparsity-accuracy sweep and the criterion comparison.

    python -m train.sweep                 # full sweep (long)
    python -m train.sweep --quick         # small version, for a smoke test

Every run is (criterion, target_sparsity, seed).  The dense control at 0%
sparsity goes through the same `train.loop.run` as everything else, so the top
of the Pareto curve is not a differently-trained model.

On the statistics
-----------------
Runs are **paired** by seed: for a given seed, the magnitude run and the fisher
run start from the identical initialisation and see the identical batch order,
because both are derived from that seed alone.  The only difference between them
is which connections got removed.  That means the right test is on the paired
differences, not on the two independent samples -- pairing removes the
seed-to-seed variance, which is the dominant term, and it is the difference
between a claim that resolves with 5 seeds and one that would need 50.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import time
from typing import Dict, List, Sequence

import numpy as np

from data.datasets import load_fashion_mnist
from nn.sparse import benchmark
from train.loop import TrainConfig, run

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")


# ---------------------------------------------------------------- statistics


def mean_std(xs: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(xs, dtype=np.float64)
    n = len(a)
    # ddof=1: we are estimating the population spread from a sample, and with
    # n=5 the difference from ddof=0 is not cosmetic (it is a factor of 1.12).
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    return {
        "mean": float(a.mean()),
        "std": sd,
        "sem": sd / math.sqrt(n) if n > 1 else 0.0,
        "n": n,
        "min": float(a.min()),
        "max": float(a.max()),
    }


def paired_test(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Paired t-test of a - b, plus the exact sign test.

    The t-test assumes the paired differences are roughly normal, which with
    n=5 cannot be checked.  The sign test assumes almost nothing (only that the
    pairs are independent and the differences are continuous), so it is reported
    alongside as a sanity check: if the t-test says p=0.01 and every seed agrees
    in sign, the conclusion is safe; if they disagree, the t-test is being
    driven by one outlier and should not be believed.
    """
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    out = {
        "n_pairs": n,
        "mean_diff": float(d.mean()),
        "std_diff": float(d.std(ddof=1)) if n > 1 else 0.0,
        "n_positive": int((d > 0).sum()),
        "all_same_sign": bool(np.all(d > 0) or np.all(d < 0)),
        "per_seed_diff": [float(x) for x in d],
    }
    if n > 1 and out["std_diff"] > 0:
        sem = out["std_diff"] / math.sqrt(n)
        t = out["mean_diff"] / sem
        out["sem_diff"] = sem
        out["t_stat"] = float(t)
        out["df"] = n - 1
        out["p_value_two_sided"] = float(_t_sf(abs(t), n - 1) * 2)
        # 95% CI using the t quantile for df = n-1.
        crit = _t_ppf_975(n - 1)
        out["ci95_low"] = float(out["mean_diff"] - crit * sem)
        out["ci95_high"] = float(out["mean_diff"] + crit * sem)
    else:
        out["sem_diff"] = 0.0
        out["t_stat"] = float("nan")
        out["p_value_two_sided"] = float("nan")
    # Exact two-sided sign test: P(as extreme as observed | p = 1/2).
    k = out["n_positive"]
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1))
    out["sign_test_p"] = float(min(1.0, 2.0 * tail / (2 ** n))) if n else float("nan")
    return out


def _t_sf(t: float, df: int) -> float:
    """Upper-tail probability of Student's t, via the regularised incomplete beta.

    Written out rather than imported: scipy is not a dependency, and the
    identity  P(T > t) = (1/2) I_{df/(df+t^2)}(df/2, 1/2)  is three lines given
    a continued-fraction betainc.
    """
    x = df / (df + t * t)
    return 0.5 * _betainc(df / 2.0, 0.5, x)


def _t_ppf_975(df: int) -> float:
    """Two-sided 95% critical value.  Bisection on the CDF -- df is tiny here."""
    lo, hi = 0.0, 100.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _t_sf(mid, df) > 0.025:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta I_x(a, b) by Lentz's continued fraction."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _betainc(b, a, 1.0 - x)
    tiny = 1e-30
    f, c, d = 1.0, 1.0, 0.0
    for i in range(0, 300):
        m = i // 2
        if i == 0:
            num = 1.0
        elif i % 2 == 0:
            num = (m * (b - m) * x) / ((a + 2.0 * m - 1.0) * (a + 2.0 * m))
        else:
            num = -((a + m) * (a + b + m) * x) / ((a + 2.0 * m) * (a + 2.0 * m + 1.0))
        d = 1.0 + num * d
        if abs(d) < tiny:
            d = tiny
        d = 1.0 / d
        c = 1.0 + num / c
        if abs(c) < tiny:
            c = tiny
        delta = c * d
        f *= delta
        if abs(1.0 - delta) < 1e-12:
            break
    return front * (f - 1.0) / a


# -------------------------------------------------------------------- sweep


def make_config(criterion: str, sparsity: float, seed: int, epochs: int,
                **overrides) -> TrainConfig:
    kw = dict(
        epochs=epochs,
        seed=seed,
        criterion="" if sparsity == 0.0 else criterion,
        target_sparsity=sparsity,
        regrow_fraction=0.2,
        verbose=False,
        eval_every_epoch=False,
    )
    kw.update(overrides)
    return TrainConfig(**kw)


def run_sweep(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Part 4: Pareto sweep + baseline comparison")
    ap.add_argument("--sparsities", type=float, nargs="+",
                    default=[0.0, 0.5, 0.75, 0.9, 0.95, 0.98])
    ap.add_argument("--criteria", nargs="+", default=["magnitude", "fisher"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--ablation", action="store_true",
                    help="also run the criterion and schedule ablations at 90%%")
    ap.add_argument("--quick", action="store_true", help="tiny sweep, for smoke-testing")
    ap.add_argument("--out", default=os.path.join(RESULTS, "part4_sweep.json"))
    args = ap.parse_args(argv)

    if args.quick:
        args.sparsities = [0.0, 0.9]
        args.seeds = [0, 1]
        args.epochs = 2
        args.out = os.path.join(RESULTS, "part4_sweep_quick.json")

    data = load_fashion_mnist()
    print(data.summary())

    jobs = []
    for sparsity, seed in itertools.product(args.sparsities, args.seeds):
        if sparsity == 0.0:
            jobs.append(("dense", sparsity, seed, {}))       # criterion is moot at 0%
        else:
            for crit in args.criteria:
                jobs.append((crit, sparsity, seed, {}))
    if args.ablation:
        for seed in args.seeds:
            for crit in ("taylor", "movement"):
                jobs.append((crit, 0.9, seed, {}))
            jobs.append(("fisher", 0.9, seed, {"schedule": "oneshot", "tag": "oneshot"}))
            jobs.append(("fisher", 0.9, seed, {"regrow_fraction": 0.0, "tag": "no-regrow"}))
            jobs.append(("fisher", 0.9, seed, {"schedule": "linear", "tag": "linear"}))

    print(f"\n{len(jobs)} runs x {args.epochs} epochs\n")
    records: List[Dict] = []
    t0 = time.perf_counter()

    for i, (crit, sparsity, seed, extra) in enumerate(jobs, 1):
        tag = extra.pop("tag", "")
        cfg = make_config(crit if crit != "dense" else "fisher", sparsity, seed,
                          args.epochs, **extra)
        t = time.perf_counter()
        result = run(cfg, data)
        f = result.final
        rec = {
            "criterion": crit,
            "tag": tag,
            "target_sparsity": sparsity,
            "seed": seed,
            "schedule": cfg.schedule,
            "regrow_fraction": cfg.regrow_fraction,
            "test_acc": f["test_acc"],
            "val_acc": f["val_acc"],
            "test_loss": f["test_loss"],
            "achieved_prunable_sparsity": f["prunable_sparsity"],
            "overall_sparsity": f["overall_sparsity"],
            "n_active_params": f["n_active_params"],
            "n_params": f["n_params"],
            "nnz_weights": f["nnz_weights"],
            "sparse_flops_per_example": f["sparse_flops"],
            "dense_flops_per_example": f["dense_flops"],
            "flop_reduction": f["flop_reduction"],
            "sparse_bytes": f["sparse_bytes"],
            "dense_bytes": f["dense_bytes"],
            "byte_reduction": f["byte_reduction"],
            "seconds": time.perf_counter() - t,
        }
        records.append(rec)
        elapsed = time.perf_counter() - t0
        eta = elapsed / i * (len(jobs) - i)
        print(f"  [{i:3d}/{len(jobs)}] {crit:>9s}{('/' + tag) if tag else '':<11s} "
              f"s={sparsity:.2f} seed={seed}  acc={rec['test_acc'] * 100:5.2f}%  "
              f"achieved={rec['achieved_prunable_sparsity'] * 100:5.2f}%  "
              f"({rec['seconds']:.0f}s, eta {eta / 60:.0f}m)", flush=True)

    summary = summarise(records, args.criteria)
    payload = {
        "meta": {
            "dataset": data.name,
            "epochs": args.epochs,
            "seeds": args.seeds,
            "sparsities": args.sparsities,
            "criteria": args.criteria,
            "total_minutes": (time.perf_counter() - t0) / 60.0,
        },
        "runs": records,
        "summary": summary,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    write_csv(records, args.out.replace(".json", ".csv"))
    print_summary(summary)
    print(f"\nwrote {args.out}")
    print(f"wrote {args.out.replace('.json', '.csv')}")


def summarise(records: List[Dict], criteria: Sequence[str]) -> Dict:
    """Aggregate per (criterion, sparsity) and run the paired comparisons."""
    by_group: Dict = {}
    for r in records:
        key = f"{r['criterion']}{'/' + r['tag'] if r['tag'] else ''}@{r['target_sparsity']}"
        by_group.setdefault(key, []).append(r)

    groups = {}
    for key, rs in sorted(by_group.items()):
        groups[key] = {
            "criterion": rs[0]["criterion"],
            "tag": rs[0]["tag"],
            "target_sparsity": rs[0]["target_sparsity"],
            "achieved_sparsity": mean_std([r["achieved_prunable_sparsity"] for r in rs]),
            "test_acc": mean_std([r["test_acc"] for r in rs]),
            "flop_reduction": mean_std([r["flop_reduction"] for r in rs]),
            "n_active_params": mean_std([r["n_active_params"] for r in rs]),
            "seeds": [r["seed"] for r in rs],
        }

    comparisons = {}
    if len(criteria) >= 2:
        base, mine = "magnitude", "fisher"
        if base in criteria and mine in criteria:
            sparsities = sorted({r["target_sparsity"] for r in records
                                 if r["criterion"] in (base, mine) and not r["tag"]})
            for s in sparsities:
                def acc_by_seed(c):
                    rs = [r for r in records
                          if r["criterion"] == c and r["target_sparsity"] == s and not r["tag"]]
                    return {r["seed"]: r["test_acc"] for r in rs}
                a, b = acc_by_seed(mine), acc_by_seed(base)
                shared = sorted(set(a) & set(b))
                if len(shared) < 2:
                    continue
                comparisons[f"fisher_vs_magnitude@{s}"] = {
                    "sparsity": s,
                    "seeds": shared,
                    "fisher_acc": [a[k] for k in shared],
                    "magnitude_acc": [b[k] for k in shared],
                    **paired_test([a[k] for k in shared], [b[k] for k in shared]),
                }
    return {"groups": groups, "comparisons": comparisons}


def write_csv(records: List[Dict], path: str) -> None:
    import csv

    if not records:
        return
    cols = list(records[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(records)


def print_summary(summary: Dict) -> None:
    print("\n" + "=" * 86)
    print("SPARSITY-ACCURACY (mean +- sd over seeds)")
    print("=" * 86)
    print(f"{'group':<26} {'target':>8} {'achieved':>10} {'test acc %':>18} {'FLOP red.':>11}")
    for key, g in summary["groups"].items():
        acc, ach, fl = g["test_acc"], g["achieved_sparsity"], g["flop_reduction"]
        print(f"{key:<26} {g['target_sparsity']:>7.0%} {ach['mean']:>9.2%} "
              f"{acc['mean'] * 100:>11.2f} +- {acc['std'] * 100:<4.2f} {fl['mean']:>10.2f}x")

    if summary["comparisons"]:
        print("\n" + "=" * 86)
        print("PAIRED COMPARISON: fisher - magnitude (same seed = same init & batch order)")
        print("=" * 86)
        print(f"{'sparsity':>9} {'diff (pp)':>12} {'95% CI (pp)':>22} {'p (t)':>9} "
              f"{'p (sign)':>9} {'wins':>7}")
        for key, c in summary["comparisons"].items():
            lo = c.get("ci95_low", float("nan")) * 100
            hi = c.get("ci95_high", float("nan")) * 100
            print(f"{c['sparsity']:>8.0%} {c['mean_diff'] * 100:>+11.3f} "
                  f"  [{lo:>+7.3f}, {hi:>+7.3f}] {c.get('p_value_two_sided', float('nan')):>9.4f} "
                  f"{c['sign_test_p']:>9.4f} {c['n_positive']:>4}/{c['n_pairs']}")


if __name__ == "__main__":
    run_sweep()
