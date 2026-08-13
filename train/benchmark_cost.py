"""Part 4: the real cost measurement.

    python -m train.benchmark_cost

Two things are measured, and they are reported separately because they are
different kinds of claim.

1.  **Exact, hardware-independent cost** of the trained pruned model: FLOPs per
    example, active parameters, and stored bytes, all counted rather than
    timed.  These are the numbers the README leads with.

2.  **Wall-clock**, dense vs the CSC sparse path, swept over sparsity so the
    *crossover* can be located rather than asserted.  At the sparsity this
    project actually targets, the sparse path is slower in NumPy; the sweep
    shows where that stops being true and the README says so plainly.

The sparsity sweep uses random masks on the same architecture.  That is
deliberate: it isolates the effect of nnz on kernel speed from the question of
which weights a criterion chose, and a timing measurement does not care whether
a mask is any good.  Accuracy claims never come from this file.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np

from nn.checkpoint import load_mlp
from nn.layers import MLP
from nn.sparse import SparseMLP, benchmark

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")


def _dense_forward_fn(model: MLP):
    weights = [np.ascontiguousarray(w, dtype=np.float32) for w in model.dense_weights()]
    biases = [np.ascontiguousarray(b, dtype=np.float32) for b in model.biases()]

    def forward(x):
        h = x
        for i, (w, b) in enumerate(zip(weights, biases)):
            h = h @ w + b
            if i < len(weights) - 1:
                h = np.maximum(h, 0.0)
        return h

    return forward


def _best_ms(fn, x, repeats: int, warmup: int = 5) -> float:
    for _ in range(warmup):
        fn(x)
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(x)
        best = min(best, time.perf_counter() - t0)
    return best * 1e3


def sweep_crossover(sizes, sparsities, batch_sizes, repeats: int, seed: int = 0) -> List[Dict]:
    """Time both paths across sparsity levels, with random masks."""
    rng = np.random.default_rng(seed)
    rows = []
    for sp in sparsities:
        model = MLP(list(sizes), activation="relu", seed=0, dtype=np.float32)
        for layer in model.layers:
            m = (rng.random(layer.weight.shape) > sp).astype(np.float32)
            layer.weight.set_mask(m)
            layer.weight.data *= m
        sparse = SparseMLP.from_mlp(model)
        dense = _dense_forward_fn(model)
        for bs in batch_sizes:
            x = rng.normal(size=(bs, sizes[0])).astype(np.float32)
            d_out, s_out = dense(x), sparse.forward(x)
            if not np.allclose(d_out, s_out, rtol=1e-4, atol=1e-4):
                raise AssertionError(f"paths disagree at sparsity {sp}, batch {bs}")
            d_ms = _best_ms(dense, x, repeats)
            s_ms = _best_ms(sparse.forward, x, repeats)
            rows.append({
                "sparsity": float(sp),
                "batch_size": int(bs),
                "nnz": int(sparse.nnz),
                "dense_ms": d_ms,
                "sparse_ms": s_ms,
                "speedup": d_ms / s_ms,
                "flop_reduction": sparse.dense_flops(bs) / sparse.flops(bs),
            })
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Part 4: measured inference cost")
    ap.add_argument("--model", default=os.path.join(RESULTS, "part3_fisher_s90_model.npz"))
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--out", default=os.path.join(RESULTS, "cost_benchmark.json"))
    args = ap.parse_args(argv)

    payload: Dict = {}

    # ---- 1. exact cost of the trained pruned model -----------------------
    if os.path.exists(args.model):
        model = load_mlp(args.model)
        sparse = SparseMLP.from_mlp(model)
        report = sparse.cost_report(batch_size=1)
        payload["trained_model"] = {
            "path": os.path.basename(args.model),
            "sizes": list(model.sizes),
            "overall_sparsity": float(model.overall_sparsity()),
            "n_params": int(model.num_parameters()),
            "n_active_params": int(model.num_active_parameters()),
            **report,
        }
        print("exact cost of the trained pruned model (counted, not timed):")
        print(f"  active params    {model.num_active_parameters():,} / "
              f"{model.num_parameters():,}")
        print(f"  stored nonzeros  {sparse.nnz:,}")
        print(f"  FLOPs / example  {report['sparse_flops']:,} vs "
              f"{report['dense_flops']:,} dense  ({report['flop_reduction']:.2f}x fewer)")
        print(f"  weight bytes     {report['sparse_bytes']:,} vs "
              f"{report['dense_bytes']:,} dense  ({report['byte_reduction']:.2f}x smaller)")

        print("\nwall-clock for the trained model (best of "
              f"{args.repeats}):")
        print(f"  {'batch':>6} {'dense ms':>10} {'sparse ms':>11} {'speedup':>9}")
        payload["trained_model_timing"] = []
        for r in benchmark(model, batch_sizes=(1, 8, 64, 512), repeats=args.repeats):
            print(f"  {r.batch_size:>6} {r.dense_ms:>10.4f} {r.sparse_ms:>11.4f} "
                  f"{r.speedup:>8.2f}x")
            payload["trained_model_timing"].append({
                "batch_size": r.batch_size, "dense_ms": r.dense_ms,
                "sparse_ms": r.sparse_ms, "speedup": r.speedup,
                "flop_reduction": r.flop_reduction,
            })
    else:
        print(f"(no trained model at {args.model}; run train.train_sparse first)")

    # ---- 2. where does sparse actually start winning? --------------------
    print("\ncrossover sweep -- random masks, same architecture:")
    print(f"  {'sparsity':>9} {'batch':>6} {'dense ms':>10} {'sparse ms':>11} "
          f"{'speedup':>9} {'FLOP red.':>10}")
    rows = sweep_crossover(
        sizes=(784, 256, 128, 10),
        sparsities=(0.5, 0.9, 0.95, 0.98, 0.99, 0.995),
        batch_sizes=(1, 32),
        repeats=args.repeats,
    )
    for r in rows:
        flag = "  <-- sparse wins" if r["speedup"] > 1.0 else ""
        print(f"  {r['sparsity']:>8.1%} {r['batch_size']:>6} {r['dense_ms']:>10.4f} "
              f"{r['sparse_ms']:>11.4f} {r['speedup']:>8.2f}x "
              f"{r['flop_reduction']:>9.2f}x{flag}")
    payload["crossover_sweep"] = rows

    wins = [r for r in rows if r["speedup"] > 1.0]
    payload["lowest_sparsity_where_sparse_wins"] = (
        min(r["sparsity"] for r in wins) if wins else None)

    os.makedirs(RESULTS, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print("\nInterpretation: the FLOP and byte reductions above are exact and")
    print("hardware-independent. The wall-clock columns are NumPy-specific -- at")
    print("90% sparsity the dense path is faster, because gathering scattered")
    print("values defeats the prefetcher and SIMD while the dense matmul is")
    print("cache-resident and lands in BLAS. See README.md and DESIGN.md.")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
