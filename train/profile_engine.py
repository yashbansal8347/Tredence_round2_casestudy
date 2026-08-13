"""Where the engine spends its time.  Backs the DESIGN.md Q3 answer.

    python -m train.profile_engine

Reports a per-stage breakdown of one training step, plus the two micro-benchmarks
that explain the sparse kernel's wall-clock behaviour.  Committed so the numbers
quoted in DESIGN.md can be regenerated rather than taken on trust.

Run it on an otherwise idle machine: every number here is a wall-clock timing,
and a background job inflates all of them (not uniformly -- the memory-bound
stages suffer most, which distorts the very comparison the table is making).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Callable, Dict

import numpy as np

from engine import functional as F
from engine.tensor import Tensor
from nn.layers import MLP
from nn.optim import Adam
from nn.sparse import SparseMLP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")


def best_ms(fn: Callable, repeats: int, warmup: int = 20) -> float:
    """Best-of-N in milliseconds -- the cost of the work, not of the scheduler."""
    for _ in range(warmup):
        fn()
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best * 1e3


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="engine profile for DESIGN.md")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--out", default=os.path.join(RESULTS, "engine_profile.json"))
    args = ap.parse_args(argv)

    sizes = [784, 256, 128, 10]
    model = MLP(sizes, seed=0, dtype=np.float32)
    opt = Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(args.batch_size, sizes[0])).astype(np.float32)
    y = rng.integers(0, sizes[-1], size=args.batch_size)

    raw_w = [np.ascontiguousarray(w, dtype=np.float32) for w in model.dense_weights()]

    def raw_forward():
        h = x
        for i, w in enumerate(raw_w):
            h = h @ w
            if i < len(raw_w) - 1:
                h = np.maximum(h, 0.0)
        return h

    def fwd():
        return F.softmax_cross_entropy(model(Tensor(x)), y)

    def fwd_bwd():
        model.zero_grad()
        fwd().backward()

    def full_step():
        model.zero_grad()
        fwd().backward()
        opt.step()

    # The optimizer must be timed with gradients present -- with `p.grad is None`
    # `step()` returns immediately and reports ~0, which is a measurement of
    # nothing.
    model.zero_grad()
    fwd().backward()
    assert all(p.grad is not None for p in model.parameters())

    loss = fwd()
    n_nodes = len(loss._topo_order())

    timings: Dict[str, float] = {
        "raw_numpy_forward": best_ms(raw_forward, args.repeats),
        "engine_forward": best_ms(fwd, args.repeats),
        "engine_forward_backward": best_ms(fwd_bwd, args.repeats),
        "adam_step": best_ms(opt.step, args.repeats),
        "topological_sort": best_ms(loss._topo_order, args.repeats),
        "full_training_step": best_ms(full_step, args.repeats),
    }

    n_params = model.num_parameters()
    print(f"one training step, {sizes} at batch {args.batch_size}, "
          f"{n_params:,} parameters, best of {args.repeats}:\n")
    print(f"  {'stage':<28} {'ms':>8}")
    for k in ("raw_numpy_forward", "engine_forward", "engine_forward_backward",
              "adam_step", "topological_sort", "full_training_step"):
        print(f"  {k:<28} {timings[k]:>8.3f}")
    print(f"\n  graph size: {n_nodes} nodes")
    print(f"  graph overhead on forward: "
          f"{timings['engine_forward'] / timings['raw_numpy_forward']:.2f}x the BLAS floor")
    print(f"  optimizer share of the step: "
          f"{timings['adam_step'] / timings['full_training_step']:.0%}")

    # ---- why the sparse kernel loses on wall-clock ----------------------
    for layer in model.layers:
        m = (rng.random(layer.weight.shape) > 0.9).astype(np.float32)
        layer.weight.set_mask(m)
        layer.weight.data *= m
    sparse = SparseMLP.from_mlp(model)
    l0 = sparse.layers[0]
    x1 = rng.normal(size=(1, sizes[0])).astype(np.float32)
    w0 = raw_w[0]

    micro = {
        "gather_only_ms": best_ms(lambda: x1[:, l0.rows] * l0.vals, args.repeats),
        "gather_plus_reduceat_ms": best_ms(
            lambda: np.add.reduceat(x1[:, l0.rows] * l0.vals, l0._starts, axis=1),
            args.repeats),
        "dense_gemv_ms": best_ms(lambda: x1 @ w0, args.repeats),
        "layer0_nnz": int(l0.nnz),
        "layer0_dense_macs": int(w0.size),
    }
    print("\nwhy the sparse path loses at 90% sparsity (layer 0, batch 1):")
    print(f"  gather of {micro['layer0_nnz']:,} scattered values   "
          f"{micro['gather_only_ms']:.4f} ms")
    print(f"  ... plus the segmented reduction         "
          f"{micro['gather_plus_reduceat_ms']:.4f} ms")
    print(f"  entire dense GEMV over {micro['layer0_dense_macs']:,} values  "
          f"{micro['dense_gemv_ms']:.4f} ms")
    print(f"\n  The gather alone costs "
          f"{micro['gather_only_ms'] / micro['dense_gemv_ms']:.1f}x the whole dense")
    print(f"  matmul, despite touching {micro['layer0_dense_macs'] / micro['layer0_nnz']:.0f}x")
    print("  fewer values. Scattered access defeats prefetch and SIMD; the dense")
    print("  weight matrix is contiguous, cache-resident and handled by BLAS.")

    payload = {
        "config": {"sizes": sizes, "batch_size": args.batch_size,
                   "repeats": args.repeats, "n_params": int(n_params),
                   "graph_nodes": n_nodes},
        "step_timings_ms": timings,
        "sparse_microbenchmark": micro,
    }
    os.makedirs(RESULTS, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
