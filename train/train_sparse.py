"""Part 3: train a network that prunes itself to a hard sparsity budget.

    python -m train.train_sparse --target-sparsity 0.90

Prints the pruning log, the per-layer sparsity the network chose for itself, and
a measured cost comparison against the dense model.
"""

from __future__ import annotations

import argparse
import os

from data.datasets import load_fashion_mnist, load_spirals
from nn.checkpoint import save_mlp
from nn.sparse import benchmark
from train.loop import TrainConfig, run, save_result

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Part 3: self-pruning training")
    p.add_argument("--dataset", default="fashion-mnist", choices=["fashion-mnist", "spirals"])
    p.add_argument("--target-sparsity", type=float, default=0.90)
    p.add_argument("--criterion", default="fisher",
                   choices=["fisher", "magnitude", "taylor", "movement"])
    p.add_argument("--schedule", default="cubic", choices=["cubic", "linear", "oneshot"])
    p.add_argument("--regrow-fraction", type=float, default=0.2,
                   help="fraction of the budget reallocated per pruning event (0 disables)")
    p.add_argument("--scope", default="auto", choices=["auto", "global", "layer"])
    p.add_argument("--prune-every", type=int, default=100)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 128])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--save-weights", default=None,
                   help="write the trained model (weights + masks) to a .npz")
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    out = args.out or os.path.join(
        RESULTS, f"part3_{args.criterion}_s{int(args.target_sparsity * 100)}.json")

    data = load_fashion_mnist() if args.dataset == "fashion-mnist" else load_spirals()
    print(data.summary())

    cfg = TrainConfig(
        hidden=tuple(args.hidden),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        criterion=args.criterion,
        target_sparsity=args.target_sparsity,
        schedule=args.schedule,
        prune_every=args.prune_every,
        regrow_fraction=args.regrow_fraction,
        scope=args.scope,
        full_sparse_eval=True,
    )
    print(f"criterion={args.criterion}  schedule={args.schedule}  "
          f"target={args.target_sparsity:.0%}  regrow={args.regrow_fraction}\n")

    result = run(cfg, data)
    save_result(result, out)
    weights_path = args.save_weights or out.replace(".json", "_model.npz")
    save_mlp(result.model, weights_path)

    f = result.final

    print("\npruning log (every 4th event):")
    print(f"  {'step':>6} {'target':>8} {'achieved':>9} {'active':>9} {'pruned':>8} {'regrown':>8}")
    events = result.prune_events
    for ev in events[::4] + ([events[-1]] if events and len(events) % 4 != 1 else []):
        print(f"  {ev['step']:>6} {ev['target_sparsity']:>7.1%} {ev['achieved_sparsity']:>8.2%} "
              f"{ev['n_active']:>9,} {ev['n_pruned_now']:>8,} {ev['n_regrown_now']:>8,}")

    print("\nper-layer sparsity the network chose:")
    print(f"  {'layer':<16} {'shape':>12} {'active':>9} {'total':>9} {'sparsity':>9}")
    for row in result.layer_report:
        print(f"  {row['name']:<16} {str(tuple(row['shape'])):>12} {row['active']:>9,} "
              f"{row['total']:>9,} {row['sparsity']:>8.1%}")

    print("\n" + "=" * 68)
    print(f"  test accuracy            {f['test_acc'] * 100:.2f}%")
    print(f"  prunable-weight sparsity {f['prunable_sparsity'] * 100:.2f}%")
    print(f"  overall sparsity         {f['overall_sparsity'] * 100:.2f}%  (incl. biases)")
    print(f"  active / total params    {f['n_active_params']:,} / {f['n_params']:,}")
    print(f"  stored nonzeros          {f['nnz_weights']:,}")
    print(f"  FLOPs/example            {f['sparse_flops']:,} vs {f['dense_flops']:,} dense "
          f"({f['flop_reduction']:.2f}x fewer)")
    print(f"  weight bytes             {f['sparse_bytes']:,} vs {f['dense_bytes']:,} dense "
          f"({f['byte_reduction']:.2f}x smaller)")
    print(f"  sparse path agrees with dense on "
          f"{f['sparse_vs_dense_pred_agreement'] * 100:.1f}% of "
          f"{f['sparse_check_rows']:,} test rows "
          f"(max logit diff {f['sparse_vs_dense_max_logit_diff']:.2e})")
    print("=" * 68)

    # Rebuild the trained model for the wall-clock benchmark.
    print("\nwall-clock, dense masked path vs CSC sparse path (best of 50):")
    print(f"  {'batch':>6} {'dense ms':>10} {'sparse ms':>10} {'speedup':>9} {'FLOP red.':>10}")
    model = result.model
    for r in benchmark(model, batch_sizes=(1, 8, 64, 512), repeats=50):
        print(f"  {r.batch_size:>6} {r.dense_ms:>10.4f} {r.sparse_ms:>10.4f} "
              f"{r.speedup:>8.2f}x {r.flop_reduction:>9.2f}x")
    print("\n  Note: the FLOP reduction is exact and hardware-independent; the")
    print("  wall-clock column is NumPy-specific and is discussed honestly in")
    print("  README.md -- at this sparsity the dense path is still faster.")
    print(f"\nresults written to {out}")


if __name__ == "__main__":
    main()
