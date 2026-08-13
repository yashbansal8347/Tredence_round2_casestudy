"""Part 2: train the dense MLP.  No pruning anywhere in this script.

    python -m train.train_dense
"""

from __future__ import annotations

import argparse
import json
import os

from data.datasets import load_fashion_mnist, load_spirals
from train.loop import TrainConfig, run, save_result

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Part 2: dense training")
    p.add_argument("--dataset", default="fashion-mnist", choices=["fashion-mnist", "spirals"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 128])
    p.add_argument("--activation", default="relu", choices=["relu", "tanh", "sigmoid", "gelu"])
    p.add_argument("--optimizer", default="adam", choices=["adam", "sgd"])
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=os.path.join(RESULTS, "part2_dense.json"))
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    data = load_fashion_mnist() if args.dataset == "fashion-mnist" else load_spirals()
    print(data.summary())

    cfg = TrainConfig(
        hidden=tuple(args.hidden),
        activation=args.activation,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        optimizer=args.optimizer,
        weight_decay=args.weight_decay,
        seed=args.seed,
    )
    n_params = (data.n_features * args.hidden[0]
                + sum(a * b for a, b in zip(args.hidden, args.hidden[1:]))
                + args.hidden[-1] * data.n_classes)
    print(f"MLP {[data.n_features, *args.hidden, data.n_classes]}  "
          f"~{n_params:,} weights  optimizer={args.optimizer}  lr={args.lr}\n")

    result = run(cfg, data)
    save_result(result, args.out)

    f = result.final
    print("\n" + "=" * 62)
    print(f"  test accuracy      {f['test_acc'] * 100:.2f}%")
    print(f"  test loss          {f['test_loss']:.4f}")
    print(f"  parameters         {f['n_params']:,}")
    print(f"  train wall-clock   {f['train_seconds']:.1f}s over {f['total_steps']} steps")
    print(f"  results written to {args.out}")
    print("=" * 62)


if __name__ == "__main__":
    main()
