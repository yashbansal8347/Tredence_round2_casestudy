"""Smoke tests for the command-line entry points named in README.md.

These do not check numbers -- the other suites do that.  They check that every
command a reader is told to run actually imports, parses its arguments, and (for
the cheap ones) completes.  A README command that fails with an ImportError is
the most embarrassing possible bug in a submission, and it is the one a
numerical test suite will never catch.
"""

from __future__ import annotations

import json
import os
import runpy
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize("module", [
    "train.train_dense",
    "train.train_sparse",
    "train.sweep",
    "train.plots",
])
def test_entry_point_imports(module):
    __import__(module)


def test_train_dense_parser_defaults():
    from train.train_dense import build_parser

    args = build_parser().parse_args([])
    assert args.epochs > 0 and args.lr > 0
    assert args.hidden == [256, 128]
    assert args.dataset == "fashion-mnist"


def test_train_sparse_parser_defaults():
    from train.train_sparse import build_parser

    args = build_parser().parse_args([])
    assert args.target_sparsity == 0.90
    assert args.criterion == "fisher"
    assert args.schedule == "cubic"


def test_train_sparse_parser_accepts_documented_flags():
    from train.train_sparse import build_parser

    args = build_parser().parse_args(
        ["--target-sparsity", "0.95", "--criterion", "magnitude",
         "--schedule", "oneshot", "--regrow-fraction", "0.0", "--scope", "layer"])
    assert args.target_sparsity == 0.95
    assert args.criterion == "magnitude"
    assert args.schedule == "oneshot"
    assert args.regrow_fraction == 0.0
    assert args.scope == "layer"


def test_train_sparse_rejects_an_unknown_criterion():
    from train.train_sparse import build_parser

    with pytest.raises(SystemExit):
        build_parser().parse_args(["--criterion", "vibes"])


def test_dense_and_sparse_scripts_run_end_to_end_on_spirals(tmp_path):
    """Actually execute both scripts, on the dataset that needs no download."""
    out_dense = tmp_path / "dense.json"
    out_sparse = tmp_path / "sparse.json"

    from train.train_dense import main as dense_main
    from train.train_sparse import main as sparse_main

    dense_main(["--dataset", "spirals", "--epochs", "3", "--hidden", "32",
                "--out", str(out_dense)])
    sparse_main(["--dataset", "spirals", "--epochs", "6", "--hidden", "32",
                 "--target-sparsity", "0.8", "--out", str(out_sparse)])

    for path in (out_dense, out_sparse):
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert {"config", "history", "final"} <= set(payload)
        assert 0.0 <= payload["final"]["test_acc"] <= 1.0

    sparse = json.loads(out_sparse.read_text(encoding="utf-8"))
    assert sparse["final"]["prunable_sparsity"] > 0.7
    assert sparse["prune_events"], "a pruning run must log its events"
    assert sparse["layer_report"]


def test_plots_runs_against_a_synthetic_sweep_file(tmp_path, monkeypatch):
    """Render every figure without needing the full sweep to have been run."""
    import train.plots as plots

    runs = []
    for crit in ("magnitude", "fisher"):
        for s in (0.5, 0.9):
            for seed in range(3):
                runs.append({
                    "criterion": crit, "tag": "", "target_sparsity": s, "seed": seed,
                    "test_acc": 0.88 - 0.02 * s + 0.001 * seed + (0.01 if crit == "fisher" else 0),
                    "achieved_prunable_sparsity": s,
                    "flop_reduction": 1.0 / (1.0 - s),
                })
    for seed in range(3):
        runs.append({"criterion": "dense", "tag": "", "target_sparsity": 0.0, "seed": seed,
                     "test_acc": 0.895 + 0.001 * seed, "achieved_prunable_sparsity": 0.0,
                     "flop_reduction": 1.0})
        runs.append({"criterion": "fisher", "tag": "oneshot", "target_sparsity": 0.9,
                     "seed": seed, "test_acc": 0.86 + 0.001 * seed,
                     "achieved_prunable_sparsity": 0.9, "flop_reduction": 10.0})
    sweep = {"meta": {"seeds": [0, 1, 2]}, "runs": runs, "summary": {}}

    history = [{"epoch": i, "train_loss": 1.0 / (i + 1), "train_acc": 0.8,
                "val_acc": 0.85, "sparsity": min(0.9, i / 10)} for i in range(10)]
    monkeypatch.setattr(plots, "RESULTS", str(tmp_path))
    (tmp_path / "part4_sweep.json").write_text(json.dumps(sweep), encoding="utf-8")
    (tmp_path / "part2_dense.json").write_text(
        json.dumps({"history": [{**h, "sparsity": 0.0} for h in history]}), encoding="utf-8")
    (tmp_path / "part3_fisher_s90.json").write_text(
        json.dumps({"history": history}), encoding="utf-8")

    plots.main()

    for name in ("pareto.png", "ablation_90.png", "learning_curves.png"):
        f = tmp_path / name
        assert f.exists() and f.stat().st_size > 5_000, f"{name} was not rendered"


def test_sweep_quick_flag_is_wired(monkeypatch):
    """`--quick` must actually shrink the job list, not just be accepted."""
    from train.sweep import run_sweep

    captured = {}

    def fake_run(cfg, data):
        captured.setdefault("n", 0)
        captured["n"] += 1
        raise SystemExit("stop after first job")

    monkeypatch.setattr("train.sweep.run", fake_run)
    monkeypatch.setattr("train.sweep.load_fashion_mnist",
                        lambda *a, **k: _tiny_dataset())
    with pytest.raises(SystemExit):
        run_sweep(["--quick"])
    assert captured["n"] == 1


def _tiny_dataset():
    from data.datasets import load_spirals

    return load_spirals(n_per_class=20, seed=0)
