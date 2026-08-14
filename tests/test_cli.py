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

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize("module", [
    "train.train_dense",
    "train.train_sparse",
    "train.sweep",
    "train.plots",
    "train.report",
    "train.benchmark_cost",
])
def test_entry_point_imports(module):
    __import__(module)


def test_report_tables_render_from_a_sweep_payload():
    """`train.report` must produce every table without a real sweep on disk."""
    import train.report as report
    from train.sweep import summarise

    # Fisher wins by ~1.2 pp, but the per-seed gap varies -- otherwise the
    # paired differences have zero sample variance and no CI is defined, which
    # is a degenerate case real data never produces.
    fisher_noise = [0.0009, -0.0006, 0.0013, -0.0011, 0.0004]
    mag_noise = [-0.0007, 0.0011, 0.0002, 0.0008, -0.0009]
    runs = []
    for seed in range(5):
        runs.append({"criterion": "dense", "tag": "", "target_sparsity": 0.0,
                     "seed": seed, "test_acc": 0.895 + 0.0005 * seed,
                     "achieved_prunable_sparsity": 0.0, "flop_reduction": 1.0,
                     "n_active_params": 235146})
        for crit, bump, noise in (("magnitude", 0.0, mag_noise),
                                  ("fisher", 0.012, fisher_noise)):
            runs.append({"criterion": crit, "tag": "", "target_sparsity": 0.9,
                         "seed": seed, "test_acc": 0.87 + bump + noise[seed],
                         "achieved_prunable_sparsity": 0.9, "flop_reduction": 9.93,
                         "n_active_params": 23514})
        runs.append({"criterion": "fisher", "tag": "oneshot", "target_sparsity": 0.9,
                     "seed": seed, "test_acc": 0.861 + 0.0006 * seed,
                     "achieved_prunable_sparsity": 0.9, "flop_reduction": 9.93,
                     "n_active_params": 23514})
    sweep = {"meta": {"seeds": [0, 1, 2, 3, 4]}, "runs": runs,
             "summary": summarise(runs, ["magnitude", "fisher"])}

    assert "| 0% |" in report.pareto_table(sweep)
    assert "90%" in report.comparison_table(sweep)
    assert "one-shot" in report.ablation_table(sweep)

    claim = report.claim_block(sweep)
    assert "90% sparsity" in claim and "percentage" in claim
    # Fisher is better by construction here, so the claim must say so.
    assert "resolved" in claim and "**not** resolved" not in claim


def test_report_claim_reports_a_null_result_honestly():
    """If the criteria tie, the generated claim must not assert a win."""
    import train.report as report
    from train.sweep import summarise

    rng_offsets = [0.004, -0.003, 0.002, -0.005, 0.001]   # noise, no real effect
    runs = []
    for seed, off in enumerate(rng_offsets):
        for crit in ("magnitude", "fisher"):
            runs.append({"criterion": crit, "tag": "", "target_sparsity": 0.9,
                         "seed": seed,
                         "test_acc": 0.87 + (off if crit == "fisher" else 0.0),
                         "achieved_prunable_sparsity": 0.9, "flop_reduction": 9.93,
                         "n_active_params": 23514})
    sweep = {"meta": {"seeds": list(range(5))}, "runs": runs,
             "summary": summarise(runs, ["magnitude", "fisher"])}
    claim = report.claim_block(sweep)
    assert "No sparsity level in this sweep resolves the difference" in claim
    assert "magnitude is an adequate baseline" in claim


def test_report_injection_is_idempotent(tmp_path, monkeypatch):
    text = "before\n<!--CLAIM-->\nold content\n<!--/CLAIM-->\nafter\n"
    once = report_inject(text, "CLAIM", "NEW")
    twice = report_inject(once, "CLAIM", "NEW")
    assert once == twice
    assert "old content" not in once
    assert "NEW" in once and "before" in once and "after" in once


def report_inject(text, marker, block):
    from train.report import inject

    return inject(text, marker, block)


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


def test_pareto_table_excludes_criterion_ablations():
    """Only Fisher and magnitude belong on the Pareto curve.

    `taylor` and `movement` are criterion ablations and carry no tag, so a
    filter on `not tag` alone lets them through -- and with the label computed
    as "fisher or else magnitude", they rendered *as* the magnitude baseline.
    The table then showed three different accuracies at 90% all named
    "magnitude", which is a table that actively misinforms.
    """
    import train.report as report
    from train.sweep import summarise

    runs = []
    for seed in range(3):
        for crit, acc in (("fisher", 0.8928), ("magnitude", 0.8903),
                          ("taylor", 0.8920), ("movement", 0.8909)):
            runs.append({"criterion": crit, "tag": "", "target_sparsity": 0.9,
                         "seed": seed, "test_acc": acc + 0.0001 * seed,
                         "achieved_prunable_sparsity": 0.9,
                         "flop_reduction": 9.93, "n_active_params": 23869})
    sweep = {"meta": {"seeds": [0, 1, 2]}, "runs": runs,
             "summary": summarise(runs, ["magnitude", "fisher"])}

    table = report.pareto_table(sweep)
    assert table.count("| magnitude |") == 1, "the baseline must appear exactly once"
    assert "taylor" not in table and "movement" not in table
    # ...but they must still be visible in the ablation table.
    ablation = report.ablation_table(sweep)
    assert "taylor" in ablation and "movement" in ablation


def test_claim_anchors_on_the_strongest_level_and_still_reports_the_weak_one():
    """The claim must not quietly drop a sparsity level that failed to resolve.

    This mirrors the real sweep: 90% is within noise, 95% is not.  The headline
    should anchor at 95% (highest resolved level), and the 90% null must still
    appear -- quoting only the significant level is precisely the cherry-pick
    the Part 4 brief is checking for.
    """
    import train.report as report
    from train.sweep import summarise

    observed = {
        0.90: {"fisher": [89.30, 89.45, 89.17, 89.13, 89.36],
               "magnitude": [89.07, 88.94, 89.11, 89.23, 88.78]},
        0.95: {"fisher": [88.75, 88.94, 88.74, 88.82, 88.73],
               "magnitude": [88.32, 88.17, 87.95, 88.57, 87.78]},
    }
    runs = []
    for sparsity, by_crit in observed.items():
        for crit, accs in by_crit.items():
            for seed, acc in enumerate(accs):
                runs.append({"criterion": crit, "tag": "", "target_sparsity": sparsity,
                             "seed": seed, "test_acc": acc / 100,
                             "achieved_prunable_sparsity": sparsity,
                             "flop_reduction": 1 / (1 - sparsity),
                             "n_active_params": 1})
    sweep = {"meta": {"seeds": [0, 1, 2, 3, 4]}, "runs": runs,
             "summary": summarise(runs, ["magnitude", "fisher"])}
    claim = report.claim_block(sweep)

    assert "At 95% sparsity" in claim, "headline should anchor on the resolved level"
    assert "at 90%" in claim, "the unresolved level must still be reported"
    assert "**not** resolved" in claim
    assert "not uniform" in claim
