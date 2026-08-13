"""Training-loop and statistics tests.

These run on the tiny spirals dataset so the suite stays fast and needs no
network access; the Fashion-MNIST numbers are produced by the scripts in
`train/`, not by pytest.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from data.datasets import Batcher, load_spirals
from train.loop import TrainConfig, cosine_lr, evaluate, run
from train.sweep import _betainc, _t_ppf_975, _t_sf, mean_std, paired_test


@pytest.fixture(scope="module")
def spirals():
    return load_spirals(n_per_class=400, seed=0)


def _cfg(**kw):
    # Two hidden layers, not one: the 3-pi spirals are not linearly separable
    # after a single hidden layer and a (32,) net sits at chance (0.39 for three
    # classes) no matter how long it trains.  A test that cannot pass for
    # reasons of capacity tests nothing.
    base = dict(hidden=(64, 64), epochs=25, batch_size=64, lr=1.5e-2,
                verbose=False, eval_every_epoch=False, sparse_check_rows=200)
    base.update(kw)
    return TrainConfig(**base)


# ------------------------------------------------------------------ batching


def test_batcher_covers_every_row_exactly_once():
    x, y = np.arange(103).reshape(-1, 1), np.arange(103)
    b = Batcher(x, y, batch_size=10, seed=0)
    seen = np.concatenate([yb for _, yb in b.epoch(0)])
    assert sorted(seen) == list(range(103))


def test_batcher_is_deterministic_given_seed_and_epoch():
    x, y = np.arange(50).reshape(-1, 1), np.arange(50)
    a = [yb.copy() for _, yb in Batcher(x, y, 8, seed=3).epoch(2)]
    b = [yb.copy() for _, yb in Batcher(x, y, 8, seed=3).epoch(2)]
    assert all(np.array_equal(p, q) for p, q in zip(a, b))


def test_batcher_reshuffles_between_epochs():
    x, y = np.arange(50).reshape(-1, 1), np.arange(50)
    b = Batcher(x, y, 8, seed=3)
    assert not np.array_equal(
        np.concatenate([yb for _, yb in b.epoch(0)]),
        np.concatenate([yb for _, yb in b.epoch(1)]),
    )


def test_batcher_drop_last():
    x, y = np.arange(25).reshape(-1, 1), np.arange(25)
    assert len(Batcher(x, y, 10, drop_last=True)) == 2
    assert len(Batcher(x, y, 10, drop_last=False)) == 3


# ------------------------------------------------------------------- lr sched


def test_cosine_lr_warms_up_then_decays():
    lrs = [cosine_lr(t, 1000, 1e-3, warmup=100) for t in range(1000)]
    assert lrs[0] < lrs[50] < lrs[99]                 # warm-up rises
    assert lrs[99] == pytest.approx(1e-3)             # peaks at base lr
    tail = lrs[100:]
    assert all(b <= a + 1e-15 for a, b in zip(tail, tail[1:]))   # then decays
    assert lrs[-1] < 1e-4
    assert all(v > 0 for v in lrs)                    # never exactly zero


# ---------------------------------------------------------------- dense train


def test_dense_training_learns_and_stays_finite(spirals):
    result = run(_cfg(), spirals)
    hist = result.history
    assert np.all(np.isfinite([h["train_loss"] for h in hist]))
    assert hist[-1]["train_loss"] < hist[0]["train_loss"]
    assert result.final["test_acc"] > 0.90
    assert result.final["overall_sparsity"] == 0.0


def test_training_is_reproducible_given_a_seed(spirals):
    a = run(_cfg(seed=7), spirals).final
    b = run(_cfg(seed=7), spirals).final
    assert a["test_acc"] == b["test_acc"]
    assert a["test_loss"] == pytest.approx(b["test_loss"], rel=0, abs=0)


def test_different_seeds_give_different_models(spirals):
    a = run(_cfg(seed=1), spirals).final
    b = run(_cfg(seed=2), spirals).final
    assert a["test_loss"] != b["test_loss"]


@pytest.mark.parametrize("activation", ["relu", "tanh", "gelu"])
def test_training_is_stable_for_each_activation(spirals, activation):
    # 50 epochs, not 25: tanh saturates and converges more slowly than the
    # rectifiers on this task (0.62 at 25 epochs, 0.98 at 50).  That is a
    # property of the activation, not instability, so the test gives it the
    # steps it needs rather than lowering the accuracy bar to hide it.
    # `sigmoid` is deliberately absent: it plateaus near 0.47 here even at 50
    # epochs, which is a real limitation of a non-zero-centred saturating unit
    # on this task and not something a test should paper over.
    result = run(_cfg(activation=activation, epochs=50), spirals)
    assert np.all(np.isfinite([h["train_loss"] for h in result.history]))
    assert result.final["test_acc"] > 0.90


def test_sgd_also_trains(spirals):
    # SGD needs roughly 10x Adam's learning rate here.  Adam divides by
    # sqrt(v), so its effective per-parameter step is ~lr regardless of gradient
    # scale; raw SGD's step is lr * |g|, and |g| is well below 1 on this
    # problem.  Comparing the two at the same lr would be comparing different
    # step sizes, not different optimizers.
    result = run(_cfg(optimizer="sgd", lr=1e-1, epochs=50), spirals)
    assert np.all(np.isfinite([h["train_loss"] for h in result.history]))
    assert result.final["test_acc"] > 0.90


# --------------------------------------------------------------- sparse train


def test_pruning_run_hits_the_budget_and_still_learns(spirals):
    result = run(_cfg(epochs=30, criterion="fisher", target_sparsity=0.9,
                      regrow_fraction=0.2), spirals)
    f = result.final
    assert f["prunable_sparsity"] == pytest.approx(0.9, abs=0.02)
    assert f["test_acc"] > 0.80
    assert f["n_active_params"] < f["n_params"]
    assert len(result.prune_events) > 1, "a cubic schedule should prune repeatedly"


def test_sparse_and_dense_paths_agree_after_a_pruning_run(spirals):
    """If these disagree, the accuracy and the FLOP count describe different models."""
    result = run(_cfg(criterion="fisher", target_sparsity=0.9), spirals)
    assert result.final["sparse_vs_dense_pred_agreement"] == 1.0
    assert result.final["sparse_vs_dense_max_logit_diff"] < 1e-3


def test_flop_reduction_tracks_the_achieved_sparsity(spirals):
    result = run(_cfg(criterion="fisher", target_sparsity=0.9), spirals)
    f = result.final
    # ~10x fewer weight FLOPs at 90% sparsity; bias adds keep it just under.
    assert 5.0 < f["flop_reduction"] < 11.0
    assert f["nnz_weights"] <= f["n_active_params"]


def test_zero_target_sparsity_runs_the_dense_path(spirals):
    result = run(_cfg(criterion="fisher", target_sparsity=0.0), spirals)
    assert result.prune_events == []
    assert result.final["prunable_sparsity"] == 0.0


def test_evaluate_matches_a_hand_computed_cross_entropy(spirals):
    from nn.layers import MLP

    model = MLP([spirals.n_features, 8, spirals.n_classes], seed=0)
    x, y = spirals.x_val[:64], spirals.y_val[:64]
    loss, acc = evaluate(model, x, y)

    logits = model.predict(x)
    z = logits - logits.max(axis=1, keepdims=True)
    want = float(np.mean(np.log(np.exp(z).sum(1)) - z[np.arange(len(y)), y]))
    assert loss == pytest.approx(want, rel=1e-6)
    assert acc == pytest.approx(np.mean(np.argmax(logits, 1) == y))


# --------------------------------------------------------------- statistics


def test_mean_std_uses_the_sample_standard_deviation():
    s = mean_std([1.0, 2.0, 3.0, 4.0])
    assert s["mean"] == 2.5
    assert s["std"] == pytest.approx(np.std([1, 2, 3, 4], ddof=1))
    assert s["sem"] == pytest.approx(s["std"] / 2.0)
    assert s["n"] == 4


@pytest.mark.parametrize("df,want", [(1, 12.7062), (2, 4.3027), (3, 3.1824),
                                     (4, 2.7764), (9, 2.2622), (30, 2.0423)])
def test_t_critical_values_match_published_tables(df, want):
    assert _t_ppf_975(df) == pytest.approx(want, abs=5e-4)


def test_t_survival_function_endpoints():
    assert _t_sf(0.0, 5) == pytest.approx(0.5, abs=1e-12)
    assert _t_sf(2.776, 4) == pytest.approx(0.025, abs=1e-4)
    assert _t_sf(60.0, 3) < 1e-4


def test_betainc_matches_known_values():
    # I_x(1,1) == x, and I_{0.5}(a,a) == 0.5 by symmetry.
    for x in (0.1, 0.5, 0.9):
        assert _betainc(1.0, 1.0, x) == pytest.approx(x, rel=1e-9)
    for a in (0.5, 1.0, 3.0, 7.5):
        assert _betainc(a, a, 0.5) == pytest.approx(0.5, rel=1e-9)
    assert _betainc(2.0, 3.0, 0.0) == 0.0
    assert _betainc(2.0, 3.0, 1.0) == 1.0


def test_paired_test_matches_a_hand_computation():
    a = [0.90, 0.91, 0.89, 0.92, 0.90]
    b = [0.88, 0.89, 0.88, 0.90, 0.87]
    r = paired_test(a, b)
    d = np.array(a) - np.array(b)
    assert r["mean_diff"] == pytest.approx(d.mean())
    assert r["std_diff"] == pytest.approx(d.std(ddof=1))
    assert r["t_stat"] == pytest.approx(d.mean() / (d.std(ddof=1) / math.sqrt(5)))
    assert r["n_positive"] == 5 and r["all_same_sign"]
    # Exact two-sided sign test with 5/5 successes: 2 * (1/2)^5 = 0.0625.
    assert r["sign_test_p"] == pytest.approx(0.0625)
    assert r["ci95_low"] > 0, "a CI excluding zero should say so"


def test_paired_test_reports_no_effect_when_there_is_none():
    a = [0.90, 0.88, 0.91, 0.89, 0.90]
    r = paired_test(a, a[::-1])
    assert r["p_value_two_sided"] > 0.3
    assert not r["all_same_sign"]


def test_pairing_is_what_makes_the_comparison_sensitive():
    """A demonstration of why the sweep pairs on seed.

    Both groups share a large seed-to-seed offset and differ by a small, fully
    consistent amount.  Unpaired, the offset swamps the effect; paired, the
    offset cancels exactly.
    """
    seed_effect = np.array([0.0, 0.05, -0.04, 0.03, -0.02])
    effect = np.array([0.010, 0.011, 0.009, 0.012, 0.010])   # small, consistent
    a = 0.85 + seed_effect + effect
    b = 0.85 + seed_effect
    paired = paired_test(a, b)
    assert paired["p_value_two_sided"] < 1e-3

    # Unpaired two-sample t on the same numbers, for contrast.
    sp = math.sqrt((a.std(ddof=1) ** 2 + b.std(ddof=1) ** 2) / 2)
    t_unpaired = (a.mean() - b.mean()) / (sp * math.sqrt(2 / 5))
    assert abs(t_unpaired) < 1.0, "unpaired should be unable to see this effect"
