"""Tests for the pruning machinery.

The properties that matter here are mostly *exactness* properties -- the budget
is hit on the nose, the mask really is applied, regrowth conserves the budget --
because every one of them, if violated, produces a Part 4 number that is wrong
in a direction that flatters the result.
"""

from __future__ import annotations

import numpy as np
import pytest

from engine import functional as F
from engine.tensor import Tensor
from nn.layers import MLP
from nn.optim import Adam
from prune.criteria import (
    FisherCriterion,
    MagnitudeCriterion,
    MovementCriterion,
    TaylorCriterion,
    build_criterion,
)
from prune.pruner import Pruner
from prune.schedule import CubicSchedule, LinearSchedule, OneShotSchedule, cosine_regrow_fraction


def _toy(seed=0, sizes=(8, 16, 4)):
    net = MLP(list(sizes), activation="relu", seed=seed, dtype=np.float64)
    opt = Adam(net.parameters(), lr=1e-3)
    return net, opt


def _train_steps(net, opt, pruner, n_steps, seed=0, x=None, y=None):
    rng = np.random.default_rng(seed)
    if x is None:
        x = rng.normal(size=(32, net.sizes[0]))
        y = rng.integers(0, net.sizes[-1], size=32)
    losses = []
    for step in range(n_steps):
        net.zero_grad()
        loss = F.softmax_cross_entropy(net(Tensor(x)), y)
        loss.backward()
        if pruner is not None:
            pruner.observe()
            pruner.maybe_prune(step)
        opt.step()
        losses.append(loss.item())
    return losses


# ---------------------------------------------------------------- schedules


def test_cubic_schedule_endpoints_and_monotonicity():
    s = CubicSchedule(final_sparsity=0.9, start_step=100, end_step=1100)
    assert s.sparsity_at(0) == 0.0
    assert s.sparsity_at(99) == 0.0
    assert s.sparsity_at(100) == pytest.approx(0.0)
    assert s.sparsity_at(1100) == pytest.approx(0.9)
    assert s.sparsity_at(5000) == pytest.approx(0.9)
    vals = [s.sparsity_at(t) for t in range(100, 1101, 10)]
    assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:])), "must be non-decreasing"


def test_cubic_front_loads_relative_to_linear():
    """The defining property: cubic removes more, earlier."""
    cub = CubicSchedule(final_sparsity=0.9, start_step=0, end_step=1000)
    lin = LinearSchedule(final_sparsity=0.9, start_step=0, end_step=1000)
    for t in (100, 250, 500, 750):
        assert cub.sparsity_at(t) > lin.sparsity_at(t)
    # Halfway through, cubic is already at 7/8 of the target.
    assert cub.sparsity_at(500) == pytest.approx(0.9 * (1 - 0.5 ** 3))


def test_oneshot_schedule_is_a_step_function():
    s = OneShotSchedule(final_sparsity=0.8, at_step=500)
    assert s.sparsity_at(499) == 0.0
    assert s.sparsity_at(500) == 0.8
    assert s.sparsity_at(900) == 0.8


def test_oneshot_prunes_exactly_once():
    """'One-shot' has to mean one event, or the ablation measures the wrong thing.

    `Pruner.is_prune_step` always fires on `end_step` so that a cadence which
    does not divide the ramp evenly still lands exactly on the budget.  When
    `OneShotSchedule.end_step` was `at_step + 1`, that rule made this schedule
    fire at both `at_step` and `at_step + 1`.
    """
    net, opt = _toy()
    pruner = Pruner(net, MagnitudeCriterion(), OneShotSchedule(0.9, at_step=20),
                    optimizer=opt, prune_every=100)
    assert [s for s in range(60) if pruner.is_prune_step(s)] == [20]

    _train_steps(net, opt, pruner, 60)
    assert len(pruner.events) == 1
    assert pruner.events[0].step == 20
    assert pruner.n_active == int(round(0.1 * pruner.n_total))


def test_cubic_schedule_prunes_on_its_final_step_exactly_once():
    """The counterpart: a gradual ramp must still fire on end_step, and once."""
    net, opt = _toy()
    sched = CubicSchedule(final_sparsity=0.9, start_step=10, end_step=90)
    pruner = Pruner(net, MagnitudeCriterion(), sched, optimizer=opt, prune_every=25)
    fired = [s for s in range(120) if pruner.is_prune_step(s)]
    assert fired == [10, 35, 60, 85, 90]
    assert len(fired) == len(set(fired)), "no step may fire twice"


def test_cosine_regrow_anneals_to_zero():
    assert cosine_regrow_fraction(0, 0, 100, 0.3) == pytest.approx(0.3)
    assert cosine_regrow_fraction(50, 0, 100, 0.3) == pytest.approx(0.15)
    assert cosine_regrow_fraction(100, 0, 100, 0.3) == 0.0
    assert cosine_regrow_fraction(150, 0, 100, 0.3) == 0.0


# ------------------------------------------------------------- hard budget


@pytest.mark.parametrize("target", [0.0, 0.5, 0.75, 0.9, 0.95, 0.99])
@pytest.mark.parametrize("scope", ["global", "layer"])
def test_budget_is_hit_exactly(target, scope):
    net, opt = _toy()
    pruner = Pruner(net, MagnitudeCriterion(), CubicSchedule(target, 0, 10),
                    optimizer=opt, scope=scope)
    pruner.prune_to(target, step=10)

    expected = int(round((1.0 - target) * pruner.n_total))
    if scope == "layer":
        expected = sum(
            int(np.clip(round((1.0 - target) * p.size), 1, p.size)) for p in pruner.params
        )
    assert pruner.n_active == expected
    assert pruner.sparsity == pytest.approx(1.0 - expected / pruner.n_total)


def test_schedule_reaches_the_target_by_the_final_event():
    net, opt = _toy()
    sched = CubicSchedule(final_sparsity=0.9, start_step=10, end_step=90)
    # prune_every deliberately does not divide the ramp length evenly.
    pruner = Pruner(net, MagnitudeCriterion(), sched, optimizer=opt, prune_every=7)
    _train_steps(net, opt, pruner, 120)

    # The budget is an integer count, so the achievable sparsity is quantised:
    # with 192 prunable weights the closest count to 10% is 19, i.e. 0.90104.
    # Asserting the *count* is the real property; asserting 0.9 exactly would be
    # asserting something arithmetically impossible.
    assert pruner.n_active == int(round(0.1 * pruner.n_total))
    assert pruner.sparsity == pytest.approx(0.9, abs=1.0 / pruner.n_total)
    assert pruner.events[-1].step == 90, "the ramp's final step must always prune"


def test_a_layer_is_never_emptied_completely():
    net, opt = _toy(sizes=(8, 16, 4))
    pruner = Pruner(net, MagnitudeCriterion(), CubicSchedule(0.999, 0, 1),
                    optimizer=opt, scope="layer")
    pruner.prune_to(0.999, step=1)
    for p in pruner.params:
        assert p.mask.sum() >= 1


# --------------------------------------------------------- masking is honest


def test_pruned_weights_are_exactly_zero_in_storage():
    net, opt = _toy()
    pruner = Pruner(net, MagnitudeCriterion(), CubicSchedule(0.8, 0, 1), optimizer=opt)
    _train_steps(net, opt, pruner, 5)
    pruner.prune_to(0.8, step=1)
    for p in pruner.params:
        dead = p.mask == 0
        assert np.array_equal(p.data[dead], np.zeros(int(dead.sum())))


def test_pruned_weights_stay_zero_for_the_rest_of_training():
    net, opt = _toy()
    sched = CubicSchedule(final_sparsity=0.8, start_step=0, end_step=20)
    pruner = Pruner(net, MagnitudeCriterion(), sched, optimizer=opt, prune_every=5)
    _train_steps(net, opt, pruner, 200)
    for p in pruner.params:
        dead = p.mask == 0
        assert dead.sum() > 0
        assert np.array_equal(p.data[dead], np.zeros(int(dead.sum())))


def test_sparse_model_output_is_unchanged_by_scribbling_on_dead_weights():
    """The end-to-end statement of 'genuinely removed from the forward pass'."""
    net, opt = _toy()
    sched = CubicSchedule(final_sparsity=0.9, start_step=0, end_step=20)
    pruner = Pruner(net, MagnitudeCriterion(), sched, optimizer=opt, prune_every=5)
    _train_steps(net, opt, pruner, 60)

    x = np.random.default_rng(1).normal(size=(7, 8))
    before = net.predict(x).copy()
    for p in pruner.params:
        p.data[p.mask == 0] = 1e3
    after = net.predict(x)
    assert np.array_equal(before, after)


# ------------------------------------------------------------------ regrowth


def test_regrowth_conserves_the_budget():
    net, opt = _toy()
    sched = CubicSchedule(final_sparsity=0.9, start_step=0, end_step=100)
    pruner = Pruner(net, FisherCriterion(), sched, optimizer=opt,
                    prune_every=10, regrow_fraction=0.3)
    _train_steps(net, opt, pruner, 150)

    for ev in pruner.events:
        expected = int(round((1.0 - ev.target_sparsity) * pruner.n_total))
        assert ev.n_active == expected, f"budget broken at step {ev.step}"


def test_regrowth_actually_revives_connections():
    net, opt = _toy(sizes=(16, 32, 4))
    sched = CubicSchedule(final_sparsity=0.8, start_step=0, end_step=200)
    pruner = Pruner(net, FisherCriterion(), sched, optimizer=opt,
                    prune_every=10, regrow_fraction=0.3)
    _train_steps(net, opt, pruner, 250)
    assert sum(ev.n_regrown_now for ev in pruner.events) > 0, "no connection ever came back"


def test_regrowth_is_off_when_fraction_is_zero():
    net, opt = _toy(sizes=(16, 32, 4))
    sched = CubicSchedule(final_sparsity=0.8, start_step=0, end_step=200)
    pruner = Pruner(net, FisherCriterion(), sched, optimizer=opt,
                    prune_every=10, regrow_fraction=0.0)
    _train_steps(net, opt, pruner, 250)
    assert sum(ev.n_regrown_now for ev in pruner.events) == 0


def test_revived_connection_starts_from_exactly_zero():
    net, opt = _toy(sizes=(16, 32, 4))
    sched = CubicSchedule(final_sparsity=0.8, start_step=0, end_step=400)
    pruner = Pruner(net, FisherCriterion(), sched, optimizer=opt,
                    prune_every=20, regrow_fraction=0.4)

    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(32, 16)), rng.integers(0, 4, size=32)
    revivals_seen = 0
    for step in range(200):
        net.zero_grad()
        F.softmax_cross_entropy(net(Tensor(x)), y).backward()
        pruner.observe()
        before = [p.mask.copy() for p in pruner.params]
        ev = pruner.maybe_prune(step)
        if ev is not None and ev.n_regrown_now:
            for p, old in zip(pruner.params, before):
                revived = (old == 0) & (p.mask == 1)
                if revived.any():
                    revivals_seen += int(revived.sum())
                    assert np.array_equal(
                        p.data[revived], np.zeros(int(revived.sum()))
                    ), "a revived connection resurrected its pre-pruning value"
        opt.step()
    assert revivals_seen > 0


def test_regrowth_leaves_optimizer_state_clean_for_revived_connections():
    net, opt = _toy(sizes=(16, 32, 4))
    sched = CubicSchedule(final_sparsity=0.8, start_step=0, end_step=400)
    pruner = Pruner(net, FisherCriterion(), sched, optimizer=opt,
                    prune_every=20, regrow_fraction=0.4)
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(32, 16)), rng.integers(0, 4, size=32)

    for step in range(100):
        net.zero_grad()
        F.softmax_cross_entropy(net(Tensor(x)), y).backward()
        pruner.observe()
        before = [p.mask.copy() for p in pruner.params]
        ev = pruner.maybe_prune(step)
        if ev is not None and ev.n_regrown_now:
            for p, old in zip(pruner.params, before):
                revived = (old == 0) & (p.mask == 1)
                if revived.any():
                    st = opt.state[id(p)]
                    assert np.array_equal(st["m"][revived], np.zeros(int(revived.sum())))
                    assert np.array_equal(st["v"][revived], np.zeros(int(revived.sum())))
                    assert np.array_equal(st["t"][revived], np.zeros(int(revived.sum()), dtype=np.int64))
        opt.step()


# ---------------------------------------------------------------- criteria


def test_magnitude_saliency_is_absolute_weight():
    net, _ = _toy()
    p = net.layers[0].weight
    assert np.array_equal(MagnitudeCriterion().saliency(p), np.abs(p.data))


def test_fisher_saliency_matches_its_definition():
    """(1/2) * E[g^2] * w^2, with the EMA bias-corrected."""
    net, opt = _toy()
    crit = FisherCriterion(beta=0.9)
    crit.reset(net.parameters())
    p = net.layers[0].weight
    p.ensure_mask()

    rng = np.random.default_rng(0)
    grads = []
    for _ in range(5):
        g = rng.normal(size=p.shape)
        grads.append(g)
        p.dense_grad = g
        crit.observe([p])

    ema = np.zeros_like(p.data)
    for g in grads:
        ema = 0.9 * ema + 0.1 * (g * g)
    ema /= 1.0 - 0.9 ** 5
    assert np.allclose(crit.saliency(p), 0.5 * ema * p.data ** 2)


def test_fisher_separates_weights_that_magnitude_cannot():
    """The point of the criterion, isolated.

    Two weights with identical magnitude but different curvature must be ranked
    differently by Fisher, and identically by magnitude.
    """
    from nn.module import Parameter

    p = Parameter(np.array([[1.0, 1.0]]), prunable=True)
    p.ensure_mask()
    crit = FisherCriterion(beta=0.5)
    crit.reset([p])
    for _ in range(10):
        # Left weight sits in a flat direction, right one in a sharp direction.
        p.dense_grad = np.array([[0.01, 1.0]])
        crit.observe([p])

    mag = MagnitudeCriterion().saliency(p)
    fis = crit.saliency(p)
    assert mag[0, 0] == mag[0, 1], "magnitude cannot tell these apart"
    assert fis[0, 1] > 100 * fis[0, 0], "Fisher must prefer the high-curvature weight"


def test_movement_prefers_weights_growing_away_from_zero():
    from nn.module import Parameter

    p = Parameter(np.array([[0.5, 0.5]]), prunable=True)
    p.ensure_mask()
    crit = MovementCriterion()
    crit.reset([p])
    for _ in range(10):
        # Negative grad on a positive weight -> gradient descent grows it.
        # Positive grad on a positive weight -> descent shrinks it toward zero.
        p.dense_grad = np.array([[-1.0, 1.0]])
        crit.observe([p])
    s = crit.saliency(p)
    assert s[0, 0] > s[0, 1]


def test_gradient_criteria_score_dead_connections_via_dense_grad():
    """A dead connection must still be scorable, or it can never come back."""
    net, opt = _toy()
    layer = net.layers[0]
    mask = np.ones(layer.weight.shape)
    mask[0, 0] = 0.0
    layer.weight.set_mask(mask)
    layer.weight.data[0, 0] = 0.0

    crit = FisherCriterion()
    crit.reset(net.parameters())
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(16, 8)), rng.integers(0, 4, size=16)
    for _ in range(5):
        net.zero_grad()
        F.softmax_cross_entropy(net(Tensor(x)), y).backward()
        crit.observe(net.parameters())

    # The dead connection has a real Fisher estimate (from dense_grad) even
    # though its *stored* gradient is exactly zero.
    assert crit.fisher_diag(layer.weight)[0, 0] > 0.0
    assert layer.weight.grad[0, 0] == 0.0
    # Its saliency is 0 only because w == 0, which is the correct statement:
    # removing an already-removed connection costs nothing.
    assert crit.saliency(layer.weight)[0, 0] == 0.0


@pytest.mark.parametrize("name", ["magnitude", "taylor", "fisher", "movement"])
def test_every_criterion_can_drive_a_full_run(name):
    net, opt = _toy(sizes=(16, 24, 4))
    sched = CubicSchedule(final_sparsity=0.9, start_step=10, end_step=110)
    pruner = Pruner(net, build_criterion(name), sched, optimizer=opt, prune_every=10)
    losses = _train_steps(net, opt, pruner, 200)
    assert np.all(np.isfinite(losses))
    assert pruner.sparsity == pytest.approx(0.9, abs=0.02)


def test_saliency_is_non_negative_for_every_criterion():
    net, opt = _toy()
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(16, 8)), rng.integers(0, 4, size=16)
    for cls in (MagnitudeCriterion, TaylorCriterion, FisherCriterion, MovementCriterion):
        crit = cls()
        crit.reset(net.parameters())
        for _ in range(5):
            net.zero_grad()
            F.softmax_cross_entropy(net(Tensor(x)), y).backward()
            crit.observe(net.parameters())
        for p in net.parameters():
            assert np.all(crit.saliency(p) >= 0.0), f"{cls.__name__} produced a negative score"


def test_auto_scope_keeps_magnitude_per_layer_and_fisher_global():
    net, opt = _toy()
    sched = CubicSchedule(0.9, 0, 10)
    assert Pruner(net, MagnitudeCriterion(), sched, optimizer=opt).scope == "layer"
    assert Pruner(net, FisherCriterion(), sched, optimizer=opt).scope == "global"


def test_training_still_converges_under_a_full_pruning_run():
    """Sanity: a learnable problem is still learned while being pruned to 90%."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(512, 16))
    w_true = rng.normal(size=(16, 4))
    y = np.argmax(x @ w_true, axis=1)

    net = MLP([16, 64, 4], activation="relu", seed=0, dtype=np.float64)
    opt = Adam(net.parameters(), lr=5e-3)
    sched = CubicSchedule(final_sparsity=0.9, start_step=100, end_step=600)
    pruner = Pruner(net, FisherCriterion(), sched, optimizer=opt,
                    prune_every=25, regrow_fraction=0.2)

    losses = _train_steps(net, opt, pruner, 900, x=x, y=y)
    acc = float(np.mean(np.argmax(net.predict(x), axis=1) == y))
    assert np.all(np.isfinite(losses))
    assert pruner.sparsity == pytest.approx(0.9, abs=1e-9)
    assert acc > 0.8, f"pruned model failed to learn a separable problem (acc={acc:.3f})"
