"""The Part 1 correctness requirement: autodiff + optimizer under a live mask.

The claim being tested is narrow and specific:

  A. A masked weight contributes **exactly zero** to the forward pass, and the
     forward pass does not depend on the value stored behind the mask.
  B. ``param.grad`` for a masked entry is **exactly zero**, and that is not a
     convention -- it is the true derivative, which finite differences confirm.
  C. ``param.dense_grad`` for a masked entry is the **counterfactual** gradient
     (what the connection would have received if alive).  It is generally
     non-zero, and it is what regrowth is allowed to look at.
  D. Zero gradient is *not sufficient* to freeze a weight under Adam or under
     SGD-with-momentum.  The optimizer must mask the update too.  This file
     measures the drift of the naive version rather than asserting it away.
  E. A revived connection behaves like a freshly initialised one: no stale
     moments, no stale step count, starts from exactly zero.
"""

from __future__ import annotations

import numpy as np
import pytest

from engine import functional as F
from engine.gradcheck import check_grad
from engine.tensor import Tensor
from nn.layers import Linear, MLP
from nn.module import Parameter
from nn.optim import SGD, Adam

RNG = np.random.default_rng(7)


def _masked_layer(in_f=6, out_f=4, keep_frac=0.5, seed=0):
    """A Linear whose weight is float64 (for gradcheck) with a random mask."""
    rng = np.random.default_rng(seed)
    layer = Linear(in_f, out_f, activation="identity", rng=rng, dtype=np.float64)
    mask = (rng.random((in_f, out_f)) < keep_frac).astype(np.float64)
    # Guarantee both populations are non-empty so the test is meaningful.
    mask[0, 0] = 0.0
    mask[-1, -1] = 1.0
    layer.weight.set_mask(mask)
    return layer, mask


# ------------------------------------------------------- A. forward is honest


def test_masked_weight_contributes_exactly_zero_to_forward():
    layer, mask = _masked_layer()
    x = Tensor(RNG.normal(size=(5, 6)))

    out_before = layer(x).data.copy()

    # Scribble arbitrary large values behind the mask.  If any of them leaks
    # into the forward pass, the output moves.
    layer.weight.data[mask == 0] = 1e6
    out_after = layer(x).data

    assert np.array_equal(out_before, out_after), "a masked weight reached the output"


def test_masked_forward_equals_explicitly_deleted_weights():
    """`apply_mask` must agree bit-for-bit with actually deleting the entries."""
    layer, mask = _masked_layer()
    x = np.asarray(RNG.normal(size=(5, 6)))

    masked = layer(Tensor(x)).data

    deleted = Linear(6, 4, activation="identity", dtype=np.float64)
    deleted.weight.data = layer.weight.data * mask   # zeros baked in, no mask
    deleted.bias.data = layer.bias.data
    reference = deleted(Tensor(x)).data

    assert np.array_equal(masked, reference)


# ------------------------------------------- B. the stored gradient is a zero


def test_masked_entries_receive_exactly_zero_gradient():
    layer, mask = _masked_layer()
    x = Tensor(RNG.normal(size=(5, 6)))
    labels = RNG.integers(0, 4, size=5)

    F.softmax_cross_entropy(layer(x), labels).backward()

    dead = mask == 0
    assert np.array_equal(layer.weight.grad[dead], np.zeros(int(dead.sum())))
    # ...and the live half is not accidentally zeroed too.
    assert np.any(layer.weight.grad[~dead] != 0.0)


def test_masked_gradient_survives_finite_differences():
    """The zero is the *true* derivative, not a convention we imposed.

    Perturbing a masked weight cannot change the loss, so the numerical
    gradient there is genuinely 0 -- and `check_grad` compares every entry,
    masked and live alike.
    """
    layer, _ = _masked_layer(seed=3)
    x = Tensor(RNG.normal(size=(5, 6)))
    labels = RNG.integers(0, 4, size=5)

    check_grad(
        lambda: F.softmax_cross_entropy(layer(x), labels),
        [layer.weight, layer.bias],
        names=["W", "b"],
    )


def test_gradcheck_through_a_masked_two_layer_net():
    """End-to-end: masks on every layer, through ReLU, through the fused loss."""
    rng = np.random.default_rng(11)
    net = MLP([5, 7, 4], activation="relu", seed=2, dtype=np.float64)
    for layer in net.layers:
        m = (rng.random(layer.weight.shape) < 0.6).astype(np.float64)
        m.flat[0] = 0.0
        layer.weight.set_mask(m)

    x = Tensor(rng.normal(size=(8, 5)))
    labels = rng.integers(0, 4, size=8)
    params = net.parameters()
    check_grad(
        lambda: F.softmax_cross_entropy(net(x), labels),
        params,
        names=[n for n, _ in net.named_parameters()],
    )


# ------------------------------------------ C. the counterfactual is retained


def test_dense_grad_is_the_counterfactual_gradient():
    """`dense_grad` must equal the gradient the same weights get with no mask.

    This is the quantity a regrowth rule needs: "how much would the loss have
    moved if this dead connection were alive?"  It is defined for masked entries
    precisely because it is a derivative w.r.t. the *effective* weight, and the
    effective weight of a dead connection is a perfectly good variable that
    simply happens to be pinned at 0.
    """
    layer, mask = _masked_layer(seed=5)
    x = Tensor(RNG.normal(size=(5, 6)))
    labels = RNG.integers(0, 4, size=5)
    F.softmax_cross_entropy(layer(x), labels).backward()

    # Reference: same *effective* weights, no mask at all -> plain grad.
    ref = Linear(6, 4, activation="identity", dtype=np.float64)
    ref.weight.data = layer.weight.data * mask
    ref.bias.data = layer.bias.data.copy()
    F.softmax_cross_entropy(ref(x), labels).backward()

    assert np.allclose(layer.weight.dense_grad, ref.weight.grad, rtol=0, atol=1e-15)
    # And the two differ exactly on the dead set -- otherwise this test is vacuous.
    dead = mask == 0
    assert np.any(np.abs(layer.weight.dense_grad[dead]) > 1e-9)
    assert np.array_equal(layer.weight.grad[dead], np.zeros(int(dead.sum())))
    # On the live set the two notions coincide.
    assert np.allclose(layer.weight.grad[~dead], layer.weight.dense_grad[~dead])


def test_zero_grad_clears_both_gradients():
    layer, _ = _masked_layer()
    x = Tensor(RNG.normal(size=(5, 6)))
    F.softmax_cross_entropy(layer(x), RNG.integers(0, 4, size=5)).backward()
    assert layer.weight.grad is not None and layer.weight.dense_grad is not None
    layer.zero_grad()
    assert layer.weight.grad is None and layer.weight.dense_grad is None


# ------------------------------- D. zero gradient does NOT freeze the weight


def _drive_optimizer(
    opt_cls, mask_aware: bool, warmup: int = 100, after: int = 300, **kw
) -> np.ndarray:
    """Train a weight while alive, prune it, then keep training.

    The warm-up phase is the whole point.  A connection that is pruned has, by
    construction, just spent the run accumulating optimizer state; the bug only
    exists because that state outlives the connection.  Pruning an entry that
    never had momentum would test nothing.

    Returns the pruned entry's value at every post-pruning step.
    """
    p = Parameter(np.full((2, 2), 0.5), prunable=True)
    p.set_mask(np.ones((2, 2)))
    opt = opt_cls([p], mask_aware=mask_aware, **kw)

    rng = np.random.default_rng(0)
    for _ in range(warmup):
        p.zero_grad()
        # Biased, noisy gradient: a consistent descent direction, as a real
        # connection would see before it is judged unimportant.
        p.grad = rng.normal(1.0, 0.3, size=(2, 2))
        opt.step()

    # Prune entry (0, 0).  `sync_masks` is what a mask-aware optimizer does here;
    # for the naive one it is a documented no-op.
    p.set_mask(np.array([[0.0, 1.0], [1.0, 1.0]]))
    opt.sync_masks()
    start = p.data[0, 0]

    history = []
    for _ in range(after):
        p.zero_grad()
        # This is exactly what `apply_mask` hands the optimizer: zero on the
        # dead entry, live gradients elsewhere.
        p.grad = rng.normal(1.0, 0.3, size=(2, 2)) * p.mask
        opt.step()
        history.append(p.data[0, 0])
    return np.asarray(history), start


def test_naive_adam_lets_a_pruned_weight_drift():
    """Quantify the bug this repository is guarding against.

    With g == 0 forever, Adam's moments decay as m ~ b1^k and v ~ b2^k, so the
    update m/sqrt(v) ~ (0.9/sqrt(0.999))^k = 0.9005^k dies only at the *ratio's*
    rate.  Summing the geometric series, the weight travels a further
    ~10 * lr * m0/sqrt(v0) after it was supposedly removed.
    """
    hist, start = _drive_optimizer(Adam, mask_aware=False, lr=1e-2)
    drift = abs(hist[-1] - start)
    assert drift > 1e-2, (
        f"expected the naive optimizer to visibly move a pruned weight, saw "
        f"{drift:.2e}; if this fails the demonstration is no longer demonstrating "
        f"anything"
    )
    # It also takes hundreds of steps to settle -- it is not a one-step blip.
    assert abs(hist[50] - hist[-1]) > 1e-4


def test_mask_aware_adam_pins_a_pruned_weight_at_exactly_zero():
    hist, start = _drive_optimizer(Adam, mask_aware=True, lr=1e-2)
    assert start == 0.0
    assert np.array_equal(hist, np.zeros_like(hist))


def test_naive_sgd_momentum_lets_a_pruned_weight_drift():
    hist, start = _drive_optimizer(SGD, mask_aware=False, lr=1e-2, momentum=0.9)
    assert abs(hist[-1] - start) > 1e-2


def test_mask_aware_sgd_pins_a_pruned_weight_at_exactly_zero():
    hist, start = _drive_optimizer(SGD, mask_aware=True, lr=1e-2, momentum=0.9)
    assert start == 0.0
    assert np.array_equal(hist, np.zeros_like(hist))


@pytest.mark.parametrize("opt_cls,kw", [(Adam, {}), (SGD, {"momentum": 0.9})])
def test_weight_decay_does_not_resurrect_a_masked_weight(opt_cls, kw):
    """Weight decay is a second, easily-missed path that touches every entry."""
    p = Parameter(np.full((2, 2), 0.5), prunable=True)
    p.set_mask(np.array([[0.0, 1.0], [1.0, 1.0]]))
    opt = opt_cls([p], lr=1e-2, weight_decay=0.1, **kw)
    opt.sync_masks()
    for _ in range(50):
        p.zero_grad()
        p.grad = np.ones((2, 2)) * p.mask
        opt.step()
    assert p.data[0, 0] == 0.0


def test_live_weights_still_train_normally_under_a_mask():
    """The freeze must not be so aggressive that it also freezes live weights."""
    p = Parameter(np.full((2, 2), 0.5), prunable=True)
    p.set_mask(np.array([[0.0, 1.0], [1.0, 1.0]]))
    opt = Adam([p], lr=1e-2)
    for _ in range(20):
        p.zero_grad()
        p.grad = np.ones((2, 2)) * p.mask   # positive gradient -> weights descend
        opt.step()
    assert p.data[0, 0] == 0.0
    assert np.all(p.data[p.mask == 1] < 0.4)


# ------------------------------------------------ E. revival is a clean slate


def test_revived_connection_has_no_stale_optimizer_state():
    p = Parameter(np.full((2, 2), 0.5), prunable=True)
    p.set_mask(np.array([[1.0, 1.0], [1.0, 1.0]]))
    opt = Adam([p], lr=1e-2)

    # Phase 1: alive, with a strongly biased gradient -> big positive momentum.
    for _ in range(100):
        p.zero_grad()
        p.grad = np.full((2, 2), 1.0)
        opt.step()
    st = opt.state[id(p)]
    # m fills at rate (1-0.9^t) -> ~1.0 after 100 steps; v at (1-0.999^t) -> ~0.095.
    # Both are substantial; v is far from converged, which is precisely why the
    # m/sqrt(v) ratio misbehaves when the gradient is switched off.
    assert st["m"][0, 0] > 0.9 and st["v"][0, 0] > 0.05
    assert st["t"][0, 0] == 100

    # Phase 2: prune it.
    p.set_mask(np.array([[0.0, 1.0], [1.0, 1.0]]))
    opt.sync_masks()
    assert st["m"][0, 0] == 0.0 and st["v"][0, 0] == 0.0 and st["t"][0, 0] == 0
    assert p.data[0, 0] == 0.0

    # Phase 3: revive it.  It must start from zero with clean state, so its
    # first step is driven purely by the new gradient.
    p.set_mask(np.ones((2, 2)))
    p.zero_grad()
    p.grad = np.full((2, 2), -1.0)          # now push the other way
    opt.step()
    # A fresh Adam parameter with constant gradient g moves by exactly -lr*sign(g)
    # (bias correction cancels m and v on the first step).  Stale momentum from
    # phase 1 would have pushed it the *other* way instead.
    assert p.data[0, 0] == pytest.approx(1e-2, rel=1e-6)


def test_revived_connection_gets_a_full_size_first_step():
    """Per-element bias correction, not global `t`.

    With a single global step counter, a revived connection's first update is
    (1-b1)/sqrt(1-b2) ~ 0.0032/0.0316 ~ 1/10 of lr... and with the bias
    correction evaluated at large t it is worse still.  A per-element counter
    restores the fresh-parameter behaviour of a full lr-sized first step.
    """
    p_fresh = Parameter(np.zeros((1, 1)), prunable=True)
    opt_fresh = Adam([p_fresh], lr=1e-2)
    p_fresh.grad = np.array([[1.0]])
    opt_fresh.step()
    fresh_step = abs(p_fresh.data[0, 0])

    p = Parameter(np.zeros((1, 1)), prunable=True)
    p.set_mask(np.ones((1, 1)))
    opt = Adam([p], lr=1e-2)
    for _ in range(500):                     # age the global counter
        p.zero_grad()
        p.grad = np.array([[0.7]])
        opt.step()
    p.set_mask(np.zeros((1, 1)))             # prune
    opt.sync_masks()
    p.set_mask(np.ones((1, 1)))              # revive
    p.zero_grad()
    p.grad = np.array([[1.0]])
    before = p.data[0, 0]
    opt.step()
    revived_step = abs(p.data[0, 0] - before)

    assert revived_step == pytest.approx(fresh_step, rel=1e-9)
    assert revived_step == pytest.approx(1e-2, rel=1e-6)


def test_revived_connection_restarts_from_zero_not_its_old_value():
    p = Parameter(np.full((1, 1), 3.0), prunable=True)
    p.set_mask(np.ones((1, 1)))
    opt = Adam([p], lr=1e-3)
    p.set_mask(np.zeros((1, 1)))
    opt.sync_masks()
    assert p.data[0, 0] == 0.0
    p.set_mask(np.ones((1, 1)))
    assert p.data[0, 0] == 0.0, "revival must not resurrect the pre-pruning value"


def test_training_stays_finite_and_improves_across_a_mask_change():
    """Integration check: prune mid-training, keep going, nothing corrupts."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(256, 12)).astype(np.float64)
    w_true = rng.normal(size=(12, 3))
    y = np.argmax(x @ w_true, axis=1)

    net = MLP([12, 24, 3], activation="relu", seed=1, dtype=np.float64)
    opt = Adam(net.parameters(), lr=5e-3)
    for p in net.parameters():
        if p.prunable:
            p.ensure_mask()

    losses = []
    for step in range(400):
        net.zero_grad()
        loss = F.softmax_cross_entropy(net(Tensor(x)), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step == 200:
            # Prune the 50% smallest-magnitude weights of every prunable tensor.
            for _, p in net.prunable_parameters():
                thresh = np.median(np.abs(p.data))
                p.set_mask((np.abs(p.data) > thresh).astype(p.dtype))
            opt.sync_masks()

    assert np.all(np.isfinite(losses))
    assert losses[-1] < losses[0]
    # The masked entries are still exactly zero at the end of training.
    for _, p in net.prunable_parameters():
        assert np.array_equal(p.data[p.mask == 0], np.zeros(int((p.mask == 0).sum())))
