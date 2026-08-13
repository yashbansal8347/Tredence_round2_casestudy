"""Finite-difference gradient checks for every differentiable op in the engine.

Each test builds a *scalar* function of one or more parameter tensors, backprops
through it, and compares against central differences.  All tensors are float64
here so the 1e-6 relative tolerance is testing the engine, not float error.

A note on the inputs: activations with kinks (ReLU) or saturating tails
(sigmoid/tanh) are fed inputs that are deliberately kept away from the pathology
— see `test_relu` for why that is a statement about finite differences, not a
weakness in the gradient.
"""

from __future__ import annotations

import numpy as np
import pytest

from engine import functional as F
from engine.gradcheck import check_grad
from engine.tensor import Tensor

RNG = np.random.default_rng(1234)


def _p(*shape, scale: float = 1.0) -> Tensor:
    return Tensor(RNG.normal(0, scale, size=shape), requires_grad=True)


# ------------------------------------------------------------ element-wise


def test_add():
    a, b = _p(4, 3), _p(4, 3)
    check_grad(lambda: (a + b).sum(), [a, b], names=["a", "b"])


def test_sub():
    a, b = _p(4, 3), _p(4, 3)
    check_grad(lambda: (a - b).sum(), [a, b], names=["a", "b"])


def test_mul():
    a, b = _p(4, 3), _p(4, 3)
    # Weight by a fixed matrix so the scalar reduction is not symmetric.
    w = Tensor(RNG.normal(size=(4, 3)))
    check_grad(lambda: ((a * b) * w).sum(), [a, b], names=["a", "b"])


def test_div():
    a = _p(4, 3)
    # Keep the denominator away from zero: 1/x^2 in the adjoint is genuinely
    # ill-conditioned near 0, which would be a property of the function, not a bug.
    b = Tensor(RNG.uniform(1.0, 2.0, size=(4, 3)), requires_grad=True)
    check_grad(lambda: (a / b).sum(), [a, b], names=["a", "b"])


def test_neg_and_pow():
    a = Tensor(RNG.uniform(0.5, 2.0, size=(3, 4)), requires_grad=True)
    check_grad(lambda: ((-a) ** 3).sum(), [a], names=["a"])


def test_exp_log():
    a = Tensor(RNG.uniform(0.5, 2.0, size=(3, 4)), requires_grad=True)
    check_grad(lambda: (a.log() * a.exp()).sum(), [a], names=["a"])


def test_scalar_rhs_ops():
    a = _p(3, 3)
    check_grad(lambda: ((a * 2.0 + 1.0 - 0.5) / 3.0).sum(), [a], names=["a"])


def test_reflected_ops():
    a = Tensor(RNG.uniform(1.0, 2.0, size=(3, 3)), requires_grad=True)
    check_grad(lambda: (2.0 - a + 3.0 * a + 6.0 / a).sum(), [a], names=["a"])


# ------------------------------------------------------------------ matmul


def test_matmul():
    a, b = _p(5, 4), _p(4, 3)
    w = Tensor(RNG.normal(size=(5, 3)))
    check_grad(lambda: ((a @ b) * w).sum(), [a, b], names=["a", "b"])


def test_matmul_batched():
    a, b = _p(2, 5, 4), _p(2, 4, 3)
    w = Tensor(RNG.normal(size=(2, 5, 3)))
    check_grad(lambda: ((a @ b) * w).sum(), [a, b], names=["a", "b"])


def test_matmul_broadcasts_a_shared_operand():
    """(B, N, K) @ (K, M): the 2-D operand's gradient must sum over the batch.

    This is the matmul equivalent of the `(N, D) + (D,)` broadcasting case --
    the adjoint for `b` arrives with a leading batch axis that `b` does not
    have, and it has to be summed away rather than reshaped.
    """
    a, b = _p(2, 5, 4), _p(4, 3)
    w = Tensor(RNG.normal(size=(2, 5, 3)))
    check_grad(lambda: ((a @ b) * w).sum(), [a, b], names=["a", "b"])


def test_matmul_rejects_1d():
    a = _p(4)
    b = _p(4)
    with pytest.raises(ValueError):
        _ = a @ b


# -------------------------------------------------------------- reductions


@pytest.mark.parametrize("axis", [None, 0, 1])
@pytest.mark.parametrize("keepdims", [False, True])
def test_sum(axis, keepdims):
    a = _p(4, 3)
    w = Tensor(RNG.normal(size=(4, 3)))
    check_grad(lambda: (a * w).sum(axis=axis, keepdims=keepdims).sum(), [a], names=["a"])


@pytest.mark.parametrize("axis", [None, 0, 1])
@pytest.mark.parametrize("keepdims", [False, True])
def test_mean(axis, keepdims):
    a = _p(4, 3)
    w = Tensor(RNG.normal(size=(4, 3)))
    check_grad(lambda: (a * w).mean(axis=axis, keepdims=keepdims).sum(), [a], names=["a"])


@pytest.mark.parametrize("axis", [(0, 1), (1, 2), (0, 2)])
@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("op", ["sum", "mean"])
def test_reductions_over_multiple_axes(axis, keepdims, op):
    """Tuple axes are reachable from the public API, so they are checked.

    `mean` is the one that can go wrong quietly: its adjoint divides by the
    number of elements reduced, which for a tuple axis is a *product* of
    dimensions.  Getting that wrong scales the gradient by a constant, which no
    shape check would catch.
    """
    a = _p(3, 4, 5)
    w = Tensor(RNG.normal(size=(3, 4, 5)))
    check_grad(
        lambda: getattr(a * w, op)(axis=axis, keepdims=keepdims).sum(), [a], names=["a"]
    )


@pytest.mark.parametrize("axis", [-1, -2])
@pytest.mark.parametrize("op", ["sum", "mean"])
def test_reductions_over_negative_axes(axis, op):
    a = _p(4, 3)
    w = Tensor(RNG.normal(size=(4, 3)))
    check_grad(lambda: getattr(a * w, op)(axis=axis).sum(), [a], names=["a"])


def test_mean_scaling_is_not_sum():
    """A mean that forgot to divide would still pass a shape check."""
    a = Tensor(np.array([[1.0, 2.0, 3.0, 4.0]]), requires_grad=True)
    a.mean().backward()
    assert np.allclose(a.grad, 0.25)


# --------------------------------------------------------------- reshaping


def test_reshape_and_transpose():
    a = _p(4, 3)
    w = Tensor(RNG.normal(size=(3, 4)))
    check_grad(lambda: ((a.T * w).reshape(12) * 1.0).sum(), [a], names=["a"])


def test_transpose_axes():
    a = _p(2, 3, 4)
    w = Tensor(RNG.normal(size=(4, 2, 3)))
    check_grad(lambda: (a.transpose(2, 0, 1) * w).sum(), [a], names=["a"])


# ------------------------------------------------------------- activations


def test_relu():
    # Offset away from 0: ReLU is not differentiable there, and a central
    # difference straddling the kink reports 0.5 while any valid sub-gradient is
    # 0 or 1.  The mismatch would be an artefact of the checker.
    a = Tensor(
        np.sign(RNG.normal(size=(5, 4))) * RNG.uniform(0.2, 2.0, size=(5, 4)),
        requires_grad=True,
    )
    w = Tensor(RNG.normal(size=(5, 4)))
    check_grad(lambda: (F.relu(a) * w).sum(), [a], names=["a"])


def test_relu_zero_subgradient():
    a = Tensor(np.array([[-1.0, 0.0, 1.0]]), requires_grad=True)
    F.relu(a).sum().backward()
    assert np.array_equal(a.grad, np.array([[0.0, 0.0, 1.0]]))


@pytest.mark.parametrize("fn", [F.tanh, F.sigmoid, F.gelu])
def test_smooth_activations(fn):
    a = _p(5, 4, scale=1.5)
    w = Tensor(RNG.normal(size=(5, 4)))
    check_grad(lambda: (fn(a) * w).sum(), [a], names=["a"])


def test_sigmoid_is_stable_at_extremes():
    a = Tensor(np.array([[-800.0, 800.0, 0.0]]), requires_grad=True)
    out = F.sigmoid(a)
    assert np.all(np.isfinite(out.data))
    assert np.allclose(out.data, [[0.0, 1.0, 0.5]])
    out.sum().backward()
    assert np.all(np.isfinite(a.grad))


# --------------------------------------------------------------------- loss


def test_softmax_cross_entropy():
    logits = _p(6, 5, scale=2.0)
    labels = RNG.integers(0, 5, size=6)
    check_grad(lambda: F.softmax_cross_entropy(logits, labels), [logits], names=["logits"])


@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_softmax_cross_entropy_reductions(reduction):
    logits = _p(6, 5, scale=2.0)
    labels = RNG.integers(0, 5, size=6)
    check_grad(
        lambda: F.softmax_cross_entropy(logits, labels, reduction=reduction),
        [logits],
        names=["logits"],
    )


def test_softmax_cross_entropy_reduction_none():
    logits = _p(6, 5, scale=2.0)
    labels = RNG.integers(0, 5, size=6)
    w = Tensor(RNG.normal(size=(6,)))
    check_grad(
        lambda: (F.softmax_cross_entropy(logits, labels, reduction="none") * w).sum(),
        [logits],
        names=["logits"],
    )


def test_softmax_cross_entropy_is_stable_for_huge_logits():
    """Naive exp(logits) would overflow to inf here and produce NaN gradients."""
    logits = Tensor(np.array([[1000.0, 999.0, -1000.0]]), requires_grad=True)
    loss = F.softmax_cross_entropy(logits, np.array([0]))
    assert np.isfinite(loss.item())
    loss.backward()
    assert np.all(np.isfinite(logits.grad))
    # Correct answer: log(1 + e^-1 + e^-2000) = log1p(exp(-1))
    assert loss.item() == pytest.approx(np.log1p(np.exp(-1.0)), rel=1e-12)


def test_softmax_cross_entropy_matches_manual_composition():
    """Cross-check the fused op against log-softmax built from primitives."""
    logits = _p(4, 3, scale=1.0)
    labels = RNG.integers(0, 3, size=4)
    fused = F.softmax_cross_entropy(logits, labels).item()
    z = logits.data - logits.data.max(axis=1, keepdims=True)
    manual = float(
        np.mean(np.log(np.exp(z).sum(axis=1)) - z[np.arange(4), labels])
    )
    assert fused == pytest.approx(manual, rel=1e-12)


def test_softmax_cross_entropy_gradient_matches_closed_form_exactly():
    """Exact check, independent of finite differences.

    The finite-difference check above is limited to ~1e-9 absolute by
    cancellation in the difference quotient.  The gradient of softmax+CE happens
    to have a closed form, ``(softmax(logits) - onehot)/N``, so it can be pinned
    to machine precision instead — which is what actually rules out a subtle
    scaling error on the small entries.
    """
    n, c = 6, 5
    logits = _p(n, c, scale=2.0)
    labels = RNG.integers(0, c, size=n)
    F.softmax_cross_entropy(logits, labels).backward()

    z = logits.data - logits.data.max(axis=1, keepdims=True)
    probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    expected = probs.copy()
    expected[np.arange(n), labels] -= 1.0
    expected /= n
    assert np.allclose(logits.grad, expected, rtol=0, atol=1e-15)


def test_softmax_op():
    a = _p(4, 5)
    w = Tensor(RNG.normal(size=(4, 5)))
    check_grad(lambda: (F.softmax(a) * w).sum(), [a], names=["a"])


# ------------------------------------------------- graph structure / accum


def test_gradient_accumulates_over_reuse():
    """A tensor consumed twice must receive the sum of both paths."""
    a = _p(3, 3)
    check_grad(lambda: (a * a + a).sum(), [a], names=["a"])


def test_diamond_graph():
    a = _p(4, 4)
    b = _p(4, 4)

    def f():
        h = a * b
        return (F.relu(h + a) * F.tanh(h - b)).sum()

    check_grad(f, [a, b], names=["a", "b"])


def test_deep_chain_does_not_recurse():
    """2000 chained ops: a recursive topo-sort would hit Python's stack limit."""
    a = Tensor(np.array([1.0]), requires_grad=True)
    x = a
    for _ in range(2000):
        x = x * 1.0005
    x.sum().backward()
    assert a.grad[0] == pytest.approx(1.0005 ** 2000, rel=1e-9)


def test_backward_requires_scalar():
    a = _p(3, 3)
    with pytest.raises(RuntimeError):
        (a * 2.0).backward()


def test_no_grad_for_constants():
    a = _p(3, 3)
    const = Tensor(np.ones((3, 3)))  # requires_grad=False
    (a * const).sum().backward()
    assert const.grad is None
    assert np.allclose(a.grad, 1.0)
