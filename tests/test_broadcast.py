"""Gradient checks specifically for broadcasting.

Broadcasting is where hand-rolled autodiff most often goes quietly wrong: the
forward pass is correct because NumPy does the work, and the backward pass has
the wrong *shape*, which either raises far away from the cause or — worse —
silently broadcasts again and produces a gradient that is off by a factor of N.

`test_bias_gradient_is_a_sum_not_a_broadcast` is the canonical case from the
brief: ``(N, D) + (D,)``.
"""

from __future__ import annotations

import numpy as np
import pytest

from engine.gradcheck import check_grad
from engine.tensor import Tensor, _unbroadcast

RNG = np.random.default_rng(7)


def _p(*shape) -> Tensor:
    return Tensor(RNG.normal(size=shape), requires_grad=True)


@pytest.mark.parametrize(
    "shape_a,shape_b",
    [
        ((4, 3), (3,)),        # the (N, D) + (D,) case from the brief
        ((4, 3), (4, 1)),      # column broadcast
        ((4, 3), (1, 3)),      # row broadcast
        ((4, 1), (1, 3)),      # both operands stretch
        ((2, 4, 3), (3,)),     # extra leading axis
        ((2, 4, 3), (4, 1)),   # leading axis + singleton
        ((5, 1, 3), (1, 4, 1)),
        ((3,), (3,)),          # no broadcasting at all
    ],
)
@pytest.mark.parametrize("op", ["add", "sub", "mul"])
def test_broadcast_binary_ops(shape_a, shape_b, op):
    a, b = _p(*shape_a), _p(*shape_b)
    out_shape = np.broadcast_shapes(shape_a, shape_b)
    w = Tensor(RNG.normal(size=out_shape))

    def f():
        if op == "add":
            c = a + b
        elif op == "sub":
            c = a - b
        else:
            c = a * b
        return (c * w).sum()

    check_grad(f, [a, b], names=[f"a{shape_a}", f"b{shape_b}"])


def test_broadcast_div():
    a = _p(4, 3)
    b = Tensor(RNG.uniform(1.0, 2.0, size=(3,)), requires_grad=True)
    w = Tensor(RNG.normal(size=(4, 3)))
    check_grad(lambda: ((a / b) * w).sum(), [a, b], names=["a", "b"])


def test_bias_gradient_is_a_sum_not_a_broadcast():
    """(N, D) + (D,): the bias gradient must be summed over the batch.

    Pinned to an exact value, so an implementation that returned the (N, D)
    gradient un-reduced, or that averaged instead of summed, fails here rather
    than merely producing a differently-scaled learning rate later.
    """
    n, d = 5, 3
    x = Tensor(np.ones((n, d)), requires_grad=True)
    bias = Tensor(np.zeros(d), requires_grad=True)
    (x + bias).sum().backward()
    assert bias.grad.shape == (d,)
    assert np.array_equal(bias.grad, np.full(d, float(n)))


def test_broadcast_gradient_shapes_are_preserved():
    a, b = _p(4, 1), _p(1, 3)
    (a * b).sum().backward()
    assert a.grad.shape == (4, 1)
    assert b.grad.shape == (1, 3)


def test_unbroadcast_is_the_adjoint_of_broadcast():
    """<broadcast(x), g> == <x, unbroadcast(g)> for random x, g.

    This is the defining property of an adjoint, and it holds for every shape
    pair simultaneously, so it is a stronger check than any single gradient.
    """
    for shape, big in [
        ((3,), (4, 3)),
        ((4, 1), (4, 3)),
        ((1, 3), (2, 4, 3)),
        ((1,), (5,)),
        ((2, 1, 3), (2, 4, 3)),
    ]:
        x = RNG.normal(size=shape)
        g = RNG.normal(size=big)
        lhs = float(np.sum(np.broadcast_to(x, big) * g))
        rhs = float(np.sum(x * _unbroadcast(g, shape)))
        assert lhs == pytest.approx(rhs, rel=1e-12)


def test_scalar_broadcast():
    a = _p(3, 4)
    s = Tensor(np.array(2.0), requires_grad=True)
    w = Tensor(RNG.normal(size=(3, 4)))
    check_grad(lambda: ((a * s) * w).sum(), [a, s], names=["a", "scalar"])


def test_linear_layer_broadcasting_end_to_end():
    """The real shape the brief cares about, through a Linear layer."""
    from engine import functional as F
    from nn.layers import Linear

    layer = Linear(6, 4, rng=np.random.default_rng(0), dtype=np.float64)
    x = Tensor(RNG.normal(size=(7, 6)))
    labels = RNG.integers(0, 4, size=7)
    params = [layer.weight, layer.bias]
    check_grad(
        lambda: F.softmax_cross_entropy(layer(x), labels),
        params,
        names=["weight", "bias"],
    )
    assert layer.bias.grad.shape == (4,)
