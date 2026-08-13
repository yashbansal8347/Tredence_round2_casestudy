"""Differentiable non-linearities, losses, and the masking primitive.

Everything here is a *fused* op: it computes its own local derivative in closed
form rather than composing primitives.  That matters twice over — once for
numerical stability (softmax + cross-entropy is the canonical example) and once
for speed, since each fused op is one node in the graph instead of a dozen.
"""

from __future__ import annotations

import numpy as np

from .tensor import Tensor

# GELU tanh-approximation constants (Hendrycks & Gimpel, 2016).
_GELU_C = np.sqrt(2.0 / np.pi)
_GELU_A = 0.044715


# --------------------------------------------------------------- activations


def relu(x: Tensor) -> Tensor:
    out = x._child(np.maximum(x.data, 0.0), (x,), "relu")
    # Sub-gradient at exactly 0 is taken to be 0 (the standard convention; the
    # set where it matters has measure zero and the choice is arbitrary there).
    positive = (x.data > 0.0)

    def _backward():
        x._accumulate(out.grad * positive)

    out._backward = _backward
    return out


def tanh(x: Tensor) -> Tensor:
    t = np.tanh(x.data)
    out = x._child(t, (x,), "tanh")

    def _backward():
        x._accumulate(out.grad * (1.0 - t * t))

    out._backward = _backward
    return out


def sigmoid(x: Tensor) -> Tensor:
    # Branch-free stable logistic: exp() never sees a large positive argument.
    pos = x.data >= 0
    z = np.empty_like(x.data)
    ex_neg = np.exp(-np.abs(x.data))
    z[pos] = 1.0 / (1.0 + ex_neg[pos])
    z[~pos] = ex_neg[~pos] / (1.0 + ex_neg[~pos])
    out = x._child(z, (x,), "sigmoid")

    def _backward():
        x._accumulate(out.grad * z * (1.0 - z))

    out._backward = _backward
    return out


def gelu(x: Tensor) -> Tensor:
    """GELU via the tanh approximation.

        g(x) = 0.5 x (1 + tanh(u)),   u = c (x + a x^3)
        g'(x) = 0.5 (1 + tanh u) + 0.5 x (1 - tanh^2 u) c (1 + 3 a x^2)
    """
    v = x.data
    u = _GELU_C * (v + _GELU_A * v ** 3)
    t = np.tanh(u)
    out = x._child(0.5 * v * (1.0 + t), (x,), "gelu")

    def _backward():
        du_dv = _GELU_C * (1.0 + 3.0 * _GELU_A * v * v)
        grad_local = 0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * du_dv
        x._accumulate(out.grad * grad_local)

    out._backward = _backward
    return out


# ---------------------------------------------------------------- loss


def softmax_cross_entropy(logits: Tensor, labels, reduction: str = "mean") -> Tensor:
    """Numerically stable softmax + cross-entropy, fused.

    `logits` is (N, C); `labels` is an integer array of shape (N,).

    Stability comes from subtracting the row max before exponentiating, so the
    largest argument to `exp` is 0 and the smallest underflows to 0 harmlessly:

        loss_i = logsumexp_j(z_ij) - z_i,y_i           with z = logits - max

    The fused gradient is the well-known
        dloss_i / dlogits_ij = softmax(z)_ij - [j == y_i]
    which never forms 1/p and therefore cannot blow up when p -> 0.
    """
    if logits.ndim != 2:
        raise ValueError(f"expected (N, C) logits, got {logits.shape}")
    y = np.asarray(labels).astype(np.int64).reshape(-1)
    n, c = logits.shape
    if y.shape[0] != n:
        raise ValueError(f"got {n} rows of logits but {y.shape[0]} labels")
    if y.min() < 0 or y.max() >= c:
        raise ValueError("label out of range for the number of classes")

    z = logits.data - logits.data.max(axis=1, keepdims=True)
    exp_z = np.exp(z)
    sum_exp = exp_z.sum(axis=1, keepdims=True)
    log_sum_exp = np.log(sum_exp)
    rows = np.arange(n)
    per_sample = (log_sum_exp[:, 0] - z[rows, y])

    if reduction == "mean":
        value = per_sample.mean()
    elif reduction == "sum":
        value = per_sample.sum()
    elif reduction == "none":
        value = per_sample
    else:
        raise ValueError(f"unknown reduction {reduction!r}")

    out = logits._child(np.asarray(value), (logits,), "softmax_cross_entropy")
    probs = exp_z / sum_exp  # == softmax(logits), computed stably

    def _backward():
        g = probs.copy()
        g[rows, y] -= 1.0
        if reduction == "mean":
            g *= out.grad / n
        elif reduction == "sum":
            g *= out.grad
        else:  # 'none' -> upstream is (N,), one scale per row
            g *= out.grad[:, None]
        logits._accumulate(g)

    out._backward = _backward
    return out


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    """Standalone softmax (used for inspection, not for the training loss)."""
    z = x.data - x.data.max(axis=axis, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(axis=axis, keepdims=True)
    out = x._child(p, (x,), "softmax")

    def _backward():
        g = out.grad
        # J^T g = p * (g - sum(g * p))
        x._accumulate(p * (g - (g * p).sum(axis=axis, keepdims=True)))

    out._backward = _backward
    return out


# ------------------------------------------------------------------ masking


def apply_mask(param: Tensor, mask: np.ndarray) -> Tensor:
    """Return ``param * mask`` as a graph node, and record the *dense* gradient.

    This is the single point where pruning meets autodiff, so it is worth being
    precise about the two different gradients involved.

    Let ``W`` be the stored (dense) parameter, ``m in {0,1}`` a constant mask,
    and ``W_eff = W (*) m`` the tensor the forward pass actually uses.  Then

        dL/dW_ij = dL/dW_eff_ij * m_ij

    For a masked entry (m_ij = 0) that is *exactly zero* — not by fiat, but
    because the loss genuinely does not depend on W_ij.  That zero is written to
    ``param.grad`` and is what the optimizer consumes; see `nn/optim.py` for why
    "gradient is zero" is not by itself enough to keep a masked weight frozen.

    The other quantity, ``dL/dW_eff_ij``, is *not* zero for masked entries.  It
    is the gradient the connection would receive if it were alive, and it is the
    signal used to decide whether a pruned connection deserves to come back
    (see `prune/criteria.py`).  It is stashed on ``param.dense_grad``.

    Keeping both is the whole trick: the optimizer sees the honest zero, the
    pruner sees the counterfactual.
    """
    if mask.shape != param.shape:
        raise ValueError(f"mask shape {mask.shape} != param shape {param.shape}")
    out = param._child(param.data * mask, (param,), "apply_mask")

    def _backward():
        g = out.grad
        # Counterfactual gradient w.r.t. the effective weight, for the pruner.
        if hasattr(param, "dense_grad"):
            if param.dense_grad is None:
                param.dense_grad = np.zeros_like(param.data)
            param.dense_grad += g.astype(param.dense_grad.dtype, copy=False)
        # True gradient w.r.t. the stored weight, for the optimizer.
        param._accumulate(g * mask)

    out._backward = _backward
    return out
