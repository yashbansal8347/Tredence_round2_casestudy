"""Finite-difference gradient checking.

Central differences are used throughout:

    df/dx ~= (f(x+h) - f(x-h)) / 2h + O(h^2)

The O(h^2) truncation error means that in float64 with h = 1e-5 the numerical
gradient is good to roughly 1e-10 relative — comfortably tighter than the 1e-6
tolerance the tests assert.  A one-sided difference would only be O(h) and would
force a looser tolerance that could hide real sign or scaling bugs.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .tensor import Tensor


def numerical_grad(f: Callable[[], Tensor], x: Tensor, h: float = 1e-5) -> np.ndarray:
    """Central-difference gradient of the scalar output of `f` w.r.t. `x.data`.

    `f` is a thunk that re-runs the forward pass reading the *current* contents
    of `x.data`, so perturbing the buffer in place is enough to move the output.
    """
    grad = np.zeros_like(x.data)
    flat = x.data.reshape(-1)
    out = grad.reshape(-1)
    for i in range(flat.size):
        original = flat[i]
        flat[i] = original + h
        plus = float(np.asarray(f().data).reshape(()))
        flat[i] = original - h
        minus = float(np.asarray(f().data).reshape(()))
        flat[i] = original
        out[i] = (plus - minus) / (2.0 * h)
    return grad


def analytic_grad(f: Callable[[], Tensor], params: Sequence[Tensor]) -> list:
    """Run `f` once and backprop, returning each parameter's gradient."""
    for p in params:
        p.zero_grad()
    loss = f()
    loss.backward()
    return [np.zeros_like(p.data) if p.grad is None else p.grad.copy() for p in params]


def max_rel_error(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    """Relative error that degrades gracefully when both sides are ~0."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = np.maximum(np.abs(a) + np.abs(b), eps)
    return float(np.max(np.abs(a - b) / denom))


def check_grad(
    f: Callable[[], Tensor],
    params: Sequence[Tensor],
    h: float = 1e-5,
    rtol: float = 1e-6,
    atol: float = 1e-9,
    names: Sequence[str] | None = None,
) -> list:
    """Compare analytic and numerical gradients; raise if any entry disagrees.

    The criterion is the standard mixed one,

        |analytic - numerical| <= atol + rtol * max(|analytic|, |numerical|)

    rather than a pure relative bound, because a pure relative bound is not
    achievable for near-zero gradient entries.  Central differences subtract two
    numbers of size |f| to produce a result of size 2h|f'|, so the *absolute*
    error floor is roughly ``machine_eps * |f| / h`` — about 1e-11 for an O(1)
    loss in float64 at h=1e-5, entirely independent of how small the true
    gradient is.  An entry whose true gradient is 1e-6 therefore cannot be
    verified to better than ~1e-5 relative no matter how correct the code is.

    ``atol = 1e-9`` sits two orders of magnitude above that noise floor and many
    orders below any gradient error a real bug would produce (a missing
    broadcast-sum, a dropped factor, a sign flip all move entries by O(1)
    relative), so the test still fails loudly on genuine mistakes.

    Returns the per-parameter max relative errors, for reporting.
    """
    analytic = analytic_grad(f, params)
    errors = []
    for idx, (p, ga) in enumerate(zip(params, analytic)):
        gn = numerical_grad(f, p, h=h)
        ga64 = np.asarray(ga, dtype=np.float64)
        gn64 = np.asarray(gn, dtype=np.float64)
        diff = np.abs(ga64 - gn64)
        allowed = atol + rtol * np.maximum(np.abs(ga64), np.abs(gn64))
        errors.append(max_rel_error(ga64, gn64))
        bad = diff > allowed
        if np.any(bad) or not np.all(np.isfinite(ga64)):
            name = names[idx] if names else f"param[{idx}]"
            worst = int(np.argmax(diff - allowed))
            raise AssertionError(
                f"gradient check failed for {name}: {int(bad.sum())}/{ga64.size} entries "
                f"outside atol={atol:.1e} + rtol={rtol:.1e}\n"
                f"  worst entry (flat index {worst}): "
                f"analytic={ga64.reshape(-1)[worst]:.12e} "
                f"numerical={gn64.reshape(-1)[worst]:.12e} "
                f"absdiff={diff.reshape(-1)[worst]:.3e}"
            )
    return errors
