"""Optimizers, written to be correct under a mask that changes during training.

Why this file needs care
------------------------
It is tempting to think that masking is the optimizer's problem solved: the
masked weight gets gradient zero (see `engine.functional.apply_mask`), so surely
it stays put.  It does not.

Adam's update is

    m_t = b1 m_{t-1} + (1-b1) g_t
    v_t = b2 v_{t-1} + (1-b2) g_t^2
    w  -= lr * mhat_t / (sqrt(vhat_t) + eps)

With ``g_t = 0`` forever after pruning, ``m`` and ``v`` both decay geometrically
but neither is ever exactly zero, and crucially they decay at *different* rates
(b1=0.9 vs b2=0.999).  The ratio ``m/sqrt(v)`` therefore does **not** go to zero
— it initially stays O(1) and only dies once m has decayed through ~1e-8.  A
"pruned" weight under naive Adam keeps sliding for hundreds of steps.  It is
invisible if you only ever read the masked forward pass, and it corrupts you the
moment the weight is revived or the mask is exported.

The same trap exists for SGD with momentum, for the same reason.

Three invariants fix it, and this module enforces all three:

  I1  **No update where the mask is 0.**  The computed step is multiplied by the
      mask before it touches the parameter.  This is what actually freezes the
      weight; zero gradient alone does not.

  I2  **No optimizer state where the mask is 0.**  Moments are zeroed on masked
      entries every step, so a connection that comes back is not steered by
      momentum accumulated before it died — state that is both stale and, after
      a topology change, describing a different loss surface.

  I3  **Masked weights are exactly 0.**  A revived connection therefore starts
      from zero and re-enters the function smoothly, instead of snapping back to
      whatever value it happened to hold when it was pruned.

Together these give the revival semantics: a revived connection is treated as a
*freshly initialised* parameter, which is why the step counter below is
per-element rather than global.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np

from .module import Parameter


def _mask_of(p: Parameter) -> Optional[np.ndarray]:
    return getattr(p, "mask", None)


class _PowTable:
    """Lookup table for ``beta ** t`` over an integer array `t`.

    The per-element step counter means the bias correction needs ``beta ** t``
    for a whole array of exponents.  Calling `np.power` with an integer-array
    exponent turns out to cost more than the entire rest of the training step:
    it was 20 ms per step for a 235k-parameter model, roughly 4x the forward and
    backward passes combined.

    Since `t` is a small non-negative integer bounded by the step count, the
    powers can be tabulated once and read with a fancy index, turning ~235k
    transcendental evaluations into ~235k array reads.  The table doubles when
    an exponent outruns it, so the amortised cost of growth is negligible.
    Values are identical to `np.power`'s: the table is built by repeated
    multiplication from `beta`, which is what `np.power` does for integer
    exponents anyway.
    """

    __slots__ = ("beta", "table")

    def __init__(self, beta: float, initial: int = 1024):
        self.beta = float(beta)
        self.table = self.beta ** np.arange(initial, dtype=np.float64)

    def __call__(self, t: np.ndarray) -> np.ndarray:
        hi = int(t.max()) if t.size else 0
        if hi >= self.table.size:
            new_size = max(hi + 1, 2 * self.table.size)
            self.table = self.beta ** np.arange(new_size, dtype=np.float64)
        return self.table[t]


class Adam:
    """Adam with per-element bias correction and mask-aware state.

    Parameters
    ----------
    mask_aware
        Leave this ``True``.  Setting it to ``False`` reproduces the naive
        implementation described above and exists only so the test-suite can
        demonstrate, quantitatively, the drift it causes
        (see `tests/test_masked_weights.py`).

    Notes on the per-element step counter
    -------------------------------------
    Standard Adam bias-corrects with a single global ``t``.  That is wrong for a
    revived connection: after zeroing its moments (I2), the correction
    ``1 - b1^t`` with a large global ``t`` evaluates to ~1, so the connection's
    first update is ``(1-b1) g / sqrt((1-b2) g^2) ~ 0.032 * lr`` — a 30x
    undersized step — and it then takes ~1/(1-b1) steps to reach full scale.  A
    per-element counter, incremented only while the connection is alive, gives a
    revived connection the same properly-corrected ``~lr``-sized first step that
    a fresh parameter gets.  The cost is one int32 array per parameter (4 bytes
    per weight, i.e. +33% optimizer state on top of Adam's existing 8 bytes);
    for a training-time-only structure that is a cheap price for correctness.
    """

    def __init__(
        self,
        params: Iterable[Parameter],
        lr: float = 1e-3,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        mask_aware: bool = True,
    ):
        self.params: List[Parameter] = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.mask_aware = mask_aware
        self.t_global = 0
        self._pow1 = _PowTable(self.beta1)
        self._pow2 = _PowTable(self.beta2)
        self.state: Dict[int, dict] = {}
        for p in self.params:
            self.state[id(p)] = {
                "m": np.zeros_like(p.data),
                "v": np.zeros_like(p.data),
                "t": np.zeros(p.shape, dtype=np.int64),
            }

    # ------------------------------------------------------------------

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()

    def sync_masks(self) -> None:
        """Re-establish I2 and I3 immediately after a mask change.

        `step` enforces them too; calling this at prune time means the invariant
        also holds for anything that inspects or checkpoints the model in
        between (and makes the pruning code's intent explicit).
        """
        if not self.mask_aware:
            return
        for p in self.params:
            mask = _mask_of(p)
            if mask is None:
                continue
            st = self.state[id(p)]
            st["m"] *= mask
            st["v"] *= mask
            st["t"] *= mask.astype(np.int64)
            p.data *= mask

    def step(self) -> None:
        self.t_global += 1
        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad
            st = self.state[id(p)]
            m, v = st["m"], st["v"]
            mask = _mask_of(p) if self.mask_aware else None

            if self.weight_decay:
                # Decoupled (AdamW): decay the weight directly, not the gradient,
                # so it is not rescaled by the second-moment denominator.
                if mask is None:
                    p.data -= self.lr * self.weight_decay * p.data
                else:
                    p.data -= self.lr * self.weight_decay * p.data * mask

            m *= self.beta1
            m += (1.0 - self.beta1) * g
            v *= self.beta2
            v += (1.0 - self.beta2) * (g * g)

            if mask is None or not self.mask_aware:
                # No mask, or the deliberately-naive path that ignores it.
                t = st["t"]
                t += 1
                bc1 = 1.0 - self._pow1(t)
                bc2 = 1.0 - self._pow2(t)
                p.data -= self.lr * (m / bc1) / (np.sqrt(v / bc2) + self.eps)
                continue

            # --- mask-aware path -------------------------------------
            t = st["t"]
            t += mask.astype(np.int64)          # only live connections age
            t_safe = np.maximum(t, 1)           # avoid 1 - b^0 == 0 on dead ones
            bc1 = 1.0 - self._pow1(t_safe)
            bc2 = 1.0 - self._pow2(t_safe)
            update = self.lr * (m / bc1) / (np.sqrt(v / bc2) + self.eps)
            p.data -= update * mask             # I1: no step where masked
            m *= mask                           # I2: no stale moments
            v *= mask
            t *= mask.astype(np.int64)
            p.data *= mask                      # I3: exact zero


class SGD:
    """SGD with (optionally Nesterov) momentum, mask-aware in the same way."""

    def __init__(
        self,
        params: Iterable[Parameter],
        lr: float = 1e-2,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        nesterov: bool = False,
        mask_aware: bool = True,
    ):
        self.params: List[Parameter] = list(params)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.nesterov = nesterov
        self.mask_aware = mask_aware
        self.state = {id(p): {"buf": np.zeros_like(p.data)} for p in self.params}

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()

    def sync_masks(self) -> None:
        if not self.mask_aware:
            return
        for p in self.params:
            mask = _mask_of(p)
            if mask is None:
                continue
            self.state[id(p)]["buf"] *= mask
            p.data *= mask

    def step(self) -> None:
        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad
            mask = _mask_of(p) if self.mask_aware else None
            if self.weight_decay:
                g = g + self.weight_decay * p.data
            buf = self.state[id(p)]["buf"]
            buf *= self.momentum
            buf += g
            d = g + self.momentum * buf if self.nesterov else buf
            if mask is None:
                p.data -= self.lr * d
            else:
                p.data -= self.lr * d * mask
                buf *= mask
                p.data *= mask
