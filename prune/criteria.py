"""Importance criteria: how a connection earns the right to survive.

The question every criterion answers is the same one:

    if I set w_i to zero, how much does the loss go up?

Write that as a Taylor expansion of L around the current weights.  Removing
connection i is the displacement dw = -w_i e_i, so

    dL_i = L(w - w_i e_i) - L(w)
         = -g_i w_i  +  (1/2) H_ii w_i^2  +  O(w_i^3)                       (*)

with g = dL/dw and H the Hessian.  Every criterion below is a different choice
about which terms of (*) to keep and how to estimate them.  The derivation in
full, including why the second-order term is the one that matters, is in
DESIGN.md; the short version accompanies each class.

A note on which gradient is used
--------------------------------
All gradient-based criteria read ``param.dense_grad``, the derivative with
respect to the *effective* weight, not ``param.grad``.  For a live connection
the two are identical.  For a dead one ``grad`` is exactly zero (correctly --
the loss really does not depend on it) while ``dense_grad`` is the
counterfactual "gradient you would get if you were alive".  Scoring dead
connections is only possible because of that second quantity, and it is what
makes regrowth work.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from nn.module import Parameter


class Criterion:
    """Base class.  Subclasses accumulate statistics and emit a saliency map.

    Lifecycle, once per training step::

        loss.backward()
        criterion.observe(params)     # <- reads .dense_grad, before opt.step()
        optimizer.step()

    and at a pruning event::

        saliency = criterion.saliency(param)   # >= 0, larger == keep
    """

    #: Whether `observe` needs to be called at all (magnitude does not).
    stateful: bool = True
    name: str = "base"

    def observe(self, params: Sequence[Parameter]) -> None:  # pragma: no cover
        raise NotImplementedError

    def saliency(self, p: Parameter) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def reset(self, params: Sequence[Parameter]) -> None:
        pass

    def comparable_across_layers(self) -> bool:
        """Is a raw saliency from layer A meaningfully rankable against layer B?

        True only for criteria whose output is an estimate of a loss *change*,
        which is a single global quantity in nats.  `magnitude` returns a
        weight, whose scale depends on the layer's fan-in, so ranking it
        globally silently prefers to prune whichever layer happens to have been
        initialised at a smaller scale.  See `Pruner` for how that is handled.
        """
        return True


# ------------------------------------------------------------------ magnitude


class MagnitudeCriterion(Criterion):
    """saliency = |w|.  The baseline everything else must beat.

    Where it comes from: drop the first-order term of (*) (justified if the
    model has converged, g ~ 0) and assume the Hessian diagonal is *uniform*,
    H_ii = c.  Then dL_i = (c/2) w_i^2, and ranking by dL is ranking by |w_i|.

    That last assumption is the whole weakness.  It says every parameter sits in
    an equally sharp direction of the loss, which is exactly the thing that is
    not true -- it is why some large weights are redundant and some small ones
    are load-bearing.  Magnitude pruning is a curvature estimate that refuses to
    measure curvature.
    """

    stateful = False
    name = "magnitude"

    def observe(self, params: Sequence[Parameter]) -> None:
        return

    def saliency(self, p: Parameter) -> np.ndarray:
        return np.abs(p.data)

    def comparable_across_layers(self) -> bool:
        # |w| is in units of "weight"; a 784-fan-in layer is initialised at
        # std 0.05 and a 128-fan-in layer at std 0.125, so a global ranking on
        # raw |w| would strip the first layer first for reasons that have
        # nothing to do with importance.
        return False


# ------------------------------------------------------------- first-order


class TaylorCriterion(Criterion):
    """saliency = EMA of |g_i w_i|: the first-order term of (*).

    Keeping only the linear term gives dL_i ~ -g_i w_i.  The sign is not
    informative for ranking (removal may lower the loss on a given batch, which
    is noise, not a reason to keep the connection), so the magnitude is used.

    The failure mode is worth being explicit about, because it is the reason
    this is not the criterion this repository leads with.  At convergence the
    *full-batch* gradient is ~0 by definition of a stationary point, so g_i here
    is dominated by mini-batch sampling noise.  What |g_i w_i| then measures is
    |w_i| * (gradient noise scale), which is correlated with importance but is
    not the quantity in (*).  Averaging |g w| over steps does not fix this: the
    absolute value is taken *before* the average, so noise accumulates rather
    than cancelling.
    """

    name = "taylor"

    def __init__(self, beta: float = 0.9):
        self.beta = beta
        self._ema: Dict[int, np.ndarray] = {}
        self._steps: Dict[int, int] = {}

    def reset(self, params: Sequence[Parameter]) -> None:
        self._ema = {id(p): np.zeros_like(p.data) for p in params}
        self._steps = {id(p): 0 for p in params}

    def observe(self, params: Sequence[Parameter]) -> None:
        for p in params:
            g = p.dense_grad
            if g is None:
                continue
            key = id(p)
            if key not in self._ema:
                self._ema[key] = np.zeros_like(p.data)
                self._steps[key] = 0
            self._ema[key] *= self.beta
            self._ema[key] += (1.0 - self.beta) * np.abs(g * p.data)
            self._steps[key] += 1

    def saliency(self, p: Parameter) -> np.ndarray:
        key = id(p)
        if key not in self._ema or self._steps[key] == 0:
            return np.abs(p.data)          # cold start: fall back to magnitude
        # Bias-correct the EMA so an early prune event is not scaled down.
        return self._ema[key] / (1.0 - self.beta ** self._steps[key])


# ------------------------------------------------------------ second-order


class FisherCriterion(Criterion):
    """saliency = (1/2) * EMA[g_i^2] * w_i^2.  The criterion this repo leads with.

    Derivation.  Keep the second-order term of (*) and drop the first, which is
    the Optimal Brain Damage argument (LeCun et al., 1990): near a minimum the
    linear term vanishes in expectation while the quadratic one does not, so the
    quadratic term is the leading contribution to the loss increase.

        dL_i ~ (1/2) H_ii w_i^2

    OBD then needs H_ii, and the full Hessian is out of reach.  The move that
    makes it cheap: softmax cross-entropy is a negative log-likelihood, and for
    an NLL the Fisher information matrix

        F = E_{x, y ~ p_model} [ (dL/dw)(dL/dw)^T ]

    coincides with the expected Hessian at the model's own distribution (it is
    the Gauss-Newton / generalised Gauss-Newton matrix for this loss).  So

        H_ii ~ F_ii = E[ g_i^2 ]

    which is a quantity backprop already hands us, for free, every step.  Two
    properties fall out that magnitude does not have:

      * It is positive by construction, so the estimated dL >= 0 -- removing a
        connection never "helps", which is the right prior for a rank ordering.
      * It carries units of loss, so saliencies from different layers are
        directly comparable and a *global* ranking across the whole network is
        meaningful.  Magnitude has no such property.

    Honest caveat, since it is a real one.  Using mini-batch gradients gives the
    *empirical* Fisher rather than the true Fisher.  For a batch of size B,

        E[g_batch,i^2] = (E[g_i])^2 + Var[g_i] / B

    so the estimate mixes the squared mean gradient with a 1/B-shrunk variance
    term, and is not the per-sample Fisher E_sample[g_i^2].  Two consequences:
    the estimate is biased low on the variance component, and the bias is not
    uniform across coordinates, so it perturbs the ranking rather than merely
    rescaling it.  Per-sample gradients would remove the approximation at
    roughly B times the cost.  This is a deliberate accuracy-for-compute trade,
    and Part 4 measures whether the resulting criterion still beats magnitude.
    """

    name = "fisher"

    def __init__(self, beta: float = 0.95):
        self.beta = beta
        self._ema: Dict[int, np.ndarray] = {}
        self._steps: Dict[int, int] = {}

    def reset(self, params: Sequence[Parameter]) -> None:
        self._ema = {id(p): np.zeros_like(p.data) for p in params}
        self._steps = {id(p): 0 for p in params}

    def observe(self, params: Sequence[Parameter]) -> None:
        for p in params:
            g = p.dense_grad
            if g is None:
                continue
            key = id(p)
            if key not in self._ema:
                self._ema[key] = np.zeros_like(p.data)
                self._steps[key] = 0
            self._ema[key] *= self.beta
            self._ema[key] += (1.0 - self.beta) * (g * g)
            self._steps[key] += 1

    def fisher_diag(self, p: Parameter) -> np.ndarray:
        key = id(p)
        if key not in self._ema or self._steps[key] == 0:
            return np.zeros_like(p.data)
        return self._ema[key] / (1.0 - self.beta ** self._steps[key])

    def saliency(self, p: Parameter) -> np.ndarray:
        key = id(p)
        if key not in self._ema or self._steps[key] == 0:
            return np.abs(p.data)          # cold start: fall back to magnitude
        return 0.5 * self.fisher_diag(p) * (p.data * p.data)


# ---------------------------------------------------------------- movement


class MovementCriterion(Criterion):
    """saliency = accumulated -sum_t g_i,t * w_i,t  (Sanh et al., 2020).

    A different question: rather than "how much does the loss rise if I remove
    this weight *now*", ask "is training pushing this weight away from zero or
    towards it?".  The per-step change of w_i^2 under gradient descent is

        d(w_i^2)/dt = 2 w_i * dw_i/dt = -2 lr * w_i g_i

    so accumulating -g_i w_i accumulates exactly the (unscaled) drift of the
    weight's squared magnitude.  Positive score == training is actively growing
    this connection == keep it.

    Where this wins is transfer/fine-tuning, where a weight can be large purely
    because it was large at initialisation and never mattered since; magnitude
    keeps it, movement notices it has been shrinking the whole time.  Note this
    is the *signed* sum, which is what distinguishes it from `TaylorCriterion`:
    the sign is the entire signal, and gradient noise cancels across steps
    instead of accumulating.
    """

    name = "movement"

    def __init__(self, beta: float = 1.0):
        # beta = 1.0 -> plain running sum over all of training, as published.
        self.beta = beta
        self._acc: Dict[int, np.ndarray] = {}

    def reset(self, params: Sequence[Parameter]) -> None:
        self._acc = {id(p): np.zeros_like(p.data) for p in params}

    def observe(self, params: Sequence[Parameter]) -> None:
        for p in params:
            g = p.dense_grad
            if g is None:
                continue
            key = id(p)
            if key not in self._acc:
                self._acc[key] = np.zeros_like(p.data)
            if self.beta != 1.0:
                self._acc[key] *= self.beta
            self._acc[key] -= g * p.data

    def saliency(self, p: Parameter) -> np.ndarray:
        key = id(p)
        if key not in self._acc:
            return np.abs(p.data)
        # Scores are signed; the ranking is on the signed value, so shift into
        # the non-negative range that `Pruner` expects while preserving order.
        s = self._acc[key]
        return s - s.min() if s.size else s

    def comparable_across_layers(self) -> bool:
        # Accumulated -gw is in units of loss, like Fisher, but the running sum
        # is unnormalised over steps and layers enter the sum at different
        # scales; per-layer ranking is the safer default.
        return False


# ------------------------------------------------------------------ registry


CRITERIA = {
    "magnitude": MagnitudeCriterion,
    "taylor": TaylorCriterion,
    "fisher": FisherCriterion,
    "movement": MovementCriterion,
}


def build_criterion(name: str, **kwargs) -> Criterion:
    if name not in CRITERIA:
        raise ValueError(f"unknown criterion {name!r}; have {sorted(CRITERIA)}")
    return CRITERIA[name](**kwargs)
