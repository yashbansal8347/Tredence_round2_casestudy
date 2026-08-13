"""The pruner: turns saliency scores into masks, under a hard budget.

Responsibilities, in order of how much they matter:

1.  Hit the budget **exactly**.  At the end of the ramp the number of surviving
    connections is a specific integer, not "approximately 10%".  Thresholding on
    a saliency value would give the latter (and would give a *different* count
    every run, which makes the Part 4 sweep meaningless); this selects by rank
    instead, so the count is exact by construction.

2.  Keep the mask, the weights and the optimizer state mutually consistent.
    Every mask change is immediately followed by `optimizer.sync_masks()`, which
    re-establishes the three invariants in `nn/optim.py`.

3.  Allow regrowth, and make revival cheap and safe.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from nn.module import Module, Parameter

from .criteria import Criterion
from .schedule import cosine_regrow_fraction


@dataclass
class PruneEvent:
    """One row of the pruning log, for the run report."""

    step: int
    target_sparsity: float
    achieved_sparsity: float
    n_active: int
    n_total: int
    n_pruned_now: int
    n_regrown_now: int


class Pruner:
    """Applies a sparsity schedule to a model's prunable parameters.

    Parameters
    ----------
    scope
        ``"global"`` ranks every prunable weight in the network against every
        other, letting layers end at different sparsities.  ``"layer"`` gives
        each layer the same sparsity.  ``"auto"`` picks per criterion:
        global only where the criterion's score is an estimated loss change
        (and therefore actually comparable across layers) -- see
        `Criterion.comparable_across_layers`.
    regrow_fraction
        Fraction of the *surviving* budget that may be re-allocated at each
        event: the lowest-saliency live connections are dropped and the same
        number of highest-counterfactual-gradient dead ones are revived, so the
        budget is unchanged.  0.0 disables regrowth.
    """

    def __init__(
        self,
        model: Module,
        criterion: Criterion,
        schedule,
        optimizer=None,
        prune_every: int = 100,
        scope: str = "auto",
        regrow_fraction: float = 0.0,
        regrow_end_step: Optional[int] = None,
    ):
        if scope not in ("auto", "global", "layer"):
            raise ValueError(f"scope must be auto/global/layer, got {scope!r}")
        self.model = model
        self.criterion = criterion
        self.schedule = schedule
        self.optimizer = optimizer
        self.prune_every = max(int(prune_every), 1)
        self.regrow_fraction = float(regrow_fraction)
        self.regrow_end_step = regrow_end_step
        self.events: List[PruneEvent] = []

        self.params: List[Parameter] = [p for _, p in model.prunable_parameters()]
        self.names: List[str] = [n for n, _ in model.prunable_parameters()]
        for p in self.params:
            p.ensure_mask()
        self.criterion.reset(self.params)

        if scope == "auto":
            scope = "global" if criterion.comparable_across_layers() else "layer"
        self.scope = scope

        self._sizes = [p.size for p in self.params]
        self.n_total = int(sum(self._sizes))
        self._offsets = np.cumsum([0] + self._sizes)

    # ------------------------------------------------------------- observation

    def observe(self) -> None:
        """Feed this step's gradients to the criterion.  Call after `backward`."""
        if self.criterion.stateful:
            self.criterion.observe(self.params)

    # ------------------------------------------------------------- accounting

    @property
    def n_active(self) -> int:
        return int(sum(int(p.mask.sum()) for p in self.params))

    @property
    def sparsity(self) -> float:
        return 1.0 - self.n_active / self.n_total if self.n_total else 0.0

    def is_prune_step(self, step: int) -> bool:
        """Prune on a cadence during the ramp, and always on the final step.

        The `end_step` case is not optional: the cadence will usually not land
        exactly on it, and missing it would leave the run a few tenths of a
        percent short of the requested budget.
        """
        if step == self.schedule.end_step:
            return True
        if not self.schedule.is_ramping(step):
            return False
        return (step - self.schedule.start_step) % self.prune_every == 0

    # ---------------------------------------------------------------- flatten

    def _gather(self, arrays: Sequence[np.ndarray]) -> np.ndarray:
        return np.concatenate([a.reshape(-1) for a in arrays])

    def _scatter(self, flat: np.ndarray) -> List[np.ndarray]:
        return [
            flat[self._offsets[i]:self._offsets[i + 1]].reshape(p.shape)
            for i, p in enumerate(self.params)
        ]

    # ------------------------------------------------------------------ step

    def maybe_prune(self, step: int) -> Optional[PruneEvent]:
        """Update masks if `step` is a pruning step.  Returns the event, if any."""
        if not self.is_prune_step(step):
            return None
        target = float(self.schedule.sparsity_at(step))
        return self.prune_to(target, step)

    def prune_to(self, target_sparsity: float, step: int = -1) -> PruneEvent:
        """Force the network to exactly `target_sparsity` on prunable weights."""
        regrow_f = 0.0
        if self.regrow_fraction > 0.0:
            end = self.regrow_end_step
            if end is None:
                end = self.schedule.end_step
            regrow_f = cosine_regrow_fraction(
                step, self.schedule.start_step, end, self.regrow_fraction
            )

        old_masks = [p.mask.copy() for p in self.params]

        if self.scope == "global":
            new_masks = self._select_global(target_sparsity, regrow_f)
        else:
            new_masks = self._select_per_layer(target_sparsity, regrow_f)

        for p, m in zip(self.params, new_masks):
            p.set_mask(m)
        # Re-establish "no update / no state / exact zero" for the new topology,
        # and zero out the weights that were just removed.
        if self.optimizer is not None:
            self.optimizer.sync_masks()

        pruned = sum(int(((o == 1) & (n == 0)).sum()) for o, n in zip(old_masks, new_masks))
        regrown = sum(int(((o == 0) & (n == 1)).sum()) for o, n in zip(old_masks, new_masks))
        event = PruneEvent(
            step=step,
            target_sparsity=target_sparsity,
            achieved_sparsity=self.sparsity,
            n_active=self.n_active,
            n_total=self.n_total,
            n_pruned_now=pruned,
            n_regrown_now=regrown,
        )
        self.events.append(event)
        return event

    # -------------------------------------------------------------- selection

    def _budget(self, total: int, target_sparsity: float) -> int:
        """Number of connections to keep.  At least one, to avoid a dead layer."""
        k = int(round((1.0 - target_sparsity) * total))
        return int(np.clip(k, 1, total))

    def _select_mask(
        self,
        saliency: np.ndarray,
        mask: np.ndarray,
        growth_score: np.ndarray,
        keep: int,
        regrow_f: float,
    ) -> np.ndarray:
        """Choose exactly `keep` survivors out of a flat score vector.

        Without regrowth this is simply "top-`keep` by saliency".

        With regrowth (RigL-style, Evci et al. 2020) the budget is split:
        ``keep - n_regrow`` slots go to the highest-saliency *live* connections,
        and ``n_regrow`` slots are handed to the dead connections with the
        largest counterfactual gradient |dL/dW_eff|.  That gradient is the
        first-order estimate of how fast the loss would fall if the connection
        were switched on -- which is the correct question for growth, and a
        different question from the one saliency answers for survival.

        Dead connections are stored as exact zeros, so a revived one enters with
        w = 0.  It changes the function not at all on the step it appears, which
        is what makes regrowth non-disruptive; it then has to earn its keep
        through gradient descent like any other parameter.
        """
        n = saliency.size
        live = mask.reshape(-1) == 1
        dead_idx = np.flatnonzero(~live)

        n_regrow = int(round(regrow_f * keep))
        # Cannot revive more than there are dead connections, and must leave at
        # least one slot to be filled on merit.
        n_regrow = int(min(n_regrow, dead_idx.size, max(keep - 1, 0)))

        new_mask = np.zeros(n, dtype=bool)
        if n_regrow == 0:
            # Plain top-k over everything.  Dead entries score ~0 under every
            # criterion (their weight is exactly 0), so they lose naturally.
            winners = np.argpartition(saliency, n - keep)[n - keep:]
            new_mask[winners] = True
            return new_mask

        # 1. Survivors on merit, chosen among the currently-live only.
        live_idx = np.flatnonzero(live)
        n_keep_live = keep - n_regrow
        if n_keep_live >= live_idx.size:
            new_mask[live_idx] = True
            n_regrow = keep - live_idx.size
        else:
            live_sal = saliency[live_idx]
            top = np.argpartition(live_sal, live_idx.size - n_keep_live)[live_idx.size - n_keep_live:]
            new_mask[live_idx[top]] = True

        # 2. Growth on counterfactual gradient, chosen among the currently-dead.
        if n_regrow > 0:
            dead_scores = growth_score[dead_idx]
            grow = np.argpartition(dead_scores, dead_idx.size - n_regrow)[dead_idx.size - n_regrow:]
            new_mask[dead_idx[grow]] = True

        return new_mask

    def _growth_scores(self) -> List[np.ndarray]:
        """|dL/dW_eff| per parameter -- zero if no backward has run yet."""
        out = []
        for p in self.params:
            g = p.dense_grad
            out.append(np.zeros_like(p.data) if g is None else np.abs(g))
        return out

    def _select_global(self, target_sparsity: float, regrow_f: float) -> List[np.ndarray]:
        saliency = self._gather([self.criterion.saliency(p) for p in self.params])
        mask = self._gather([p.mask for p in self.params])
        growth = self._gather(self._growth_scores())
        keep = self._budget(self.n_total, target_sparsity)
        flat = self._select_mask(saliency, mask, growth, keep, regrow_f)
        return [m.astype(p.dtype) for m, p in zip(self._scatter(flat), self.params)]

    def _select_per_layer(self, target_sparsity: float, regrow_f: float) -> List[np.ndarray]:
        growth = self._growth_scores()
        out = []
        for p, g in zip(self.params, growth):
            keep = self._budget(p.size, target_sparsity)
            m = self._select_mask(
                self.criterion.saliency(p).reshape(-1),
                p.mask,
                g.reshape(-1),
                keep,
                regrow_f,
            )
            out.append(m.reshape(p.shape).astype(p.dtype))
        return out

    # ------------------------------------------------------------- reporting

    def layer_report(self) -> List[Dict]:
        rows = []
        for name, p in zip(self.names, self.params):
            rows.append({
                "name": name,
                "shape": list(p.shape),
                "total": int(p.size),
                "active": int(p.mask.sum()),
                "sparsity": float(1.0 - p.mask.sum() / p.size),
            })
        return rows
