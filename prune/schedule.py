"""Sparsity schedules: *when* connections are removed, and how fast.

The schedule is a function from training step to target sparsity.  Three phases:

    [0, start)            warm-up: dense training, no pruning
    [start, end)          ramp: sparsity climbs to the target
    [end, total)          fine-tune: mask frozen, weights keep training

Both boundaries earn their place, and the fine-tune tail is the one people
forget.  Every pruning event is a discrete jump in the function being optimised;
the surviving weights need gradient steps afterwards to re-fit around the hole.
If pruning is still happening at the last step, the final weights have never
been trained against the final topology, and that alone costs a couple of points
of accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CubicSchedule:
    """Zhu & Gupta (2017) cubic sparsity ramp.

        s(t) = s_f * (1 - (1 - u)^3),      u = (t - start) / (end - start)

    clamped to 0 before `start` and to s_f after `end`.

    Why cubic rather than linear
    ----------------------------
    Differentiate: ds/du = 3 s_f (1 - u)^2.  The rate is maximal at the start of
    the ramp and decays to zero at the end.  That matches the shape of the
    problem.  Saliency distributions in a trained-ish network are heavy-tailed
    near zero -- the first half of the weights you remove are genuinely inert
    and cost almost nothing, so there is no reason to spend training steps
    removing them slowly.  The last few percent are drawn from an increasingly
    load-bearing pool, where each removal does real damage and the network needs
    recovery steps in between.  A linear schedule spends its budget the wrong
    way round: too slow when pruning is free, too fast when it is expensive.

    The cubic also front-loads the topology changes into the part of training
    where the weights are still plastic, leaving the late, low-learning-rate
    phase to converge against a nearly-fixed mask.

    Trade-off versus one-shot pruning
    ---------------------------------
    One-shot (prune everything at `end == start`) is strictly a special case
    here, and it is available via `OneShotSchedule` for the Part 4 comparison.
    It is cheaper -- no repeated saliency bookkeeping -- and at low sparsity it
    is nearly as good.  It falls apart at high sparsity because it gives the
    network no opportunity to route around a removed connection: a gradual
    schedule lets the surviving weights absorb the function that the removed
    ones were computing, one small increment at a time, and that redistribution
    is most of why gradual beats one-shot at 90%+.
    """

    final_sparsity: float
    start_step: int
    end_step: int
    initial_sparsity: float = 0.0

    def __post_init__(self):
        if not 0.0 <= self.final_sparsity < 1.0:
            raise ValueError(f"final_sparsity must be in [0, 1), got {self.final_sparsity}")
        if self.end_step < self.start_step:
            raise ValueError("end_step must not precede start_step")

    def sparsity_at(self, step: int) -> float:
        if step < self.start_step:
            return self.initial_sparsity
        if step >= self.end_step:
            return self.final_sparsity
        span = self.end_step - self.start_step
        if span <= 0:
            return self.final_sparsity
        u = (step - self.start_step) / span
        span_s = self.final_sparsity - self.initial_sparsity
        return self.initial_sparsity + span_s * (1.0 - (1.0 - u) ** 3)

    def is_ramping(self, step: int) -> bool:
        return self.start_step <= step < self.end_step


@dataclass(frozen=True)
class LinearSchedule:
    """Linear ramp, kept for the schedule-shape ablation."""

    final_sparsity: float
    start_step: int
    end_step: int
    initial_sparsity: float = 0.0

    def sparsity_at(self, step: int) -> float:
        if step < self.start_step:
            return self.initial_sparsity
        if step >= self.end_step:
            return self.final_sparsity
        span = max(self.end_step - self.start_step, 1)
        u = (step - self.start_step) / span
        return self.initial_sparsity + (self.final_sparsity - self.initial_sparsity) * u

    def is_ramping(self, step: int) -> bool:
        return self.start_step <= step < self.end_step


@dataclass(frozen=True)
class OneShotSchedule:
    """Everything removed in a single event at `at_step`.

    The weaker answer, included so Part 4 can quantify *how much* weaker rather
    than assert it.
    """

    final_sparsity: float
    at_step: int

    @property
    def start_step(self) -> int:
        return self.at_step

    @property
    def end_step(self) -> int:
        # Deliberately `at_step`, not `at_step + 1`.  `Pruner.is_prune_step`
        # always fires on `end_step` (so a cadence that does not divide the ramp
        # evenly still reaches the exact budget).  With `end_step = at_step + 1`
        # this schedule therefore fired twice, at `at_step` and again at
        # `at_step + 1` -- reaching the same sparsity both times, but re-ranking
        # and swapping a few connections on the second pass.  Harmless to the
        # budget, but it made "one-shot" a two-event schedule, which is not what
        # the ablation is supposed to be measuring.
        return self.at_step

    def sparsity_at(self, step: int) -> float:
        return self.final_sparsity if step >= self.at_step else 0.0

    def is_ramping(self, step: int) -> bool:
        # Empty half-open interval [at_step, at_step); `is_prune_step`'s
        # end_step branch is what fires this schedule, exactly once.
        return False


def cosine_regrow_fraction(step: int, start: int, end: int, initial: float) -> float:
    """Regrowth fraction, annealed to exactly zero by `end`.

        f(t) = initial * 0.5 * (1 + cos(pi * u))

    Regrowth has to stop before training does.  Every revived connection enters
    at zero and needs steps to become useful; one revived in the final hundred
    steps is strictly worse than the one it displaced, because it contributes
    nothing yet and the displaced weight contributed something.  Annealing to
    zero freezes the topology while there is still time to converge into it, and
    it is what keeps the sparsity--accuracy curve from being noisy at the top
    end.
    """
    if step < start or step >= end or initial <= 0.0:
        return 0.0
    import math

    u = (step - start) / max(end - start, 1)
    return initial * 0.5 * (1.0 + math.cos(math.pi * u))


SCHEDULES = {
    "cubic": CubicSchedule,
    "linear": LinearSchedule,
    "oneshot": OneShotSchedule,
}
