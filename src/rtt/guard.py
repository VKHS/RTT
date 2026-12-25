# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Ship a model update without risking the predictions you already trust.

Give :func:`serve` the class probabilities of the model you run today and of the
update you would like to use. It returns probabilities that follow the update as
far as two budgets allow:

* **row budget** ``h``: no class of any row falls below ``exp(-h)`` times its
  current probability, so no single prediction can lose more than ``h`` nats;
* **call budget** ``H``: the average loss of the call cannot rise by more than
  ``H`` nats, whatever the true labels turn out to be.

Both hold for every update, including a broken one. No labels are needed.

>>> import numpy as np
>>> from rtt import guard
>>> today = np.array([[0.70, 0.20, 0.10], [0.05, 0.90, 0.05]])
>>> update = np.array([[0.10, 0.85, 0.05], [0.05, 0.92, 0.03]])
>>> served = guard.serve(today, update, call_budget=0.10, row_budget=0.5)
>>> bool((served.probs >= np.exp(-0.5) * today - 1e-12).all())
True
>>> served.worst_case_loss_increase <= 0.10
True

:func:`audit` turns the measured losses of independent calls into a regression-rate
bound and a lower bound on the mean gain. :class:`Monitor` watches a running service
and raises an alarm when calls get worse more often than you accept. :class:`NextToken`
is the guard for a language model while it writes.

This is the output-space rule of the paper (Proposition 1(iv) and Theorem 2(i)).
It needs both predictions. The engine in ``rtt.core`` applies the same budgets
inside a network, where an admitted update needs no second rollout.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch

from .frontier import continuous_floor_frontier

__all__ = ["Audit", "Monitor", "NextToken", "Served", "audit", "floor", "serve"]
_TINY = 1e-300


@dataclass(frozen=True)
class Served:
    """Outcome of one guarded call."""

    probs: Any                         # probabilities to serve, in the type of the inputs
    fallback: bool                     # True when the current model was served unchanged
    reason: str                        # why, when fallback is True
    worst_case_loss_increase: float    # recomputed from the served output; at most the call budget
    row_damage: np.ndarray             # worst-case loss increase of each row; at most the row budget
    row_budget: np.ndarray             # budget allocated to each row

    def __repr__(self) -> str:
        state = f"fallback ({self.reason})" if self.fallback else "update admitted"
        return (f"Served({state}, worst-case loss increase {self.worst_case_loss_increase:.4g} nats, "
                f"largest row {float(self.row_damage.max()):.4g} nats)")


@dataclass(frozen=True)
class Audit:
    """Statistical summary of a frozen policy on independent calls."""

    calls: int
    regressions: int                   # calls whose loss rose by more than the tolerance
    regression_rate_upper: float       # one-sided Clopper-Pearson bound
    mean_gain: float
    mean_gain_lower: float             # betting lower confidence bound; uses only loss change <= call budget
    level: float

    def __repr__(self) -> str:
        return (f"Audit({self.calls} calls, {self.regressions} regressions, rate <= {self.regression_rate_upper:.2%}, "
                f"mean gain {self.mean_gain:.4g} (>= {self.mean_gain_lower:.4g}) nats, each at {1 - self.level:.0%})")


def _probabilities(value, logits: bool) -> torch.Tensor:
    x = torch.as_tensor(value).detach()
    x = (x.cpu() if x.device.type == "mps" else x).to(torch.float64)          # Apple GPUs have no float64
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 2:
        raise ValueError("expected a [rows, classes] array with at least two classes")
    return torch.softmax(x, 1) if logits else x


def _valid(p: torch.Tensor) -> bool:
    return bool(torch.isfinite(p).all()) and bool((p >= 0).all()) and bool(((p.sum(1) - 1).abs() <= 1e-4).all())


def _like(p: torch.Tensor, template):
    """``p`` in the type of the caller's arrays; half precision is too coarse for a floor and becomes float32."""
    if isinstance(template, torch.Tensor):
        single = template.dtype.is_floating_point and template.dtype != torch.float64
        return p.to(torch.float32 if single else torch.float64).to(template.device)
    return p.cpu().numpy()


def _row_damage(reference: torch.Tensor, served: torch.Tensor) -> torch.Tensor:
    """Largest possible loss increase of each row: max over classes of log(reference / served)."""
    return (torch.log(reference.clamp_min(_TINY)) - torch.log(served.clamp_min(_TINY))).max(1).values.clamp_min(0)


def _rows_alone(update: torch.Tensor, today: torch.Tensor, budget: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The frontier when every row may spend its whole budget: one sort instead of a search over the call."""
    ratio, order = torch.sort(update / today, dim=1)
    below = torch.nn.functional.pad(today.gather(1, order).cumsum(1), (1, 0))[:, :-1]     # today's mass of the classes with a smaller ratio
    above = update.gather(1, order).flip(1).cumsum(1).flip(1)                             # the update's mass of the others
    lift = math.exp(budget)
    held = (below + above / ratio > lift).sum(1, keepdim=True)                            # how many classes stay on their floor
    rho = above.gather(1, held) / (lift - below.gather(1, held))
    probs = torch.maximum(today, update / rho) / lift
    probs = probs / probs.sum(1, keepdim=True)
    return torch.log(today / probs).max(1).values.clamp(0, budget), probs


def floor(reference, row_budget: float):
    """Smallest probability each class may be served with under a row budget."""
    return math.exp(-row_budget) * reference


def serve(reference, update, *, call_budget: float = 0.05, row_budget: float = 1.0,
          weights=None, logits: bool = False) -> Served:
    """Follow ``update`` as far as the budgets allow, starting from ``reference``.

    Args:
        reference: ``[rows, classes]`` probabilities of the model in production.
        update: probabilities of the proposed update, for the same rows.
        call_budget: largest possible increase of the call's mean loss, in nats.
        row_budget: largest possible loss increase of any single row, in nats.
        weights: nonnegative row weights that sum to one; uniform by default.
        logits: set when both inputs are logits.

    The call budget goes where the update claims the largest gain per nat of risk
    (water-filling), and each row receives the closest distribution to the update
    that respects its floor. For a row with budget ``h`` this is
    ``max(today, update / rho) / exp(h)``, with ``rho`` such that it sums to one:
    every class keeps ``today / exp(h)``, whatever the update says. An update with NaN, infinite, negative or
    unnormalised rows is rejected for the whole call. NumPy arrays and torch
    tensors are accepted; the result has the type of ``reference``. Values are
    float64 computations checked after the fact, not a floating-point proof.
    """
    if not (math.isfinite(call_budget) and call_budget >= 0 and row_budget >= 0):
        raise ValueError("budgets must be nonnegative and the call budget finite")
    p_ref = _probabilities(reference, logits)
    p_new = _probabilities(update, logits).to(p_ref.device)
    if p_ref.shape != p_new.shape:
        raise ValueError(f"reference has shape {tuple(p_ref.shape)}, update has {tuple(p_new.shape)}")
    if not _valid(p_ref):
        raise ValueError("the reference must hold finite, normalised probabilities")
    n = p_ref.shape[0]
    if weights is None:
        w = torch.full((n,), 1.0 / n, dtype=torch.float64, device=p_ref.device)
    else:
        w = torch.as_tensor(weights, dtype=torch.float64, device=p_ref.device)
        if w.shape != (n,) or not bool(torch.isfinite(w).all()) or bool((w < 0).any()) or abs(float(w.sum()) - 1) > 1e-5:
            raise ValueError("weights must be nonnegative, one per row, and sum to one")

    def fall_back(reason: str) -> Served:
        zeros = np.zeros(n)
        return Served(_like(p_ref, reference), True, reason, 0.0, zeros, zeros)

    if not _valid(p_new):
        return fall_back("the update is not a finite, normalised distribution")
    # Two small amounts are set aside: rounding the output to the caller's type moves each log-probability
    # by up to half an ulp, and rows of the reference may sum to slightly more than one.
    today = _like(p_ref, reference)                             # what the current model serves in that type
    single = isinstance(today, torch.Tensor) and today.dtype == torch.float32
    safe = p_ref.clamp_min(_TINY)
    mass = safe.sum(1, keepdim=True)
    margin = (2 * torch.finfo(torch.float32).eps if single else 1e-12) + max(0.0, math.log(float(mass.max())))
    if call_budget <= 2 * margin or row_budget <= 2 * margin:
        return fall_back("no budget to spend")
    try:
        goal, start = p_new / p_new.sum(1, keepdim=True), safe / mass
        if call_budget >= row_budget and bool((w > 0).all()):
            h, probs = _rows_alone(goal, start, row_budget * (1 - 1e-9) - margin)
        else:
            h, probs, _, _ = continuous_floor_frontier(goal, start, w, call_budget * (1 - 1e-9) - margin, row_budget - margin)
    except (FloatingPointError, ValueError) as error:
        return fall_back(f"allocation failed: {error}")
    # Classes below single-precision range keep their current probability: no damage, no visible mass.
    probs = torch.where(p_ref < 1e-30, torch.maximum(probs, p_ref), probs)
    # Release only what a separate computation of the damage confirms.
    out = _like(probs, reference)
    damage = _row_damage(*(torch.as_tensor(p, dtype=torch.float64, device=p_ref.device) for p in (today, out)))
    total = float(w @ damage)
    if not (math.isfinite(total) and total <= call_budget and float(damage.max()) <= row_budget):
        return fall_back("the served output did not pass the budget check")
    return Served(out, False, "", total, damage.cpu().numpy(), h.cpu().numpy())


class NextToken:
    """A floor under every next token of a language model.

    Give it to ``generate`` of Hugging Face transformers, which runs the new model::

        new.generate(**inputs, logits_processor=[guard.NextToken(today, budget=0.1)])

    Every token keeps at least ``exp(-budget)`` times the probability that ``today``
    gives it after the same text. So the perplexity of any text is at most
    ``exp(budget)`` times what it is today. This holds for the probabilities returned
    here; a temperature, top-k or top-p that follows changes them.

    ``today`` is a model whose output has ``logits``, or a function from token numbers
    ``[rows, length]`` to logits. It reads the whole text again for every token; a
    function that keeps a cache saves this time. Several texts at once must have the
    same length, since padding is not hidden from ``today``.
    """

    def __init__(self, today, *, budget: float = 0.1):
        self.today, self.budget = today, budget

    def __call__(self, input_ids, scores):
        with torch.no_grad():
            before = self.today(input_ids)
        before = getattr(before, "logits", before)
        before = before[:, -1] if before.ndim == 3 else before
        before, after = (_probabilities(x, True) for x in (before, scores))
        served = serve(before, after, call_budget=self.budget, row_budget=self.budget)
        return torch.log(served.probs).to(scores.dtype).to(scores.device)


def audit(reference_loss, served_loss, *, call_budget: float, tolerance: float, level: float = 0.05) -> Audit:
    """Bounds from the mean losses of independent calls served by one frozen policy.

    ``tolerance`` is the loss increase above which a call counts as a regression.
    Fix the policy, the tolerance and the level before looking at these calls. The
    two bounds hold separately, each with probability at least ``1 - level``.
    """
    from .core.statistics import betting_ucb, clopper_pearson_upper

    before, after = np.asarray(reference_loss, dtype=np.float64), np.asarray(served_loss, dtype=np.float64)
    if before.ndim != 1 or before.shape != after.shape or not len(before):
        raise ValueError("expected two equally long one-dimensional arrays of per-call losses")
    if not (np.isfinite(before).all() and np.isfinite(after).all()):
        raise ValueError("a missing or failed call cannot be dropped from an audit")
    change = after - before
    regressions = int((change > tolerance).sum())
    return Audit(len(change), regressions, clopper_pearson_upper(regressions, len(change), level),
                 float(-change.mean()), float(-betting_ucb(change, call_budget, level)), level)


class Monitor:
    """Alarm for a running service: do calls get worse more often than ``rate``?

    Report both losses of a call when its labels arrive. A call counts as a regression when
    its loss rose by more than ``tolerance``. As long as each call, given everything before
    it, regresses with probability at most ``rate``, the chance of ever raising an alarm is
    at most ``level``, for a stream of any length and with dependent calls.

    >>> watch = Monitor(rate=0.05, tolerance=0.002, level=0.01)
    >>> any(watch.update(1.0, 0.9) for _ in range(500))          # 500 calls that improve
    False
    >>> next(n for n in range(1, 100) if watch.update(1.0, 1.1))  # from here on every call gets worse
    7

    The evidence is a mixture of likelihood ratios over the rate after the change and over
    the call at which the change happened, a nonnegative supermartingale with mean one under
    the agreed rate. The alarm is raised when it reaches ``1 / level`` (Ville's inequality).
    """

    def __init__(self, *, rate: float = 0.05, tolerance: float = 0.0, level: float = 0.05):
        if not (0 < rate < 1 and 0 < level < 1 and math.isfinite(tolerance)):
            raise ValueError("rate and level must lie between 0 and 1, and the tolerance must be finite")
        self.rate, self.tolerance, self.level = float(rate), float(tolerance), float(level)
        self.calls = self.regressions = 0
        self.alarm_at: int | None = None                                    # number of the call that raised it
        after = rate + (1 - rate) * np.array([0.05, 0.1, 0.2, 0.4, 0.8])    # rates to be detected
        self._ratio = {True: after / rate, False: (1 - after) / (1 - rate)}
        self._started = np.zeros(len(after))

    @property
    def evidence(self) -> float:
        """Factor by which the calls speak against the agreed rate; one before the first call."""
        return float(self._started.mean()) + 1.0 / (self.calls + 1)

    def update(self, reference_loss: float, served_loss: float) -> bool:
        """Report the mean loss of one call under both models. True from the alarm on."""
        change = float(served_loss) - float(reference_loss)
        if not math.isfinite(change):
            raise ValueError("a missing or failed call cannot be left out")
        worse = change > self.tolerance
        self.calls += 1
        self.regressions += worse
        # A change may start at call t with prior weight 1 / (t (t + 1)).
        # The cap keeps a long run of bad calls finite; lowering the evidence never causes a false alarm.
        self._started = np.minimum((self._started + 1.0 / (self.calls * (self.calls + 1))) * self._ratio[worse], 1e200)
        if self.alarm_at is None and self.evidence >= 1.0 / self.level:
            self.alarm_at = self.calls
        return self.alarm_at is not None

    def __repr__(self) -> str:
        state = f"alarm at call {self.alarm_at}" if self.alarm_at else "no alarm"
        return f"Monitor({state}, {self.regressions} regressions in {self.calls} calls, evidence {self.evidence:.3g})"
