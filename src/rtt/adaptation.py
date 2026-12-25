# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""General reference-tail admission for graph, image, molecular and tabular models.

This backend evaluates the actual frozen continuation before and after a trial
step. It computes an exact all-class price in real arithmetic, and a label-free
finite-step remainder around a tail JVP. The slope of a step comes from the label
probabilities that a posterior head reads off the finished reference pass, pulled
back through the same frozen continuation. The backend trades additional tail
evaluations for applicability to arbitrary supplied model primitives. The native
arxiv tube backend remains in rtt.core; their runtime claims must not be conflated.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .batching import Batch
from .frontier import continuous_floor_frontier
from .losses import floor_damage, log_probabilities, supervised_loss, unit_weights
from .runtime import NUMERICAL_STATUS, Timer


def row_features(state):
    return state if state.ndim == 2 else state.mean(dim=tuple(range(2, state.ndim)))


def broadcast_rows(features, state):
    return features if state.ndim == 2 else features[(...,) + (None,) * (state.ndim - 2)].expand_as(state)


def row_norm(value):
    return value.flatten(1).double().norm(dim=1)


def trim_rows(direction, limit):
    factor = (float(limit) / row_norm(direction).clamp_min(1e-30)).clamp_max(1).to(direction)
    return direction * factor.reshape((-1,) + (1,) * (direction.ndim - 1))


class DepthAdapter(nn.Module):
    """Two-candidate hull, node weights and slope uncertainty at one intervention depth."""
    def __init__(self, channels, config, seed):
        super().__init__()
        hidden, count = config["head_hidden"], config["bank_size"]
        rank = min(16, channels)
        self.bank = nn.Parameter(torch.randn(count, channels) * 0.02)
        self.bank_weights = nn.Sequential(nn.Linear(channels, hidden), nn.Tanh(), nn.Linear(hidden, count))
        self.value = nn.Sequential(nn.Linear(channels, rank), nn.Tanh(), nn.Linear(rank, channels))
        self.query = nn.Linear(channels, min(8, channels), bias=False)
        self.key = nn.Linear(channels, min(8, channels), bias=False)
        self.sign = nn.Linear(channels, channels)
        generator = torch.Generator().manual_seed(seed)
        probes = torch.randn(config["probes"], channels, generator=generator)
        probes = F.normalize(probes, dim=1)
        self.register_buffer("probes", torch.cat((probes, -probes), dim=0))
        input_features = channels + 2 * config["probes"]
        self.variance = nn.Sequential(nn.Linear(input_features, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.node_weight = nn.Sequential(nn.Linear(input_features, hidden), nn.Tanh(), nn.Linear(hidden, 1), nn.Sigmoid())
        self.covariance_floor = config["covariance_floor"]

    def _signed_message(self, state, context):
        features = row_features(state)
        value = self.value(features)
        edge = context.get("edge_index")
        if state.ndim > 2:
            # P=I at the example level; the proposal may use spatial neighbours.
            local = F.avg_pool2d(state, 3, stride=1, padding=1) - state
            return local * broadcast_rows(torch.tanh(self.sign(features)), state)
        if edge is None or edge.numel() == 0:
            return torch.tanh(self.sign(features)) * value
        source, target = edge
        q, k = self.query(features), self.key(features)
        score = torch.tanh((q[target] * k[source]).sum(1) / math.sqrt(q.shape[1]))
        denominator = score.new_zeros(len(state)).index_add_(0, target, score.abs()).clamp_min(1e-6)
        # Edge by edge: the backward pass of torch.sparse.mm would form a dense rows x rows matrix.
        messages = (score / denominator[target])[:, None] * value[source]
        return torch.zeros_like(value).index_add(0, target, messages)

    def support_features(self, candidates):
        vectors = torch.stack([row_features(candidate) for candidate in candidates])
        support = torch.einsum("mnc,pc->mnp", vectors, self.probes).amax(dim=0).clamp_min(0)
        return support

    def candidates(self, state, context, row_trim, exported_state=None):
        features = row_features(state)
        first = broadcast_rows(torch.softmax(self.bank_weights(features), dim=1) @ self.bank, state)
        if exported_state is not None:
            if exported_state.shape != state.shape:
                raise ValueError("Exported proposal state has incompatible shape")
            first = exported_state.to(state) - state
        second = self._signed_message(state, context)
        candidates = [trim_rows(first, row_trim), trim_rows(second, row_trim)]
        inputs = torch.cat((features, self.support_features(candidates)), dim=1)
        weight = self.node_weight(inputs)
        return torch.stack([candidate * weight.reshape((-1,) + (1,) * (state.ndim - 1)) for candidate in candidates])

    def start_variance(self, value):
        """Make the untrained uncertainty the same everywhere, at a given size."""
        value, last = max(float(value), self.covariance_floor), self.variance[-1]
        with torch.no_grad():
            last.weight.zero_()
            last.bias.fill_(value + math.log(-math.expm1(-value)))          # softplus(bias) = value

    def estimate(self, state, candidates, units, pullback):
        """Slope field of every row and the variance of its error; the field is the pulled-back posterior."""
        moving = candidates.flatten(2).abs().amax(dim=(0, 2)) > 0            # the other rows have no slope to be wrong about
        features = torch.cat((row_features(state[moving]), self.support_features(candidates[:, moving])), dim=1)
        spatial_size = state[0, 0].numel() if state.ndim > 2 else 1
        variance = state.new_zeros(len(state)).masked_scatter(
            moving, F.softplus(self.variance(features)).squeeze(1) + self.covariance_floor)
        return pullback, variance / (max(1, units) * spatial_size) ** 2


class AdaptationModules(nn.Module):
    def __init__(self, model, config, *, seed=1):
        super().__init__()
        self.config = dict(config)
        first = model.T - 1 if config["open_first"] == -1 else min(config["open_first"], model.T)
        self.open_depths = list(range(first, model.T))
        self.depths = nn.ModuleDict({str(depth): DepthAdapter(model.state_channels(depth), config, seed + depth)
                                    for depth in self.open_depths})
        # One head predicts the labels for both sides of the comparison: RTT pulls its
        # probabilities back to the open depths, the one-pass corrector serves them within
        # the same budgets.
        self.corrector = nn.Sequential(nn.Linear(model.embedding_dim, config["head_hidden"]), nn.Tanh(),
                                       nn.Linear(config["head_hidden"], model.output_dim))
        self.capacity = {"posterior_parameters": sum(p.numel() for p in self.corrector.parameters()),
                         "variance_parameters": sum(p.numel() for p in self.head_parameters())}

    def posterior_logits(self, embedding, reference_logits):
        return reference_logits + self.corrector(embedding)

    def proposal_parameters(self):
        for module in self.depths.values():
            for name in ("bank", "bank_weights", "value", "query", "key", "sign", "node_weight"):
                part = getattr(module, name)
                if isinstance(part, nn.Parameter):
                    yield part
                else:
                    yield from part.parameters()

    def head_parameters(self):
        for module in self.depths.values():
            yield from module.variance.parameters()


def confidence_roles(batch, log_p, context, roles):
    """Blocks of state rows that admission scales separately.

    Rows are grouped by the confidence of the reference, in equal parts of the scored items;
    rows that only support others form groups of their own. The groups use no label.
    ``log_p`` covers every node of a graph, or every item of any other task.
    """
    confidence, half = log_p.amax(-1), max(1, roles // 2)
    if batch.multilabel:
        confidence = (confidence * batch.mask).sum(1) / batch.mask.sum(1).clamp_min(1)
    scored = confidence if batch.query is None else confidence[batch.query]
    edges = torch.quantile(scored, torch.arange(1, half).to(scored) / half) if half > 1 else scored[:0]
    group = torch.bucketize(confidence, edges)
    if batch.query is not None:
        support = torch.ones_like(group)
        support[batch.query] = 0
        return group + half * support
    membership = context.get("batch")
    # Atoms follow their molecule; a virtual node is a further row for each molecule.
    return group if membership is None else torch.cat((group[membership], group))


def coefficient_geometry(candidates, field, variance, role, roles):
    count, rows = candidates.shape[:2]
    flat = candidates.flatten(2).double()
    f = field.flatten(1).double()
    row_gram = torch.einsum("mnd,pnd->nmp", flat, flat)
    row_slope = torch.einsum("mnd,nd->nm", flat, f)
    slope = field.new_zeros((roles, count), dtype=torch.float64).index_add_(0, role, row_slope)
    gram_blocks = field.new_zeros((roles, count, count), dtype=torch.float64).index_add_(0, role, row_gram)
    covariance_blocks = torch.zeros_like(gram_blocks).index_add_(0, role, row_gram * variance.double()[:, None, None])
    gram = torch.block_diag(*gram_blocks.unbind(0))
    covariance = torch.block_diag(*covariance_blocks.unbind(0))
    return slope.flatten(), covariance, gram


def physical_step(coefficients, candidates, role):
    factors = coefficients.reshape(-1, candidates.shape[0])[role].T
    factors = factors.reshape(factors.shape + (1,) * (candidates.ndim - 2))
    return (candidates * factors.to(candidates)).sum(dim=0)


def capped_simplex(t, cap):
    """Euclidean projection of every row onto {t >= 0, sum(t) <= cap}."""
    ordered = t.sort(dim=1, descending=True).values
    excess = (ordered.cumsum(1) - cap) / torch.arange(1, t.shape[1] + 1).to(t)
    threshold = excess.gather(1, (ordered > excess).sum(1, keepdim=True) - 1)
    positive = t.clamp_min(0)
    return torch.where(positive.sum(1, keepdim=True) > cap, (t - threshold).clamp_min(0), positive)


def projected_direction(slope, covariance, gram, kappa, config):
    """Projected convex surrogate solve; exact nonlinear predicates follow it.

    It starts from the best vertex of the candidate hull, which is optimal for known
    slopes, and lets the uncertainty move the solution from there.
    """
    if math.isnan(kappa) or kappa < 0:
        raise ValueError("Uncertainty radii must be nonnegative; positive infinity closes admission")
    if not math.isfinite(kappa) or slope.numel() == 0 or not bool((slope < 0).any()):
        return torch.zeros_like(slope), "zero_or_infinite_radius"
    cap, blocks = config["coefficient_cap"], slope.reshape(config["roles"], -1)
    smallest, chosen = blocks.min(dim=1, keepdim=True)
    t = torch.zeros_like(blocks).scatter(1, chosen, torch.where(smallest < 0, cap, 0.0).to(slope)).flatten()
    best, best_value = torch.zeros_like(slope), 0.0
    regularizer = config["rho_x"] / config["omega"]
    for iteration in range(config["solver_steps"] + 1):
        spread, curvature = covariance @ t, regularizer * (gram @ t)
        norm = torch.sqrt((t @ spread).clamp_min(0))
        objective = slope @ t + kappa * norm + 0.5 * (t @ curvature)
        if torch.isfinite(objective) and float(objective) < best_value:
            best, best_value = t, float(objective)
        gradient = slope + kappa * spread / norm.clamp_min(1e-300) + curvature
        step = 0.5 * cap / math.sqrt(iteration + 1) / gradient.abs().max().clamp_min(1e-300)
        t = capped_simplex((t - step * gradient).reshape_as(blocks), cap).flatten()
    return best, "approximate_projected_surrogate" if best_value < 0 else "zero_no_robust_descent"


def tail_logits(model, batch, state, next_depth, context):
    return batch.select(model.tail(state, next_depth, context))


def true_tail_gradient(model, batch, state, next_depth, context):
    with torch.enable_grad():
        variable = state.detach().requires_grad_(True)
        logits = tail_logits(model, batch, variable, next_depth, context)
        loss = supervised_loss(logits, batch.labels, batch.multilabel, batch.mask)
        return torch.autograd.grad(loss, variable)[0].detach()


def expected_tail_gradient(model, batch, state, next_depth, context, posterior):
    """Gradient of the call loss expected under predicted label probabilities; it needs no label."""
    with torch.enable_grad():
        variable = state.detach().requires_grad_(True)
        log_p = log_probabilities(tail_logits(model, batch, variable, next_depth, context), batch.multilabel)
        loss = -((posterior * log_p).sum(-1) * unit_weights(batch.mask, state.device)).sum()
        return torch.autograd.grad(loss, variable)[0].detach()


@dataclass
class ReferencePass:
    state: torch.Tensor
    logits: torch.Tensor
    posterior: torch.Tensor
    embedding: torch.Tensor
    context: dict
    first: int                  # the first open depth, and the state there
    prefix: torch.Tensor


@dataclass
class CallResult:
    logits: torch.Tensor
    reference_logits: torch.Tensor
    state: torch.Tensor
    reference_state: torch.Tensor
    context: dict
    report: dict


class ReferenceTailEngine:
    def __init__(self, model, modules, config):
        self.model, self.modules, self.config = model, modules, dict(config)

    def reference(self, batch):
        """The complete unmodified pass, with the label posterior read off its end."""
        model, context = self.model, dict(batch.context)
        first, prefix = min(self.modules.open_depths, default=model.T - 1), None
        with torch.no_grad():
            state = model.encode(batch.x, context)
            for depth in range(model.T):
                state = model.transition(state, depth, context)
                prefix = state if depth == first else prefix
            every = model.logits(state, context)
            logits = batch.select(every)
            if not bool(torch.isfinite(logits).all()):
                raise FloatingPointError("The incumbent produced nonfinite logits; fallback is unavailable")
            embedding = batch.select(model.embedding(state, context))
            posterior = log_probabilities(self.modules.posterior_logits(embedding, logits), batch.multilabel).exp()
            roles = confidence_roles(batch, log_probabilities(every, batch.multilabel), context, self.config["roles"])
        context["rtt_posterior"], context["rtt_roles"] = posterior, roles[:len(state)]
        return ReferencePass(state, logits, posterior, embedding, context, first, prefix)

    def frontier_candidates(self, batch, state, context, shares=(0.4, 1.0)):
        """Changes of the last state that reach the best predictions inside the remaining budgets.

        Theorem 2(i) gives the best prediction for a budget in closed form. The readout is
        affine in a pooled state, so the smallest state change that produces this prediction
        solves a linear system. The candidates belong to the given shares of the call budget.
        """
        call, rows = context["rtt_budget"]
        margin = self.config["budget_margin"]
        with torch.no_grad():
            log_p = log_probabilities(batch.select(self.model.logits(state, context)), batch.multilabel)
            units, outcomes = batch.mask.shape, log_p.shape[-1]
            weights = unit_weights(batch.mask, state.device).reshape(-1)
            readout = (self.model.readout.weight / self.model.temperature).double()
            if not batch.multilabel:
                readout = readout - readout.mean(0)              # softmax ignores a shift of all logits
            inverse = torch.linalg.pinv(readout)
        ones, spread = self._pooling(batch, state, context)
        candidates = []
        for share in shares:
            budget, caps = share * max(0.0, 0.999 * call - 2 * margin), (0.999 * rows - 2 * margin).clamp_min(0)
            _, best, _, _ = continuous_floor_frontier(context["rtt_posterior"].reshape(-1, outcomes), log_p.exp().reshape(-1, outcomes),
                                                      weights, budget, caps.reshape(-1))
            change = best.log().reshape(log_p.shape) - log_p
            change = change[..., 1] - change[..., 0] if batch.multilabel else change - change.mean(-1, keepdim=True)
            embedding = (change.reshape(units[0], -1) @ inverse.T).to(state)
            candidates.append(spread(embedding / ones))
        return torch.stack(candidates)

    def _pooling(self, batch, state, context):
        """The linear map from the last state to the scored embeddings: its row weights and its transpose."""
        with torch.enable_grad():
            variable = state.detach().requires_grad_(True)
            embedding = batch.select(self.model.embedding(variable, context))

        def spread(value):
            return torch.autograd.grad(embedding, variable, value, retain_graph=True)[0]

        with torch.no_grad():
            ones = batch.select(self.model.embedding(spread(torch.ones_like(embedding)), context))
        return ones, spread

    def slope_inputs(self, batch, state, depth, context):
        """Candidates, estimated slope field, variance and roles of one open depth, without labels."""
        module = self.modules.depths[str(depth)]
        with torch.no_grad():
            if self.config["proposal_kind"] == "frontier" and depth == self.model.T - 1:
                candidates = self.frontier_candidates(batch, state, context)
            else:
                exported = context.get("rtt_exported_states", {}).get(depth)
                candidates = module.candidates(state, context, self.config["row_trim"], exported)
        pullback = expected_tail_gradient(self.model, batch, state, depth + 1, context, context["rtt_posterior"])
        field, variance = module.estimate(state, candidates, batch.units, pullback)
        return candidates, field, variance, context["rtt_roles"]

    def _step(self, batch, state, depth, context, kappa, remaining_call, remaining_rows, open_left):
        config, model = self.config, self.model
        with torch.no_grad():
            candidates, field, variance, role = self.slope_inputs(batch, state, depth, context)
            slope, covariance, gram = coefficient_geometry(candidates, field, variance, role, config["roles"])
            coefficients, solver_status = projected_direction(slope, covariance, gram, kappa, config)
        if not bool(coefficients.any()):
            return state, None, {"depth": depth, "status": solver_status}
        weights = unit_weights(batch.mask, state.device)
        price_budget = max(0.0, remaining_call) / max(1, open_left)
        margin = config["budget_margin"]
        with torch.no_grad():
            before = tail_logits(model, batch, state, depth + 1, context)
            before_log = log_probabilities(before, batch.multilabel)
        for trial in range(config["line_search_steps"]):
            t = coefficients * (0.5 ** trial)
            displacement = physical_step(t, candidates, role)
            ideal_displacement = displacement
            proposed = state + displacement
            # The actual rounded displacement is used in the finite-step JVP.
            displacement = proposed - state
            with torch.no_grad():
                after = tail_logits(model, batch, proposed, depth + 1, context)
                after_log = log_probabilities(after, batch.multilabel)
                per_unit = (before_log - after_log).amax(-1).clamp_min(0)
                charge = float((per_unit * weights).sum())
            if not math.isfinite(charge) or charge > max(0.0, price_budget - margin):
                continue
            if bool((per_unit[batch.mask] > remaining_rows[batch.mask] - margin).any()):
                continue
            def log_tail(variable):
                return log_probabilities(tail_logits(model, batch, variable, depth + 1, context), batch.multilabel)
            with torch.enable_grad():
                _, tangent = torch.autograd.functional.jvp(log_tail, state.detach(), displacement.detach(),
                                                          create_graph=False, strict=False)
            # For every possible label: loss change <= true linear slope + this
            # measured, label-independent remainder. No smoothness assumption is
            # substituted for a crossed ReLU kink.
            remainder = float((((before_log - after_log + tangent).amax(-1)).clamp_min(0) * weights).sum())
            uncertainty = kappa * math.sqrt(max(0.0, float(t @ covariance @ t)))
            regularizer = config["rho_x"] * float(displacement.double().square().sum()) / 2
            phi = float(slope @ t) + uncertainty + (remainder + regularizer) / config["omega"]
            if math.isfinite(phi) and phi <= -margin:
                return proposed.detach(), per_unit.detach(), {
                    "depth": depth, "status": "ADMITTED", "charge": charge, "remainder": remainder,
                    "robust_model": phi, "uncertainty": uncertainty, "scale": 0.5 ** trial,
                    "solver": solver_status, "row_step_max": float(row_norm(displacement).max()),
                    "addition_rounding_residual_norm": float((displacement - ideal_displacement).double().norm()),
                }
        return state, None, {"depth": depth, "status": "NO_FEASIBLE_DESCENT", "solver": solver_status}

    def serve(self, batch: Batch, radii, *, budget=None, stop_before=None, observer=None):
        if batch.labels is not None:
            raise ValueError("Online admission accepts only batch.unlabeled(); labels belong to offline training/audit")
        model, config = self.model, self.config
        H_plus = config["H_plus"] if budget is None else float(budget)
        if not math.isfinite(H_plus) or H_plus < 0:
            raise ValueError("The call budget must be finite and nonnegative")
        model.eval()
        self.modules.eval()
        accepted, steps = 0, []
        row_spend = torch.zeros_like(batch.mask, dtype=torch.float64)
        with Timer(batch.device) as timer:
            exported, proposal_report = {}, None
            if config.get("proposal_kind", "native") == "tent":
                from .tent import TentProposal
                proposal = TentProposal(model, learning_rate=config.get("tent_lr", 0.001), steps=config.get("tent_steps", 1))
                exported = proposal.prepare(batch)
                proposal_report = proposal.report
            unmodified = self.reference(batch)
            reference, state, context = unmodified.logits, unmodified.prefix, unmodified.context
            context["rtt_exported_states"] = exported
            spent = 0.0
            # Both runs agree before the first open depth, so the adapted one starts there.
            for depth in range(unmodified.first, model.T):
                if depth > unmodified.first:
                    with torch.no_grad():
                        state = model.transition(state, depth, context).detach()
                context["rtt_budget"] = (H_plus - spent, config["H_row"] - row_spend)
                if depth == stop_before:
                    if observer is not None:
                        observer(state, depth, context)
                    return state, context
                if depth not in self.modules.open_depths or H_plus <= 0:
                    continue
                if observer is not None:
                    observer(state, depth, context)
                kappa = float(radii.get(depth, radii.get(str(depth), float("inf"))))
                if math.isnan(kappa) or kappa < 0:
                    raise ValueError("Uncertainty radii must be nonnegative")
                state, per_unit, record = self._step(
                    batch, state, depth, context, kappa, H_plus - spent, config["H_row"] - row_spend,
                    sum(d >= depth for d in self.modules.open_depths))
                steps.append(record)
                if per_unit is not None:
                    row_spend += per_unit
                    spent += record["charge"]
                    accepted += 1
            with torch.no_grad():
                logits = batch.select(model.logits(state, context))
                damage, row_damage, _, _ = floor_damage(reference, logits, batch.mask, batch.multilabel)
                consistent = bool(torch.isfinite(logits).all())
                passed = consistent and float(damage) <= H_plus and bool((row_damage[batch.mask] <= config["H_row"]).all())
                passed = passed and spent <= H_plus and bool((row_spend[batch.mask] <= config["H_row"]).all())
                passed = passed and all(row.get("robust_model", -1) <= 0 for row in steps)
                if not passed:
                    logits, state, mode = reference.clone(), unmodified.state, "F"
                    damage = damage.new_zeros(())
                    row_damage = torch.zeros_like(row_damage)
                else:
                    mode = "R1" if accepted else "NO_STEP"
        report = {"mode": mode, "accepted_steps": accepted if passed else 0,
                  "attempted_accepted_steps": accepted, "steps": steps,
                  "call_damage_bound": float(damage), "row_damage_max": float(row_damage[batch.mask].max()),
                  "sum_tail_charges": spent, "H_plus": H_plus, "H_row": config["H_row"],
                  "checker_passed_before_fallback": passed, "labels_supplied": False,
                  "endpoint_checked": True,
                  "backend": "exact_reference_tail", "separate_full_reference_count": 1,
                  "latency_seconds": timer.seconds, "numerical_status": NUMERICAL_STATUS,
                  "proposal": proposal_report}
        return CallResult(logits.detach(), reference.detach(), state.detach(), unmodified.state.detach(), context, report)
