# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Candidates, slopes and uncertainty of the shared engine, for every task it serves."""
import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from rtt.adaptation import (AdaptationModules, DepthAdapter, ReferenceTailEngine, capped_simplex, coefficient_geometry,
                            confidence_roles, expected_tail_gradient, projected_direction, true_tail_gradient)
from rtt.frontier import continuous_floor_frontier
from rtt.losses import log_probabilities, unit_weights
from rtt.models import build_model
from rtt.training import slope_error, slope_error_likelihood
from test_reference_tail_engine import make_batch, settings

RING = torch.stack((torch.arange(12), (torch.arange(12) + 1) % 12))
FAMILIES = ["appnp", "gcn", "residual_tanh_mlp", "contractive_diffusion", "gin_virtual", "resnet50"]


def make_call(family, labels=False):
    """A frozen random model and one call: some nodes of a ring, table rows, molecules or images."""
    torch.manual_seed(3)
    if family == "resnet50":
        model, batch = build_model(family, 3, 4, {"pretrained": False}), make_batch(torch.randn(5, 3, 32, 32).double())
    elif family in {"contractive_diffusion", "gin_virtual"}:
        model = build_model(family, 9, 3, {"hidden": 8, "T": 2})
        source = torch.tensor([0, 1, 1, 2, 3, 4, 5, 6])
        context = {"batch": torch.tensor([0, 0, 0, 1, 1, 2, 2]), "edge_index": torch.stack((source, source[[1, 0, 3, 2, 5, 4, 7, 6]])),
                   "edge_attr": torch.zeros(8, 3, dtype=torch.long)}
        mask = torch.tensor([[1, 1, 0], [0, 1, 1], [1, 1, 1]], dtype=torch.bool)
        batch = make_batch(torch.randint(0, 2, (7, 9)), context, mask=mask, multilabel=True)
    elif family == "residual_tanh_mlp":
        model, batch = build_model(family, 5, 4, {"hidden": 8, "T": 2}), make_batch(torch.randn(9, 5).double())
    else:
        model = build_model(family, 5, 4, {"hidden": 8, "T": 3})
        batch = make_batch(torch.randn(12, 5).double(), {"edge_index": torch.cat((RING, RING.flip(0)), 1)},
                           query=torch.tensor([1, 3, 4, 6, 8, 10]))
    if labels:
        batch.labels = (torch.where(batch.mask, torch.randint(0, 2, batch.mask.shape).double(), torch.nan) if batch.multilabel
                        else torch.randint(0, 4, batch.mask.shape))
    return model.double().freeze(), batch


def make_engine(model, **overrides):
    config = settings(**{"roles": 4, "proposal_kind": "frontier", "open_first": model.T - 1, "H_plus": 0.05, "H_row": 0.4,
                         **overrides})
    modules = AdaptationModules(model, config).double()
    with torch.no_grad():
        modules.corrector[-1].weight.normal_(generator=torch.Generator().manual_seed(5))
    return ReferenceTailEngine(model, modules, config)


@pytest.mark.parametrize("family", FAMILIES)
def test_frontier_candidates_reach_the_best_prediction_of_their_budget(family):
    model, batch = make_call(family)
    engine, last = make_engine(model), model.T - 1
    with torch.no_grad():
        state, context = engine.serve(batch, {}, stop_before=last)
        candidates, *_ = engine.slope_inputs(batch, state, last, context)
        before = log_probabilities(batch.select(model.logits(state, context)), batch.multilabel)
        weights, outcomes = unit_weights(batch.mask).reshape(-1), before.shape[-1]
        for share, candidate in zip((0.4, 1.0), candidates):
            after = log_probabilities(batch.select(model.logits(state + candidate, context)), batch.multilabel)
            _, best, _, _ = continuous_floor_frontier(context["rtt_posterior"].reshape(-1, outcomes), before.exp().reshape(-1, outcomes),
                                                      weights, share * (0.999 * 0.05 - 2e-8), 0.999 * 0.4 - 2e-8)
            torch.testing.assert_close(after.exp().reshape(-1, outcomes), best, atol=1e-8, rtol=0)
            charge = float((before - after).amax(-1).reshape(-1) @ weights)
            assert 0.9 * share * 0.05 < charge < share * 0.05
        served = engine.serve(batch, {last: 0.0})
    assert served.report["mode"] == "R1" and 0.045 < served.report["call_damage_bound"] <= 0.05
    assert served.report["row_damage_max"] <= 0.4


@pytest.mark.parametrize("family", FAMILIES)
def test_pulled_back_slope_is_the_true_slope_when_the_posterior_knows_the_labels(family):
    model, batch = make_call(family, labels=True)
    known = (torch.stack((1 - batch.labels, batch.labels), -1).nan_to_num(0.5) if batch.multilabel
             else F.one_hot(batch.labels, 4)).double()
    context = dict(batch.context)
    with torch.no_grad():
        state = model.transition(model.encode(batch.x, context), 0, context)
    expected = expected_tail_gradient(model, batch, state, 1, context, known)
    torch.testing.assert_close(expected, true_tail_gradient(model, batch, state, 1, context), atol=1e-12, rtol=1e-9)
    assert expected.norm() > 0


def test_blocks_follow_confidence_and_separate_support_rows():
    log_p = torch.log(torch.tensor([[0.5, 0.5], [0.9, 0.1], [0.6, 0.4], [0.95, 0.05], [0.7, 0.3], [0.99, 0.01]]))
    everything = make_batch(torch.zeros(6, 2))
    assert confidence_roles(everything, log_p, {}, 4).tolist() == [0, 1, 0, 1, 0, 1]
    nodes = make_batch(torch.zeros(6, 2), query=torch.tensor([0, 1, 2, 3]))
    assert confidence_roles(nodes, log_p, {}, 4).tolist() == [0, 1, 0, 1, 2, 3]
    molecules = make_batch(torch.zeros(3, 9), mask=torch.tensor([[True, False], [True, True]]), multilabel=True)
    log_p = torch.log(torch.tensor([[[0.9, 0.1], [0.5, 0.5]], [[0.6, 0.4], [0.6, 0.4]]]))
    # two atoms of the first molecule, one of the second, then a virtual node for each
    assert confidence_roles(molecules, log_p, {"batch": torch.tensor([0, 0, 1])}, 4).tolist() == [1, 1, 0, 1, 0]


def test_projection_on_the_capped_simplex_is_the_nearest_point():
    generator = torch.Generator().manual_seed(1)
    points = 2 * torch.randn(200, 3, generator=generator, dtype=torch.float64)
    nearest = capped_simplex(points, 1.0)
    assert bool((nearest >= 0).all()) and float(nearest.sum(1).max()) <= 1 + 1e-12
    others = torch.rand(200, 3, generator=generator, dtype=torch.float64)
    others = others / others.sum(1, keepdim=True).clamp_min(1)
    # the angle at a projection is at least a right one, seen from any other feasible point
    assert float(((points - nearest)[:, None] * (others - nearest[:, None])).sum(-1).max()) <= 1e-12


@pytest.mark.parametrize("kappa", [0.0, 0.5, 2.0])
def test_direction_is_close_to_the_best_of_many_feasible_steps(kappa):
    generator, config = torch.Generator().manual_seed(2), settings(roles=2)
    for _ in range(20):
        slope = torch.randn(4, generator=generator, dtype=torch.float64)
        root = torch.randn(4, 4, generator=generator, dtype=torch.float64) * 0.5
        covariance, gram = root @ root.T, torch.eye(4, dtype=torch.float64)

        def objective(t):
            return t @ slope + kappa * ((t @ covariance) * t).sum(-1).sqrt() + 0.5 * config["rho_x"] / config["omega"] * (t * t).sum(-1)

        steps = torch.rand(20000, 2, 2, generator=generator, dtype=torch.float64)
        steps = (steps * (torch.rand(20000, 2, 2, generator=generator) < 0.7)).reshape(-1, 2)
        steps = capped_simplex(1.5 * steps, 1.0).reshape(-1, 4)
        best = min(0.0, float(objective(steps).min()))
        chosen, status = projected_direction(slope, covariance, gram, kappa, config)
        assert float(objective(chosen[None])[0]) <= best + 0.03 * slope.abs().max()
        assert (status == "approximate_projected_surrogate") == bool(chosen.any())


def test_error_coordinates_keep_the_size_of_an_error_and_its_likelihood():
    generator = torch.Generator().manual_seed(4)
    candidates = torch.randn(2, 10, 6, generator=generator, dtype=torch.float64)
    field, target = torch.randn(2, 10, 6, generator=generator, dtype=torch.float64)
    variance, role = torch.rand(10, generator=generator, dtype=torch.float64), torch.arange(10) % 2
    error, covariance = slope_error(candidates, field, variance, target, role, 2, units=7)
    slope, S, _ = coefficient_geometry(candidates, field, variance, role, 2)
    actual, _, _ = coefficient_geometry(candidates, target, variance, role, 2)
    size = (actual - slope) @ torch.linalg.solve(S, actual - slope)
    assert float(error @ torch.linalg.solve(covariance, error)) == pytest.approx(float(size), rel=1e-9)
    normal = torch.distributions.MultivariateNormal(torch.zeros(4, dtype=torch.float64), covariance)
    expected = -float(normal.log_prob(error)) / 4 - 0.5 * math.log(2 * math.pi)
    assert float(slope_error_likelihood(error, covariance)) == pytest.approx(expected, rel=1e-9)


def test_signed_message_and_its_gradient_equal_the_dense_formula():
    torch.manual_seed(6)
    adapter = DepthAdapter(6, settings(), seed=1).double()
    state, edge = torch.randn(20, 6).double(), torch.randint(0, 20, (2, 90))            # with repeated edges
    query, key, value = adapter.query(state), adapter.key(state), adapter.value(state)
    scores = torch.tanh((query[edge[1]] * key[edge[0]]).sum(1) / math.sqrt(query.shape[1]))
    dense = torch.zeros(20, 20).double().index_put((edge[1], edge[0]), scores, accumulate=True)
    size = torch.zeros(20).double().index_add(0, edge[1], scores.abs()).clamp_min(1e-6)
    expected, message = (dense / size[:, None]) @ value, adapter._signed_message(state, {"edge_index": edge})
    torch.testing.assert_close(message, expected)
    parameters, weight = [*adapter.value.parameters(), *adapter.query.parameters(), *adapter.key.parameters()], torch.randn(20, 6).double()
    for ours, theirs in zip(torch.autograd.grad((message * weight).sum(), parameters), torch.autograd.grad((expected * weight).sum(), parameters)):
        torch.testing.assert_close(ours, theirs)
