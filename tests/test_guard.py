"""Budgets, fail-closed behaviour and audit numbers of the public guard API."""
import doctest
import math

import numpy as np
import pytest
import torch

from rtt import guard


def _random_case(rng):
    n, c = int(rng.integers(1, 40)), int(rng.integers(2, 12))
    concentration = [0.05, 0.5, 3.0]
    return (rng.dirichlet(np.full(c, rng.choice(concentration)), n),
            rng.dirichlet(np.full(c, rng.choice(concentration)), n))


@pytest.mark.parametrize("dtype", [np.float64, torch.float64, torch.float32])
def test_budgets_hold_for_arbitrary_updates(dtype):
    rng = np.random.default_rng(3)
    admitted = 0
    for _ in range(150):
        reference, update = _random_case(rng)
        call = float(rng.choice([1e-3, 0.05, 0.5, 3.0]))
        row = float(rng.choice([0.1, 1.0, 5.0, math.inf]))
        if dtype is not np.float64:
            reference, update = torch.tensor(reference, dtype=dtype), torch.tensor(update, dtype=dtype)
        result = guard.serve(reference, update, call_budget=call, row_budget=row)
        served = np.asarray(result.probs, dtype=np.float64)
        before = np.asarray(reference, dtype=np.float64)
        slack = 1e-6 if dtype is torch.float32 else 1e-12
        assert type(result.probs) is type(reference)
        assert (served >= math.exp(-row) * before - 1e-12).all()
        assert (served <= 1 - math.exp(-row) * (1 - before) + slack).all()          # the matching ceiling
        damage = np.log(np.maximum(before, 1e-300) / np.maximum(served, 1e-300)).max(1)
        assert damage.mean() <= call + slack and result.worst_case_loss_increase <= call
        # The bound covers every label vector, so it covers any particular one.
        labels = rng.integers(0, before.shape[1], before.shape[0])
        pick = np.arange(before.shape[0]), labels
        realised = np.log(np.maximum(before[pick], 1e-300) / np.maximum(served[pick], 1e-300)).mean()
        assert realised <= call + slack
        np.testing.assert_allclose(served.sum(1), 1.0, atol=1e-5)
        admitted += not result.fallback
    assert admitted == 150


def test_a_large_budget_serves_the_update_and_a_small_one_stays_close():
    reference, update = np.array([[0.6, 0.3, 0.1]]), np.array([[0.2, 0.3, 0.5]])
    np.testing.assert_allclose(guard.serve(reference, update, call_budget=9.0, row_budget=9.0).probs, update, atol=1e-8)
    near = guard.serve(reference, update, call_budget=1e-4, row_budget=1.0)
    assert not near.fallback and np.abs(near.probs - reference).max() < 2e-4


@pytest.mark.parametrize("broken", [np.nan, np.inf, -0.2, 0.0])
def test_a_broken_update_never_reaches_the_output(broken):
    reference = np.array([[0.6, 0.4], [0.1, 0.9]])
    update = np.array([[0.5, 0.5], [broken, 0.4]])
    result = guard.serve(reference, update)
    assert result.fallback and result.reason and result.worst_case_loss_increase == 0.0
    np.testing.assert_array_equal(result.probs, reference)


def test_logits_weights_and_invalid_inputs():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(6, 4)), rng.normal(size=(6, 4))
    softmax = lambda z: np.exp(z) / np.exp(z).sum(1, keepdims=True)  # noqa: E731
    np.testing.assert_allclose(guard.serve(a, b, logits=True).probs, guard.serve(softmax(a), softmax(b)).probs, atol=1e-9)
    weights = np.array([1.0, 0, 0, 0, 0, 0])
    only_first = guard.serve(softmax(a), softmax(b), weights=weights, call_budget=0.01)
    np.testing.assert_allclose(only_first.probs[1:], softmax(a)[1:], atol=1e-12)
    with pytest.raises(ValueError):
        guard.serve(softmax(a), softmax(b)[:5])
    with pytest.raises(ValueError):
        guard.serve(a, softmax(b))
    with pytest.raises(ValueError):
        guard.serve(softmax(a), softmax(b), call_budget=-1)


def test_audit_reproduces_the_paper_bound_for_twelve_regressions():
    change = np.where(np.arange(2048) < 12, 0.003, -0.0065)
    report = guard.audit(np.ones(2048), 1 + change, call_budget=0.05, tolerance=0.002)
    assert report.regressions == 12 and round(100 * report.regression_rate_upper, 2) == 0.95
    assert 0 < report.mean_gain_lower < report.mean_gain
    with pytest.raises(ValueError):
        guard.audit([1.0, np.nan], [1.0, 1.0], call_budget=0.05, tolerance=0.002)


def test_documented_example_runs():
    assert doctest.testmod(guard).failed == 0
