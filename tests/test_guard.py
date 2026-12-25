# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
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


def test_a_served_row_is_the_larger_of_today_and_the_scaled_update():
    generator = np.random.default_rng(5)
    today, update = generator.dirichlet(np.ones(30), 40), generator.dirichlet(np.full(30, 0.3), 40)
    update[:5] = today[:5] * np.exp(0.05 * generator.normal(size=(5, 30)))          # five updates with little to offer
    update /= update.sum(1, keepdims=True)
    served = guard.serve(today, update, call_budget=0.2, row_budget=1.0)
    raised = served.probs * np.exp(served.row_damage)[:, None]                      # this undoes the division by exp(h)
    scale = (update / raised).max(1, keepdims=True)                                 # rho
    assert np.allclose(raised, np.maximum(today, update / scale), rtol=1e-9, atol=0)
    # Water-filling: one more nat is worth the same in every row that gets some, and less in the others.
    price = np.maximum(scale * today - update, 0).sum(1)
    assert served.row_damage[:5].max() < 1e-9 < 0.05 < served.row_damage[5:].min()
    assert np.allclose(price[5:], price[5], rtol=1e-6) and price[:5].max() < price[5]


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_rows_that_share_no_budget_are_solved_like_a_call(dtype):
    """Without competition for the call budget one sort has to give what the search over the call gives."""
    generator = np.random.default_rng(9)
    for classes, spread in ((2, 1.0), (12, 0.05), (200, 0.3), (400, 3.0)):
        today, update = generator.dirichlet(np.ones(classes), 30), generator.dirichlet(np.full(classes, spread), 30)
        update[0], update[1] = today[1], today[1]                                   # row 1 has nothing to change
        update[2], update[3] = np.eye(classes)[0], np.eye(classes)[-1]              # zeros everywhere else
        today, update = (torch.tensor(x, dtype=dtype) for x in (today, update))
        for budget in (0.01, 0.1, 1.0, 6.0):
            alone = guard.serve(today, update, call_budget=budget, row_budget=budget)
            searched = guard.serve(today, update, call_budget=budget * (1 - 1e-9), row_budget=budget)
            assert not alone.fallback and not searched.fallback
            assert torch.allclose(alone.probs, searched.probs, atol=2e-6 if dtype is torch.float32 else 1e-7, rtol=0)
            assert alone.row_damage.max() <= budget and alone.worst_case_loss_increase <= budget


def test_tensors_on_an_apple_gpu():
    if not torch.backends.mps.is_available():
        pytest.skip("needs an Apple GPU")
    try:
        today, new = (torch.softmax(torch.tensor(x, device="mps"), 1) for x in ([[2.0, 0.0, 1.0]], [[0.0, 5.0, 1.0]]))
    except RuntimeError as error:
        pytest.skip(f"the GPU of this machine cannot be used: {error}")
    served = guard.serve(today, new, call_budget=0.1, row_budget=0.1)
    scores = guard.NextToken(lambda ids: torch.log(today), budget=0.1)(None, torch.log(new))
    assert served.probs.device.type == scores.device.type == "mps" and not served.fallback
    expected = guard.serve(today.cpu(), new.cpu(), call_budget=0.1, row_budget=0.1).probs
    assert torch.allclose(served.probs.cpu(), expected, atol=1e-6) and torch.allclose(scores.exp().cpu(), expected, atol=1e-5)


def test_every_next_token_of_a_language_model_keeps_its_floor():
    generator = torch.Generator().manual_seed(2)
    today, new = (3 * torch.randn(50, 50, generator=generator) for _ in range(2))   # the next token depends on the last one
    step = guard.NextToken(lambda ids: today[ids], budget=0.1)
    text, floors = torch.randint(50, (4, 1), generator=generator), []
    for _ in range(30):
        scores = step(text, new[text[:, -1]])
        before = torch.log_softmax(today[text[:, -1]], 1)
        assert scores.dtype == new.dtype and torch.allclose(scores.exp().sum(1), torch.ones(4))
        floors.append(float((before - scores).max()))
        text = torch.cat([text, torch.multinomial(scores.exp(), 1, generator=generator)], 1)
    assert max(floors) <= 0.1 + 1e-5 and max(floors) > 0.099
    unguarded = torch.log_softmax(today, 1) - torch.log_softmax(new, 1)
    assert float(unguarded.max()) > 5


def test_large_vocabulary_in_single_precision_is_not_rejected():
    """Rows of 20,000 float32 probabilities do not sum to exactly one."""
    g = torch.Generator().manual_seed(2)
    today = torch.softmax(3 * torch.randn(8, 20000, generator=g), 1)
    update = torch.softmax(torch.log(today) + torch.randn(8, 20000, generator=g), 1)
    today = today * (1 + 5e-5)
    result = guard.serve(today, update, call_budget=0.05, row_budget=0.5)
    assert not result.fallback and 0.04 < result.worst_case_loss_increase <= 0.05
    assert bool((result.probs.double() >= math.exp(-0.5) * today.double() * (1 - 1e-6)).all())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_logits_with_vanishing_classes_are_served_in_single_precision(dtype):
    """Many classes underflow in the output type, for today's model as well."""
    g = torch.Generator().manual_seed(3)
    today = (60 * torch.randn(16, 500, generator=g)).to(dtype)
    update = (today.float() + 3 * torch.randn(16, 500, generator=g)).to(dtype)
    result = guard.serve(today, update, call_budget=0.05, row_budget=0.5, logits=True)
    assert not result.fallback and result.probs.dtype == torch.float32
    before = torch.softmax(today.double(), 1).float().double()
    assert bool((result.probs.double() >= math.exp(-0.5) * before * (1 - 1e-6)).all())
    assert float(result.probs.sum(1).sub(1).abs().max()) < 1e-5


def test_monitor_evidence_is_fair_at_the_agreed_rate():
    """At the agreed rate the expected evidence after one more call equals the evidence before it."""
    rng = np.random.default_rng(5)
    for _ in range(200):
        rate = float(rng.uniform(0.005, 0.5))
        history = rng.random(int(rng.integers(0, 60))) < rng.uniform(0, 1)
        after = []
        for worse in (False, True):
            watch = guard.Monitor(rate=rate, level=0.01)
            for past in history:
                watch.update(0.0, float(past))
            before = watch.evidence
            watch.update(0.0, float(worse))
            after.append(watch.evidence)
        assert (1 - rate) * after[0] + rate * after[1] == pytest.approx(before, rel=1e-12)
        assert after[1] >= after[0]                    # so a lower rate can only shrink the expected evidence


def test_monitor_finds_a_late_change_and_stays_quiet_before_it():
    rng = np.random.default_rng(6)
    delays = []
    for _ in range(40):
        watch = guard.Monitor(rate=0.05, tolerance=0.002, level=0.01)
        assert not any(watch.update(1.0, 1.0 + 0.01 * worse) for worse in rng.random(300) < 0.01)
        while not watch.update(1.0, 1.0 + 0.01 * (rng.random() < 0.6)):
            pass
        delays.append(watch.alarm_at - 300)
        assert watch.update(1.0, 0.5) and watch.alarm_at == 300 + delays[-1]          # the alarm stays on
    assert np.median(delays) <= 20


def test_monitor_ignores_changes_inside_the_tolerance_and_rejects_missing_losses():
    watch = guard.Monitor(rate=0.05, tolerance=0.1, level=0.05)
    assert not any(watch.update(1.0, 1.05) for _ in range(200)) and watch.regressions == 0
    for value in (math.nan, math.inf):
        with pytest.raises(ValueError):
            watch.update(1.0, value)
    assert watch.calls == 200 and "no alarm" in repr(watch)
    with pytest.raises(ValueError):
        guard.Monitor(rate=0.0)


def test_monitor_evidence_stays_finite_when_a_service_stays_broken():
    watch = guard.Monitor(rate=0.01, level=0.01)
    with np.errstate(over="raise"):
        for _ in range(5000):
            watch.update(1.0, 2.0)
    assert math.isfinite(watch.evidence) and watch.alarm_at < 10
