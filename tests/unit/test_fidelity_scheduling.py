"""Independent bracket, promotion, and proposal oracles for multi-fidelity search."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import trapezoid

from omniforge.automl import Choice, Fidelity, FloatRange, MultiFidelityScheduler, hyperband_brackets
from omniforge.automl.fidelity import FidelityJob, Strategy, _DensityProposer
from omniforge.core.exceptions import DataValidationError

_SPLIT = "0123456789abcdef" * 4


def _fidelity() -> Fidelity:
    return Fidelity("epochs", 2, 18, _SPLIT, reduction=3)


def _report(s: MultiFidelityScheduler, j: FidelityJob, loss: float) -> None:
    s.tell(j, loss, consumed_resource=j.resource, split_digest=_SPLIT)


@pytest.mark.parametrize("eta", [2, 3, 4, 6])
@pytest.mark.parametrize("depth", [0, 1, 2, 3])
def test_brackets_match_paper_formula(eta: int, depth: int) -> None:
    max_r = 35 * eta**depth
    plans = hyperband_brackets(Fidelity("trees", 35, max_r, _SPLIT, reduction=eta))
    for s, plan in zip(range(depth, -1, -1), plans, strict=True):
        assert plan.initial_trials == math.ceil((depth + 1) * eta**s / (s + 1))
        assert plan.resources == tuple(max_r // (eta ** (s - j)) for j in range(s + 1))


def test_asha_promotes_before_peers_finish_and_never_exceeds_credit() -> None:
    scheduler = MultiFidelityScheduler(
        {"model": Choice(("a", "b"))}, fidelity=_fidelity(), strategy="asha", initial_trials=9
    )
    jobs = [scheduler.ask() for _ in range(9)]
    assert all(j is not None and j.resource == 2 for j in jobs)
    assert scheduler.ask() is None and not scheduler.done
    promoted = []
    # Every third completion releases credit. Earlier promotions are not
    # revoked when later trials post even better scores.
    losses = [8, 7, 6, 5, 4, 3, 2, 1, 0]
    for i, (j, loss) in enumerate(zip(jobs, losses, strict=True), 1):
        assert j is not None
        _report(scheduler, j, loss)
        nxt = scheduler.ask()
        if i % 3:
            assert nxt is None
        else:
            assert nxt is not None
            assert nxt.trial_id == j.trial_id and nxt.parameters == j.parameters
            assert (nxt.previous_resource, nxt.resource) == (2, 6)
            promoted.append(nxt)
    for j in promoted:
        _report(scheduler, j, 10 - j.trial_id)
    j = scheduler.ask()
    assert j is not None and j.trial_id == jobs[-1].trial_id and j.resource == 18
    assert scheduler.best is None
    _report(scheduler, j, 100)  # low-fidelity scores are not pooled for the winner
    assert scheduler.done and scheduler.best.job == j


def test_hyperband_waits_for_entire_rung_and_breaks_ties_by_id() -> None:
    scheduler = MultiFidelityScheduler(
        {"rate": FloatRange(0.01, 1, log=True)}, fidelity=_fidelity(), strategy="hyperband"
    )
    first = [scheduler.ask() for _ in range(9)]
    assert len([j for j in first if j is not None and j.bracket == 0]) == 9
    for j in reversed(first[1:]):
        assert j is not None
        _report(scheduler, j, 1.0)
    other = scheduler.ask()
    assert other is not None and other.bracket == 1  # not a premature promotion
    assert first[0] is not None
    _report(scheduler, first[0], 1.0)
    winners = [scheduler.ask() for _ in range(3)]
    assert [j.trial_id for j in winners if j is not None] == [1, 2, 3]
    assert [j.resource for j in winners if j is not None] == [6, 6, 6]


@pytest.mark.parametrize("strategy", ["hyperband", "bohb"])
def test_all_rungs_match_synchronous_sorting_oracle(strategy: Strategy) -> None:
    scheduler = MultiFidelityScheduler(
        {"x": FloatRange(-1, 1), "tree": Choice((10, 20, 30))}, fidelity=_fidelity(), strategy=strategy, random_seed=82
    )
    rows = defaultdict(list)
    while (job := scheduler.ask()) is not None:
        params = dict(job.parameters)
        loss = abs(float(params["x"]) - 0.33) + 0.001 * float(params["tree"])
        rows[job.bracket, job.resource].append((loss, job.trial_id, job.parameters))
        _report(scheduler, job, loss)
    assert scheduler.done
    for plan in scheduler.brackets:
        assert len(rows[plan.index, plan.resources[0]]) == plan.initial_trials
        for r, nxt in zip(plan.resources[:-1], plan.resources[1:], strict=True):
            prev = sorted(rows[plan.index, r])
            following = sorted(rows[plan.index, nxt])
            assert prev[: len(prev) // 3] == following
    assert scheduler.best.loss == min(rec.loss for rec in scheduler.records if rec.job.resource == 18)


def test_timeouts_partial_stops_split_and_receipt_integrity() -> None:
    clock = [0.0]
    scheduler = MultiFidelityScheduler(
        {"x": Choice((1, 2))},
        fidelity=_fidelity(),
        strategy="asha",
        initial_trials=4,
        clock=lambda: clock[0],
        timeout=5.0,
    )
    one = scheduler.ask()
    two = scheduler.ask()
    three = scheduler.ask()
    assert one and two and three
    for lease, loss, resource, digest in [
        (one, 1.0, 1, _SPLIT),
        (one, 1.0, 2, "x"),
        (one, math.nan, 2, _SPLIT),
        (replace(one, trial_id=99), 1.0, 2, _SPLIT),
    ]:
        with pytest.raises(DataValidationError):
            scheduler.tell(lease, loss, consumed_resource=resource, split_digest=digest)
    assert not scheduler.records
    scheduler.stop(one, reason="failed")
    scheduler.stop(two, reason="early_stopped")
    clock[0] = 5.0
    assert scheduler.expire()[0].job == three
    with pytest.raises(DataValidationError, match="stale"):
        _report(scheduler, three, 0.0)
    four = scheduler.ask()
    assert four
    _report(scheduler, four, 1.0)
    assert scheduler.done and scheduler.best is None
    assert [x.status for x in scheduler.records] == ["failed", "early_stopped", "timed_out", "completed"]
    clock[0] = 0.0
    with pytest.raises(DataValidationError, match="monotonic"):
        scheduler.ask()


def test_mixed_kernel_integrates_and_bohb_uses_largest_eligible_resource() -> None:
    proposer = _DensityProposer({"continuous": FloatRange(0, 1), "label": Choice(("a", "b", "c"))}, 4)
    support = np.array([[0.0, 1], [0.5, 0], [1, 2]])
    grid = np.linspace(0, 1, 4001)
    bandwidth = np.array([0.04, 0.23])
    total = sum(
        trapezoid(np.exp(proposer._density(np.c_[grid, np.full(len(grid), i)], support, bandwidth)), grid)
        for i in range(3)
    )
    assert total == pytest.approx(1.0, abs=1e-8)
    vectors = {i: np.array([0.13 + 0.06 * i, 1.0]) for i in range(1, 13)}
    hi = {i: abs(i - 7) for i in range(7, 13)}
    lo = {i: float(i) for i in range(1, 7)}
    low_excluded = _DensityProposer({"continuous": FloatRange(0, 1), "label": Choice(("a", "b", "c"))}, 4)
    a, source = proposer.propose({1: lo, 9: hi}, vectors, model_based=True)
    b, other = low_excluded.propose({9: hi}, vectors, model_based=True)
    assert source == other == "density"
    np.testing.assert_array_equal(a, b)
    assert 0 <= a[0] <= 1 and int(a[1]) in (0, 1, 2)


def test_bohb_proposes_from_observations_with_repeatable_sequential_history() -> None:
    def run(strategy: Strategy) -> list[tuple[float, str]]:
        scheduler = MultiFidelityScheduler(
            {"x": FloatRange(0, 1)}, fidelity=Fidelity("samples", 3, 81, _SPLIT), strategy=strategy, random_seed=119
        )
        acquisitions = []
        while (job := scheduler.ask()) is not None:
            x = float(dict(job.parameters)["x"])
            if job.previous_resource == 0 and job.bracket == 0:
                acquisitions.append((x, job.proposal))
            _report(scheduler, job, (x - 0.2) ** 2)
        return acquisitions

    bohb = run("bohb")
    assert bohb == run("bohb")
    assert all(kind == "random" for _, kind in bohb[:4])
    chosen = [x for x, kind in bohb if kind == "density"]
    assert len(chosen) >= 8 and np.median(np.abs(np.array(chosen) - 0.2)) < 0.08
    assert all(kind == "random" for _, kind in run("hyperband"))


@pytest.mark.parametrize(
    "args",
    [("wall_time", 1, 9, _SPLIT), ("epochs", 2, 20, _SPLIT), ("trees", 1, 9, "wrong"), ("epochs", True, 9, _SPLIT)],
)
def test_fidelity_rejects_incomparable_designs(args) -> None:
    with pytest.raises(DataValidationError):
        Fidelity(*args)


def test_asha_does_not_commit_promotion_until_worker_is_available() -> None:
    scheduler = MultiFidelityScheduler({"x": Choice((1, 2))}, fidelity=_fidelity(), strategy="asha", initial_trials=9)
    first, second, third, fourth = (scheduler.ask() for _ in range(4))
    assert first is not None and second is not None and third is not None and fourth is not None
    for job, loss in zip((first, second, third, fourth), (4.0, 3.0, 2.0, 1.0), strict=True):
        _report(scheduler, job, loss)
    available = scheduler.ask()
    assert available is not None and available.trial_id == fourth.trial_id
