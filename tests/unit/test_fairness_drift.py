"""Fairness drift monitoring: delayed labels, small groups, and FDR control.

The tests are written to fail if the implementation becomes *optimistic*:

* a partial window must never produce an alarm or an OK,
* a group too small to test must appear in the report rather than vanish,
* Benjamini–Hochberg must match a brute-force definition, not just "look reasonable",
* a statistically detectable but practically trivial drift must not alarm.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from omniforge.evaluation.fairness_drift import (
    AssessmentStatus,
    DriftMetric,
    FairnessDriftError,
    FairnessDriftMonitor,
    FairnessWindow,
    GroupObservation,
    WindowStatus,
    _benjamini_hochberg,
    _two_proportion_test,
    build_window,
)


def _observation(
    group: str, *, labeled: int, selected: int, positives: int | None = None,
    true_positives: int = 0, unlabeled: int = 0,
) -> GroupObservation:
    return GroupObservation(
        group=group,
        labeled=labeled,
        selected=selected,
        true_positives=true_positives,
        positives=positives if positives is not None else labeled,
        unlabeled=unlabeled,
    )


def _balanced_baseline() -> FairnessWindow:
    return build_window(
        "baseline",
        [
            _observation("a", labeled=1000, selected=300),
            _observation("b", labeled=1000, selected=300),
        ],
        observed_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


# --------------------------------------------------------------------------------------------
# Benjamini-Hochberg against a brute-force oracle
# --------------------------------------------------------------------------------------------


def test_benjamini_hochberg_matches_a_brute_force_definition() -> None:
    """BH: q_(i) = min over j>=i of (m/j) * p_(j), applied to ascending p-values."""

    def oracle(p_values: list[float]) -> list[float]:
        m = len(p_values)
        order = sorted(range(m), key=lambda i: p_values[i])
        result = [1.0] * m
        running = 1.0
        for rank in range(m, 0, -1):
            index = order[rank - 1]
            running = min(running, p_values[index] * m / rank)
            result[index] = min(1.0, running)
        return result

    rng = np.random.default_rng(2026)
    for _ in range(200):
        size = int(rng.integers(1, 12))
        values = [float(value) for value in rng.random(size)]
        produced = _benjamini_hochberg(values)
        expected = oracle(values)
        assert produced == pytest.approx(expected, abs=1e-15)
        # Adjusted p-values can only be larger than raw p-values, and are bounded by 1.
        assert all(q >= p - 1e-15 for q, p in zip(produced, values, strict=True))
        assert all(0.0 <= q <= 1.0 for q in produced)


def test_benjamini_hochberg_edge_cases() -> None:
    assert _benjamini_hochberg([]) == []
    assert _benjamini_hochberg([0.01]) == [0.01]
    # Monotone in the same order as the p-values.
    adjusted = _benjamini_hochberg([0.001, 0.02, 0.5])
    assert adjusted[0] <= adjusted[1] <= adjusted[2]


def test_two_proportion_test_agrees_with_an_independent_z_computation() -> None:
    from scipy import stats

    successes_a, total_a = 300, 1000
    successes_b, total_b = 360, 1000
    difference, p_value = _two_proportion_test(successes_a, total_a, successes_b, total_b)
    pooled = (successes_a + successes_b) / (total_a + total_b)
    variance = pooled * (1 - pooled) * (1 / total_a + 1 / total_b)
    z_score = (successes_a / total_a - successes_b / total_b) / np.sqrt(variance)
    assert difference == pytest.approx(300 / 1000 - 360 / 1000)
    assert p_value == pytest.approx(2 * stats.norm.sf(abs(z_score)))


def test_degenerate_proportions_do_not_divide_by_zero() -> None:
    assert _two_proportion_test(0, 100, 0, 100) == (0.0, 1.0)
    assert _two_proportion_test(0, 0, 10, 100) == (0.0, 1.0)


# --------------------------------------------------------------------------------------------
# Window modeling and validation
# --------------------------------------------------------------------------------------------


def test_label_coverage_is_row_weighted_not_a_mean_of_rates() -> None:
    window = build_window(
        "w1",
        [
            _observation("big", labeled=990, selected=100, unlabeled=10),   # 99%
            _observation("small", labeled=10, selected=1, unlabeled=90),    # 10%
        ],
    )
    total = 1000 + 100
    assert window.label_coverage == pytest.approx((990 + 10) / total)
    # A mean-of-rates would report 54.5%, which misrepresents the volume-weighted reality.
    assert window.label_coverage != pytest.approx((0.99 + 0.10) / 2)


def test_window_status_uses_the_coverage_floor() -> None:
    window = build_window("w", [_observation("a", labeled=90, selected=10, unlabeled=10)])
    assert window.status_for(0.95) is WindowStatus.PARTIAL
    assert window.status_for(0.85) is WindowStatus.MATURE


@pytest.mark.parametrize(
    "kwargs",
    [
        {"labeled": 10, "selected": 11},                       # select more than labeled
        {"labeled": 10, "selected": 5, "true_positives": 6},   # TPs exceed selections
        {"labeled": 10, "selected": 5, "positives": 3, "true_positives": 4},  # TPs exceed positives
        {"labeled": 10, "selected": 5, "positives": 11},        # positives exceed labeled
    ],
)
def test_incoherent_confusion_counts_are_rejected(kwargs) -> None:
    with pytest.raises(FairnessDriftError):
        GroupObservation(group="a", **kwargs)


def test_counts_must_be_non_negative_integers() -> None:
    with pytest.raises(FairnessDriftError):
        GroupObservation(group="a", labeled=-1, selected=0, true_positives=0, positives=0)
    with pytest.raises(FairnessDriftError):
        GroupObservation(group="a", labeled=1.5, selected=0, true_positives=0, positives=0)  # type: ignore[arg-type]
    with pytest.raises(FairnessDriftError):
        GroupObservation(group="", labeled=1, selected=0, true_positives=0, positives=0)


def test_window_rejects_duplicate_groups_and_bad_ids() -> None:
    with pytest.raises(FairnessDriftError):
        build_window("w", [_observation("a", labeled=1, selected=0), _observation("a", labeled=1, selected=0)])
    with pytest.raises(FairnessDriftError):
        build_window("", [_observation("a", labeled=1, selected=0)])
    with pytest.raises(FairnessDriftError):
        build_window("w", [])


def test_window_fingerprint_is_stable_and_group_order_independent() -> None:
    stamp = datetime(2026, 1, 1, tzinfo=UTC)
    left = build_window(
        "w", [_observation("a", labeled=5, selected=1), _observation("b", labeled=5, selected=2)], observed_at=stamp
    )
    right = build_window(
        "w", [_observation("b", labeled=5, selected=2), _observation("a", labeled=5, selected=1)], observed_at=stamp
    )
    assert left.fingerprint() == right.fingerprint()
    changed = build_window(
        "w", [_observation("a", labeled=5, selected=2), _observation("b", labeled=5, selected=2)], observed_at=stamp
    )
    assert changed.fingerprint() != left.fingerprint()
    # The observation timestamp is part of the identity: the same counts at a different time
    # are a different window, not a duplicate.
    later = build_window(
        "w", [_observation("a", labeled=5, selected=1), _observation("b", labeled=5, selected=2)],
        observed_at=stamp + timedelta(hours=1),
    )
    assert later.fingerprint() != left.fingerprint()


# --------------------------------------------------------------------------------------------
# Delayed labels
# --------------------------------------------------------------------------------------------


def test_partial_window_is_never_assessed_as_ok_or_alarm() -> None:
    monitor = FairnessDriftMonitor(_balanced_baseline())
    partial = monitor.observe(
        build_window(
            "w1",
            [
                _observation("a", labeled=400, selected=200, unlabeled=600),  # 40% coverage, huge "drift"
                _observation("b", labeled=400, selected=120, unlabeled=600),
            ],
        )
    )
    report = monitor.assess(partial)
    assert report.status is AssessmentStatus.INSUFFICIENT_EVIDENCE
    assert report.alarms == ()
    assert report.alarmed is False
    # The shape is still reported so an operator can see what is coming.
    assert len(report.tests) == 2
    assert all(not test.testable for test in report.tests)
    assert any("below the" in note for note in report.notes)


def test_partial_baseline_is_rejected_at_construction() -> None:
    partial_baseline = build_window(
        "baseline", [_observation("a", labeled=100, selected=50, unlabeled=900)]
    )
    with pytest.raises(FairnessDriftError, match="not adequately labeled"):
        FairnessDriftMonitor(partial_baseline)


def test_a_matured_window_with_a_real_drop_alarms() -> None:
    monitor = FairnessDriftMonitor(_balanced_baseline())
    window = monitor.observe(
        build_window(
            "w1",
            [
                _observation("a", labeled=1000, selected=300),
                _observation("b", labeled=1000, selected=180),  # 30% -> 18% is a real drop
            ],
        )
    )
    report = monitor.assess(window)
    assert report.status is AssessmentStatus.ALARM
    assert report.alarms == ("b",)
    assert report.alarmed is True


def test_no_drift_reports_ok_with_an_explicit_caveat() -> None:
    monitor = FairnessDriftMonitor(_balanced_baseline())
    window = monitor.observe(
        build_window("w1", [_observation("a", labeled=1000, selected=300), _observation("b", labeled=1000, selected=305)])
    )
    report = monitor.assess(window)
    assert report.status is AssessmentStatus.OK
    assert report.alarms == ()
    assert any("No group met" in note for note in report.notes)


# --------------------------------------------------------------------------------------------
# Small groups
# --------------------------------------------------------------------------------------------


def test_small_groups_are_reported_but_cannot_alarm() -> None:
    monitor = FairnessDriftMonitor(_balanced_baseline(), min_group_size=50)
    window = monitor.observe(
        build_window(
            "w1",
            [
                _observation("a", labeled=1000, selected=300),
                _observation("b", labeled=1000, selected=300),
                # 20 observations with a devastating apparent drop: must not alarm.
                _observation("tiny", labeled=20, selected=1),
            ],
        )
    )
    report = monitor.assess(window)
    assert "tiny" in report.suppressed_groups
    assert "tiny" not in report.alarms
    names = {test.group for test in report.tests}
    assert "tiny" in names  # present in the report, not silently dropped
    tiny = next(test for test in report.tests if test.group == "tiny")
    assert tiny.testable is False
    assert tiny.untestable_reason is not None
    assert report.status is AssessmentStatus.OK


def test_all_groups_too_small_is_insufficient_evidence_not_a_pass() -> None:
    monitor = FairnessDriftMonitor(_balanced_baseline(), min_group_size=500)
    window = monitor.observe(
        build_window("w1", [_observation("a", labeled=100, selected=30), _observation("b", labeled=100, selected=30)])
    )
    report = monitor.assess(window)
    assert report.status is AssessmentStatus.INSUFFICIENT_EVIDENCE
    assert report.alarms == ()
    assert any("insufficient evidence" in note for note in report.notes)


def test_group_missing_from_baseline_is_suppressed_not_compared() -> None:
    monitor = FairnessDriftMonitor(_balanced_baseline())
    window = monitor.observe(
        build_window(
            "w1",
            [
                _observation("a", labeled=1000, selected=300),
                _observation("b", labeled=1000, selected=300),
                _observation("newcomer", labeled=1000, selected=10),
            ],
        )
    )
    report = monitor.assess(window)
    assert "newcomer" in report.suppressed_groups
    assert "newcomer" not in report.alarms


# --------------------------------------------------------------------------------------------
# Statistical versus practical significance
# --------------------------------------------------------------------------------------------


def test_statistically_detectable_but_trivial_drift_does_not_alarm() -> None:
    """With huge n, a 0.4pp difference is significant but not operationally meaningful."""
    monitor = FairnessDriftMonitor(
        build_window("baseline", [_observation("a", labeled=200_000, selected=60_000),
                                  _observation("b", labeled=200_000, selected=60_000)]),
        practical_threshold=0.05,
    )
    window = monitor.observe(
        build_window("w1", [_observation("a", labeled=200_000, selected=60_000),
                            _observation("b", labeled=200_000, selected=59_200)])  # 0.4pp
    )
    report = monitor.assess(window)
    test = next(item for item in report.tests if item.group == "b")
    assert test.p_value < 0.05  # statistically detectable
    assert abs(test.difference) < 0.05  # practically trivial
    assert report.status is AssessmentStatus.OK


def test_many_groups_are_fdr_controlled_rather_than_tested_independently() -> None:
    """With 20 groups at alpha=0.05, uncorrected testing would alarm on noise ~64% of the time."""
    rng = np.random.default_rng(7)
    baseline_groups = [_observation(f"g{index}", labeled=2000, selected=600) for index in range(20)]
    monitor = FairnessDriftMonitor(
        build_window("baseline", baseline_groups), alpha=0.05, false_discovery_rate=0.10,
    )
    current_groups = [
        _observation(f"g{index}", labeled=2000, selected=int(rng.binomial(2000, 0.30)))
        for index in range(20)
    ]
    report = monitor.assess(monitor.observe(build_window("w1", current_groups)))
    # Every raw p-value above its own corrected q-value: the correction is applied.
    testable = [test for test in report.tests if test.testable]
    assert testable
    for test in testable:
        assert test.q_value >= test.p_value - 1e-12
    # Under pure noise, a corrected alarm should be rare; this seed produces none.
    assert report.alarms == ()


def test_reference_group_mode_compares_groups_to_one_anchor() -> None:
    monitor = FairnessDriftMonitor(_balanced_baseline(), reference_group="a", min_group_size=50)
    window = monitor.observe(
        build_window("w1", [_observation("a", labeled=1000, selected=300), _observation("b", labeled=1000, selected=150)])
    )
    report = monitor.assess(window)
    assert report.alarms == ("b",)
    test = next(item for item in report.tests if item.group == "b")
    assert test.baseline_rate == pytest.approx(0.30)  # the anchor, not b's own history
    assert test.current_rate == pytest.approx(0.15)


def test_reference_mode_with_small_anchor_is_insufficient() -> None:
    monitor = FairnessDriftMonitor(_balanced_baseline(), reference_group="a", min_group_size=2000)
    window = monitor.observe(
        build_window("w1", [_observation("a", labeled=1000, selected=300), _observation("b", labeled=1000, selected=150)])
    )
    report = monitor.assess(window)
    assert report.status is AssessmentStatus.INSUFFICIENT_EVIDENCE


def test_true_positive_rate_metric_ignores_groups_without_positives() -> None:
    baseline = build_window(
        "baseline",
        [_observation("a", labeled=500, selected=200, positives=100, true_positives=80),
         _observation("b", labeled=500, selected=200, positives=100, true_positives=80)],
    )
    monitor = FairnessDriftMonitor(baseline, metric=DriftMetric.TRUE_POSITIVE_RATE)
    window = monitor.observe(
        build_window("w1", [_observation("a", labeled=500, selected=200, positives=100, true_positives=80),
                            _observation("b", labeled=500, selected=200, positives=100, true_positives=40)])
    )
    report = monitor.assess(window)
    assert report.metric is DriftMetric.TRUE_POSITIVE_RATE
    assert report.alarms == ("b",)

    no_positives = monitor.observe(
        build_window("w2", [_observation("a", labeled=500, selected=200, positives=100, true_positives=80),
                            _observation("b", labeled=500, selected=0, positives=0, true_positives=0)])
    )
    report = monitor.assess(no_positives)
    b_test = next(test for test in report.tests if test.group == "b")
    assert b_test.testable is False  # a rate of 0/0 is undefined, not zero
    assert "b" in report.suppressed_groups


# --------------------------------------------------------------------------------------------
# Monitor state
# --------------------------------------------------------------------------------------------


def test_monitor_rejects_bad_configuration() -> None:
    with pytest.raises(FairnessDriftError):
        FairnessDriftMonitor(_balanced_baseline(), min_group_size=0)
    with pytest.raises(FairnessDriftError):
        FairnessDriftMonitor(_balanced_baseline(), min_label_coverage=1.5)
    with pytest.raises(FairnessDriftError):
        FairnessDriftMonitor(_balanced_baseline(), alpha=1.0)
    with pytest.raises(FairnessDriftError):
        FairnessDriftMonitor(_balanced_baseline(), false_discovery_rate=0.0)
    with pytest.raises(FairnessDriftError):
        FairnessDriftMonitor(_balanced_baseline(), practical_threshold=-0.1)
    with pytest.raises(FairnessDriftError):
        FairnessDriftMonitor(_balanced_baseline(), reference_group="missing")
    with pytest.raises(FairnessDriftError):
        FairnessDriftMonitor("not a window")  # type: ignore[arg-type]


def test_duplicate_and_baseline_window_ids_are_rejected() -> None:
    monitor = FairnessDriftMonitor(_balanced_baseline())
    window = build_window("w1", [_observation("a", labeled=100, selected=30), _observation("b", labeled=100, selected=30)])
    monitor.observe(window)
    with pytest.raises(FairnessDriftError, match="already observed"):
        monitor.observe(window)
    with pytest.raises(FairnessDriftError, match="baseline's id"):
        monitor.observe(build_window("baseline", [_observation("a", labeled=100, selected=30)]))
    assert len(monitor.history) == 1


def test_assess_without_observation_is_an_error() -> None:
    monitor = FairnessDriftMonitor(_balanced_baseline())
    with pytest.raises(FairnessDriftError, match="No window to assess"):
        monitor.assess()


def test_report_payload_is_json_safe_and_deterministic() -> None:
    import json

    monitor = FairnessDriftMonitor(_balanced_baseline())
    monitor.observe(
        build_window("w1", [_observation("a", labeled=1000, selected=300), _observation("b", labeled=1000, selected=180)])
    )
    first = monitor.assess().to_dict()
    second = monitor.assess().to_dict()
    assert first == second
    json.dumps(first, allow_nan=False)  # no NaN/infinity leaks into the payload
    assert first["thresholds"]["alpha"] == 0.05
    assert first["status"] in {"ok", "alarm", "insufficient_evidence"}


def test_history_retains_partial_windows_for_audit() -> None:
    monitor = FairnessDriftMonitor(_balanced_baseline())
    monitor.observe(build_window("w1", [_observation("a", labeled=100, selected=30, unlabeled=900)]))
    assert len(monitor.history) == 1
    assert monitor.history[0].label_coverage == pytest.approx(0.1)
    # Re-assessing explicitly with an earlier window is possible during backfill.
    assert monitor.assess(monitor.history[0]).status is AssessmentStatus.INSUFFICIENT_EVIDENCE


def test_windows_can_be_ordered_by_observation_time() -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    windows = [
        build_window(f"w{index}", [_observation("a", labeled=100, selected=30)], observed_at=start + timedelta(days=index))
        for index in range(3)
    ]
    assert [window.observed_at for window in windows] == sorted(window.observed_at for window in windows)
    assert all(isinstance(window, FairnessWindow) for window in windows)
