"""Fairness drift monitoring with delayed labels, small-group suppression, and FDR control.

Monitoring fairness over time is not the same as auditing it once. Three problems make the
difference, and this module handles each explicitly rather than assuming them away.

**Delayed labels.** Outcomes arrive later than predictions, so the most recent window is
almost always partially labeled. A partially-labeled window has a *biased* selection rate
(the labels that arrived first are rarely a random sample), so comparing it to a fully-matured
baseline produces confident nonsense. Each window therefore carries its label coverage, and a
window below ``min_label_coverage`` is reported as `PARTIAL` and excluded from alarms. It is
never silently treated as mature.

**Small groups.** A group with 12 rows can show a 40-point disparity by chance. Groups below
``min_group_size`` are still reported — hiding them would be worse — but they cannot fire an
alarm, and if too few groups remain testable the whole check returns
`INSUFFICIENT_EVIDENCE` rather than `OK`. *Not alarming* and *nothing to check* are different
results.

**Multiple comparisons.** Scanning G groups across multiple metrics inflates the alarm rate
far above ``alpha``. p-values are corrected with Benjamini–Hochberg across the family of
tests in one assessment, and an alarm additionally requires a practical-significance
threshold, so a statistically detectable but operationally trivial 0.4-point drift does not
page anyone.

What is *not* claimed:

* The delay process is unknown. Coverage tells you how much of the label set has arrived, not
  whether the missing labels are missing at random. A window that reaches full coverage can
  still be biased if labeling itself is selective.
* An alarm is a signal to investigate, not evidence of harm to any person, and no alarm is
  not evidence of fairness.
* Thresholds (``alpha``, ``practical_threshold``, ``min_group_size``) are policy choices, not
  statistical constants. They are recorded in every report so a decision can be attributed to
  the thresholds that produced it.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from scipy import stats

from omniforge.core.exceptions import OmniForgeError
from omniforge.core.logging import get_logger

logger = get_logger(__name__)


class FairnessDriftError(OmniForgeError):
    """Raised when fairness drift inputs are internally inconsistent."""

    default_error_code = "OmniForge-FAIRDRIFT-001"


class DriftMetric(StrEnum):
    """Which group-fairness quantity is tracked over time."""

    #: Positive selection rate. Its max-minus-min across groups is demographic parity.
    SELECTION_RATE = "selection_rate"
    #: True-positive rate among actual positives (equal opportunity).
    TRUE_POSITIVE_RATE = "true_positive_rate"


class WindowStatus(StrEnum):
    """Whether a window's labels have matured enough to be compared."""

    MATURE = "mature"
    PARTIAL = "partial"


class AssessmentStatus(StrEnum):
    """Overall outcome of a drift assessment.

    ``OK`` means "tested and no alarm fired", which is a weaker statement than "fair".
    """

    OK = "ok"
    ALARM = "alarm"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


@dataclass(frozen=True, slots=True)
class GroupObservation:
    """A group's confusion-matrix cell counts in one window.

    All counts are over *labeled* rows only, because unlabeled rows have no outcome to score.
    """

    group: str
    labeled: int
    selected: int
    true_positives: int = 0
    positives: int | None = None
    unlabeled: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.group, str) or not self.group.strip():
            raise FairnessDriftError("A group observation needs a non-empty group name.")
        if self.positives is None:
            # A caller tracking only selection rates need not supply the positive count; the
            # most conservative reading is "every labeled row could be positive".
            object.__setattr__(self, "positives", self.labeled)
        counts = {
            "labeled": self.labeled,
            "selected": self.selected,
            "true_positives": self.true_positives,
            "positives": self.positives,
            "unlabeled": self.unlabeled,
        }
        for name, value in counts.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise FairnessDriftError(
                    f"Group {self.group!r} has an invalid {name} count.",
                    context={"group": self.group, "field": name, "value": repr(value)},
                )
        if self.selected > self.labeled:
            raise FairnessDriftError(
                f"Group {self.group!r} selects more rows ({self.selected}) than it has labeled ({self.labeled})."
            )
        if self.true_positives > self.selected:
            raise FairnessDriftError(
                f"Group {self.group!r} has more true positives ({self.true_positives}) than selections ({self.selected})."
            )
        if self.positives is not None and self.true_positives > self.positives:
            raise FairnessDriftError(
                f"Group {self.group!r} has more true positives ({self.true_positives}) than actual positives ({self.positives})."
            )
        if self.positives is not None and self.positives > self.labeled:
            raise FairnessDriftError(
                f"Group {self.group!r} has more actual positives ({self.positives}) than labeled rows ({self.labeled})."
            )

    @property
    def total(self) -> int:
        return self.labeled + self.unlabeled

    @property
    def label_coverage(self) -> float:
        """Fraction of the group's rows whose outcome has arrived."""
        return 1.0 if self.total == 0 else self.labeled / self.total

    def successes_trials(self, metric: DriftMetric) -> tuple[int, int]:
        """``(successes, trials)`` for the requested metric.

        ``TRUE_POSITIVE_RATE`` is undefined for a group with no actual positives; that group
        yields ``(0, 0)`` and is treated as untestable rather than as a rate of zero.
        """
        if metric is DriftMetric.SELECTION_RATE:
            return self.selected, self.labeled
        positive_count = self.positives or 0
        return (self.true_positives, positive_count) if positive_count else (0, 0)


@dataclass(frozen=True, slots=True)
class FairnessWindow:
    """One monitoring window of group observations."""

    window_id: str
    observed_at: datetime
    groups: tuple[GroupObservation, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.window_id, str) or not self.window_id.strip():
            raise FairnessDriftError("A fairness window needs a non-empty window_id.")
        if not isinstance(self.observed_at, datetime):
            raise FairnessDriftError("A fairness window needs an observed_at datetime.")
        names = [group.group for group in self.groups]
        if len(set(names)) != len(names):
            raise FairnessDriftError(
                "A fairness window may not observe the same group twice.",
                context={"window": self.window_id, "groups": names},
            )
        if not self.groups:
            raise FairnessDriftError("A fairness window needs at least one group.")

    def group(self, name: str) -> GroupObservation | None:
        for observation in self.groups:
            if observation.group == name:
                return observation
        return None

    @property
    def label_coverage(self) -> float:
        """Row-weighted label coverage across all groups (not the mean of per-group rates)."""
        total = sum(group.total for group in self.groups)
        if total == 0:
            return 0.0
        return sum(group.labeled for group in self.groups) / total

    @property
    def status(self) -> WindowStatus:
        return WindowStatus.MATURE if self.label_coverage >= 0.0 else WindowStatus.PARTIAL

    def status_for(self, min_label_coverage: float) -> WindowStatus:
        return WindowStatus.MATURE if self.label_coverage >= min_label_coverage else WindowStatus.PARTIAL

    def fingerprint(self) -> str:
        payload = {
            "window_id": self.window_id,
            "observed_at": self.observed_at.astimezone(UTC).isoformat(),
            "groups": [
                {
                    "group": group.group,
                    "labeled": group.labeled,
                    "selected": group.selected,
                    "true_positives": group.true_positives,
                    "positives": group.positives,
                    "unlabeled": group.unlabeled,
                }
                for group in sorted(self.groups, key=lambda group: group.group)
            ],
        }
        return hashlib.sha256(
            b"omniforge-fairness-window-v1|" + json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()


def _benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Benjamini–Hochberg adjusted q-values, in input order, monotone and clamped to [0, 1]."""
    count = len(p_values)
    if count == 0:
        return []
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [1.0] * count
    running = 1.0
    for rank_from_end, index in enumerate(reversed(order), start=1):
        rank = count - rank_from_end + 1
        candidate = p_values[index] * count / rank
        running = min(running, candidate)
        adjusted[index] = min(1.0, max(0.0, running))
    return adjusted


def _two_proportion_test(success_a: int, total_a: int, success_b: int, total_b: int) -> tuple[float, float]:
    """Two-sided pooled two-proportion z-test. Returns ``(difference, p_value)``.

    Independent rows are assumed *within* a window. Clustered outcomes need the clustered
    machinery in :mod:`omniforge.evaluation.fairness`, not this test.
    """
    if total_a <= 0 or total_b <= 0:
        return 0.0, 1.0
    rate_a = success_a / total_a
    rate_b = success_b / total_b
    difference = rate_a - rate_b
    pooled = (success_a + success_b) / (total_a + total_b)
    variance = pooled * (1.0 - pooled) * (1.0 / total_a + 1.0 / total_b)
    if variance <= 0.0:
        # Both proportions are pinned at 0 or 1; no variance means no evidence of a change.
        return difference, 1.0
    z_score = difference / math.sqrt(variance)
    return difference, float(2.0 * stats.norm.sf(abs(z_score)))


@dataclass(frozen=True, slots=True)
class GroupDriftTest:
    """One group's drift test against the baseline window."""

    group: str
    metric: DriftMetric
    baseline_rate: float
    current_rate: float
    difference: float
    p_value: float
    q_value: float
    baseline_trials: int
    current_trials: int
    #: Populated when the group could not be tested; the test is then non-alarming by design.
    untestable_reason: str | None = None

    @property
    def testable(self) -> bool:
        return self.untestable_reason is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "group": self.group,
            "metric": self.metric.value,
            "baseline_rate": self.baseline_rate,
            "current_rate": self.current_rate,
            "difference": self.difference,
            "p_value": self.p_value,
            "q_value": self.q_value,
            "baseline_trials": self.baseline_trials,
            "current_trials": self.current_trials,
            "untestable_reason": self.untestable_reason,
        }


@dataclass(frozen=True, slots=True)
class FairnessDriftReport:
    """Outcome of one assessment, including everything needed to reproduce the verdict."""

    status: AssessmentStatus
    metric: DriftMetric
    baseline_window: str
    current_window: str
    tests: tuple[GroupDriftTest, ...]
    alarms: tuple[str, ...]
    suppressed_groups: tuple[str, ...]
    current_label_coverage: float
    thresholds: Mapping[str, float] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    @property
    def alarmed(self) -> bool:
        return self.status is AssessmentStatus.ALARM

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "metric": self.metric.value,
            "baseline_window": self.baseline_window,
            "current_window": self.current_window,
            "alarms": list(self.alarms),
            "suppressed_groups": list(self.suppressed_groups),
            "current_label_coverage": self.current_label_coverage,
            "thresholds": dict(sorted(self.thresholds.items())),
            "notes": list(self.notes),
            "tests": [test.to_dict() for test in self.tests],
        }


class FairnessDriftMonitor:
    """Tracks one fairness metric against a fixed baseline window across successive windows.

    Args:
        baseline: The matured window everything is compared against.
        metric: Which rate is tracked.
        min_group_size: Groups with fewer ``trials`` than this in *either* window cannot alarm.
        min_label_coverage: A window below this coverage is ``PARTIAL`` and never assessed.
        practical_threshold: Minimum absolute rate difference that can alarm, in rate units.
        alpha: Per-test significance level *before* multiple-comparison correction.
        false_discovery_rate: Target FDR for the Benjamini–Hochberg correction across tests.
        reference_group: Optional group treated as the comparison baseline. When set, each
            other group is tested against it instead of against its own history.
    """

    def __init__(
        self,
        baseline: FairnessWindow,
        *,
        metric: DriftMetric = DriftMetric.SELECTION_RATE,
        min_group_size: int = 50,
        min_label_coverage: float = 0.95,
        practical_threshold: float = 0.05,
        alpha: float = 0.05,
        false_discovery_rate: float = 0.10,
        reference_group: str | None = None,
    ) -> None:
        if not isinstance(baseline, FairnessWindow):
            raise FairnessDriftError("FairnessDriftMonitor needs a FairnessWindow baseline.")
        if min_group_size < 1:
            raise FairnessDriftError("min_group_size must be at least 1.")
        if not 0.0 <= min_label_coverage <= 1.0:
            raise FairnessDriftError("min_label_coverage must be in [0, 1].")
        if not 0.0 < alpha < 1.0:
            raise FairnessDriftError("alpha must be in (0, 1).")
        if not 0.0 < false_discovery_rate < 1.0:
            raise FairnessDriftError("false_discovery_rate must be in (0, 1).")
        if practical_threshold < 0.0:
            raise FairnessDriftError("practical_threshold must be non-negative.")
        if reference_group is not None and baseline.group(reference_group) is None:
            raise FairnessDriftError(
                f"Reference group {reference_group!r} is not present in the baseline window.",
                context={"baseline": baseline.window_id},
            )
        if baseline.label_coverage < min_label_coverage:
            # A partially-labeled baseline cannot serve as ground truth for anything.
            raise FairnessDriftError(
                "The baseline window is not adequately labeled to act as a reference.",
                suggestions=[
                    "Wait for baseline labels to mature, or lower min_label_coverage and record why.",
                ],
                context={
                    "baseline": baseline.window_id,
                    "label_coverage": baseline.label_coverage,
                    "min_label_coverage": min_label_coverage,
                },
            )
        self.baseline = baseline
        self.metric = metric
        self.min_group_size = min_group_size
        self.min_label_coverage = min_label_coverage
        self.practical_threshold = practical_threshold
        self.alpha = alpha
        self.false_discovery_rate = false_discovery_rate
        self.reference_group = reference_group
        self._history: list[FairnessWindow] = []

    @property
    def history(self) -> tuple[FairnessWindow, ...]:
        return tuple(self._history)

    def observe(self, window: FairnessWindow) -> FairnessWindow:
        """Record a window. Windows are kept even when partial, so coverage is auditable."""
        if not isinstance(window, FairnessWindow):
            raise FairnessDriftError("observe expects a FairnessWindow.")
        if window.window_id == self.baseline.window_id:
            raise FairnessDriftError(
                "A monitored window may not reuse the baseline's id.",
                context={"window_id": window.window_id},
            )
        if any(existing.window_id == window.window_id for existing in self._history):
            raise FairnessDriftError(
                f"Window {window.window_id!r} was already observed.",
                suggestions=["Window ids must be unique so a report can be reproduced."],
            )
        self._history.append(window)
        return window

    def _thresholds(self) -> dict[str, float]:
        return {
            "min_group_size": float(self.min_group_size),
            "min_label_coverage": self.min_label_coverage,
            "practical_threshold": self.practical_threshold,
            "alpha": self.alpha,
            "false_discovery_rate": self.false_discovery_rate,
        }

    def assess(self, window: FairnessWindow | None = None) -> FairnessDriftReport:
        """Assess the latest (or given) window against the baseline.

        Returns an `INSUFFICIENT_EVIDENCE` report rather than an `OK` one whenever the check
        could not actually be performed: a partial window, or fewer than two testable groups.
        """
        current = window if window is not None else (self._history[-1] if self._history else None)
        if current is None:
            raise FairnessDriftError(
                "No window to assess.",
                suggestions=["Call observe() with a window before assess()."],
            )
        if not isinstance(current, FairnessWindow):
            raise FairnessDriftError("assess expects a FairnessWindow.")

        notes: list[str] = []
        coverage = current.label_coverage
        status = current.status_for(self.min_label_coverage)
        if status is WindowStatus.PARTIAL:
            notes.append(
                f"Label coverage {coverage:.1%} is below the {self.min_label_coverage:.0%} floor, so labels "
                "are still arriving; the window is not assessed."
            )
            # Still emit per-group descriptive rates: an operator needs to see the shape.
            tests = self._describe_only(current)
            return self._report(
                AssessmentStatus.INSUFFICIENT_EVIDENCE, current, tests, (), tuple(
                    sorted(group.group for group in current.groups)
                ), coverage, notes,
            )

        tests, suppressed = self._run_tests(current)
        testable = [test for test in tests if test.testable]
        # In reference mode each group is compared against a common anchor, so a single
        # testable group is a complete comparison. In history mode a group compared only with
        # itself says nothing about disparity, which needs at least two groups.
        minimum_testable = 1 if self.reference_group is not None else 2
        if len(testable) < minimum_testable:
            notes.append(
                "Fewer than two groups are large enough to test, so no disparity comparison is possible. "
                "This is reported as insufficient evidence, not as a pass."
                if self.reference_group is None
                else "No group other than the reference is large enough to test, so no comparison is possible. "
                "This is reported as insufficient evidence, not as a pass."
            )
            return self._report(
                AssessmentStatus.INSUFFICIENT_EVIDENCE, current, tests, (), tuple(suppressed), coverage, notes,
            )

        alarms = tuple(
            test.group
            for test in testable
            if test.q_value <= self.false_discovery_rate and abs(test.difference) >= self.practical_threshold
        )
        if suppressed:
            notes.append(
                f"{len(suppressed)} group(s) fell below the {self.min_group_size}-observation minimum and "
                "cannot alarm; they are listed in suppressed_groups, not omitted."
            )
        if alarms:
            notes.append(
                f"Alarm requires both an FDR-controlled q-value <= {self.false_discovery_rate} and a "
                f"drift of at least {self.practical_threshold}; {len(alarms)} group(s) met both."
            )
        else:
            notes.append("No group met both the statistical and practical conditions for an alarm.")
        status_out = AssessmentStatus.ALARM if alarms else AssessmentStatus.OK
        if alarms:
            logger.warning("fairness_drift_alarm", window=current.window_id, groups=list(alarms))
        return self._report(status_out, current, tests, alarms, tuple(suppressed), coverage, notes)

    def _describe_only(self, window: FairnessWindow) -> tuple[GroupDriftTest, ...]:
        """Descriptive tests for a partial window: rates shown, nothing testable."""
        tests: list[GroupDriftTest] = []
        for group in sorted(window.groups, key=lambda observation: observation.group):
            baseline_group = self.baseline.group(group.group)
            successes, trials = group.successes_trials(self.metric)
            base_successes, base_trials = (
                baseline_group.successes_trials(self.metric) if baseline_group else (0, 0)
            )
            tests.append(
                GroupDriftTest(
                    group=group.group,
                    metric=self.metric,
                    baseline_rate=base_successes / base_trials if base_trials else 0.0,
                    current_rate=successes / trials if trials else 0.0,
                    difference=0.0,
                    p_value=1.0,
                    q_value=1.0,
                    baseline_trials=base_trials,
                    current_trials=trials,
                    untestable_reason="window labels have not matured",
                )
            )
        return tuple(tests)

    def _run_tests(self, window: FairnessWindow) -> tuple[tuple[GroupDriftTest, ...], list[str]]:
        """Build comparison pairs, test each, then correct across the whole family."""
        suppressed: list[str] = []
        raw: list[tuple[str, int, int, int, int, str | None]] = []

        if self.reference_group is not None:
            reference = window.group(self.reference_group)
            if reference is None:
                raise FairnessDriftError(
                    f"Reference group {self.reference_group!r} is missing from this window.",
                    context={"window": window.window_id},
                )
            ref_successes, ref_trials = reference.successes_trials(self.metric)
            if ref_trials < self.min_group_size:
                # Without a usable reference nothing can be compared at all.
                return (
                    tuple(
                        self._untestable(group, "reference group has too few observations", 0, 0, ref_trials)
                        for group in window.groups
                        if group.group != self.reference_group
                    ),
                    [self.reference_group],
                )
            for group in sorted(window.groups, key=lambda observation: observation.group):
                if group.group == self.reference_group:
                    continue
                successes, trials = group.successes_trials(self.metric)
                reason = None
                if trials < self.min_group_size:
                    reason = f"only {trials} observations, below the {self.min_group_size} minimum"
                    suppressed.append(group.group)
                raw.append((group.group, successes, trials, ref_successes, ref_trials, reason))
        else:
            for group in sorted(window.groups, key=lambda observation: observation.group):
                baseline_group = self.baseline.group(group.group)
                successes, trials = group.successes_trials(self.metric)
                if baseline_group is None:
                    suppressed.append(group.group)
                    reason = "group is absent from the baseline window, so there is no history to compare"
                    raw.append((group.group, successes, trials, 0, 0, reason))
                    continue
                base_successes, base_trials = baseline_group.successes_trials(self.metric)
                reason = None
                if trials < self.min_group_size or base_trials < self.min_group_size:
                    reason = (
                        f"fewer than {self.min_group_size} observations in "
                        f"{'baseline' if base_trials < self.min_group_size else 'current'} window"
                    )
                    suppressed.append(group.group)
                raw.append((group.group, successes, trials, base_successes, base_trials, reason))

        # Compute p-values only for testable pairs; untestable pairs are fixed at p=1.
        results: list[tuple[float, float, int, int, int, int, str | None]] = []
        for successes, trials, base_successes, base_trials, reason in (row[1:] for row in raw):
            if reason is not None:
                results.append((0.0, 1.0, successes, trials, base_successes, base_trials, reason))
                continue
            difference, p_value = _two_proportion_test(successes, trials, base_successes, base_trials)
            results.append((difference, p_value, successes, trials, base_successes, base_trials, None))

        testable_indices = [index for index, row in enumerate(results) if row[6] is None]
        q_values = _benjamini_hochberg([results[index][1] for index in testable_indices])
        q_by_index = dict(zip(testable_indices, q_values, strict=True))

        tests: list[GroupDriftTest] = []
        for index, (difference, p_value, successes, trials, base_successes, base_trials, reason) in enumerate(results):
            tests.append(
                GroupDriftTest(
                    group=raw[index][0],
                    metric=self.metric,
                    baseline_rate=base_successes / base_trials if base_trials else 0.0,
                    current_rate=successes / trials if trials else 0.0,
                    difference=difference,
                    p_value=p_value,
                    q_value=q_by_index.get(index, 1.0),
                    baseline_trials=base_trials,
                    current_trials=trials,
                    untestable_reason=reason,
                )
            )
        return tuple(tests), suppressed

    def _untestable(
        self, group: GroupObservation, reason: str, successes: int, _trials: int, reference_trials: int,
    ) -> GroupDriftTest:
        return GroupDriftTest(
            group=group.group,
            metric=self.metric,
            baseline_rate=0.0,
            current_rate=0.0,
            difference=0.0,
            p_value=1.0,
            q_value=1.0,
            baseline_trials=reference_trials,
            current_trials=group.successes_trials(self.metric)[1],
            untestable_reason=reason,
        )

    def _report(
        self,
        status: AssessmentStatus,
        current: FairnessWindow,
        tests: tuple[GroupDriftTest, ...],
        alarms: tuple[str, ...],
        suppressed: tuple[str, ...],
        coverage: float,
        notes: list[str],
    ) -> FairnessDriftReport:
        return FairnessDriftReport(
            status=status,
            metric=self.metric,
            baseline_window=self.baseline.window_id,
            current_window=current.window_id,
            tests=tests,
            alarms=alarms,
            suppressed_groups=suppressed,
            current_label_coverage=coverage,
            thresholds=self._thresholds(),
            notes=tuple(notes),
        )


def build_window(
    window_id: str,
    groups: Sequence[GroupObservation],
    *,
    observed_at: datetime | None = None,
) -> FairnessWindow:
    """Convenience constructor that stamps ``observed_at`` in UTC when omitted."""
    return FairnessWindow(
        window_id=window_id,
        observed_at=observed_at or datetime.now(UTC),
        groups=tuple(groups),
    )
