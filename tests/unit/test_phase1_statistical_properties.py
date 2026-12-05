"""Generated independent oracles for resampling and preregistered assignment."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from collections import defaultdict
from itertools import accumulate

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.stats import bootstrap, chisquare

from omniforge.core.exceptions import DataValidationError
from omniforge.evaluation.bootstrap import bca_interval, cluster_bootstrap_interval
from omniforge.experiments import ExperimentDesign, assign_arm, sample_ratio_mismatch

SEEDS = st.one_of(st.sampled_from([0, 2**32 - 1]), st.integers(0, 2**32 - 1))


@given(seed=SEEDS, n=st.integers(9, 30), scale=st.sampled_from([0.125, 1, 32]), offset=st.integers(-50, 50))
@settings(max_examples=36, derandomize=True, deadline=None)
def test_bca_row_resampling_matches_scipy_and_affine_units(seed: int, n: int, scale: float, offset: int) -> None:
    # A skewed sample of exact dyadic numbers avoids unrelated comparisons of
    # floating-point tie conventions and remains safely within MC resolution.
    sample = np.arange(n, dtype=float)**2
    draws = 1024
    confidence = 0.80
    oracle = bootstrap((sample,), np.mean, rng=np.random.default_rng(seed), n_resamples=draws,
                       confidence_level=confidence, method="BCa")
    result = bca_interval(sample, np.mean, seed=seed, draws=draws, confidence=confidence)
    transformed = bca_interval(sample * scale + offset, np.mean, seed=seed, draws=draws, confidence=confidence)
    expected = tuple(oracle.confidence_interval)
    assert (result.lower, result.upper) == pytest.approx(expected, abs=2e-11)
    assert result.estimate == pytest.approx(sample.mean())
    assert (result.draws, result.units, result.confidence_level, result.method) == (draws, n, confidence, "bca")
    assert (transformed.lower, transformed.upper) == pytest.approx(tuple(scale * v + offset for v in expected))
    assert transformed.quantile_levels == pytest.approx(result.quantile_levels)
    assert transformed.bias_correction == pytest.approx(result.bias_correction)
    assert transformed.acceleration == pytest.approx(result.acceleration)


@given(seed=SEEDS, sizes=st.lists(st.integers(1, 6), min_size=3, max_size=8), confidence=st.sampled_from([0.7, 0.8, 0.9, 0.95]))
@settings(max_examples=38, derandomize=True, deadline=None)
def test_cluster_resampling_matches_count_weighted_oracle(seed: int, sizes: list[int], confidence: float) -> None:
    groups = np.repeat(np.arange(len(sizes)), sizes)
    x = (100 * groups + np.arange(len(groups))).astype(float)
    order = np.random.default_rng(seed ^ 0x1133).permutation(len(x))
    rows = list(zip(groups[order], x[order], strict=True))
    clusters: dict[int, list[float]] = defaultdict(list)
    for label, score in rows:
        clusters[int(label)].append(float(score))
    keys = list(clusters)
    draws = 420
    draw_ids = np.random.default_rng(seed).integers(len(keys), size=(draws, len(keys)))
    expected = [sum(sum(clusters[keys[i]]) for i in draw) / sum(len(clusters[keys[i]]) for i in draw) for draw in draw_ids]
    tail = (1 - confidence) / 2
    wanted = np.quantile(expected, [tail, 1 - tail])
    original = cluster_bootstrap_interval(x[order], groups[order], np.mean, draws=draws, seed=seed, confidence=confidence)
    replicated = cluster_bootstrap_interval(np.repeat(x[order], 2), np.repeat(groups[order], 2).astype(str), np.mean,
                                           draws=draws, seed=seed, confidence=confidence)
    assert original.units == replicated.units == len(sizes)
    assert original.draws == replicated.draws == draws
    assert original.quantile_levels == pytest.approx((tail, 1 - tail))
    assert (original.lower, original.upper) == pytest.approx(tuple(wanted))
    assert (replicated.lower, replicated.upper, replicated.estimate) == pytest.approx((*wanted, np.mean(x)))


def _assignment_oracle(experiment: str, weights: list[int], unit: str, key: bytes) -> str:
    def encode(message: list[str]) -> bytes:
        return json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode()

    spec = ["omniforge-hmac-sha256-v1", experiment]
    for i, weight in enumerate(weights):
        spec.extend((f"arm-{i}", str(weight)))
    fingerprint = hashlib.sha256(encode(spec)).hexdigest()
    modulus = sum(weights)
    ceiling = (2**256 // modulus) * modulus
    for sequence in range(128):
        payload = encode(["assignment-v1", fingerprint, unit, str(sequence)])
        candidate = int(hmac.new(key, payload, hashlib.sha256).hexdigest(), 16)
        if candidate < ceiling:
            bucket = candidate % modulus
            return f"arm-{next(i for i, end in enumerate(accumulate(weights)) if end > bucket)}"
    raise AssertionError("unexpected rejection exhaustion in oracle")


@given(weights=st.lists(st.integers(1, 10**9), min_size=2, max_size=8), key=st.binary(min_size=32, max_size=48),
       seed=SEEDS)
@settings(max_examples=51, derandomize=True, deadline=None)
def test_assignment_matches_independent_protocol(weights: list[int], key: bytes, seed: int) -> None:
    for experiment, unit in [(f"trial-{seed}", 'unit:雪/"'), (f"trial-{seed}-2", f"unit-{seed}")]:
        design = ExperimentDesign(experiment, tuple((f"arm-{i}", weight) for i, weight in enumerate(weights)))
        assert assign_arm(design, key, unit) == _assignment_oracle(experiment, weights, unit, key)


@pytest.mark.parametrize("bucket", (0, 2, 3, 7, 8, 9))
def test_assignment_rejects_outside_uniform_bucket_and_handles_exact_edges(monkeypatch: pytest.MonkeyPatch, bucket: int) -> None:
    key = bytes(range(32))
    weights = [3, 5, 2]
    design = ExperimentDesign("edges", (("arm-0", 3), ("arm-1", 5), ("arm-2", 2)))
    calls: list[list[str]] = []

    def digest(secret: bytes, message: bytes, name: str) -> bytes:
        assert secret == key and name == "sha256"
        calls.append(json.loads(message))
        assert len(calls) <= 2  # fail promptly if retry never accepts
        limit = (2**256 // sum(weights)) * sum(weights)
        return (limit if len(calls) == 1 else bucket).to_bytes(32, "big")

    monkeypatch.setattr(hmac, "digest", digest)
    expected = next(i for i, end in enumerate(accumulate(weights)) if end > bucket)
    assert assign_arm(design, key, "unit") == f"arm-{expected}"
    assert [parts[-1] for parts in calls] == ["0", "1"]


@given(weights=st.lists(st.integers(1, 17), min_size=2, max_size=8), shift=st.integers(-4, 4),
       multiplier=st.integers(2, 7))
@settings(max_examples=45, derandomize=True, deadline=None)
def test_srm_matches_chisquare_under_relabeling_and_count_scaling(weights: list[int], shift: int, multiplier: int) -> None:
    names = tuple(f"arm-{i}" for i in range(len(weights)))
    design = ExperimentDesign("srm", tuple(zip(names, weights, strict=True)))
    expected = [5 * w for w in weights]  # tests the inclusive minimum whenever any weight is 1
    counts = expected[:]
    counts[0] += shift
    counts[-1] -= shift
    result = sample_ratio_mismatch(design, dict(zip(names[::-1], counts[::-1], strict=True)))
    oracle = chisquare(counts, expected)
    assert result.expected_counts == pytest.approx(expected)
    assert result.observed_counts == tuple(counts)
    assert result.arm_order == names and result.assigned == sum(counts)
    assert result.degrees_of_freedom == len(weights) - 1
    assert (result.statistic, result.p_value) == pytest.approx((oracle.statistic, oracle.pvalue), abs=1e-14)
    reversed_result = sample_ratio_mismatch(ExperimentDesign("reversed", design.allocations[::-1]),
                                            dict(zip(names, [n * multiplier for n in counts], strict=True)))
    assert reversed_result.statistic == pytest.approx(result.statistic * multiplier, abs=1e-14)
    assert math.isfinite(reversed_result.p_value)
    assert reversed_result.p_value <= result.p_value + 1e-14


@pytest.mark.parametrize("counts", [{"a": 4, "b": 5}, {"a": True, "b": 10}, {"a": 10, "b": 10, "c": 0}, {"a": 20}])
def test_srm_does_not_coerce_invalid_or_low_expected_counts(counts: dict[str, int]) -> None:
    with pytest.raises(DataValidationError):
        sample_ratio_mismatch(ExperimentDesign("srm-invalid", (("a", 1), ("b", 1))), counts)


def test_cluster_resampling_preserves_record_order_inside_each_selected_block() -> None:
    # Use an order-sensitive statistic and deliberately interleave unequal
    # clusters. A class-wide row mean cannot detect unstable sorting here.
    labels = np.resize(np.array([2, 0, 1, 0, 3]), 91)
    values = np.column_stack((np.arange(len(labels)), np.arange(len(labels)) ** 2))
    members = {label: values[labels == label].tolist() for label in dict.fromkeys(labels)}
    draws = 128
    seed = 59
    replay = np.random.default_rng(seed).integers(len(members), size=(draws, len(members)))
    level_order = list(members)
    expected_rows = iter([values.tolist(), *[[row for g in draw for row in members[level_order[g]]] for draw in replay]])

    def statistic(sample: np.ndarray) -> float:
        assert not sample.flags.writeable
        assert sample.tolist() == next(expected_rows)
        return float(sample[0, 1] + sample[-1, 0])

    result = cluster_bootstrap_interval(values, labels, statistic, confidence=0.8, draws=draws, seed=seed)
    assert result.draws == draws
    assert next(expected_rows, None) is None
