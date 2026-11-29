"""Run fixed-seed HL coverage and ADWIN sensitivity replays on the imported tree."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

import omniforge
from omniforge.eda.statistics import StatisticalAnalyzer
from omniforge.mlops.drift import DriftDetector


def hl_coverage(reps: int) -> list[dict[str, Any]]:
    rows = []
    for n in (500, 2_000, 8_000):
        rng = np.random.default_rng(174)
        hits = 0
        widths = []
        for _ in range(reps):
            a, b = rng.normal(1, 1, n), rng.normal(0, 1, n)
            result = StatisticalAnalyzer.two_sample_test(a, b, parametric=False)
            assert result.ci_low is not None and result.ci_high is not None
            hits += result.ci_low <= 1.0 <= result.ci_high
            widths.append(result.ci_high - result.ci_low)
        rows.append({"n_per_group": n, "hits": hits, "reps": reps, "coverage": hits / reps,
                     "median_width": float(np.median(widths))})
    return rows


def drift_replay(reps: int) -> list[dict[str, Any]]:
    results = []
    for kind in ("gaussian_shift", "binary_shift", "gaussian_stationary", "binary_stationary"):
        rng = np.random.default_rng(4242)
        pre_alarms = 0
        delays = []
        stationary = kind.endswith("stationary")
        for _ in range(reps):
            if kind.startswith("gaussian"):
                stream = np.r_[rng.normal(0, 1, 300), rng.normal(0 if stationary else 2, 1, 200)]
            else:
                stream = np.r_[rng.binomial(1, 0.2, 300), rng.binomial(1, 0.2 if stationary else 0.5, 200)]
            points = DriftDetector.detect_concept_drift_adwin(stream)["drift_indices"]
            pre_alarms += any(point < (500 if stationary else 300) for point in points)
            if not stationary and (delay := next((point - 300 for point in points if point >= 300), None)) is not None:
                delays.append(delay)
        results.append({"stream": kind, "reps": reps, "false_alarm_streams": pre_alarms,
                        "detections": None if stationary else len(delays),
                        "median_delay": float(np.median(delays)) if delays else None})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-src", type=Path, required=True, help="Require SDK imports from this src directory.")
    parser.add_argument("--hl-reps", type=int, default=120)
    parser.add_argument("--drift-reps", type=int, default=40)
    args = parser.parse_args()
    if not Path(omniforge.__file__).resolve().is_relative_to(args.expected_src.resolve()):
        parser.error("OmniForge was not imported from --expected-src.")
    if args.hl_reps < 1 or args.drift_reps < 1:
        parser.error("Repetition counts must be positive.")
    print(json.dumps({"source": omniforge.__file__, "hl": hl_coverage(args.hl_reps),
                      "drift": drift_replay(args.drift_reps)}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
