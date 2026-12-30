"""Isolate the measured row-accounting expression without changing application code."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from omniforge.data.cleaning import CleaningConfig, DataCleaner


def quadratic(original: pd.Index, cleaned: pd.Index) -> list[Any]:
    return [idx for idx in original if idx not in set(cleaned)]


def linear(original: pd.Index, cleaned: pd.Index) -> list[Any]:
    present = set(cleaned)
    return [idx for idx in original if idx not in present]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    measurements = []
    for size in (1000, 4000, 10000):
        original = pd.RangeIndex(size)
        cleaned = pd.Index(np.arange(size))
        for name, implementation in (("current_expression", quadratic), ("set_built_once_prototype", linear)):
            elapsed = []
            for _ in range(3):
                started = time.perf_counter()
                result = implementation(original, cleaned)
                elapsed.append(time.perf_counter() - started)
                assert result == []
            measurements.append({"rows": size, "implementation": name, "median_seconds": statistics.median(elapsed), "seconds": elapsed})
    equivalence_cases = [
        (pd.Index([1, 2, 3]), pd.Index([1, 3])),
        (pd.Index([1, 1, 2]), pd.Index([2])),
        (pd.Index(["a", "b", "c"]), pd.Index(["b"])),
        (pd.Index([], dtype=int), pd.Index([], dtype=int)),
    ]
    assert all(quadratic(left, right) == linear(left, right) for left, right in equivalence_cases)
    frame = pd.read_csv(args.flights).drop(columns="rownames")
    started = time.perf_counter()
    prototype_result = linear(frame.index, pd.Index(frame.index.to_numpy()))
    prototype_seconds = time.perf_counter() - started
    assert prototype_result == []
    cleaner = DataCleaner(CleaningConfig(
        infer_types=False, drop_exact_duplicates=False, outlier_action="none",
        numeric_imputation="median", categorical_imputation="most_frequent",
    ))
    started = time.perf_counter()
    cleaned_frame, report = cleaner.fit_transform(frame)
    cleaner_seconds = time.perf_counter() - started
    checks = []
    for column in frame.select_dtypes(include="number"):
        missing = frame[column].isna()
        if not missing.any():
            continue
        observed = np.sort(frame.loc[~missing, column].to_numpy(dtype=float))
        median = float((observed[(len(observed) - 1) // 2] + observed[len(observed) // 2]) / 2)
        actual = cleaned_frame.loc[missing, column].to_numpy(dtype=float)
        checks.append({"column": column, "imputed_rows": int(missing.sum()), "expected_median": median,
            "maximum_difference": float(np.max(np.abs(actual - median))), "passed": bool(np.all(actual == median))})
    payload = {"expression_microbenchmarks": measurements, "equivalence_cases": len(equivalence_cases),
        "flight_rows": len(frame), "linear_prototype_seconds": prototype_seconds,
        "sdk_cleaner_seconds": cleaner_seconds, "sdk_rows_out": len(cleaned_frame),
        "missing_before": int(frame.isna().sum().sum()), "missing_after": int(cleaned_frame.isna().sum().sum()),
        "numeric_imputation_checks": checks, "report_rows_after": report.output_shape[0],
        "scope": "isolated expression and SDK timings; application endpoint remains unchanged"}
    args.output.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
