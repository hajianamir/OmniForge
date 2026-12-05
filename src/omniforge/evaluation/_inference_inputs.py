"""Shared input and resampling-unit validation for inference routines."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from omniforge.core.exceptions import DataValidationError

Alternative = Literal["two-sided", "greater", "less"]


def validate_alignment(*arrays: ArrayLike | None) -> None:
    """Pandas inputs imply a row identity contract; never silently align or drop rows."""
    provided = [x for x in arrays if x is not None]
    labelled = [x for x in provided if isinstance(x, (pd.Series, pd.DataFrame))]
    if labelled and (
        len(labelled) != len(provided)
        or not labelled[0].index.is_unique
        or any(not x.index.equals(labelled[0].index) for x in labelled[1:])
    ):
        raise DataValidationError(
            "Labelled inputs must all have the same unique index in the same order.",
            suggestions=["Align all inputs by observation ID or explicitly provide aligned positional arrays."],
        )


def numeric_array(values: ArrayLike, *, dimensions: tuple[int, ...], minimum_rows: int) -> NDArray[np.float64]:
    error = DataValidationError("Expected finite real numeric observations with the specified shape and sample size.")
    try:
        if np.ma.is_masked(values):
            raise error
        raw = np.asarray(values)
        if raw.dtype.kind not in "biuf" or raw.ndim not in dimensions or raw.shape[0] < minimum_rows:
            raise error
        with np.errstate(over="ignore", invalid="ignore"):
            result = raw.astype(np.float64, copy=True)
    except (ValueError, TypeError, OverflowError) as exc:
        raise error from exc
    if result.size == 0 or not np.isfinite(result).all():
        raise error
    if raw.dtype.kind in "iu" or (raw.dtype.kind == "f" and raw.dtype.itemsize > 8):
        with np.errstate(over="ignore", invalid="ignore"):
            if not np.array_equal(raw, result.astype(raw.dtype)):
                raise DataValidationError("Input values lose precision in float64; supply exactly representable values or rescale.")
    return result


def cluster_codes(groups: ArrayLike, n: int, *, minimum: int) -> tuple[NDArray[np.intp], int]:
    error = DataValidationError("Cluster identifiers must be a complete one-dimensional vector aligned with the rows.")
    try:
        if np.ma.is_masked(groups):
            raise error
        labels = np.asarray(groups, dtype=object)
        if labels.shape != (n,):
            raise error
        codes, levels = pd.factorize(labels, sort=False)
    except (ValueError, TypeError) as exc:
        raise error from exc
    if (codes < 0).any():
        raise error
    count = len(levels)
    if count < minimum:
        raise DataValidationError(f"This procedure requires at least {minimum} independent clusters.")
    return np.asarray(codes, dtype=np.intp), count


def rng_for_seed(seed: int) -> np.random.Generator:
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise DataValidationError("Seed must be an unsigned 32-bit integer.")
    return np.random.default_rng(seed)


def validate_draws(draws: int, *, minimum: int) -> None:
    if isinstance(draws, (bool, np.bool_)) or not isinstance(draws, (int, np.integer)) or not minimum <= draws <= 100_000:
        raise DataValidationError(f"Draw count must be an integer between {minimum} and 100000.")


def validate_confidence(confidence: float) -> None:
    if not math.isfinite(confidence) or not 0 < confidence < 1:
        raise DataValidationError("Confidence must be strictly between zero and one.")
