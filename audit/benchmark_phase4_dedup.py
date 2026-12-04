"""Benchmark and cross-check two distinct fuzzy deduplication contracts.

Run against an installed wheel: python audit/benchmark_phase4_dedup.py
The generated names are synthetic. The script does not change cleaning defaults.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
from collections import Counter
from collections.abc import Callable
from difflib import SequenceMatcher
from statistics import median
from string import ascii_lowercase
from time import perf_counter

import pandas as pd

from omniforge.data.cleaning import DataCleaner, fuzzy_deduplicate_lsh_blocking


def blocked_oracle(values: list[str], threshold: float) -> list[int]:
    """Brute-force positional comparison with every previously retained row."""
    keep: list[int] = []
    keys = [value.strip().lower() for value in values]
    tokens = [" ".join(key.split()) for key in keys]
    grams = [set(zip(text, text[1:], text[2:], strict=False)) if len(text) >= 3 else {text} - {""}
             for text in tokens]
    for i, key in enumerate(keys):
        for j in keep:
            previous = keys[j]
            if (key[:3], len(key) // 4) != (previous[:3], len(previous) // 4):
                continue
            common = sum(gram in grams[j] for gram in grams[i])
            union = len(grams[i]) + len(grams[j]) - common
            if union and common / union >= threshold:
                break
        else:
            keep.append(i)
    return keep


def cleaner_oracle(values: list[str], threshold: float) -> list[int]:
    """Greedy SequenceMatcher reference computed from matching blocks."""
    keep: list[int] = []
    normalized = [value.strip().lower() for value in values]
    for i, value in enumerate(normalized):
        if value:
            for j in keep:
                previous = normalized[j]
                if not previous or abs(len(previous) - len(value)) / max(len(previous), len(value)) > 1 - threshold:
                    continue
                matched = sum(block.size for block in SequenceMatcher(None, previous, value).get_matching_blocks())
                if 2 * matched / (len(previous) + len(value)) >= threshold:
                    break
            else:
                keep.append(i)
        else:
            keep.append(i)
    return keep


def generated_values(rng: random.Random, size: int, *, crowded: bool) -> list[str]:
    values: list[str] = []
    for i in range(size):
        if i % 8 == 7:
            values.append(values[-1].upper())
        else:
            suffix = "".join(rng.choices(ascii_lowercase, k=12))
            values.append("xyz" + suffix if crowded else suffix + "abc")
    return values


def blocked(frame: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, int]:
    return fuzzy_deduplicate_lsh_blocking(frame, ["name"], threshold=threshold)


def cleaner(frame: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, int]:
    kept, removed, mask = DataCleaner()._fuzzy_deduplicate(frame, "name", threshold)
    assert kept["row_id"].tolist() == frame.loc[mask, "row_id"].tolist()
    return kept, removed


def check_case(values: list[str], threshold: float, repeats: int = 1) -> dict[str, float | int]:
    # Nonunique labels intentionally verify selection by row position.
    frame = pd.DataFrame({"name": values, "row_id": range(len(values))}, index=[i // 2 for i in range(len(values))])
    result: dict[str, float | int] = {}
    implementations: tuple[
        tuple[str, Callable[[pd.DataFrame, float], tuple[pd.DataFrame, int]], Callable[[list[str], float], list[int]]], ...
    ] = (("blocked", blocked, blocked_oracle), ("cleaner", cleaner, cleaner_oracle))
    for label, run, oracle in implementations:
        expected = oracle(values, threshold)
        elapsed = []
        for _ in range(repeats):
            start = perf_counter()
            selected, removed = run(frame, threshold)
            elapsed.append(perf_counter() - start)
            assert selected["row_id"].tolist() == expected, (label, threshold)
            assert removed == len(frame) - len(expected)
        result[label + "_seconds"] = round(median(elapsed), 6)
        result[label + "_removed"] = removed
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[200, 400, 800])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.sizes) < 1 or args.repeats < 1:
        parser.error("sizes and repetitions must be positive")
    rng = random.Random(4204)
    # Check blanks, Unicode, prefix changes, length boundaries, and first-row retention.
    edge = ["", " ", "ABC", " abc ", "abc d", "abc  d", "abc de", "abd de", "Åbc", "åbc", "abc"]
    assert blocked_oracle(["aaaaaa", "aaaaab", "aaaabb"], 0.5) == [0, 2]
    assert blocked_oracle(["x" + "a" * 10, "y" + "a" * 10], 0.5) == [0, 1]
    for threshold in (0, 0.5, 0.85, 1):
        check_case(edge, threshold)
    for _ in range(100):
        values = rng.choices(edge + generated_values(rng, 20, crowded=True), k=40)
        check_case(values, rng.choice((0.25, 0.5, 0.7, 0.85, 0.97, 1)))
    print(json.dumps({"oracle_cases": 104, "python": platform.python_version(), "pandas": pd.__version__}), flush=True)
    for size in args.sizes:
        for crowded in (False, True):
            values = generated_values(random.Random(204), size, crowded=crowded)
            blocks = Counter((value[:3].lower(), len(value) // 4) for value in values)
            result = check_case(values, 0.85, repeats=args.repeats)
            print(json.dumps({"rows": size, "distribution": "crowded" if crowded else "dispersed",
                              "largest_block": max(blocks.values()), "repeats": args.repeats, **result}), flush=True)


if __name__ == "__main__":
    main()
