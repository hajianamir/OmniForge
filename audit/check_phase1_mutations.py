"""Require selected statistical mutants to be killed and audit reviewed equivalences.

Install the optional hash-locked mutation requirements alongside the normal
repository locks. This is not an exhaustive mutation-score campaign.
The source, config and selected tests are copied so the checkout stays clean.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, TypedDict

_MUTMUT_VERSION = "3.10.0"
_MANIFEST = Path("audit/phase1-mutation-review.json")
_ID = re.compile(r"omniforge\.(evaluation|experiments)\.[a-z_]+\.x[\wǁ]+__mutmut_[1-9][0-9]*")
_TEST_PATH = re.compile(r"tests/unit/test_[a-z_0-9]+\.py")
_EXPECTED_RESULTS = frozenset({"killed", "survived", "timeout", "no tests", "not checked", "suspicious", "skipped",
                               "caught by type check", "check was interrupted by user"})
# Pinned mutmut-generated names. Review mutmut show <name> and the rationale
# whenever this list changes; do not refresh it by taking the first N mutants.
_TARGETS: dict[str, dict[str, tuple[int, ...]]] = {
    "mean_inference": {
        "cliffs_delta": (18, 25),  # comparison orientation and ties
        "hedges_g": (2, 9, 47, 70),  # precision contract, weighting and J correction
        "_mean_contrast": (66, 92),  # paired and Welch degrees of freedom
        "_studentized_gap": (2,),
        "tost_equivalence": (65, 80),
        "non_inferiority_test": (33, 40, 66, 80),
    },
    "bootstrap": {"bca_interval": (115, 132), "cluster_bootstrap_interval": (78,)},
    "holdout_inference": {"_placements": (20,), "delong_auc_test": (96, 136), "paired_permutation_test": (165, 170)},
    "cluster_inference": {"_fit": (117,), "wild_cluster_bootstrap_test": (60, 136)},
    "sequential": {"bernoulli_confidence_sequence": (50,), "bernoulli_sprt": (48,)},
    "bayesian_experiment": {"_posterior": (30,), "bayesian_ab_test": (55,)},
}


@dataclass(frozen=True, slots=True)
class Review:
    name: str
    decision: Literal["require_kill", "equivalent"]
    patch_sha256: str
    rationale: str
    source_sha256: str | None = None


class ReviewResult(TypedDict):
    decision: str
    tool_status: str
    verdict: str
    expected_patch_sha256: str
    observed_patch_sha256: str | None
    equivalent_source_sha256: str | None
    rationale: str


class GateReport(TypedDict):
    schema_version: int
    tool: str
    tool_version: str
    scope: str
    passed: bool
    error: str | None
    targets: dict[str, str]
    reviews: dict[str, ReviewResult]


def _legacy_names() -> tuple[str, ...]:
    return tuple(f"omniforge.evaluation.{module}.x_{function}__mutmut_{number}"
                 for module, functions in _TARGETS.items()
                 for function, numbers in functions.items() for number in numbers)


def _load_reviews(root: Path) -> tuple[Review, ...]:
    document = json.loads((root / _MANIFEST).read_text(encoding="utf-8"))
    if not isinstance(document, list) or not document:
        raise ValueError("The review manifest must contain reviewed candidates.")
    names = set(_legacy_names())
    entries: list[Review] = []
    keys = {"name", "decision", "patch_sha256", "rationale"}
    for entry in document:
        if (not isinstance(entry, dict) or set(entry) not in (keys, keys | {"source_sha256"})
                or any(not isinstance(x, str) for x in entry.values())):
            raise ValueError("A mutation review has missing or malformed fields.")
        review = Review(**entry)
        if not _ID.fullmatch(review.name) or review.name in names:
            raise ValueError("A mutation review has an invalid or duplicate ID.")
        if (review.decision not in ("require_kill", "equivalent")
                or not re.fullmatch(r"[0-9a-f]{64}", review.patch_sha256) or not review.rationale.strip()):
            raise ValueError(f"A mutation review lacks a decision, patch hash or rationale: {review.name}.")
        expected_anchor = review.decision == "equivalent"
        if expected_anchor != bool(review.source_sha256 and re.fullmatch(r"[0-9a-f]{64}", review.source_sha256)) or (
                not expected_anchor and review.source_sha256 is not None):
            raise ValueError(f"Only reviewed equivalences require a pinned source scope: {review.name}.")
        names.add(review.name)
        entries.append(review)
    return tuple(entries)


def _check_equivalence_context(root: Path, reviews: tuple[Review, ...]) -> None:
    for review in reviews:
        if review.decision != "equivalent":
            continue
        package, area, module, _ = review.name.split(".")
        source = root / "src" / package / area / f"{module}.py"
        # Normalize newlines for checkouts with different Git EOL settings.
        digest = sha256(source.read_text(encoding="utf-8").encode()).hexdigest()
        if digest != review.source_sha256:
            raise ValueError(f"Re-review equivalence after its source changed: {review.name}.")


def _test_paths(root: Path) -> tuple[str, ...]:
    with (root / "pyproject.toml").open("rb") as stream:
        paths = tomllib.load(stream).get("tool", {}).get("mutmut", {}).get("pytest_add_cli_args_test_selection")
    if (not isinstance(paths, list) or not paths or any(not isinstance(path, str) or not _TEST_PATH.fullmatch(path) for path in paths)
            or len(set(paths)) != len(paths)):
        raise ValueError("Configure unique, explicit unit test paths for the isolated mutation gate.")
    return tuple(paths)


def _patch_digest(output: str, name: str, status: str) -> str:
    lines = output.splitlines()
    if not lines or lines[0] != f"# {name}: {status}":
        raise ValueError(f"Patch evidence does not match the tool result for {name}.")
    # Hash just the actual changed lines, not filenames, hunk positions, or
    # context: unrelated line movement should not invalidate reviewed evidence.
    changed = [line for line in lines[1:] if line.startswith(("+", "-")) and not line.startswith(("+++ ", "--- "))]
    if not changed:
        raise ValueError(f"Missing patch evidence for {name}.")
    return sha256("\n".join(changed).encode()).hexdigest()


def _adjudicate(review: Review, status: str, observed: str | None) -> ReviewResult:
    if status not in ("killed", "survived"):
        verdict = status  # timeout, missing, tooling uncertainty, etc. are not adjudications
    elif observed != review.patch_sha256:
        verdict = "patch_mismatch"
    elif review.decision == "equivalent":
        verdict = "equivalent" if status == "survived" else "equivalence_conflict"
    else:
        verdict = status
    return {"decision": review.decision, "tool_status": status, "verdict": verdict,
            "expected_patch_sha256": review.patch_sha256, "observed_patch_sha256": observed,
            "equivalent_source_sha256": review.source_sha256, "rationale": review.rationale}


def _read_selected_results(output: str, names: tuple[str, ...]) -> dict[str, str]:
    """Ignore out-of-scope rows but never accept duplicate or absent selected IDs."""
    selected = set(names)
    if not selected or len(selected) != len(names):
        raise ValueError("The mutation gate must select a nonempty set of unique IDs.")
    seen: dict[str, str] = {}
    for row in output.splitlines():
        name, _, status = row.strip().partition(":")
        if name not in selected:
            continue
        if name in seen:
            raise ValueError(f"Duplicate result for {name}.")
        status = status.strip()
        seen[name] = status if status in _EXPECTED_RESULTS else "invalid result"
    return {name: seen.get(name, "missing") for name in names}


def _isolated_env(workspace: Path) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items()
           if key not in {"PYTHONPATH", "PYTHONHOME", "PYTEST_ADDOPTS", "PYTEST_PLUGINS"}}
    return dict(env, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                OMNIFORGE_KEY_DIR=str(workspace / "keys"),
                OMNIFORGE_PATHS__WORKSPACE_DIR=str(workspace / "workspace"),
                OMNIFORGE_PATHS__AUDIT_LOG_PATH=str(workspace / "workspace" / "audit.jsonl"))


def _campaign(root: Path, names: tuple[str, ...], reviewed: tuple[str, ...]) -> tuple[dict[str, str], dict[str, str]]:
    if version("mutmut") != _MUTMUT_VERSION:
        raise ValueError(f"Expected mutmut=={_MUTMUT_VERSION}; regenerate nothing until the tool version matches.")
    runner = [sys.executable, "-m", "mutmut"]
    with TemporaryDirectory(prefix="omniforge-phase1-mutations-") as workspace:
        isolated = Path(workspace)
        env = _isolated_env(isolated)
        shutil.copytree(root / "src", isolated / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
        shutil.copy2(root / "pyproject.toml", isolated / "pyproject.toml")
        (isolated / "tests" / "unit").mkdir(parents=True)
        shutil.copy2(root / "tests" / "conftest.py", isolated / "tests" / "conftest.py")
        for test in _test_paths(root):
            shutil.copy2(root / test, isolated / test)
        subprocess.run([*runner, "run", "--max-children", "1", *names], cwd=isolated, env=env, check=True)
        result = subprocess.run([*runner, "results", "--all", "true"], cwd=isolated, env=env,
                                check=True, text=True, stdout=subprocess.PIPE, timeout=60)
        statuses = _read_selected_results(result.stdout, names)
        digests: dict[str, str] = {}
        for name in reviewed:
            if statuses[name] in ("killed", "survived"):
                patch = subprocess.run([*runner, "show", name], cwd=isolated, env=env, check=True,
                                       text=True, stdout=subprocess.PIPE, timeout=60)
                digests[name] = _patch_digest(patch.stdout, name, statuses[name])
        return statuses, digests


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=Path, help="Write a versioned JSON report, including failures.")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    required = _legacy_names()
    error = None
    reviews: tuple[Review, ...] = ()
    statuses = dict.fromkeys(required, "not verified")
    digests: dict[str, str] = {}
    try:
        reviews = _load_reviews(root)
        required += tuple(review.name for review in reviews if review.decision == "require_kill")
        reviewed = tuple(review.name for review in reviews)
        names = (*_legacy_names(), *reviewed)
        statuses = dict.fromkeys(names, "not verified")
        _check_equivalence_context(root, reviews)
        statuses, digests = _campaign(root, names, reviewed)
    except PackageNotFoundError:
        error = f"Install the locked mutmut=={_MUTMUT_VERSION} developer tooling."
    except subprocess.CalledProcessError as exc:
        error = f"Mutation tooling failed (exit code {exc.returncode}); inspect the command log."
    except subprocess.TimeoutExpired:
        error = "Mutation result or patch reporting timed out; no results were verified."
    except (OSError, ValueError) as exc:
        error = str(exc)
    targets = {name: statuses.get(name, "missing") for name in required}
    review_results = {review.name: _adjudicate(review, statuses.get(review.name, "missing"), digests.get(review.name))
                      for review in reviews}
    killed = sum(status == "killed" and (name not in review_results or review_results[name]["verdict"] == "killed")
                 for name, status in targets.items())
    equivalent = sum(item["verdict"] == "equivalent" for item in review_results.values())
    expected_equivalent = sum(review.decision == "equivalent" for review in reviews)
    passed = error is None and killed == len(targets) and equivalent == expected_equivalent
    if args.report is not None:
        report: GateReport = {"schema_version": 2, "tool": "mutmut", "tool_version": _MUTMUT_VERSION,
                              "scope": "phase1-selected", "passed": passed, "error": error, "targets": targets,
                              "reviews": review_results}
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, status in targets.items():
        verdict = review_results[name]["verdict"] if name in review_results else status
        print(f"{name}: {status}" if status == verdict else f"{name}: {status} ({verdict})")
    for name, item in review_results.items():
        if item["decision"] == "equivalent":
            print(f"{name}: {item['tool_status']} ({item['verdict']}; excluded from kill tally)")
    print(f"{killed}/{len(targets)} required Phase 1 mutants killed; {equivalent}/{expected_equivalent} reviewed equivalents confirmed.")
    if error is not None:
        print(error, file=sys.stderr)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
