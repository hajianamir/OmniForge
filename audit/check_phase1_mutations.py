"""Require selected Phase 1 mutants to be killed and audit reviewed equivalences.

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
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, TypedDict

_MUTMUT_VERSION = "3.10.0"
_MANIFEST = Path("audit/phase1-mutation-review.json")
_RECOVERY_SOURCE = Path("scripts/experiment_ledger_recovery.py")
_ARTIFACT = "phase1-mutations"
_EVIDENCE_TITLE = "Phase 1 mutation evidence"
_ID = re.compile(
    r"(?:omniforge\.(?:(?:evaluation|experiments)\.[a-z_]+|api\.studios\.(?:heldout_auc|study_inputs))"
    r"|scripts\.experiment_ledger_recovery)\.x[\wǁ]+__mutmut_[1-9][0-9]*"
)
_TEST_PATH = re.compile(r"tests/unit/test_[a-z_0-9]+\.py")
_EXPECTED_RESULTS = frozenset({"killed", "survived", "timeout", "no tests", "not checked", "suspicious", "skipped",
                               "caught by type check", "check was interrupted by user"})
# Separate from the evidence manifest so dropping a reviewed row or changing
# its verdict cannot silently shrink or weaken the campaign.
_PANEL_SHA256 = "af9038c3db5964d2f15c0da16693e4f611c4603d2cbc8e37d70dec8a87b42cdb"
_PATCH_FORMAT = "mutmut-function-context-v1"
_HUNK = re.compile(r"@@ -[0-9]+(?:,([0-9]+))? \+[0-9]+(?:,([0-9]+))? @@")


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
    patch_format: str
    passed: bool
    error: str | None
    targets: dict[str, str]
    reviews: dict[str, ReviewResult]


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("A mutation review contains duplicate JSON fields.")
        result[key] = value
    return result


def _load_reviews(root: Path) -> tuple[Review, ...]:
    document = json.loads((root / _MANIFEST).read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(document, list) or not document:
        raise ValueError("The review manifest must contain reviewed candidates.")
    names: set[str] = set()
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
    inventory = "\n".join(sorted(f"{item.decision} {item.name}" for item in entries))
    if sha256(inventory.encode()).hexdigest() != _PANEL_SHA256:
        raise ValueError("Mutation review panel membership or decision changed; explicitly re-review the inventory.")
    return tuple(entries)


def _review_source(name: str) -> str:
    module, _, _ = name.rpartition(".")
    if module == "scripts.experiment_ledger_recovery":
        return _RECOVERY_SOURCE.as_posix()
    return f"src/{module.replace('.', '/')}.py"


def _check_equivalence_context(root: Path, reviews: tuple[Review, ...]) -> None:
    for review in reviews:
        if review.decision != "equivalent":
            continue
        source = root / _review_source(review.name)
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
    lines = output.replace("\r\n", "\n").rstrip("\n").split("\n")
    if lines[0] != f"# {name}: {status}":
        raise ValueError(f"Patch evidence does not match the tool result for {name}.")
    source = _review_source(name)
    if lines[1:3] != [f"--- {source}", f"+++ {source}"]:
        raise ValueError(f"Unexpected patch source for {name}.")
    # mutmut 3.10 renders a diff relative to the function, not the file.
    # Bind the hunk offsets and context so a textually identical local edit
    # cannot claim the same evidence at a different location in that function.
    counts: tuple[int, int] | None = None
    has_edits = False
    for line in lines[3:]:
        hunk = _HUNK.fullmatch(line)
        if hunk and counts in (None, (0, 0)):
            left, right = hunk.groups()
            counts = (int(left) if left is not None else 1, int(right) if right is not None else 1)
            continue
        if counts is None or not line or line[0] not in " +-":
            raise ValueError(f"Malformed patch hunk for {name}.")
        counts = (counts[0] - int(line[0] != "+"), counts[1] - int(line[0] != "-"))
        if min(counts) < 0:
            raise ValueError(f"Malformed patch hunk for {name}.")
        has_edits |= line[0] != " "
    if counts != (0, 0) or not has_edits:
        raise ValueError(f"Missing or incomplete patch evidence for {name}.")
    return sha256("\n".join(lines[1:]).encode()).hexdigest()


def _adjudicate(review: Review, status: str, observed: str | None) -> ReviewResult:
    if status not in ("killed", "survived"):
        verdict = status  # timeout, missing, tooling uncertainty, etc. are not adjudications
    elif observed is None:
        verdict = "patch_missing"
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


def _campaign(root: Path, names: tuple[str, ...]) -> tuple[dict[str, str], dict[str, str]]:
    if version("mutmut") != _MUTMUT_VERSION:
        raise ValueError(f"Expected mutmut=={_MUTMUT_VERSION}; regenerate nothing until the tool version matches.")
    runner = [sys.executable, "-m", "mutmut"]
    with TemporaryDirectory(prefix="omniforge-phase1-mutations-") as workspace:
        isolated = Path(workspace)
        env = _isolated_env(isolated)
        shutil.copytree(root / "src", isolated / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
        (isolated / _RECOVERY_SOURCE.parent).mkdir()
        shutil.copy2(root / _RECOVERY_SOURCE, isolated / _RECOVERY_SOURCE)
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
        for name in names:
            if statuses[name] in ("killed", "survived"):
                patch = subprocess.run([*runner, "show", name], cwd=isolated, env=env, check=True,
                                       text=True, stdout=subprocess.PIPE, timeout=60)
                digests[name] = _patch_digest(patch.stdout, name, statuses[name])
        return statuses, digests


_SUMMARY_VERDICTS = _EXPECTED_RESULTS | {
    "equivalent", "equivalence_conflict", "invalid result", "missing", "not verified", "patch_mismatch", "patch_missing",
}


def _publish_github_evidence(summary: Path, report: GateReport, payload: bytes) -> None:
    """Expose bounded evidence without including campaign diagnostics in runner commands."""
    reviews = report["reviews"]
    counts = Counter(r["verdict"] if r["verdict"] in _SUMMARY_VERDICTS else "unrecognized" for r in reviews.values())
    killed = sum(reviews[name]["verdict"] == "killed" for name in report["targets"])
    equivalents = sum(r["decision"] == "equivalent" for r in reviews.values())
    campaign_error = "yes" if report["error"] is not None else "no"
    result = "passed" if report["passed"] else "failed"
    digest = sha256(payload).hexdigest()
    lines = [
        "", f"## {_EVIDENCE_TITLE}", "",
        f"- Gate: **{result}** (report schema {report['schema_version']})",
        f"- Required mutants killed: **{killed}/{len(report['targets'])}**",
        f"- Reviewed equivalents confirmed: **{counts['equivalent']}/{equivalents}**",
        f"- Campaign error: **{campaign_error}**",
        f"- Panel inventory SHA-256: `{_PANEL_SHA256}`",
        f"- JSON report SHA-256: `{digest}` (artifact: `{_ARTIFACT}`)", "",
        "This is a selected panel, not an overall mutation score. Inspect the JSON report for individual patch evidence and diagnostics.", "",
    ]
    if counts:
        lines.extend(["| Reviewed verdict | Count |", "| --- | ---: |"])
        lines.extend(f"| `{verdict}` | {count} |" for verdict, count in sorted(counts.items()))
        lines.append("")
    with summary.open("a", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    # All free-form failure messages remain in the JSON, not in a workflow command.
    level = "notice" if report["passed"] else "error"
    print(f"::{level} file=audit/check_phase1_mutations.py,line=1,title={_EVIDENCE_TITLE}::"
          f"result={result} schema={report['schema_version']} required_killed={killed}/{len(report['targets'])} "
          f"equivalents_confirmed={counts['equivalent']}/{equivalents} campaign_error={campaign_error} "
          f"panel_sha256={_PANEL_SHA256} report_sha256={digest} artifact={_ARTIFACT}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=Path, help="Write a versioned JSON report, including failures.")
    parser.add_argument("--github-summary", type=Path, help="Append GitHub job evidence and emit a check annotation; requires --report.")
    args = parser.parse_args(argv)
    if args.github_summary is not None:
        if args.report is None:
            parser.error("--github-summary requires --report")
        if (args.report.resolve() == args.github_summary.resolve()
                or (args.report.exists() and args.github_summary.exists() and args.report.samefile(args.github_summary))):
            parser.error("The JSON report and GitHub summary must be distinct files.")
    root = Path(__file__).resolve().parents[1]
    required: tuple[str, ...] = ()
    error = None
    reviews: tuple[Review, ...] = ()
    statuses = dict.fromkeys(required, "not verified")
    digests: dict[str, str] = {}
    try:
        reviews = _load_reviews(root)
        required = tuple(review.name for review in reviews if review.decision == "require_kill")
        names = tuple(review.name for review in reviews)
        statuses = dict.fromkeys(names, "not verified")
        _check_equivalence_context(root, reviews)
        statuses, digests = _campaign(root, names)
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
    killed = sum(review_results[name]["verdict"] == "killed" for name in targets)
    equivalent = sum(item["verdict"] == "equivalent" for item in review_results.values())
    expected_equivalent = sum(review.decision == "equivalent" for review in reviews)
    passed = error is None and bool(targets) and killed == len(targets) and equivalent == expected_equivalent
    evidence_written = True
    if args.report is not None:
        report: GateReport = {"schema_version": 3, "tool": "mutmut", "tool_version": _MUTMUT_VERSION,
                              "scope": "phase1-selected", "patch_format": _PATCH_FORMAT, "passed": passed, "error": error, "targets": targets,
                              "reviews": review_results}
        payload = (json.dumps(report, indent=2) + "\n").encode("utf-8")
        args.report.write_bytes(payload)
        if args.github_summary is not None:
            try:
                _publish_github_evidence(args.github_summary, report, payload)
            except OSError:
                evidence_written = False
                print("Could not append GitHub job evidence; the JSON report is still available.", file=sys.stderr)
    for name, status in targets.items():
        verdict = review_results[name]["verdict"]
        print(f"{name}: {status}" if status == verdict else f"{name}: {status} ({verdict})")
    for name, item in review_results.items():
        if item["decision"] == "equivalent":
            print(f"{name}: {item['tool_status']} ({item['verdict']}; excluded from kill tally)")
    print(f"{killed}/{len(targets)} required Phase 1 mutants killed; {equivalent}/{expected_equivalent} reviewed equivalents confirmed.")
    if error is not None:
        message = error if args.github_summary is None else "Mutation campaign did not complete; inspect the JSON report for diagnostics."
        print(message, file=sys.stderr)
    return 0 if passed and evidence_written else 1


if __name__ == "__main__":
    raise SystemExit(main())
