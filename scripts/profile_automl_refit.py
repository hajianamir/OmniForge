"""Compare legacy fitted-model copying with native configuration-only refit cloning."""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import subprocess
import time
import tracemalloc
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--key-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["OMNIFORGE_KEY_DIR"] = str(args.key_dir.resolve())

    import numpy as np
    import pandas as pd

    from omniforge.automl.pipeline_search import _candidate_for_refit
    from omniforge.models.base import BaseOmniForgeModel

    model = BaseOmniForgeModel.load(args.model)
    frame = pd.read_csv(args.data, nrows=1000).drop(columns=["rownames"], errors="ignore")
    X, y = frame.drop(columns=[args.target]), frame[args.target]
    original_predictions = model.predict(X)
    observations: list[dict[str, Any]] = []
    predictions: list[np.ndarray] = []
    for name, duplicate in [("legacy_fitted_deepcopy", copy.deepcopy), ("configuration_refit", _candidate_for_refit)]:
        gc.collect()
        tracemalloc.start()
        started = time.perf_counter()
        replica = duplicate(model)
        elapsed = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        observations.append({"operation": name, "seconds": elapsed, "traced_peak_bytes": peak})
        replica.fit(X, y)
        predictions.append(replica.predict(X))
        del replica
    np.testing.assert_allclose(predictions[0], predictions[1], rtol=0, atol=1e-9)
    np.testing.assert_allclose(model.predict(X), original_predictions, rtol=0, atol=1e-9)
    with args.model.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_artifact_sha256": digest, "source_artifact_bytes": args.model.stat().st_size,
        "observations": observations, "refit_rows": len(frame),
        "refit_predictions_match": True, "screening_predictions_unchanged": True,
        "scope": "Traced allocation during duplication only, excluding loading and refit. Not whole-search RSS or latency.",
    }
    (args.output / "profile.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
