"""Measure signed model loading and isolated registration without modifying the source artifact."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import subprocess
import tempfile
import threading
import time
import tracemalloc
from collections.abc import Callable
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
    os.environ["OMNIFORGE_PATHS__WORKSPACE_DIR"] = str(args.output / "runtime")
    os.environ["OMNIFORGE_PATHS__AUDIT_LOG_PATH"] = str(args.output / "audit.jsonl")
    import numpy as np
    import pandas as pd
    import psutil

    from omniforge.core import security
    from omniforge.core.types import ModelStage
    from omniforge.mlops.registry import ModelRegistry
    from omniforge.models.base import BaseOmniForgeModel

    process = psutil.Process()
    observations: list[dict[str, Any]] = []

    def measured(name: str, action: Callable[[], Any]) -> Any:
        gc.collect()
        stopped = threading.Event()
        rss = [process.memory_info().rss]

        def sample() -> None:
            while not stopped.wait(0.005):
                rss.append(process.memory_info().rss)

        thread = threading.Thread(target=sample, daemon=True)
        thread.start()
        tracemalloc.start()
        started = time.perf_counter()
        try:
            return action()
        finally:
            elapsed = time.perf_counter() - started
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            stopped.set()
            thread.join()
            rss.append(process.memory_info().rss)
            observations.append({"operation": name, "seconds": elapsed,
                "rss_before_bytes": rss[0], "rss_peak_bytes": max(rss), "rss_after_bytes": rss[-1],
                "rss_increase_bytes": max(rss) - rss[0],
                "traced_current_bytes": current, "traced_peak_bytes": peak})

    with args.model.open("rb") as stream:
        source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    model = measured("signed_load", lambda: BaseOmniForgeModel.load(args.model))
    sample = pd.read_csv(args.data, nrows=100).drop(columns=["rownames", args.target], errors="ignore")
    before = model.predict(sample)
    with tempfile.TemporaryDirectory(dir=args.output) as directory:
        root = Path(directory)
        registry = ModelRegistry(root / "registry.db", root / "artifacts")
        registered = measured("register_unencrypted", lambda: registry.register_model(
            model, "profile", stage=ModelStage.STAGING,
        ))
        artifact_bytes = Path(registered.artifact_path).stat().st_size
        restored = measured("registered_signed_reload", lambda: BaseOmniForgeModel.load(registered.artifact_path))
        np.testing.assert_allclose(before, restored.predict(sample), rtol=0, atol=1e-9)
    with args.model.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == source_hash
    result = {"revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "signer_source_sha256": hashlib.sha256(Path(security.__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(), "platform": platform.platform(),
        "source_artifact_sha256": source_hash, "source_artifact_bytes": args.model.stat().st_size,
        "registered_artifact_bytes": artifact_bytes, "observations": observations,
        "source_unchanged": True, "roundtrip_prediction_rows": len(sample), "roundtrip_predictions_match": True,
        "scope": "Fresh-process signed loading and registration; excludes AutoML candidate retention. Timings include tracemalloc overhead."}
    (args.output / "profile.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
