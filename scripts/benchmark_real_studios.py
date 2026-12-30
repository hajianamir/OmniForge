"""Measured, authenticated Studio workflows on locally supplied observed CSV data.

Run one workload per fresh process. Raw datasets are deliberately not downloaded
or committed by this harness. API responses, timings and independent checks are
written incrementally so an interrupted run retains its completed measurements.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workload", choices=["diamonds", "flights"], required=True)
    parser.add_argument("--rows", type=int, default=0)
    parser.add_argument("--skip-clean", action="store_true", help="Continue independent workloads after a separately recorded cleaning timeout.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update({
        "OMNIFORGE_KEY_DIR": str(args.output / "runtime/keys"),
        "OMNIFORGE_PATHS__WORKSPACE_DIR": str(args.output / "runtime/workspace"),
        "OMNIFORGE_PATHS__AUDIT_LOG_PATH": str(args.output / "runtime/audit.jsonl"),
        "OMNIFORGE_API__RATE_LIMIT_PER_MINUTE": "0",
        "OMNIFORGE_API_KEY": "isolated-real-data-benchmark-local-only-key",
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    })
    import numpy as np
    import pandas as pd
    import psutil
    from fastapi.testclient import TestClient

    from omniforge.api.main import create_app
    from omniforge.api.workbench import _sid
    from omniforge.core.types import Principal
    from omniforge.ui.state import get_active_split_frames, get_session_state

    raw = args.data.read_bytes()
    frame = pd.read_csv(args.data).drop(columns=["rownames"], errors="ignore")
    source_rows = len(frame)
    if args.rows:
        frame = frame.sample(n=min(args.rows, len(frame)), random_state=173).sort_index()
    # Remove exact repeated records explicitly, without learned transformations.
    # This prevents repeated observations from entering both split partitions.
    duplicates = int(frame.duplicated().sum())
    frame = frame.drop_duplicates().reset_index(drop=True)
    principal = Principal(subject="api_key_principal", roles=["admin"], tenant_id="default-tenant")
    sid = "real-data-benchmark"
    client = TestClient(create_app(), raise_server_exceptions=False, headers={
        "X-API-Key": os.environ["OMNIFORGE_API_KEY"], "X-Session-ID": sid,
    })
    state = get_session_state(_sid(sid, principal))
    process = psutil.Process()
    results: dict[str, Any] = {
        "workload": args.workload, "source_sha256": hashlib.sha256(raw).hexdigest(),
        "source_rows": source_rows, "selected_rows": len(frame), "removed_exact_duplicates": duplicates,
        "cleaning_skipped": args.skip_clean,
        "columns": list(frame.columns), "frame_bytes": int(frame.memory_usage(deep=True).sum()),
        "python": platform.python_version(), "platform": platform.platform(),
        "cpu_affinity_count": len(process.cpu_affinity()), "blas_thread_limit": 1,
        "cpu_quota": Path("/sys/fs/cgroup/cpu.max").read_text().strip() if Path("/sys/fs/cgroup/cpu.max").exists() else None,
        "source_bytes": len(raw), "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "steps": [], "checks": [],
    }

    def save() -> None:
        (args.output / "measurements.json").write_text(json.dumps(results, indent=2, default=str))

    def check(name: str, passed: bool, **details: Any) -> None:
        results["checks"].append({"name": name, "passed": bool(passed), **details})
        save()

    def request(studio: str, operation: str, path: str, *, method: str = "post", **kwargs: Any) -> dict[str, Any]:
        stopped = threading.Event()
        rss = [process.memory_info().rss]

        def observe() -> None:
            while not stopped.wait(.02):
                rss.append(process.memory_info().rss)

        watcher = threading.Thread(target=observe, daemon=True)
        watcher.start()
        start = time.perf_counter()
        cpu_start = time.process_time()
        print(f"START {studio} {operation}", flush=True)
        response = None
        try:
            response = getattr(client, method)("/api/workbench" + path, **kwargs)
            body = response.json() if "json" in response.headers.get("content-type", "") else {"bytes": len(response.content)}
            return body if isinstance(body, dict) else {"response": body}
        finally:
            elapsed = time.perf_counter() - start
            stopped.set()
            watcher.join()
            rss.append(process.memory_info().rss)
            step = {"studio": studio, "operation": operation, "wall_seconds": elapsed,
                "cpu_seconds": time.process_time() - cpu_start, "rss_before_mib": rss[0] / 2**20,
                "rss_peak_mib": max(rss) / 2**20, "rss_increase_mib": (max(rss) - rss[0]) / 2**20,
                "http_status": response.status_code if response is not None else None,
                "response_bytes": len(response.content) if response is not None else 0}
            results["steps"].append(step)
            if response is not None:
                (args.output / f"{len(results['steps']):02d}-{studio}-{operation}.response").write_bytes(response.content)
            save()
            print(json.dumps(step), flush=True)

    start = time.perf_counter()
    csv = frame.to_csv(index=False).encode()
    ingested = request("00", "upload", "/s01/upload", files={"file": (args.workload + ".csv", csv, "text/csv")})
    check("ingestion_row_count", ingested.get("state", {}).get("n_rows") == len(frame), expected=len(frame), actual=ingested.get("state", {}).get("n_rows"))
    request("01", "quality", "/s01/quality")
    if args.workload == "diamonds":
        request("00", "target", "/targets", json={"targets": ["price"]})
        lock = request("00", "split_lock", "/split-lock", json={"strategy": "random", "target_col": "price", "test_size": .2, "cv_folds": 3})
        check("split_passed", lock.get("state", {}).get("split_lock", {}).get("passed") is True)
    before = state["uap_df"].copy(deep=True)
    if not args.skip_clean:
        request("01", "clean", "/s01/clean", json={"drop_duplicates": False, "handle_outliers": "none", "infer_types": False,
            "impute_numeric": "median", "impute_categorical": "most_frequent"})
        check("cleaning_row_count", len(state["uap_df"]) == len(before), expected=len(before), actual=len(state["uap_df"]))
    if args.workload == "flights":
        request("09", "route_graph", "/s09/graph", json={"source_col": "origin", "target_col": "dest", "run_supervised": False, "run_neural_gae": False})
        # Hourly counts are observed aggregates, not synthetic expansion.
        dates = pd.to_datetime(frame[["year", "month", "day"]])
        hourly = frame.assign(timestamp=pd.to_datetime(frame["time_hour"], utc=True)).set_index("timestamp").resample("h").size().rename("flights").reset_index()
        results["forecast_input"] = {"rows": len(hourly), "total_flights": int(hourly.flights.sum()), "days": dates.nunique()}
        request("08", "forecast_upload", "/s01/upload", files={"file": ("hourly_flights.csv", hourly.to_csv(index=False).encode(), "text/csv")})
        request("08", "forecast", "/s08/forecast", json={"target_col": "flights", "time_col": "timestamp", "order": "time_column",
            "horizon": 24, "epochs": 5, "interval_calibration_origins": 0, "interval_evaluation_origins": 1})
    else:
        train, test, _ = get_active_split_frames(state, state["uap_df"])
        check("split_disjoint_and_complete", test is not None and not train.index.intersection(test.index).size and len(train) + len(test) == len(frame),
              train_rows=len(train), test_rows=len(test) if test is not None else 0)
        check("cleaning_preserves_complete_observations", before[list(frame)].equals(state["uap_df"][list(frame)]))
        request("02", "clustering", "/s02/clustering", json={"algorithm": "kmeans", "n_clusters": 4, "run_auto_k": False})
        request("02", "anomaly", "/s02/anomaly", json={"method": "isolation_forest", "contamination": .05})
        request("03", "diagnostics", "/s03/run", json={"mode": "auto", "alpha": .05})
        request("04", "eda", "/s04/eda")
        correlation = request("04", "pearson", "/s04/hypothesis", json={"test_type": "pearson", "col_a": "carat", "col_b": "price"})
        reference = float(np.corrcoef(state["uap_df"].carat, state["uap_df"].price)[0, 1])
        results["pearson_reference"] = reference
        results["pearson_response"] = correlation
        reported_correlation = correlation.get("result", {}).get("statistic")
        check("pearson_reference", reported_correlation is not None and abs(reported_correlation - reference) < 1e-5,
              expected=reference, actual=reported_correlation)
        request("05", "engineer", "/s05/engineer", json={"add_interactions": True, "correct_skew": False, "commit": False})
        request("05", "select", "/s05/select", json={"method": "mutual_info", "top_k": 6, "commit": False})
        automl = request("06", "automl", "/s06/automl", json={"backend": "omniforge_native", "target": "price", "time_budget_seconds": 30, "cv_folds": 3})
        if state.get("uap_active_model") is not None:
            model = state["uap_active_model"]
            X, y = state["uap_active_X_test"], state["uap_active_y_test"]
            predictions = np.asarray(model.predict(X), dtype=float)
            truth = np.asarray(y, dtype=float)
            r2 = float(1 - np.sum((truth - predictions) ** 2) / np.sum((truth - truth.mean()) ** 2))
            results["independent_holdout_metrics"] = {"n": len(y), "r2": r2, "rmse": float(np.sqrt(np.mean((truth - predictions) ** 2))), "mae": float(np.mean(np.abs(truth - predictions)))}
            results["automl_reported"] = {key: automl.get(key) for key in ("best_score", "primary_metric", "metadata", "best_model_name")}
            reported_score = automl.get("best_score")
            expected_score = results["independent_holdout_metrics"].get(automl.get("primary_metric"))
            check("automl_holdout_metric", reported_score is not None and expected_score is not None and abs(reported_score - expected_score) < 1e-5,
                  expected=expected_score, actual=reported_score, metric=automl.get("primary_metric"))
            heldout_raw = state["uap_df"].loc[y.index]
            results["batch_input_rows"] = len(heldout_raw)
            request("06", "predict_batch", "/s06/predict-batch", files={"file": ("holdout.csv", heldout_raw.to_csv(index=False).encode(), "text/csv")})
            scored = state.get("uap_future_prediction_result", {}).get("scored_df")
            if scored is not None:
                difference = float(np.max(np.abs(scored["predicted_price"].to_numpy(dtype=float) - predictions)))
                check("batch_matches_holdout_predictions", difference < 1e-5, max_abs_difference=difference, rows=len(scored))
            request("07", "explain", "/s07/explain", json={"row_index": 0})
            request("07", "fairness", "/s07/fairness", json={"sensitive_col": "cut"})
            request("11", "register", "/s11/register", json={"model_name": "real_diamonds", "stage": "Staging"})
        sim = request("08", "simulation", "/s08/simulate", json={"target_col": "price", "n_simulations": 25000, "horizon_steps": 12, "seed": 173})
        mu = float(state["uap_df"].price.mean())
        sigma = float(state["uap_df"].price.std(ddof=0)) * np.sqrt(1 + 12 / 16)
        results["simulation_reference"] = {"mean": mu, "std": sigma, "mean_mc_se_iid_reference": sigma / np.sqrt(25000), "actual": sim.get("simulation")}
        request("09", "category_graph", "/s09/graph", json={"source_col": "cut", "target_col": "color", "run_supervised": False, "run_neural_gae": False})
        request("10", "dag", "/s10/run", json={"stages": ["quality", "clean", "eda", "features"], "target": "price"})
        request("11", "drift", "/s11/drift", json={"split_ratio": .5})
        request("12", "report", "/s12/compile", json={"title": "Observed diamonds benchmark", "include_dataset_appendix": False})
        request("12", "html_export", "/s12/export/html", method="get")
        request("13", "copilot", "/s13/chat", json={"message": "Summarize my active dataset"})
        quick = request("14", "ridge", "/s14/quick-train", json={"method": "ridge", "target": "price"})
        entry = state.get("uap_baseline_models", {}).get("price", {}).get("Linear Baseline (Ridge)")
        if entry is not None:
            train, _, _ = get_active_split_frames(state, state["uap_df"])
            columns = entry["feature_cols"]
            prep = entry["input_preprocessor"]
            features = prep.transform(train.drop(columns=["price"]))[columns].to_numpy(dtype=float)
            truth = train.price.to_numpy(dtype=float)
            center = features.mean(axis=0)
            centered = features - center
            coef = np.linalg.solve(centered.T @ centered + np.eye(centered.shape[1]), centered.T @ (truth - truth.mean()))
            heldout_x, heldout_y = entry["evaluation_holdout"]
            reference_prediction = (heldout_x.to_numpy(dtype=float) - center) @ coef + truth.mean()
            model_prediction = entry["model"].predict(heldout_x)
            maximum = float(np.max(np.abs(reference_prediction - model_prediction)))
            ref_r2 = float(1 - np.sum((heldout_y.to_numpy() - reference_prediction) ** 2) / np.sum((heldout_y.to_numpy() - heldout_y.mean()) ** 2))
            check("ridge_closed_form_predictions", maximum < 1e-5, max_abs_difference=maximum, independent_r2=ref_r2, reported_score=quick.get("score"))
        request("14", "supervisory_single", "/s14/evaluate-single", json={"record": frame.iloc[0].drop(labels="price").to_dict(), "actual_value": float(frame.iloc[0].price)})
        if state.get("uap_active_model") is not None:
            supervised = request("14", "supervisory_batch", "/s14/evaluate-file", data={"actual_col": "price"},
                files={"file": ("holdout.csv", heldout_raw.to_csv(index=False).encode(), "text/csv")})
            check("supervisory_batch_row_count", supervised.get("row_counts", {}).get("scored_rows") == len(heldout_raw),
                expected=len(heldout_raw), actual=supervised.get("row_counts", {}).get("scored_rows"))
            actual_rmse = supervised.get("kpis", {}).get("rmse")
            expected_rmse = results["independent_holdout_metrics"]["rmse"]
            check("supervisory_batch_rmse", actual_rmse is not None and abs(actual_rmse - expected_rmse) < 1e-4,
                expected=expected_rmse, actual=actual_rmse)
    results["workflow_wall_seconds"] = time.perf_counter() - start
    results["completed"] = True
    save()
    client.close()


if __name__ == "__main__":
    main()
