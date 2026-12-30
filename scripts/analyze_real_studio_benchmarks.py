"""Recalculate independent numerical references and export observed benchmark evidence."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    checks = []
    timings = []
    for path in sorted((args.root / "results").glob("*/measurements.json")):
        result = json.loads(path.read_text())
        name = path.parent.name
        summaries.append({"run": name, **{key: value for key, value in result.items() if key not in {
            "steps", "pearson_response", "automl_reported", "simulation_reference"}}})
        timings.extend({"run": name, "rows": result["selected_rows"], **step} for step in result["steps"])
        if result["workload"] == "diamonds":
            df = pd.read_csv(args.root / "data/diamonds.csv").drop(columns="rownames")
            if "10000" in name:
                df = df.sample(n=10000, random_state=173).sort_index()
            df = df.drop_duplicates().reset_index(drop=True)
            for response in path.parent.glob("*.response"):
                if response.name.endswith("pearson.response"):
                    body = json.loads(response.read_text())
                    actual = body["result"]["statistic"]
                    x = df.carat.to_numpy() - df.carat.mean()
                    y = df.price.to_numpy() - df.price.mean()
                    expected = float((x @ y) / math.sqrt((x @ x) * (y @ y)))
                    checks.append({"run": name, "check": "centered_dot_product_Pearson", "expected": expected,
                        "actual": actual, "abs_difference": abs(actual - expected), "passed": abs(actual - expected) < 1e-5})
                if response.name.endswith("category_graph.response"):
                    body = json.loads(response.read_text())
                    edges = {tuple(sorted(pair)) for pair in df[["cut", "color"]].itertuples(index=False, name=None)}
                    nodes = set(df.cut) | set(df.color)
                    checks.append({"run": name, "check": "graph_nodes_edges", "expected": [len(nodes), len(edges)],
                        "actual": [body["structure"]["n_nodes"], body["structure"]["n_edges"]],
                        "passed": body["structure"]["n_nodes"] == len(nodes) and body["structure"]["n_edges"] == len(edges)})
                if response.name.endswith("drift.response"):
                    body = json.loads(response.read_text())
                    for feature in body["drift_report"]["features"]:
                        if feature.get("ks_statistic") is None:
                            continue
                        column = feature["column"]
                        values = df[column].dropna().to_numpy(dtype=float)
                        left, right = np.sort(values[:len(df) // 2]), np.sort(values[len(df) // 2:])
                        support = np.unique(np.r_[left, right])
                        distance = float(np.max(np.abs(np.searchsorted(left, support, side="right") / len(left)
                            - np.searchsorted(right, support, side="right") / len(right))))
                        actual = feature["ks_statistic"]
                        checks.append({"run": name, "check": "empirical_CDF_KS_" + column,
                            "expected": distance, "actual": actual, "abs_difference": abs(actual - distance),
                            "passed": abs(actual - distance) < 1e-6})
                if response.name.endswith("copilot.response"):
                    body = json.loads(response.read_text())
                    tool_result = body["tool_calls"][0]["result"]
                    checks.append({"run": name, "check": "copilot_dataset_counts", "passed":
                        tool_result["rows"] == len(df) and tool_result["columns"] == len(df.columns)
                        and tool_result["missing_cells"] == int(df.isna().sum().sum()),
                        "provider": body["provider_used"]})
            if "simulation_reference" in result:
                ref = result["simulation_reference"]
                actual = ref["actual"]
                mean_error = abs(actual["mean"] - ref["mean"])
                std_relative_error = abs(actual["std"] - ref["std"]) / ref["std"]
                checks.append({"run": name, "check": "normal_scenario_moments", "expected_mean": ref["mean"],
                    "actual_mean": actual["mean"], "expected_std": ref["std"], "actual_std": actual["std"],
                    "mean_error_in_iid_SE": mean_error / ref["mean_mc_se_iid_reference"], "std_relative_error": std_relative_error,
                    "passed": mean_error < 5 * ref["mean_mc_se_iid_reference"] and std_relative_error < .02,
                    "scope": "configured hypothetical normal scenario, not a calibrated diamond price forecast"})
        else:
            for response in path.parent.glob("*.response"):
                if response.name.endswith("route_graph.response"):
                    df = pd.read_csv(args.root / "data/flights.csv", usecols=["origin", "dest"])
                    edges = {tuple(sorted(pair)) for pair in df.itertuples(index=False, name=None)}
                    nodes = set(df.origin) | set(df.dest)
                    actual = json.loads(response.read_text())["structure"]
                    checks.append({"run": name, "check": "flight_graph_nodes_edges", "expected": [len(nodes), len(edges)],
                        "actual": [actual["n_nodes"], actual["n_edges"]], "passed": actual["n_nodes"] == len(nodes) and actual["n_edges"] == len(edges)})
                if response.name.endswith("-forecast.response"):
                    body = json.loads(response.read_text())["classical_summary"]
                    df = pd.read_csv(args.root / "data/flights.csv", usecols=["time_hour"])
                    counts = df.assign(timestamp=pd.to_datetime(df.time_hour, utc=True)).set_index("timestamp").resample("h").size()
                    history = counts.tail(body["metadata"]["n_history"]).to_numpy(dtype=float)
                    scope = body["metadata"]["selection_scope"]
                    train = history[:scope["training_end_position"]]
                    val = history[scope["validation_start_position"]:scope["validation_end_position"]]
                    for model, predicted in {
                        "Baseline_naive": np.full(len(val), train[-1]),
                        "Baseline_drift": train[-1] + np.arange(1, len(val) + 1) * (train[-1] - train[0]) / (len(train) - 1),
                    }.items():
                        expected = float(np.sqrt(np.mean((val - predicted) ** 2)))
                        actual = body["baseline_benchmarks"][model]["rmse"]
                        checks.append({"run": name, "check": "forecast_RMSE_" + model, "expected": expected,
                            "actual": actual, "abs_difference": abs(actual - expected), "passed": abs(actual - expected) < 1e-6,
                            "validation_rows": len(val), "history_rows": len(history), "source_hourly_rows": len(counts)})
    frame = pd.DataFrame(timings)
    frame.to_csv(args.output / "timings.csv", index=False)
    (args.output / "evidence.json").write_text(json.dumps({"runs": summaries, "independent_checks": checks}, indent=2))
    # First-run scaling comparisons use exactly the same 25 operations, excluding
    # later-added batch requests, and are not population tail-latency estimates.
    small = frame[frame.run == "diamonds-10000-r1"].groupby("studio").wall_seconds.sum()
    large = frame[frame.run == "diamonds-full-r1"].groupby("studio").wall_seconds.sum()
    ratio = 53794 / 10000
    table = pd.DataFrame({"10000_rows_seconds": small, "53794_rows_seconds": large, "linear_prediction_seconds": small * ratio})
    table["observed_over_linear"] = table["53794_rows_seconds"] / table["linear_prediction_seconds"]
    table.to_csv(args.output / "studio_scaling.csv")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    positions = np.arange(len(table))
    ax.bar(positions - .18, table["53794_rows_seconds"], .36, label="Measured: 53,794 rows")
    ax.bar(positions + .18, table["linear_prediction_seconds"], .36, label="Linear estimate from 10,000 rows")
    ax.set_xticks(positions, table.index)
    ax.set_yscale("log")
    ax.set_ylabel("Seconds per studio (log scale)")
    ax.set_xlabel("Studio")
    ax.set_title("Observed diamond workflow: measured time versus linear scaling")
    ax.legend()
    fig.savefig(args.output / "studio_scaling.png", dpi=180)
    plt.close(fig)
    print(json.dumps({"runs": len(summaries), "independent_checks": len(checks), "failed": [r for r in checks if not r["passed"]]}, indent=2))


if __name__ == "__main__":
    main()
