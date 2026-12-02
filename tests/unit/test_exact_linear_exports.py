"""Prediction parity of portable exact equations under changes of units and output shape."""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from omniforge.evaluation.equations import ModelEquationExtractor, ModelEquationReport


def evaluate(report: ModelEquationReport, row: dict[str, float]) -> float:
    namespace = {}
    exec(report.formula_python, namespace)
    return namespace[f"predict_{report.target_name}"](row)


@pytest.mark.parametrize("scale", [1e-14, 1.0, 1e13])
def test_exact_formula_respects_units_and_required_inputs(scale: float) -> None:
    x = pd.DataFrame({"charge": scale * np.arange(5)})
    model = make_pipeline(StandardScaler(), LinearRegression()).fit(x, np.arange(5))
    report = ModelEquationExtractor.extract(model, X_reference=x, target_name="y")
    assert "charge" in report.plain_equation
    assert report.coefficients["charge"] == pytest.approx(1 / scale, rel=1e-12, abs=0)
    with sqlite3.connect(":memory:") as database:
        x.to_sql("your_table", database, index=False)
        sql_predictions = [row[0] for row in database.execute(report.formula_sql)]
    np.testing.assert_allclose(sql_predictions, model.predict(x), atol=1e-12)
    np.testing.assert_allclose([evaluate(report, {"charge": value}) for value in x.charge], model.predict(x), atol=1e-12)
    with pytest.raises(KeyError):
        evaluate(report, {})
    with pytest.raises(ValueError, match="finite"):
        evaluate(report, {"charge": float("nan")})


@pytest.mark.parametrize("n_outputs", [1, 2])
def test_matrix_response_preserves_all_output_equations_after_reload(n_outputs: int) -> None:
    x = pd.DataFrame({"sensor": np.arange(5)})
    y = np.column_stack([x.sensor, 1 + 2 * x.sensor])[:, :n_outputs]
    model = LinearRegression().fit(x, y)
    report = ModelEquationExtractor.extract(model, target_name="measurement")
    restored = ModelEquationReport.model_validate_json(report.model_dump_json())
    assert not restored.formula_python
    assert [r.output_index for r in restored.output_equations] == list(range(n_outputs))
    result = [[evaluate(r, {"sensor": value}) for r in restored.output_equations] for value in x.sensor]
    np.testing.assert_allclose(result, model.predict(x), atol=1e-12)


@pytest.mark.skipif(shutil.which("cc") is None, reason="A C compiler is required to execute the generated formula")
def test_compiled_c_export_preserves_small_slope_in_physical_units(tmp_path: Path) -> None:
    values = pd.DataFrame({"sensor": 1e13 * np.arange(5)})
    model = LinearRegression().fit(values, np.arange(5))
    report = ModelEquationExtractor.extract(model, target_name="reading")
    source = tmp_path / "model.c"
    source.write_text(
        '#include <stdio.h>\nint main(void) { double feature_1 = 3e13;\n'
        + report.formula_c + '\nprintf("%.17g", y_hat_reading); return 0; }\n',
        encoding="utf-8",
    )
    program = tmp_path / "model"
    subprocess.run(["cc", "-std=c99", str(source), "-o", str(program)], check=True)
    result = subprocess.run([str(program)], capture_output=True, text=True, check=True)
    assert float(result.stdout) == pytest.approx(model.predict(values.iloc[[3]])[0])
