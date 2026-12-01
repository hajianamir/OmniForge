"""Numerical and public API regressions for closed-loop twin telemetry."""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.core.exceptions import SimulationError
from omniforge.simulation import ClosedLoopMPCController, DigitalTwinEngine, build_default_twin


def test_observation_can_violate_bounds_despite_feasible_mpc_plan() -> None:
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}) as client:
        result = client.post("/api/workbench/s09/twin-control", json={
            "n_steps": 1, "horizon": 2, "x_min": [-1, -1], "x_max": [1, 1],
            "measurements": [[100, 0]],
        })
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["planned_constraints_satisfied"] is True
    assert body["applied_controls_within_bounds"] is True
    assert body["posterior_states_within_bounds"] is False
    assert body["all_constraints_satisfied"] is False
    assert body["constraint_scope"] == "planned_horizons_applied_controls_posterior_states"
    report = body["twin_control"]
    assert report["bounds"]["state_upper"] == [1.0, 1.0]
    assert report["step_feasibility"] == ["hard_feasible"]
    step = report["telemetry"][0]
    assert step["measurement_time"] == 1.0
    assert step["prior_state"] == step["predicted_state"] == [0.0, 0.0]
    assert not step["predicted_state_violations"]
    np.testing.assert_allclose(step["posterior_state"], [91.7293793309, 7.4510096118], rtol=1e-10)
    violations = step["posterior_state_violations"]
    assert [(item["component"], item["side"]) for item in violations] == [(0, "upper"), (1, "upper")]
    np.testing.assert_allclose([item["magnitude"] for item in violations], [90.7293793309, 6.4510096118], rtol=1e-10)
    assert body["trajectory_chart"]["measurement_times"] == [1.0]
    assert body["trajectory_chart"]["state_trajectory"] == [step["posterior_state"]]
    assert body["trajectory_chart"]["stage_cost_state"] == "prior_state"
    assert body["total_cost"] == 0.0


def _scalar_controller() -> ClosedLoopMPCController:
    return ClosedLoopMPCController(DigitalTwinEngine(
        A=np.ones((1, 1)), B=np.ones((1, 1)), H=np.ones((1, 1)),
        Q=np.zeros((1, 1)), R=np.ones((1, 1)), x0=np.zeros(1),
    ), horizon=2)


def test_reference_windows_use_future_values_and_extend_the_final_target() -> None:
    mpc = _scalar_controller()
    report = mpc.run_closed_loop(
        np.zeros((4, 1)), setpoint=np.array([[0.0], [10.0]]), measurement_times=np.array([0.25, 0.5, 0.75, 1.0]),
    )
    # For r=[0, 10] the objective is 2*u0²+(u0+u1-10)²+u1², minimized at (2, 4).
    assert report.control_history[0][0] == pytest.approx(2.0)
    assert report.setpoint == [[0.0], [10.0], [10.0], [10.0]]
    assert [step.measurement_time for step in report.telemetry] == [0.25, 0.5, 0.75, 1.0]
    assert report.measurement_time_basis == "supplied"

    # Reference entries provided beyond the last observed measurement also guide that plan.
    last = _scalar_controller().run_closed_loop(np.zeros((1, 1)), setpoint=np.array([[0.0], [10.0]]))
    assert last.control_history[0][0] == pytest.approx(2.0)

    vector = _scalar_controller().run_closed_loop(np.zeros((3, 1)), setpoint=np.array([5.0]))
    schedule = _scalar_controller().run_closed_loop(np.zeros((3, 1)), setpoint=np.array([[5.0]] * 5))
    np.testing.assert_allclose(vector.control_history, schedule.control_history)


@pytest.mark.parametrize(("measurement", "control"), [
    (np.array([1.0]), None),
    (np.array([[1.0, 2.0]]), None),
    (np.array([1.0, np.nan]), None),
    (np.array([1.0, 2.0]), np.array([0.0, 0.0])),
    (np.array([1.0, 2.0]), np.array([np.inf])),
])
def test_invalid_sensor_or_control_vector_does_not_mutate_twin(
    measurement: np.ndarray, control: np.ndarray | None,
) -> None:
    twin = build_default_twin()
    before = twin.x.copy(), twin.P.copy()
    with pytest.raises(SimulationError, match="finite values"):
        twin.assimilate(measurement, control=control)
    np.testing.assert_array_equal(twin.x, before[0])
    np.testing.assert_array_equal(twin.P, before[1])


def test_kalman_oracle_and_preflight_validation_of_all_measurements() -> None:
    twin = build_default_twin()
    x0, P0 = twin.x.copy(), twin.P.copy()
    controller = ClosedLoopMPCController(twin, horizon=2)
    with pytest.raises(SimulationError, match="Measurement"):
        controller.run_closed_loop([np.array([0.0, 10.0]), np.array([1.0])])
    np.testing.assert_array_equal(twin.x, x0)
    np.testing.assert_array_equal(twin.P, P0)

    sensor = np.array([1.0, 2.0])
    control = np.array([0.25])
    predicted = twin.A @ x0 + twin.B @ control
    covariance = twin.A @ P0 @ twin.A.T + twin.Q
    gain = np.linalg.solve(twin.H @ covariance @ twin.H.T + twin.R, twin.H @ covariance).T
    np.testing.assert_allclose(twin.assimilate(sensor, control), predicted + gain @ (sensor - twin.H @ predicted))
    np.testing.assert_allclose(twin.P, covariance - gain @ twin.H @ covariance, atol=1e-12)
