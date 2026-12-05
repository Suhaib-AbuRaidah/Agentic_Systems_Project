"""Replay the archived transfer carriage and reproduce its benchmark scores."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from pxr import Usd

from articraft.sdk.chrono import ChronoKinematics
from articraft.viewer import _read_version

HERE = Path(__file__).resolve().parent


def require(condition: bool, explanation: str) -> None:
    if not condition:
        raise ValueError(explanation)


def checked_file(fixture: dict[str, str]) -> Path:
    path = HERE / fixture["file"]
    require(
        hashlib.sha256(path.read_bytes()).hexdigest() == fixture["sha256"],
        f"Fixture checksum mismatch: {path.name}",
    )
    return path


def maximum_errors(
    positions: np.ndarray, angles: np.ndarray, target_x: np.ndarray, target_angle: np.ndarray
) -> tuple[float, float]:
    return (
        float(np.max(np.abs(positions - target_x))),
        float(np.rad2deg(np.max(np.abs(angles - target_angle)))),
    )


def main() -> None:
    data = json.loads((HERE / "measurements.json").read_text(encoding="utf-8"))
    fixture = data["geared_carriage_replay"]
    checked_file(fixture["prompt"])
    count = data["benchmark"]["samples_per_complete_replay"]
    t = np.linspace(0, 1, count)
    u = np.clip(np.where(t <= 0.4, t / 0.4, (t - 0.6) / 0.4), 0, 1)
    s = u**3 * (10 + u * (-15 + 6 * u))
    fraction = np.where(t <= 0.4, s, np.where(t <= 0.6, 1, 1 - s))
    target_x = 0.24 * np.pi * fraction
    target_angle = -2 * np.pi * fraction

    solver = ChronoKinematics(checked_file(fixture["native"]))
    require(
        [drive["axis"] for drive in solver._model["drives"]] == ["input_hinge.rotZ"],
        "The stored drive should actuate only the input shaft.",
    )
    samples = solver.simulate(samples=count)
    require(len(samples) == count, "Chrono did not complete the sampling grid.")
    carriages, shaft_angles = [], []
    for sample in samples:
        if sample.state is None:
            raise ValueError(f"Chrono solve failed: {sample.diagnostic}")
        state = sample.state
        base_inverse = np.linalg.inv(state.matrix("ground"))
        carriages.append((base_inverse @ state.matrix("carriage"))[0, 3])
        shaft = base_inverse @ state.matrix("compound")
        shaft_angles.append(np.arctan2(shaft[1, 0], shaft[0, 0]))
    x = np.asarray(carriages) - carriages[0]
    angles = np.unwrap(shaft_angles) - shaft_angles[0]
    native_x, native_angle = maximum_errors(x, angles, target_x, target_angle)
    expected = fixture["native_measurement"]
    require(
        abs(native_x - expected["position_max_error_m"]) <= 5e-6
        and abs(native_angle - expected["angular_max_error_deg"]) <= 0.002,
        "Native replay differs from the archived score outside the reproduction tolerance.",
    )

    usd = checked_file(fixture["baseline"])
    stage = Usd.Stage.Open(str(usd))
    require(stage is not None, "The paired USDZ could not be reopened.")
    require(
        all(
            not attr.GetNumTimeSamples()
            for prim in stage.Traverse()
            for attr in prim.GetAttributes()
        ),
        "The paired USDZ should contain static transforms.",
    )
    joints = _read_version(usd)["model"]["articulations"]
    require(
        sum(joint["type"] not in ("fixed", None) for joint in joints) == 3,
        "The paired USDZ should contain three movable joints.",
    )
    stationary_x, stationary_angle = maximum_errors(
        np.zeros_like(t), np.zeros_like(t), target_x, target_angle
    )
    carriage_case = next(
        case
        for case in data["cases"]
        if case["scenario"] == "Geared rack-and-pinion transfer carriage"
    )
    expected_baseline = carriage_case["baseline"]["independent_measurement"]
    require(
        abs(stationary_x - expected_baseline["position_max_error_m"]) <= 1e-10
        and abs(stationary_angle - expected_baseline["angular_max_error_deg"]) <= 1e-8,
        "Stationary baseline replay disagrees with the archived result.",
    )

    preview_t, preview_x, preview_angle = np.asarray(fixture["baseline_preview"]).T
    require(np.allclose(t, preview_t, atol=1e-12, rtol=0), "Preview grid does not match targets.")
    scripted_x, scripted_angle = maximum_errors(preview_x, preview_angle, target_x, target_angle)
    require(
        scripted_x <= 1e-10 and scripted_angle <= 1e-8,
        "Direct preview exceeds numerical tolerance.",
    )

    print(f"Native drive: {len(samples)}/{count} solved, reach {np.max(x):.6f} m")
    print(f"Native drive: {native_x * 1000:.6f} mm, {native_angle:.6f} deg maximum errors")
    print(f"Stationary baseline: {stationary_x * 1000:.6f} mm, {stationary_angle:.6f} deg")
    print(f"Saved direct preview: {scripted_x * 1000:.3g} mm, {scripted_angle:.3g} deg")


if __name__ == "__main__":
    main()
