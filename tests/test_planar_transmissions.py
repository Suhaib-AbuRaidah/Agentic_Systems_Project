from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from harness import WarmEnvironment, run

from articraft.agent.tools import ToolContext, get
from articraft.agent.workspace.local import LocalWorkspace
from articraft.agent.workspace.planar_synthesis_worker import main as solve_task
from articraft.sdk._planar_synthesis import (
    PlanarModel,
    SpecificationError,
    fivebar_example,
    synthesize_planar_mechanism,
)


def joint(name: str, kind: str, a: list[str], b: list[str]) -> dict:
    return {"id": name, "type": kind, "a": a, "b": b}


def gear_spec() -> dict:
    return {
        "units": "m",
        "bodies": [
            {"id": "ground", "ground": True, "frames": {"a": [0, 0, 0], "b": [0.05, 0, 0]}},
            {"id": "input", "frames": {"axis": [0, 0, 0]}},
            {"id": "output", "pose": [0.05, 0, 0], "frames": {"axis": [0, 0, 0]}},
        ],
        "joints": [
            joint("in", "revolute", ["ground", "a"], ["input", "axis"]),
            joint("out", "revolute", ["ground", "b"], ["output", "axis"]),
        ],
        "transmissions": [
            {
                "id": "mesh",
                "type": "gear",
                "joints": ["in", "out"],
                "pitch_radius_a": 0.02,
                "pitch_radius_b": 0.03,
                "phase": 0.11,
            }
        ],
        "drivers": [{"joint": "in", "values": [0.15, 0.55, 0.85, 1.25]}],
        "design": {"mode": "explicit"},
        "options": {"closure_tolerance": 1e-7, "angular_closure_tolerance": 1e-7},
    }


def add_rack(spec: dict, pinion: str, *, radius: float, side: int) -> None:
    ground = spec["bodies"][0]["frames"]
    pinion_joint = next(item for item in spec["joints"] if item["id"] == pinion)
    ground["rail"] = [0.0, ground[pinion_joint["a"][1]][1] - side * (radius + 0.004), 0.0]
    spec["bodies"].append(
        {
            "id": "rack",
            "pose": [0.002, ground["rail"][1], 0],
            "frames": {"slider": [0, 0, 0]},
        }
    )
    spec["joints"].append(joint("slide", "prismatic", ["ground", "rail"], ["rack", "slider"]))
    spec["transmissions"].append(
        {
            "id": "rack_mesh",
            "type": "rack_and_pinion",
            "joints": [pinion, "slide"],
            "pitch_radius": radius,
            "pitch_line_offset": side * 0.004,
            "side": side,
            "offset": 0.002,
        }
    )


def assert_transmission_motion(result: dict, mobility: int = 1) -> None:
    validation = result["validation"]
    assert result["status"] == "success", result
    assert validation["continuation_pass"]
    assert validation["sampled_mobility_rank_min"] == mobility
    assert validation["sampled_mobility_rank_max"] == mobility
    assert math.isfinite(validation["jacobian_condition_number_max"])
    motion = result["motion"]
    names = {item["id"] for item in result["mechanism"]["transmissions"]}
    assert len(motion["transmission_residuals"]) == len(motion["joint_coordinates"])
    assert len(motion["intermediate"]) == 2 * (len(motion["joint_coordinates"]) - 1)
    for residuals in [
        *motion["transmission_residuals"],
        *(sample["transmission_residuals"] for sample in motion["intermediate"]),
    ]:
        assert residuals.keys() == names
        for residual in residuals.values():
            assert max(abs(error) for error in residual.values()) < 1e-7


def test_gear_preserves_unwrapped_coordinates_and_serializes_through_worker(tmp_path: Path) -> None:
    spec = gear_spec()
    angles = [math.tau + angle for angle in spec["drivers"][0]["values"]]
    spec["drivers"][0]["values"] = angles
    model = PlanarModel(spec)
    initial = model.initial_q()
    assert initial[:, 2] == pytest.approx(angles, abs=1e-6)
    assert initial[:, 5] == pytest.approx([0.11 - 2 / 3 * a for a in angles], abs=1e-6)
    task = tmp_path / "task.json"
    output = tmp_path / "result.json"
    task.write_text(json.dumps(spec))
    solve_task(task, output)
    result = json.loads(output.read_text())
    assert_transmission_motion(result)
    assert result["validation"]["generic_mobility_count"] == 1
    assert result["mechanism"]["transmissions"] == spec["transmissions"]
    for waypoint, angle in zip(result["motion"]["joint_coordinates"], angles, strict=True):
        assert waypoint == pytest.approx({"in": angle, "out": 0.11 - 2 / 3 * angle})


def test_target_only_gear_infers_a_drive_from_unwrapped_motion() -> None:
    spec = gear_spec()
    angles = [math.tau + angle for angle in spec.pop("drivers")[0]["values"]]
    spec["targets"] = [{"body": "input", "orientations": angles}]
    spec["options"].update(smoothness=0, orientation_tolerance=1e-7)
    model = PlanarModel(spec)
    assert model.initial_q()[:, 2] == pytest.approx(angles, abs=1e-5)
    result = model.solve()
    assert_transmission_motion(result)
    assert result["validation"]["continuation_driver_source"] == "inferred_from_solved_motion"
    assert result["validation"]["continuation_driver_joint_ids"] == ["in"]


@pytest.mark.parametrize("side", [-1, 1])
def test_rack_synthesizes_radius_motion_offset_and_pitch_line(side: int) -> None:
    spec = gear_spec()
    spec["bodies"].pop()
    del spec["bodies"][0]["frames"]["b"]
    spec["joints"].pop()
    spec["transmissions"].clear()
    add_rack(spec, "in", radius=0.018, side=side)
    # Turn the guide and its initial rack pose together to exercise the local normal.
    guide_angle = 0.4
    axis = np.array([math.cos(guide_angle), math.sin(guide_angle)])
    normal = np.array([-axis[1], axis[0]])
    origin = -side * 0.022 * normal
    spec["bodies"][0]["frames"]["rail"] = [*origin, guide_angle]
    spec["bodies"][-1]["pose"] = [*(origin + 0.002 * axis), guide_angle]
    angles = spec["drivers"][0]["values"]
    expected = [0.002 + side * 0.018 * angle for angle in angles]
    spec["targets"] = [
        {
            "body": "rack",
            "frame": "slider",
            "positions": [(origin + position * axis).tolist() for position in expected],
        }
    ]
    spec["transmissions"][0].update(
        pitch_radius={"value": 0.014, "bounds": [0.010, 0.022]},
        pitch_line_offset={"value": 0.0, "bounds": [-0.01, 0.01]},
        offset={"value": 0.0, "bounds": [-0.01, 0.01]},
    )
    spec["options"].update(regularization=0, smoothness=0, trajectory_tolerance=1e-7)

    result = synthesize_planar_mechanism(spec)
    assert_transmission_motion(result)
    changes = {change["path"]: change["optimized"] for change in result["design_changes"]}
    assert changes == pytest.approx(
        {
            "transmissions.rack_mesh.pitch_radius": 0.018,
            "transmissions.rack_mesh.pitch_line_offset": side * 0.004,
            "transmissions.rack_mesh.offset": 0.002,
        },
        abs=1e-7,
    )
    assert [p["slide"] for p in result["motion"]["joint_coordinates"]] == pytest.approx(expected)
    optimized = result["mechanism"]["transmissions"][0]
    assert optimized["pitch_radius"]["bounds"] == [0.01, 0.022]
    assert optimized["pitch_radius"]["value"] == pytest.approx(0.018)
    assert_transmission_motion(synthesize_planar_mechanism(result["mechanism"]))


@pytest.mark.parametrize("prescribed_output", [False, True])
def test_gear_synthesizes_radii_and_phase_from_motion_and_center_distance(
    prescribed_output: bool,
) -> None:
    spec = gear_spec()
    spec["transmissions"][0].update(
        pitch_radius_a={"value": 0.023, "bounds": [0.015, 0.03]},
        pitch_radius_b={"value": 0.032, "bounds": [0.02, 0.04]},
        phase={"value": 0.0, "bounds": [-0.1, 0.3]},
    )
    orientations = [0.035, -0.165, -0.315, -0.515]
    if prescribed_output:
        spec["drivers"].append({"joint": "out", "values": orientations})
    else:
        spec["targets"] = [{"body": "output", "orientations": orientations}]
    spec["options"].update(regularization=0, smoothness=0, orientation_tolerance=1e-7)
    result = synthesize_planar_mechanism(spec)
    assert_transmission_motion(result)
    changes = {change["path"]: change["optimized"] for change in result["design_changes"]}
    assert changes == pytest.approx(
        {
            "transmissions.mesh.pitch_radius_a": 1 / 60,
            "transmissions.mesh.pitch_radius_b": 1 / 30,
            "transmissions.mesh.phase": 0.11,
        },
        abs=1e-7,
    )


@pytest.mark.parametrize("drive_output", [False, True])
def test_gear_and_rack_couple_a_closed_five_bar(drive_output: bool) -> None:
    spec = fivebar_example(samples=5)
    del spec["targets"]
    for body in spec["bodies"]:
        pose = body.setdefault("pose", [0, 0, 0])
        pose[:2] = [value * 0.001 for value in pose[:2]]
        for frame in body["frames"].values():
            frame[:2] = [value * 0.001 for value in frame[:2]]
    spec["units"] = "m"
    spec["design"] = {"mode": "explicit"}
    del spec["geometry_constraints"]
    spec["transmissions"] = [
        {
            "id": "mesh",
            "type": "gear",
            "joints": ["A", "E"],
            "pitch_radius_a": 0.06,
            "pitch_radius_b": 0.08,
            "phase": 2.85,
        }
    ]
    add_rack(spec, "E", radius=0.02, side=1)
    spec["options"].update(closure_tolerance=1e-7)
    angles = spec["drivers"][0]["values"]
    follower = [2.85 - 0.75 * angle for angle in angles]
    if drive_output:
        spec["drivers"][1]["values"] = follower
    else:
        spec["drivers"].pop()

    result = synthesize_planar_mechanism(spec)
    assert_transmission_motion(result)
    assert result["validation"]["generic_mobility_count"] == 1
    assert result["validation"]["closure_max_length_units"] < 1e-7
    assert result["validation"]["continuation_max_closure_length_units"] < 1e-7
    assert [p["E"] for p in result["motion"]["joint_coordinates"]] == pytest.approx(follower)
    assert [p["slide"] for p in result["motion"]["joint_coordinates"]] == pytest.approx(
        [0.002 + 0.02 * angle for angle in follower]
    )


def test_moving_transmission_geometry_constrains_carrier_mobility() -> None:
    spec = gear_spec()
    spec["bodies"].append(
        {"id": "carrier", "pose": [0.06, 0, 0], "frames": {"slide": [0, 0, 0], "hub": [0, 0, 0]}}
    )
    spec["bodies"][0]["frames"]["rail"] = [0, 0, 0]
    spec["joints"][1]["a"] = ["carrier", "hub"]
    spec["joints"].append(
        joint("carrier_slide", "prismatic", ["ground", "rail"], ["carrier", "slide"])
    )
    result = synthesize_planar_mechanism(spec)
    assert_transmission_motion(result)
    assert result["validation"]["generic_mobility_count"] == 1
    for coordinates in result["motion"]["joint_coordinates"]:
        assert coordinates["carrier_slide"] == pytest.approx(0.05)


def test_gear_center_distance_changes_an_adjustable_joint_attachment() -> None:
    spec = gear_spec()
    spec["bodies"][0]["frames"]["b"] = {
        "pose": [0.046, 0, 0],
        "free": ["x"],
        "bounds": {"x": [0.04, 0.06]},
    }
    result = synthesize_planar_mechanism(spec)
    assert_transmission_motion(result)
    assert result["mechanism"]["bodies"][0]["frames"]["b"]["pose"] == pytest.approx(
        [0.05, 0, 0], abs=1e-8
    )
    assert result["design_changes"][0]["path"] == "bodies.ground.frames.b.x"


def test_transmission_geometry_can_fail_between_valid_samples() -> None:
    spec = gear_spec()
    difference = 0.6
    distance = math.hypot(0.04 + 0.03 * math.cos(difference), 0.03 * math.sin(difference))
    spec["bodies"].append(
        {
            "id": "carrier",
            "pose": [0.04, 0, -difference],
            "frames": {"pivot": [0, 0, 0], "hub": [0.03, 0, 0]},
        }
    )
    spec["bodies"][0]["frames"]["b"] = [0.04, 0, 0]
    spec["joints"][1]["a"] = ["carrier", "hub"]
    spec["joints"].append(joint("rocker", "revolute", ["ground", "b"], ["carrier", "pivot"]))
    spec["transmissions"][0]["pitch_radius_b"] = distance - 0.02
    spec["drivers"] = [
        {"joint": "in", "values": [0.15, 0.55]},
        {"joint": "rocker", "values": [-difference, difference]},
    ]
    model = PlanarModel(spec)
    exact = []
    for angle, rocker in zip([0.15, 0.55], [-difference, difference], strict=True):
        follower = 0.11 - 0.02 / (distance - 0.02) * angle
        q = [
            0,
            0,
            angle,
            0.04 + 0.03 * math.cos(rocker),
            0.03 * math.sin(rocker),
            rocker + follower,
            0.04,
            0,
            rocker,
        ]
        assert model.constraint_metrics(q, [])["transmission_geometry"] < 1e-12
        exact.append(q)
    continuation = model.verify_continuation([], exact, 1)
    assert continuation["continuation_pass"] is False
    assert continuation["continuation_max_transmission_geometry_length_units"] > 1e-4
    assert "mesh" in continuation["continuation_failures"][0]["transmission_residuals"]


def test_closed_gear_cycle_has_one_mobility_despite_redundant_constraints() -> None:
    spec = gear_spec()
    spec["transmissions"].clear()
    ground = spec["bodies"][0]
    joint_names = ["in", "out", "third", "fourth"]
    for name, pos in (("third", [0.05, 0.05, 0]), ("fourth", [0.0, 0.05, 0])):
        ground["frames"][name] = pos
        spec["bodies"].append({"id": name, "pose": pos, "frames": {"axis": [0, 0, 0]}})
        spec["joints"].append(joint(name, "revolute", ["ground", name], [name, "axis"]))
    for first, second in zip(joint_names, [*joint_names[1:], joint_names[0]], strict=True):
        spec["transmissions"].append(
            {
                "id": f"{first}_mesh",
                "type": "gear",
                "joints": [first, second],
                "pitch_radius_a": 0.025,
                "pitch_radius_b": 0.025,
            }
        )
    result = synthesize_planar_mechanism(spec)
    assert_transmission_motion(result)
    assert result["validation"]["generic_mobility_count"] == 0
    for waypoint in result["motion"]["joint_coordinates"]:
        assert waypoint["in"] == pytest.approx(waypoint["third"])
        assert waypoint["in"] == pytest.approx(-waypoint["fourth"])


@pytest.mark.parametrize("native", [False, True], ids=["saved_poses", "chrono"])
def test_transmission_tool_and_compiler_verify_rebuilt_motion(tmp_path: Path, native: bool) -> None:
    if native and not all(
        (Path(sys.prefix) / "opt" / f"articraft-{name}" / "bin/python").is_file()
        for name in ("freecad", "chrono")
    ):
        pytest.skip("Articraft native runtimes are required for FCStd")
    env = (
        LocalWorkspace(output_dir=tmp_path, artifact_format="fcstd")
        if native
        else WarmEnvironment(output_dir=tmp_path)
    )
    run_dir = env.create_run("planar-transmissions")
    workspace = run_dir / "workspace"
    spec = gear_spec()
    add_rack(spec, "out", radius=0.017, side=1)
    (workspace / "task.json").write_text(json.dumps(spec))
    feedback = run(
        get("synthesize_planar_mechanism").run(
            ToolContext(env, run_dir, workspace), {"task_path": "task.json"}
        )
    )
    assert feedback["status"] == "success", feedback
    assert_transmission_motion(json.loads((workspace / feedback["result_path"]).read_text()))
    (workspace / "main.py").write_text(f"""
import json
from pathlib import Path
from build123d import Box
from articraft.sdk import RigidBodyAssembly, TestContext
from articraft.sdk.planar import apply_planar_joints, planar_motion_states

result = json.loads(Path({feedback["result_path"]!r}).read_text())
object_model = RigidBodyAssembly("transmissions")
for item in result["mechanism"]["bodies"]:
    object_model.rigid_body(item["id"]).add(Box(0.004, 0.004, 0.003), name="body")
apply_planar_joints(object_model, result, layers={{"input": 0.005}})

def run_tests():
    ctx = TestContext(object_model)
    for state in planar_motion_states(object_model, result):
        with ctx.state(state):
            ctx.expect_no_collision("ground", "input")
    return ctx.report()
""")
    compiled = env.compile_path(run_dir)
    assert compiled["status"] == "success", compiled
    assert "planar transmissions" in str(compiled["test_report"])


@pytest.mark.parametrize("mismatch", ["gear_center", "rack_pitch_line", "prescribed_motion"])
def test_incompatible_transmission_is_reported(mismatch: str) -> None:
    spec = gear_spec()
    length_error = "transmission_geometry_max_length_units"
    if mismatch == "gear_center":
        spec["transmissions"][0]["pitch_radius_a"] = 0.021
    elif mismatch == "rack_pitch_line":
        add_rack(spec, "in", radius=0.02, side=1)
        spec["transmissions"][-1]["pitch_line_offset"] += 0.001
    else:
        spec["drivers"].append({"joint": "out", "values": [0.3, 0.3, 0.3, 0.3]})
    result = synthesize_planar_mechanism(spec)
    assert result["status"] == "infeasible_or_unverified"
    validation = result["validation"]
    assert validation["continuation_pass"] is False
    if mismatch != "prescribed_motion":
        assert validation[length_error] == pytest.approx(0.001)
        assert validation["continuation_max_transmission_geometry_length_units"] == pytest.approx(
            0.001
        )
    else:
        assert (
            max(
                validation["continuation_max_transmission_angle_radians"],
                validation["continuation_max_driver_angle_radians"],
            )
            > 0.01
        )


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"joints": ["in", "missing"]}, "joints"),
        ({"joints": ["in", "in"]}, "joints"),
        ({"type": "rack_and_pinion"}, "prismatic"),
        ({"pitch_radius_a": 0}, "positive"),
        ({"pitch_radius_a": {"value": 1, "bounds": [0, 2]}}, "bounds"),
        ({"phase": {"value": 2, "bounds": [0, 1]}}, "bounds"),
        ({"phase": float("nan")}, "finite"),
    ],
)
def test_invalid_transmission_input(changes: dict, error: str) -> None:
    spec = gear_spec()
    spec["transmissions"][0].update(changes)
    with pytest.raises(SpecificationError, match=error):
        PlanarModel(spec)
