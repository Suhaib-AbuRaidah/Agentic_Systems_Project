from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from harness import WarmEnvironment, run

from articraft.agent.tools import ToolContext, get
from articraft.agent.workspace.local import LocalWorkspace
from articraft.sdk._planar_synthesis import (
    PlanarModel,
    SpecificationError,
    fourbar_example,
    slidercrank_example,
)
from articraft.sdk.chrono import ChronoKinematics
from articraft.viewer import load_viewer_run

MAIN = """
import json
from pathlib import Path

from build123d import Box

from articraft.sdk import RigidBodyAssembly, TestContext
from articraft.sdk.planar import apply_planar_joints, planar_motion_states

result = json.loads(Path({result_path!r}).read_text())
object_model = RigidBodyAssembly("planar")
for item in result["mechanism"]["bodies"]:
    body = object_model.rigid_body(item["id"])
    body.add(Box(0.005, 0.005, 0.003), name="body")
layers = {{item["id"]: 0.006 * i for i, item in enumerate(result["mechanism"]["bodies"])}}
apply_planar_joints(object_model, result, layers=layers)
planar_targets = {targets}

def run_tests():
    ctx = TestContext(object_model)
    for state in planar_motion_states(object_model, result):
        with ctx.state(state):
            ctx.expect_no_collision("ground", "crank")
    return ctx.report()
"""


def task_spec(driver_only: bool) -> dict:
    spec = (slidercrank_example if driver_only else fourbar_example)(samples=7)
    spec["units"] = "m"
    for body in spec["bodies"]:
        body["pose"][:2] = [value / 1000 for value in body["pose"][:2]]
        for frame in body["frames"].values():
            frame[:2] = [value / 1000 for value in frame[:2]]
        for point in body.get("points", {}).values():
            point["xy"] = [value / 1000 for value in point["xy"]]
            point["bounds"] = {
                axis: [value / 1000 for value in limits]
                for axis, limits in point.get("bounds", {}).items()
            }
    if driver_only:
        del spec["targets"]
        spec["design"] = {"mode": "explicit"}
        next(joint for joint in spec["joints"] if joint["id"] == "rail")["limits"] = [0.08, 0.12]
    else:
        spec["targets"][0]["positions"] = [
            [x / 1000, y / 1000] for x, y in spec["targets"][0]["positions"]
        ]
    spec["options"].update(trajectory_tolerance=0.0005, closure_tolerance=1e-6)
    return spec


def test_planar_rejects_incompatible_fixed_distance() -> None:
    spec = fourbar_example(samples=7)
    spec["geometry_constraints"] = [
        {
            "type": "distance",
            "body": "ground",
            "a": ["frame", "A"],
            "b": ["frame", "D"],
            "max": 110,
        }
    ]
    with pytest.raises(SpecificationError, match=r"Fixed distance on ground .* is 120, outside"):
        PlanarModel(spec).solve()


@pytest.mark.parametrize(
    ("native", "driver_only", "inferred"),
    [
        (False, False, False),
        (False, True, False),
        (True, False, False),
        (True, True, False),
        (True, False, True),
    ],
    ids=["usdz-target", "usdz-driver", "fcstd-target", "fcstd-reversing", "fcstd-inferred"],
)
def test_planar_tool_and_compiler_verify_saved_linkage(
    tmp_path: Path, driver_only: bool, native: bool, inferred: bool
) -> None:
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
    run_dir = env.create_run("planar")
    workspace = run_dir / "workspace"
    spec = task_spec(driver_only)
    if native and driver_only:
        spec["drivers"][0]["values"] = [-0.6, -0.25, 0.4, 0.75, 0.62, 0.8, 1.0]
    if inferred:
        spec["drivers"] = [{"joint": "A", "monotonic": "increasing"}]
    task = workspace / "planar_task.json"
    task.write_text(json.dumps(spec))
    feedback = run(
        get("synthesize_planar_mechanism").run(
            ToolContext(env, run_dir, workspace), {"task_path": task.name}
        )
    )
    assert feedback["status"] == "success", feedback
    assert feedback["validation"]["continuation_pass"]
    report = json.loads((workspace / feedback["result_path"]).read_text())
    assert len(report["motion"]["intermediate"]) == 12
    targets = "[]"
    wrong_targets = targets
    if not driver_only:
        assert feedback["design_changes"]
        tip = next(body for body in report["mechanism"]["bodies"] if body["id"] == "coupler")
        x, y = tip["points"]["trace"]["xy"]
        targets = f'[object_model.get_rigid_body("coupler").at(({x!r}, {y!r}, 0))]'
        wrong_targets = targets.replace(repr(x), repr(x + 0.03))
    main = workspace / "main.py"
    if not driver_only and not inferred:
        main.write_text(MAIN.format(result_path=feedback["result_path"], targets="[]"))
        rejected = env.compile_path(run_dir)
        assert rejected["status"] == "error"
        assert "coupler.trace" in rejected["error"]
    main.write_text(MAIN.format(result_path=feedback["result_path"], targets=targets))
    result = env.compile_path(run_dir)
    assert result["status"] == "success", result.get("error") or result.get("test_report")
    assert "planar loop motion" in result["test_report"]["checks"]
    if native:
        assert not result["usdz"]
        trajectory = ChronoKinematics(result["fcstd"]).simulate(samples=7)
        assert all(sample.state is not None for sample in trajectory), trajectory[-1]
        drive = spec["drivers"][0]
        if inferred:
            assert report["validation"]["continuation_driver_joint_ids"] == [drive["joint"]]
            drive_values = [
                float(point[drive["joint"]]) for point in report["motion"]["joint_coordinates"]
            ]
        else:
            drive_values = [float(value) for value in drive["values"]]
        states = [sample.state for sample in trajectory if sample.state is not None]
        assert [state.dof_positions[drive["joint"] + ".rotZ"] for state in states] == pytest.approx(
            [value - drive_values[0] for value in drive_values], abs=1e-7
        )
        closing_joint = spec["joints"][-1]["id"]
        assert trajectory[-1].residuals[f"joint:{closing_joint}:linear_m"] < 1e-7
        if driver_only:
            values = [state.dof_positions["rail.transX"] for state in states]
            expected = [point["rail"] for point in report["motion"]["joint_coordinates"]]
            assert values == pytest.approx([value - expected[0] for value in expected], abs=1e-6)
        elif not inferred:
            main.write_text(MAIN.format(result_path=feedback["result_path"], targets=wrong_targets))
            rejected = env.compile_path(run_dir)
            assert rejected["status"] == "error"
            assert "planar waypoint position" in str(rejected["test_report"])
        return
    # A clean linkage on separate layers: the solved cycle was collision-checked and
    # the solver target re-checked, so nothing needs a human look.
    assert result["review_reasons"] == [], result["review_reasons"]
    viewer = load_viewer_run(run_dir)
    version = Path(result["usdz"]).stem
    playback = json.loads(viewer.trajectories[version].read_text())
    frames = playback["body_frames"]
    assert len(frames) == 19
    follower = "slider" if driver_only else "coupler"
    assert frames[0]["bodies"][follower]["pos"] != frames[-1]["bodies"][follower]["pos"]

    if not driver_only:
        assert playback["base_body"] == "ground"
        assert playback["tcp"]["body"] == "coupler"
        assert [point[:2] for point in playback["target_positions_m"]] == spec["targets"][0][
            "positions"
        ]
        assert len(playback["achieved_positions_m"]) == len(frames)
        assert playback["achieved_positions_m"][0][2] == pytest.approx(0.012)
        main.write_text(MAIN.format(result_path=feedback["result_path"], targets=wrong_targets))
        rejected = env.compile_path(run_dir)
        assert rejected["status"] == "error"
        assert "planar waypoint position" in str(rejected["test_report"])
    else:
        assert "target_positions_m" not in playback
    task.write_text(task.read_text() + "\n")
    assert "Planar task changed" in env.compile_path(run_dir)["error"]
