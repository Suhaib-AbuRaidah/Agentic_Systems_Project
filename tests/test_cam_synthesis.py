from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest
from harness import WarmEnvironment, run

from articraft.agent.tools import ToolContext, get
from articraft.agent.workspace.local import LocalWorkspace
from articraft.sdk import RigidBodyAssembly
from articraft.sdk.cam import apply_cam_motion, build_cam_solid, load_cam_result
from articraft.sdk.chrono import ChronoKinematics

EXAMPLE = Path(__file__).resolve().parents[1] / "cam_example_input.json"

MAIN = """
from itertools import islice

from build123d import Align, Box, Cylinder, Pos

from articraft.sdk import RigidBodyAssembly, TestContext
from articraft.sdk.cam import build_cam_solid, load_cam_result
from articraft.sdk.planar import apply_planar_joints, planar_motion_states

result = load_cam_result({result_path!r})
object_model = RigidBodyAssembly("disc_cam")
ground = object_model.rigid_body("ground")
rotor = object_model.rigid_body("rotor")
follower = object_model.rigid_body("motion_link")
ground.add(Pos(Z=-0.01) * Box(0.15, 0.15, 0.006), name="plate")
rotor.add(build_cam_solid(result), name="disc")
footprint = result["mechanism"]["cam"]["contacts"][0]["footprint"]
follower.add(Cylinder(footprint["radius"] / 1000, 0.009,
                      align=(Align.CENTER, Align.CENTER, Align.MIN)), name="roller")
apply_planar_joints(object_model, result)
cam_targets = [follower.at((0, 0, 0))]


def run_tests():
    ctx = TestContext(object_model)
    for state in islice(planar_motion_states(object_model, result), 0, None, 64):
        with ctx.state(state):
            ctx.expect_contact("rotor", "motion_link", contact_tol=0.00035)
    return ctx.report()
"""


@pytest.mark.parametrize(
    ("native", "prepared"),
    [(False, False), (True, False), (False, True)],
    ids=["standalone-usdz", "standalone-fcstd", "external-planar"],
)
def test_cam_tool_builds_and_compiles_saved_motion(
    tmp_path: Path, native: bool, prepared: bool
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
    run_dir = env.create_run("cam")
    workspace = run_dir / "workspace"
    task = workspace / "cam_task.json"
    spec = json.loads(EXAMPLE.read_text())
    spec["bodies"][1]["frames"]["rim_reference"] = [10, 0, 0]
    spec["geometry_constraints"] = [
        {
            "type": "distance",
            "body": "rotor",
            "a": ["frame", "shaft"],
            "b": ["frame", "rim_reference"],
            "min": 10,
            "max": 10,
        }
    ]
    context = ToolContext(env, run_dir, workspace)
    tool = get("synthesize_cam_mechanism")
    if prepared:
        definition = {**spec.pop("cam"), "id": "main", "shaft_frame": "shaft"}
        spec["bodies"][1]["frames"]["shaft"] = {
            "pose": [0.4, 0, 0],
            "free": ["x"],
            "bounds": {"x": [-1, 1]},
        }
        task.write_text(json.dumps({"units": "mm", "cams": [definition]}))
        prep = run(tool.run(context, {"operation": "prepare", "task_path": task.name}))
        assert prep["status"] == "prepared"
        fragment = json.loads((workspace / prep["fragment_path"]).read_text())
        spec["cams"] = fragment["cams"]
        spec["geometry_constraints"].extend(fragment["geometry_constraints"])
        planar_task = workspace / "planar.json"
        planar_task.write_text(json.dumps(spec))
        planar = run(
            get("synthesize_planar_mechanism").run(context, {"task_path": planar_task.name})
        )
        assert planar["status"] == "success", planar
        planar_report = workspace / planar["result_path"]
        original = planar_report.read_bytes()
        feedback = run(
            tool.run(
                context,
                {
                    "operation": "finalize",
                    "task_path": task.name,
                    "planar_result_path": planar["result_path"],
                },
            )
        )
        assert feedback["status"] == "ready", feedback
        assert feedback["registered_for_compile"]
        assert planar_report.read_bytes() == original
        result = load_cam_result(workspace / feedback["result_path"])
        assert next(
            change["optimized"]
            for change in result["design_changes"]
            if change["path"] == "bodies.rotor.frames.shaft.x"
        ) == pytest.approx(0, abs=1e-5)
        assert result["motion"] == json.loads(original)["motion"]
        assert result["optimization"] == json.loads(original)["optimization"]
        assert result["cam_geometry"] is result["cam_geometries"]["main"]
        assert result["validation"]["cam"] is result["validation"]["cams"]["main"]
        planar_report.write_bytes(original + b"\n")
        with pytest.raises(ValueError, match="planar result changed"):
            load_cam_result(workspace / feedback["result_path"])
        planar_report.write_bytes(original)
    else:
        task.write_text(json.dumps(spec))
        feedback = run(tool.run(context, {"task_path": task.name}))
        assert feedback["status"] == "success", feedback

    saved = workspace / feedback["result_path"]
    report = load_cam_result(saved)
    assert report["validation"]["cam_contact_pass"]
    assert report["design_changes"][0]["optimized"] == pytest.approx(0, abs=0.001)
    geometry = report["cam_geometry"]
    assert len(geometry["profile_xy_local"]) == 720
    thickness = build_cam_solid(report).bounding_box().size.Z
    assert thickness == pytest.approx(0.009, abs=1e-6)
    assert report["motion"]["intermediate"]

    if native:
        # A bogus saved passive pose must never enter the native solve or the authored tests.
        report["motion"]["intermediate"][0]["bodies"]["motion_link"][1] = 999
        saved.write_text(json.dumps(report))

    (workspace / "main.py").write_text(MAIN.format(result_path=feedback["result_path"]))
    compiled = env.compile_path(run_dir)
    assert compiled["status"] == "success", compiled.get("error") or compiled.get("test_report")
    assert "cam motion" in compiled["test_report"]["checks"]
    if native:
        assert "cam roller contact on the physical profile" in compiled["test_report"]["checks"]
        assert not compiled["usdz"]
        artifact = compiled["fcstd"]
        with ZipFile(artifact) as document:
            xml = document.read("Document.xml")
            assert b"Drive_synthesis_input" in xml
            assert b"Drive_synthesis_guided" not in xml
            assert b"Mate_synthesized_roller_path" in xml
        samples = ChronoKinematics(artifact).simulate(samples=17)
        assert len(samples) == 17 and all(sample.state is not None for sample in samples)
        states = [sample.state for sample in samples if sample.state is not None]
        assert states[-1].dof_positions["input.rotZ"] == pytest.approx(math.tau)
        displacement = [state.matrix("motion_link")[1, 3] for state in states]
        assert max(displacement) - min(displacement) == pytest.approx(0.012, abs=0.0002)
        assert displacement[-1] == pytest.approx(displacement[0], abs=1e-7)
        return
    version = Path(compiled["usdz"]).stem
    playback = json.loads((run_dir / "result" / "trajectories" / f"{version}.json").read_text())
    assert playback["target_positions_m"][0][:2] == pytest.approx([0, 0.065])
    displacements = [frame["bodies"]["motion_link"]["pos"][1] for frame in playback["body_frames"]]
    assert max(displacements) - min(displacements) == pytest.approx(0.012, abs=0.0002)

    task.write_text(task.read_text() + "\n")
    stale = env.compile_path(run_dir)
    assert stale["status"] == "error"
    expected = (
        "CAM profile task changed since finalization"
        if prepared
        else "Cam task changed since synthesis"
    )
    assert expected in stale["error"]


@pytest.mark.parametrize(
    "contacts",
    [
        [{"footprint": {"type": "polygon"}}],
        [{"footprint": {"type": "capsule"}}],
        [{"footprint": {"type": "circle"}}] * 2,
    ],
)
def test_chrono_cam_rejects_unsupported_contacts(contacts: list[dict]) -> None:
    with pytest.raises(ValueError, match="one circular roller footprint"):
        apply_cam_motion(
            RigidBodyAssembly("cam"),
            {"mechanism": {"cam": {"contacts": contacts}}},
        )


def test_cam_tool_returns_contact_diagnostics_for_infeasible_profile(tmp_path: Path) -> None:
    env = WarmEnvironment(output_dir=tmp_path)
    run_dir = env.create_run("cam")
    workspace = run_dir / "workspace"
    spec = json.loads(EXAMPLE.read_text())
    spec["cam"]["profile"]["max_radius"] = 30
    task = workspace / "cam_task.json"
    task.write_text(json.dumps(spec))
    feedback = run(
        get("synthesize_cam_mechanism").run(
            ToolContext(env, run_dir, workspace), {"task_path": task.name}
        )
    )

    assert feedback["status"] == "needs_revision", feedback
    assert not feedback["validation"]["cam_contact_pass"]
    assert feedback["validation"]["max_contact_gap_length_units"] > 20
    report = json.loads((workspace / feedback["result_path"]).read_text())
    with pytest.raises(ValueError, match="successful cam synthesis"):
        build_cam_solid(report)
