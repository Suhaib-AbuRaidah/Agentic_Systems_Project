from __future__ import annotations

import sys
from pathlib import Path

import pytest
from harness import ModelQuery, Response, calls, run_scenario, text, tool_call

from articraft.agent.workspace.local import LocalWorkspace
from articraft.compiler.worker import texture_run

_GEARS = """from math import sin
from build123d import Box
from articraft.sdk import JointDOF, RigidBodyAssembly, TestContext, TestReport
from articraft.sdk.visual import ModelView, MotionStripView, render_view

object_model = RigidBodyAssembly("gears")
ground = object_model.rigid_body("ground")
pinion = object_model.rigid_body("pinion")
wheel = object_model.rigid_body("wheel")
for body in ground, pinion, wheel:
    body.add(Box(0.01, 0.01, 0.01), name="solid")
hinge = (JointDOF("rotZ", (-1, 1)),)
object_model.joint("input", ground.at((0.04, 0, 0)), pinion.at(), dofs=hinge)
object_model.joint("output", ground.at((0.10, 0, 0)), wheel.at((-0.025, 0, 0)), dofs=hinge)
object_model.mate("mesh", "gear", "input", "output", ratio=-2)

def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    with ctx.pose(input=0.25):
        y = ctx.part_world_position(wheel)[1]
        ctx.check("passive gear was solved", abs(y - 0.025 * sin(-0.5)) < 1e-7)
    render_view(object_model, ModelView(width=160, height=120), "qa/gears.png", pose={"input": 0.25})
    render_view(object_model, MotionStripView("input", samples=3), "qa/motion.png")
    return ctx.report()
"""
_DRIVE = """
object_model.drive("motor", "input", "rotZ", initial_position=0, final_position=0.4, duration=1)
"""


@pytest.fixture
def native_runtimes() -> None:
    if not all(
        (Path(sys.prefix) / "opt" / f"articraft-{kind}" / "bin" / "python").is_file()
        for kind in ("freecad", "chrono")
    ):
        pytest.skip("Install the optional FreeCAD and PyChrono runtimes")


def test_mates_select_fcstd_and_agent_completes_with_solved_poses(
    tmp_path: Path, native_runtimes: None
) -> None:
    def read_visual_guide(query: ModelQuery) -> Response:
        assert query.contains("For Chrono-solved views, render inside `run_tests()`")
        return calls(tool_call("read", {"path": "docs/sdk/common/45_visual_evidence.md"}))

    def author_views(query: ModelQuery) -> Response:
        (output,) = query.tool_outputs()
        guide = output["result"]["text"]
        assert "Specify independent inputs with `pose`" in guide
        return calls(tool_call("write", {"path": "main.py", "content": _GEARS + _DRIVE}))

    run = run_scenario(
        "a gear pair",
        [
            read_visual_guide,
            author_views,
            calls(tool_call("compile")),
            text("Done"),
        ],
        tmp_path=tmp_path,
    )

    assert run.result["status"] == "success", run.result
    assert run.record.result == run.result["result"] == "result/fcstd/0000.FCStd"
    assert (run.run_dir / run.record.result).is_file()
    assert (run.run_dir / "workspace/qa/gears.png").is_file()
    assert (run.run_dir / "workspace/qa/motion.png").is_file()
    assert not (run.run_dir / "result/usdz").exists()
    report = run.result["compile_report"]
    assert "passive gear was solved" in report["test_report"]["checks"]
    assert any("t=1s" in check for check in report["test_report"]["checks"])
    assert any("validated the reopened assembly with Chrono" in str(p) for p in run.tool_outputs())
    assert texture_run(run.run_dir).error == "Texture export requires a USDZ result"


@pytest.mark.parametrize("command", ["", "\nmotion_positions = [{'input': 0.3}]\n"])
def test_mated_motion_without_permanent_drives(
    tmp_path: Path, native_runtimes: None, command: str
) -> None:
    workspace = LocalWorkspace(output_dir=tmp_path)
    run_dir = workspace.create_run("gears")
    (run_dir / "workspace/main.py").write_text(_GEARS + command)
    result = workspace.compile_path(run_dir)

    assert result["status"] == "success", result
    assert result["artifact"] == result["fcstd"]
    assert not result["usdz"]
    assert any(
        "Chrono motion overlap" in name and "input" in name
        for name in result["test_report"]["checks"]
    )


def test_agent_uses_chrono_diagnostics_to_repair_a_drive(
    tmp_path: Path, native_runtimes: None
) -> None:
    extra_drive = """
object_model.drive("conflict", "output", "rotZ", initial_position=0, final_position=0.4, duration=1)
"""
    joints = "docs/sdk/common/35_joints.md"
    formats = "docs/sdk/common/51_freecad_export.md"

    def read_guides(query: ModelQuery) -> Response:
        assert query.contains("Drive only independent inputs", "Let Chrono solve dependent motion")
        assert query.contains("advanced mates select FCStd", joints, formats)
        return calls(tool_call("read", {"path": joints}), tool_call("read", {"path": formats}))

    def author_attempt(query: ModelQuery) -> Response:
        guides = {item["result"]["path"]: item["result"]["text"] for item in query.tool_outputs()}
        assert "output_angle = ratio * input_angle + phase" in guides[joints]
        assert "--artifact-format fcstd" in guides[formats]
        return calls(
            tool_call("write", {"path": "main.py", "content": _GEARS + _DRIVE + extra_drive})
        )

    def repair(query: ModelQuery) -> Response:
        feedback = query.tool_outputs()[-1]["result"]["compile_signals"]
        assert "[kinematics]" in feedback and "transmission:mesh" in feedback
        assert "t=" in feedback and "Check the named joints" in feedback
        return calls(
            tool_call(
                "edit",
                {
                    "path": "main.py",
                    "edits": [{"old_text": extra_drive, "new_text": ""}],
                },
            )
        )

    run = run_scenario(
        "a gear pair",
        [
            read_guides,
            author_attempt,
            calls(tool_call("compile")),
            repair,
            calls(tool_call("compile")),
            text("Done"),
        ],
        tmp_path=tmp_path,
    )

    assert run.result["status"] == "success"
    assert run.record.result == "result/fcstd/0001.FCStd"
    assert (run.run_dir / run.record.result).is_file()
    script = (run.run_dir / "workspace/main.py").read_text()
    assert 'model.mate("mesh", "gear"' in script and extra_drive not in script


def test_explicit_fcstd_selects_native_worker_for_conventional_model(
    tmp_path: Path, native_runtimes: None
) -> None:
    workspace = LocalWorkspace(output_dir=tmp_path, artifact_format="fcstd")
    run_dir = workspace.create_run("box")

    result = workspace.compile_path(run_dir)

    assert result["status"] == "success", result
    assert result["artifact"] == result["fcstd"]
    assert Path(result["fcstd"]).is_file()
    assert not result["usdz"]


def test_forcing_usdz_does_not_discard_mates(tmp_path: Path) -> None:
    workspace = LocalWorkspace(output_dir=tmp_path, artifact_format="usdz")
    run_dir = workspace.create_run("gears")
    (run_dir / "workspace/main.py").write_text(_GEARS)
    result = workspace.compile_path(run_dir)

    assert result["status"] == "error"
    assert "Advanced assembly mates require FCStd" in result["compile_report"]["signals_text"]
    assert not result.get("artifact")


def test_compiler_checks_overlaps_during_chrono_motion(
    tmp_path: Path, native_runtimes: None
) -> None:
    workspace = LocalWorkspace(output_dir=tmp_path)
    run_dir = workspace.create_run("interference")
    code = (
        _GEARS
        + _DRIVE
        + """
from math import cos

stop = object_model.rigid_body("stop")
stop.add(Box(0.012, 0.012, 0.012), name="solid")
object_model.joint("bracket", ground.at((0.10 + 0.025*cos(-0.8), 0.025*sin(-0.8), 0)), stop.at())
"""
    )
    (run_dir / "workspace/main.py").write_text(code)
    result = workspace.compile_path(run_dir)

    assert result["status"] == "error"
    (failure,) = result["test_report"]["failures"]
    assert failure["kind"] == "overlap"
    assert "Chrono motion overlap at t=" in failure["name"]
    assert "stop" in failure["details"] and "wheel" in failure["details"]


def test_compiler_checks_a_full_non_circular_cam_cycle(
    tmp_path: Path, native_runtimes: None
) -> None:
    workspace = LocalWorkspace(output_dir=tmp_path)
    run_dir = workspace.create_run("cam")
    (run_dir / "workspace/main.py").write_text(
        """from math import cos, sin, tau
from build123d import Box, Edge, Face, Pos, Wire, extrude
from articraft.sdk import JointDOF, RigidBodyAssembly, TestContext, TestReport

object_model = RigidBodyAssembly("spline_cam")
ground = object_model.rigid_body("ground")
cam = object_model.rigid_body("cam")
follower = object_model.rigid_body("follower")
ground.add(Pos(0, 0, -0.03) * Box(0.01, 0.01, 0.01), name="base")
curve = Edge.make_spline([
    (0.025, 0, 0), (0.014, 0.018, 0), (-0.009, 0.019, 0),
    (-0.018, 0.004, 0), (-0.014, -0.016, 0), (0.009, -0.018, 0),
], periodic=True)
cam.add(extrude(Face(Wire([curve])), amount=0.004), name="lobe")
follower.add(Pos(0, 0, 0.02) * Box(0.01, 0.01, 0.01), name="knife")
object_model.joint("spin", ground.at(), cam.at(), dofs=(JointDOF("rotZ"),))
object_model.joint("slide", ground.at((0.025, 0, 0)), follower.at(), dofs=(JointDOF("transX"),))
object_model.mate("profile", "path", follower.at(), cam, curve=curve)
object_model.drive("motor", "spin", "rotZ", initial_position=0, final_position=tau, duration=1)

def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    angle = 1.1
    with ctx.pose(spin=angle):
        x, y, z = ctx.part_world_position(follower)
        point = (cos(angle)*x + sin(angle)*y, -sin(angle)*x + cos(angle)*y, z)
        ctx.check("knife on exact CAM edge", curve.distance_to(point) < 1e-7)
        ctx.check("passive slide moves", abs(x - 0.025) > 0.001)
    return ctx.report()
"""
    )
    result = workspace.compile_path(run_dir)

    assert result["status"] == "success", result
    assert "knife on exact CAM edge" in result["test_report"]["checks"]
    assert any("t=1s" in name for name in result["test_report"]["checks"])
