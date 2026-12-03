from __future__ import annotations

import hashlib
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from build123d import Box, Pos
from PIL import Image

from articraft.agent.record import Record
from articraft.sdk import WORLD, JointDOF, Material, RigidBodyAssembly
from articraft.sdk import chrono as chrono_sdk
from articraft.sdk.ambientcg import TextureSet
from articraft.sdk.freecad_export import export_freecad

EXTRA_TOOLS = Path(__file__).resolve().parents[1] / "Project_extra_tools" / "freecad_chrono"


def test_body_highlight_is_optional_and_keeps_existing_traces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.syspath_prepend(str(EXTRA_TOOLS))
    from PySide6.QtWidgets import QApplication
    from view_panel import ControlPanel
    from view_session import Trace

    app = QApplication.instance() or QApplication([])
    trace = Trace("tip", "wheel", (0.0, 0.0, 0.0), None)
    session = SimpleNamespace(
        engine=SimpleNamespace(bodies={"wheel": object(), "base": object()}, data={"joints": {}}),
        speed=1.0,
        steps=[(0.0, {})],
        playing=False,
        next_index=None,
        valid={"time": 0.0},
        targets=[],
        traces=[trace],
        diagnostic="",
        residuals={},
    )
    panel = ControlPanel(session, "Gears", 1.0)
    assert panel.body.currentData() == "wheel"
    assert panel.highlighted_body is None

    panel.body.activated.emit(panel.body.currentIndex())
    assert panel.highlighted_body == "wheel"
    panel.body.setCurrentIndex(panel.body.findData("base"))
    panel.body.activated.emit(panel.body.currentIndex())
    assert panel.highlighted_body == "base"
    panel.body.setCurrentIndex(0)
    panel.body.activated.emit(0)
    assert panel.highlighted_body is None
    assert not panel.track.isEnabled()
    assert session.traces == [trace]
    panel.close()
    app.processEvents()


def test_chrono_viewer_uses_published_artifact_and_body_local_metres(tmp_path: Path) -> None:
    prefix = Path(sys.prefix) / "opt" / "articraft-freecad"
    if not (prefix / "bin" / "python").is_file():
        pytest.skip("The optional FreeCAD runtime is required to extract visual geometry")

    model = RigidBodyAssembly("display_mesh")
    body = model.rigid_body("base")
    body.add(Pos(0.03, 0.04, 0.05) * Box(0.02, 0.02, 0.02), name="block")
    model.joint("mount", WORLD.at((0.2, 0.3, 0.4)), body.at())

    Record(status="success", result="result/0005.FCStd").save(tmp_path / "record.json")
    (tmp_path / "result").mkdir()
    (tmp_path / "result" / "0000.FCStd").touch()
    expected = export_freecad(model, tmp_path / "result" / "0005.FCStd")
    namespace = runpy.run_path(str(EXTRA_TOOLS / "view.py"))
    assert namespace["_fcstd"](tmp_path) == expected

    assets = tmp_path / "assets"
    assets.mkdir()
    namespace["_run_native"]("freecad", "extract", expected, assets)
    scene = json.loads((assets / "scene.json").read_text())
    assert scene["label"] == "display_mesh"
    assert scene["center"] == pytest.approx((0.23, 0.34, 0.45))
    (mesh,) = scene["meshes"]["base"]
    assert mesh["color"] is None and not mesh["texture_asset"]
    vertices = [
        tuple(map(float, fields[1:]))
        for line in (assets / mesh["file"]).read_text().splitlines()
        if (fields := line.split())[0] == "v"
    ]
    assert tuple(min(axis) for axis in zip(*vertices, strict=True)) == pytest.approx(
        (0.02, 0.03, 0.04)
    )
    assert tuple(max(axis) for axis in zip(*vertices, strict=True)) == pytest.approx(
        (0.04, 0.05, 0.06)
    )


def test_viewer_moves_visual_bodies_with_live_constraints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opt = Path(sys.prefix) / "opt"
    freecad, chrono = (opt / f"articraft-{runtime}" for runtime in ("freecad", "chrono"))
    if not all((prefix / "bin" / "python").is_file() for prefix in (freecad, chrono)):
        pytest.skip("The optional FreeCAD and Chrono runtimes are required")

    model = RigidBodyAssembly("live_gears")
    base, pinion, wheel = (model.rigid_body(name) for name in ("base", "pinion", "wheel"))
    for body in (base, pinion):
        body.add(Box(0.02, 0.02, 0.02), name="block")
    wheel.add(Box(0.02, 0.02, 0.02), name="block", material=Material.STEEL, color=(0.2, 0.4, 0.6))
    base.add(Pos(0, 0, 0.02) * Box(0.01, 0.01, 0.01), name="cap", color=(0.8, 0.4, 0.2))
    model.joint("mount", WORLD.at(), base.at())
    model.joint("input", base.at(), pinion.at(), dofs=(JointDOF("rotZ"),))
    model.joint("output", base.at((0.04, 0, 0)), wheel.at(), dofs=(JointDOF("rotZ", (-1.0, 1.0)),))
    model.mate("gears", "gear", "input", "output", ratio=-2)
    model.drive("drive", "input", "rotZ", initial_position=0, final_position=0.4, duration=1)
    artifact = export_freecad(model, tmp_path / "model.FCStd")

    sample = tmp_path / "texture.png"
    Image.new("RGB", (4, 4), "white").save(sample)
    monkeypatch.setattr(
        "articraft.sdk.ambientcg.fetch_texture_set",
        lambda asset: TextureSet(asset, "test", sample),
    )
    launcher = runpy.run_path(str(EXTRA_TOOLS / "view.py"))
    launcher["_prepare"](artifact, tmp_path, 3)
    scene = json.loads((tmp_path / "scene.json").read_text())
    (mesh,) = scene["meshes"]["wheel"]
    assert mesh["texture_asset"] == Material.STEEL.texture
    assert mesh["texture"] == str(sample)
    steps = json.loads((tmp_path / "commands.json").read_text())
    assert [time for time, _ in steps] == [0.0, 0.5, 1.0]
    for (_, commands), position in zip(steps, (0.0, 0.2, 0.4), strict=True):
        assert commands == {"input.rotZ": pytest.approx(position)}
    worker_dir = Path(chrono_sdk.__file__).resolve().parent
    result = subprocess.run(
        [
            str(chrono / "bin" / "python"),
            "-c",
            """
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
import pychrono as ch
sys.path[:0] = sys.argv[1:3]
from view_native import _Silhouette, _build_system, _draw_body_highlight
from view_session import ViewerSession, deviation

assets = Path(sys.argv[3])
engine, scene = _build_system(assets)
wheel = engine.bodies["wheel"]
assert not wheel.IsFixed()
assert wheel.GetVisualModel().GetNumShapes() == 1
material = wheel.GetVisualShape(0).GetMaterial(0)
assert material.GetKdTexture() == str(assets / "texture.png")
color = material.GetDiffuseColor()
assert all(math.isclose(a, b, abs_tol=1e-7) for a, b in zip(
    (color.R, color.G, color.B), (0.2, 0.4, 0.6)
))
assert len(scene["visual_meshes"]["wheel"][0].GetIndicesUV()) == 12
assert engine.bodies["base"].GetVisualModel().GetNumShapes() == 2
steps = json.loads((assets / "commands.json").read_text())
targets = [{
    "name": "test target", "body": "wheel", "point": [0.01, 0, 0.01], "base": "base",
    "points": [[0.04, 0, 0.01], [0.06, 0, 0.01]], "planar": False,
}]
session = ViewerSession(engine, steps, targets, 2)
trace = session.traces[0]
assert math.isclose(trace.latest, 0, abs_tol=1e-10)
assert not session.playing
session.step()
assert session.valid["time"] == 0.5
assert math.isclose(session.valid["positions"]["output.rotZ"], -0.4, abs_tol=1e-10)
session.play()
session.tick(0.3)
assert not session.playing
assert math.isclose(wheel.GetRot().e3, -math.sin(0.4), abs_tol=1e-10)
assert math.isclose(trace.latest, 0.01 * math.sin(0.8), abs_tol=1e-10)
point_count = len(trace.points)
assert point_count > 3

assert not session.set_position("input.rotZ", 0.7)
assert "limit:output.rotZ" in session.diagnostic
assert session.residuals["limit:output.rotZ"] > 0
assert session.valid["time"] == engine.system.GetChTime() == 1
assert math.isclose(wheel.GetRot().e3, -math.sin(0.4), abs_tol=1e-10)
assert len(trace.points) == point_count
assert session.set_position("input.rotZ", 0.25)
assert not session.diagnostic
assert math.isclose(wheel.GetRot().e3, -math.sin(0.25), abs_tol=1e-10)
outline = _Silhouette(scene["visual_meshes"]["wheel"])
for local_camera, expected_edges in (((0, 0, 0.1), 4), ((0.1, 0.1, 0.1), 6)):
    camera = wheel.TransformPointLocalToParent(ch.ChVector3d(*local_camera))
    position = SimpleNamespace(X=camera.x, Y=camera.y, Z=camera.z)
    viewer = SimpleNamespace(
        GetActiveCamera=lambda: SimpleNamespace(getAbsolutePosition=lambda: position)
    )
    edges = []
    irr = SimpleNamespace(drawSegment=lambda viewer, a, b, color, depth: edges.append((a, b, depth)))
    _draw_body_highlight(viewer, wheel, outline, ch, irr)
    assert len(edges) == expected_edges
    assert all(depth for _, _, depth in edges)
    for a, b, _ in edges:
        a = wheel.TransformPointParentToLocal(a)
        b = wheel.TransformPointParentToLocal(b)
        assert all(
            math.isclose(abs(v), 0.01, abs_tol=2e-6) for v in (a.x, a.y, a.z, b.x, b.y, b.z)
        )
        # Face diagonals change two coordinates. The silhouette uses only cube edges.
        delta = b - a
        assert sum(abs(v) > 0.01 for v in (delta.x, delta.y, delta.z)) == 1
assert not engine.temporary
assert session.residuals["transmission:gears"] < 1e-10
assert engine.system.GetNumContacts() == 0
assert session.reset()
assert engine.bodies["wheel"] is wheel and session.valid["time"] == 0
assert list(trace.points)[-2] is None
session.clear(trace)
assert not trace.points and trace.latest is None and session.targets[0].points
assert session.set_position("input.rotZ", 0.2)
session.clear(session.targets[0])
assert trace.points and trace.latest is None
assert deviation((0.5, 3, 4), [(0, 0, 0), (1, 0, 0)], planar=True) == 3.0
assert deviation((0.5, 3, 4), [(0, 0, 0), (1, 0, 0)], planar=False) == 5.0

assert session.reset()
session.clear(trace)
session.set_loop(True)
session.play()
session.tick(0.625)
assert session.playing and session.valid["time"] == 0 and None in trace.points
# Carry the unspent time into the next forward pass.
session.tick(0.125)
assert session.valid["time"] == 0.5
assert math.isclose(session.valid["positions"]["output.rotZ"], -0.4, abs_tol=1e-10)
session.set_loop(False)
session.tick(0.25)
assert not session.playing and session.valid["time"] == 1
assert session.next_index is None

engine.data["joints"]["output"]["limits"].clear()
engine.data["joints"]["input"]["limits"]["rotZ"] = [0, math.tau]
engine.reset()
rotations = [(i / 16, {"input.rotZ": math.tau * i / 16}) for i in range(17)]
periodic = ViewerSession(engine, rotations, [], 1)
rotation_trace = periodic.add_trace("wheel", (0.01, 0, 0))
reset_engine = engine.reset
def prohibit_reset():
    raise AssertionError("A closed cycle should not reset the bodies")
engine.reset = prohibit_reset
periodic.set_loop(True)
periodic.play()
for _ in range(2):
    for i in range(1, 17):
        periodic.tick(1 / 16)
        assert periodic.playing and not periodic.diagnostic
        target = math.tau * (i % 16) / 16
        assert math.isclose(periodic.valid["positions"]["input.rotZ"], target, abs_tol=1e-9)
assert None not in rotation_trace.points

engine.reset = reset_engine
engine.data["joints"]["input"]["limits"].clear()
engine.reset()
undriven = ViewerSession(engine, [(0, {})], [], 1)
undriven.play()
assert not undriven.playing
assert undriven.set_position("input.rotZ", -0.2)
assert math.isclose(undriven.valid["positions"]["output.rotZ"], 0.4, abs_tol=1e-10)
""",
            str(EXTRA_TOOLS),
            str(worker_dir),
            str(tmp_path),
        ],
        capture_output=True,
        check=False,
        text=True,
        env={**os.environ, "LD_LIBRARY_PATH": str(chrono / "lib")},
    )
    assert result.returncode == 0, result.stderr


def test_viewer_uses_saved_planar_and_spatial_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(EXTRA_TOOLS))
    from view_targets import load_targets

    source = tmp_path / "sample.FCStd"
    model = {
        "bodies": {
            "base": {"pose": {"xyz": [2, 3, 4], "quaternion": [0, 0, 0, 1]}},
            "tool": {"pose": {"xyz": [2, 3, 4.2], "quaternion": [0, 0, 0, 1]}},
        },
        "joints": {"hinge": {"parent": "base", "child": "tool"}},
    }
    workspace = tmp_path / "workspace"
    output = workspace / "output"
    output.mkdir(parents=True)
    (tmp_path / "trajectory_request.json").write_text(
        json.dumps({"kind": "cam", "task": "task.json", "output": "output"})
    )
    task = workspace / "task.json"
    task.write_text(
        json.dumps(
            {"targets": [{"body": "tool", "point": "tip", "positions": [[10, 20], [10, 120]]}]}
        )
    )
    (output / "result.json").write_text(
        json.dumps(
            {
                "status": "success",
                "task_digest": hashlib.sha256(task.read_bytes()).hexdigest(),
                "mechanism": {
                    "units": "mm",
                    "joints": [{"id": "hinge", "a": ["base", "a"], "b": ["tool", "b"]}],
                    "bodies": [
                        {"id": "base", "ground": True, "pose": [10, 20, 1.5707963267948966]},
                        {"id": "tool", "points": {"tip": {"xy": [50, 0]}}},
                    ],
                },
            }
        )
    )
    (target,) = load_targets(source, tmp_path, model, None)
    assert target["planar"] and target["base"] == "base" and target["body"] == "tool"
    assert target["point"] == [0.05, 0, 0]
    assert target["points"][0] == pytest.approx([0, 0, 0.2])
    assert target["points"][1] == pytest.approx([0.1, 0, 0.2])

    preview = source.with_suffix(".trajectory.json")
    preview.write_text(
        json.dumps(
            {
                "base_body": "base",
                "tcp": {"body": "tool", "xyz_m": [0, 0, 0.1]},
                "target_positions_m": [[0, 0, 0.3], [0.1, 0.2, 0.4]],
                "achieved_positions_m": [[99, 99, 99]],
            }
        )
    )
    (target,) = load_targets(source, tmp_path, model, None)
    assert not target["planar"]
    assert target["points"] == [[0, 0, 0.3], [0.1, 0.2, 0.4]]
