from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import pytest
from build123d import Box, Pos

from articraft.agent.record import Record
from articraft.sdk import WORLD, RigidBodyAssembly
from articraft.sdk.freecad_export import export_freecad

EXTRA_TOOLS = Path(__file__).resolve().parents[1] / "Project_extra_tools" / "freecad_chrono"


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
    vertices = [
        tuple(map(float, fields[1:]))
        for line in (assets / scene["meshes"]["base"]).read_text().splitlines()
        if (fields := line.split())[0] == "v"
    ]
    assert tuple(min(axis) for axis in zip(*vertices, strict=True)) == pytest.approx(
        (0.02, 0.03, 0.04)
    )
    assert tuple(max(axis) for axis in zip(*vertices, strict=True)) == pytest.approx(
        (0.04, 0.05, 0.06)
    )
