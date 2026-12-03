from __future__ import annotations

import json
import threading
import urllib.request
import xml.etree.ElementTree as ET
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from build123d import Box
from PIL import Image
from scipy.spatial.transform import Rotation

from articraft.agent.record import Record
from articraft.compiler.worker import compile_run
from articraft.sdk import JointDOF, JointFrame, Material, RigidBodyAssembly
from articraft.sdk._synthesis import SerialURDF
from articraft.sdk.ambientcg import MaterialSpec, TextureSet
from articraft.sdk.urdf import export_urdf
from articraft.viewer import _handler, load_viewer_run


def test_compile_and_view_textured_urdf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image = tmp_path / "color.png"
    Image.new("RGB", (8, 8), (250, 50, 130)).save(image)
    monkeypatch.setattr(
        "articraft.sdk.ambientcg.fetch_material",
        lambda _: (TextureSet("Metal009", "test", image), MaterialSpec("Metal009")),
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "main.py").write_text(
        """from build123d import Box
from articraft.sdk import Material, RigidBodyAssembly, TestContext

object_model = RigidBodyAssembly("textured")
base = object_model.rigid_body("base")
base.add(Box(.02, .02, .02), name="block", material=Material.STEEL, color=(.2, .4, .6))

def run_tests():
    return TestContext(object_model).report()
"""
    )
    result = compile_run(tmp_path, artifact_format="urdf")
    assert result["status"] == "success", result.get("error")
    artifact = Path(result["urdf"])
    assert result["artifact"] == str(artifact)
    visual = ET.parse(artifact).find(".//visual")
    assert visual is not None
    mesh = artifact.parent / visual.find("geometry/mesh").attrib["filename"]
    texture = artifact.parent / visual.find("material/texture").attrib["filename"]
    assert texture.read_bytes() == image.read_bytes()
    assert any(line.startswith("vt ") for line in mesh.read_text().splitlines())

    Record(status="success", result=artifact.relative_to(tmp_path).as_posix()).save(
        tmp_path / "record.json"
    )
    run = load_viewer_run(tmp_path)
    version = run.versions[0]
    assert version["format"] == "urdf"
    base = next(part for part in version["model"]["parts"] if part["name"] == "base")
    (shape,) = base["shapes"]
    assert shape["appearance"]["base_color"] == [0.2, 0.4, 0.6]
    assert run.assets[shape["texture_url"]] == texture
    with ThreadingHTTPServer(
        ("127.0.0.1", 0),
        _handler(b"", json.dumps(run.bootstrap()).encode(), run.files, assets=run.assets),
    ) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with urllib.request.urlopen(url + shape["texture_url"], timeout=2) as response:
                assert response.headers["Content-Type"] == "image/png"
                assert response.read() == image.read_bytes()
            with urllib.request.urlopen(url + shape["mesh_url"], timeout=2) as response:
                assert response.read() == mesh.read_bytes()
        finally:
            server.shutdown()
            thread.join()


def test_exported_urdf_reproduces_authored_joint_with_offset_child_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assembly = RigidBodyAssembly("offset")
    base = assembly.rigid_body("base")
    arm = assembly.rigid_body("arm")
    base.add(Box(0.02, 0.02, 0.02), name="base")
    arm.add(Box(0.02, 0.02, 0.02), name="arm", material=Material.STEEL, color=(1, 0, 0))

    def unavailable(_material: Material) -> None:
        raise RuntimeError("offline")

    monkeypatch.setattr("articraft.sdk.ambientcg.fetch_material", unavailable)
    assembly.joint(
        "hinge",
        arm.at(JointFrame((0.01, 0, 0), (0.1, 0, 0))),
        base.at(JointFrame((0.03, 0, 0), (0, 0.2, 0))),
        dofs=(JointDOF("rotZ", (-1, 1)),),
    )
    assembly.articulation("motion", root=base)
    artifact = export_urdf(assembly, tmp_path)
    appearance = ET.parse(artifact).find(".//link[@name='arm']/visual/material")
    assert appearance is not None
    assert appearance.find("texture") is None
    assert appearance.find("color").attrib["rgba"] == "1.0 0.0 0.0 1.0"
    urdf = SerialURDF(artifact, "base", "arm", [])
    q = np.array([[0.0], [0.3], [-0.5]])
    positions, rotations, _ = urdf.fk(np.array([]), q)
    resolved = assembly.resolve()
    for value, position, rotation in zip(q[:, 0], positions, rotations, strict=True):
        pose = resolved.forward_kinematics({"hinge.rotZ": value}).frame_in(arm.at(), base)
        assert position == pytest.approx(pose.xyz)
        assert rotation == pytest.approx(Rotation.from_euler("xyz", pose.rpy).as_matrix())
