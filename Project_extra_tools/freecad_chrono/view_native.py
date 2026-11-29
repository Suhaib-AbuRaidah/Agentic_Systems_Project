"""Convert geometry with FreeCAD and render it in the separate Chrono runtime."""

from __future__ import annotations

import json
import os
import sys
import time
from bisect import bisect_right
from itertools import cycle
from pathlib import Path
from typing import Any


def extract(source: Path, assets: Path) -> None:
    import FreeCAD as app  # pyright: ignore[reportMissingImports]
    import Mesh  # noqa: F401  # pyright: ignore[reportMissingImports]
    import Part  # noqa: F401  # pyright: ignore[reportMissingImports]

    document = app.openDocument(str(source))
    try:
        objects = document.getObject("Bodies")
        if objects is None:
            raise ValueError("The FCStd has no Articraft Bodies group")
        bounds = app.BoundBox()
        meshes = {}
        for index, body in enumerate(objects.Group):
            filename = f"body-{index}.obj"
            offset = 1
            with (assets / filename).open("w", encoding="utf-8") as obj:
                for feature in body.Group:
                    kind = getattr(feature, "GeometryKind", None)
                    if kind == "BREP":
                        vertices, faces = feature.Shape.tessellate(0.5)
                    elif kind == "Mesh":
                        vertices, faces = feature.Mesh.Topology
                    else:
                        continue
                    for vertex in vertices:
                        bounds.add(body.Placement.multVec(vertex))
                        x, y, z = (value / 1000 for value in vertex)
                        obj.write(f"v {x:.12g} {y:.12g} {z:.12g}\n")
                    for a, b, c in faces:
                        obj.write(f"f {offset + a} {offset + b} {offset + c}\n")
                    offset += len(vertices)
            if offset == 1:
                raise ValueError(f"No renderable geometry in body {body.ArticraftName!r}")
            meshes[body.ArticraftName] = filename
        (assets / "scene.json").write_text(
            json.dumps(
                {
                    "label": document.Articraft.ArticraftName,
                    "meshes": meshes,
                    "center": [value / 1000 for value in bounds.Center],
                    "size": max(bounds.XLength, bounds.YLength, bounds.ZLength) / 1000,
                }
            ),
            encoding="utf-8",
        )
    finally:
        app.closeDocument(document.Name)


def play(assets: Path, speed: float) -> None:
    import pychrono as ch  # pyright: ignore[reportMissingImports]

    # The viewer bindings share the installed core without living in its package directory.
    ch.__path__.append(str(Path(os.environ["ARTICRAFT_CHRONO_VIEWER_LIB"]) / "pychrono"))
    from pychrono.irrlicht import ChVisualSystemIrrlicht  # pyright: ignore[reportMissingImports]

    ch.SetChronoDataPath(str(Path(sys.prefix) / "share" / "chrono" / "data") + "/")
    scene = json.loads((assets / "scene.json").read_text())
    frames = json.loads((assets / "motion.json").read_text())
    times = [frame["time"] for frame in frames]
    colors = cycle(
        [
            (0.53, 0.59, 0.66),
            (0.24, 0.50, 0.73),
            (0.91, 0.57, 0.26),
            (0.31, 0.67, 0.59),
            (0.79, 0.39, 0.30),
        ]
    )
    system = ch.ChSystemNSC()
    bodies = {}
    for name, filename in scene["meshes"].items():
        mesh = ch.ChTriangleMeshConnected()
        if not mesh.LoadWavefrontMesh(str(assets / filename), False, False):
            raise ValueError(f"Could not load the visual mesh of {name!r}")
        shape = ch.ChVisualShapeTriangleMesh()
        shape.SetMesh(mesh, False)
        shape.SetBackfaceCull(False)
        color = next(colors)
        material = ch.ChVisualMaterial()
        material.SetDiffuseColor(ch.ChColor(*color))
        material.SetAmbientColor(ch.ChColor(*color))
        material.SetSpecularColor(ch.ChColor(0.10, 0.10, 0.10))
        shape.AddMaterial(material)
        body = ch.ChBody()
        body.SetName(name)
        body.SetFixed(True)
        body.EnableCollision(False)
        body.AddVisualShape(shape)
        system.AddBody(body)
        bodies[name] = body

    def show(frame: dict[str, Any]) -> None:
        for name, body in bodies.items():
            pose = frame["poses"][name]
            body.SetPos(ch.ChVector3d(*pose["position"]))
            body.SetRot(ch.ChQuaterniond(*pose["rotation"]))
        system.SetChTime(frame["time"])

    show(frames[0])
    viewer = ChVisualSystemIrrlicht()
    viewer.AttachSystem(system)
    viewer.SetWindowSize(960, 700)
    viewer.SetWindowTitle(f"Articraft Chrono - {scene['label']}")
    viewer.SetCameraVertical(ch.CameraVerticalDir_Z)
    viewer.Initialize()
    viewer.AddLightDirectional(
        60,
        115,
        ch.ChColor(0.45, 0.45, 0.45),
        ch.ChColor(0.1, 0.1, 0.1),
        ch.ChColor(0.65, 0.65, 0.65),
    )
    x, y, z = scene["center"]
    size = scene["size"]
    viewer.AddCamera(
        ch.ChVector3d(x + 0.50 * size, y - 0.64 * size, z + 0.78 * size),
        ch.ChVector3d(x, y, z),
    )
    start = time.monotonic()
    previous = 0
    while viewer.Run():
        elapsed = ((time.monotonic() - start) * speed) % times[-1]
        index = bisect_right(times, elapsed) - 1
        if index != previous:
            show(frames[index])
            previous = index
        viewer.BeginScene()
        viewer.Render()
        viewer.EndScene()
        time.sleep(1 / 60)


if __name__ == "__main__":
    mode, first, second = sys.argv[1:]
    if mode == "extract":
        extract(Path(first), Path(second))
    elif mode == "play":
        play(Path(first), float(second))
    else:
        raise ValueError(f"Unknown native viewer mode {mode!r}")
