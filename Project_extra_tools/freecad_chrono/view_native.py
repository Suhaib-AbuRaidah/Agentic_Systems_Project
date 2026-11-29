"""Convert geometry with FreeCAD and render it in the separate Chrono runtime."""

from __future__ import annotations

import json
import os
import sys
import time
from itertools import cycle, groupby, pairwise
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


def _build_system(assets: Path, *, show_paths: bool = False) -> tuple[Any, dict[str, Any]]:
    import pychrono as ch  # pyright: ignore[reportMissingImports]
    from _chrono_worker import _Assembly  # pyright: ignore[reportMissingImports]

    scene = json.loads((assets / "scene.json").read_text(encoding="utf-8"))
    data = json.loads((assets / "mechanism.json").read_text(encoding="utf-8"))
    engine = _Assembly(data, None)
    colors = cycle(
        [
            (0.53, 0.59, 0.66),
            (0.24, 0.50, 0.73),
            (0.91, 0.57, 0.26),
            (0.31, 0.67, 0.59),
            (0.79, 0.39, 0.30),
        ]
    )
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
        engine.bodies[name].AddVisualShape(shape)
    if show_paths:
        for _, line, cam, *_ in engine.paths:
            shape = ch.ChVisualShapeLine()
            shape.SetLineGeometry(line)
            shape.SetColor(ch.ChColor(1.0, 0.85, 0.15))
            shape.SetNumRenderPoints(257)
            cam.AddVisualShape(shape)
    return engine, scene


def _draw_trajectories(viewer: Any, session: Any, ch: Any, irr: Any, size: float) -> None:
    trace_color = ch.ChColor(0.2, 0.9, 1.0)
    target_color = ch.ChColor(1.0, 0.48, 0.25)
    for trace in session.traces:
        if not trace.visible:
            continue
        for has_point, segment in groupby(trace.points, key=lambda point: point is not None):
            if not has_point:
                continue
            points = ch.vector_ChVector3d()
            for point in segment:
                points.append(ch.ChVector3d(*point))
            irr.drawPolyline(viewer, points, trace_color)
        if trace.points and trace.points[-1] is not None:
            point = ch.ChVector3d(*trace.points[-1])
            for direction in ((size, 0, 0), (0, size, 0), (0, 0, size)):
                axis = ch.ChVector3d(*direction) * 0.006
                irr.drawSegment(viewer, point - axis, point + axis, trace_color)
    for target in session.targets:
        if not target.visible or not target.points:
            continue
        base = session.engine.bodies[target.base] if target.base is not None else None
        points = [
            base.TransformPointLocalToParent(ch.ChVector3d(*point))
            if base is not None
            else ch.ChVector3d(*point)
            for point in target.points
        ]
        # Leave gaps so a coincident solved trace is still visible.
        pieces = max(1, 12 // max(1, len(points) - 1))
        for a, b in pairwise(points):
            delta = (b - a) * (1 / pieces)
            for piece in range(pieces):
                irr.drawSegment(viewer, a + delta * piece, a + delta * (piece + 0.55), target_color)
        if len(points) == 1:
            point = points[0]
            for direction in ((size, 0, 0), (0, size, 0), (0, 0, size)):
                axis = ch.ChVector3d(*direction) * 0.004
                irr.drawSegment(viewer, point - axis, point + axis, target_color)


def view(assets: Path, speed: float, *, show_paths: bool = False) -> None:
    import pychrono as ch  # pyright: ignore[reportMissingImports]

    # The viewer bindings share the installed core without living in its package directory.
    library = Path(os.environ["ARTICRAFT_CHRONO_VIEWER_LIB"])
    ch.__path__.append(str(library / "pychrono"))
    sys.path.insert(0, str(library / "panel"))
    from pychrono import irrlicht as irr  # pyright: ignore[reportMissingImports]
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtWidgets import QApplication, QSplitter, QWidget
    from view_panel import ControlPanel
    from view_session import ViewerSession

    ch.SetChronoDataPath(str(Path(sys.prefix) / "share" / "chrono" / "data") + "/")
    engine, scene = _build_system(assets, show_paths=show_paths)
    steps = json.loads((assets / "commands.json").read_text(encoding="utf-8"))
    targets = json.loads((assets / "targets.json").read_text(encoding="utf-8"))
    session = ViewerSession(engine, steps, targets, speed)
    # Irrlicht uses X11, including on Wayland desktops that provide XWayland.
    app = QApplication(
        ["articraft-chrono", "-platform", "xcb"]
        if sys.platform == "linux" and os.environ.get("DISPLAY")
        else ["articraft-chrono"]
    )
    screen = app.primaryScreen().availableGeometry()
    width = min(960, max(400, screen.width() - 600))
    viewer = irr.ChVisualSystemIrrlicht()
    viewer.AttachSystem(engine.system)
    viewer.SetWindowSize(width, min(700, screen.height()))
    title = f"Articraft Chrono - {scene['label']}"
    viewer.SetWindowTitle(title)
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
    viewer.SetSymbolScale(0.06 * size)
    viewer.AddCamera(
        ch.ChVector3d(x + 0.50 * size, y - 0.64 * size, z + 0.78 * size),
        ch.ChVector3d(x, y, z),
    )
    panel = ControlPanel(session, scene["label"], size)
    viewport = None
    if sys.platform == "linux" and app.platformName() == "xcb":
        from view_x11 import embed_irrlicht

        viewport = embed_irrlicht(viewer.GetVideoDriver())
    if viewport is not None:
        window = QSplitter(Qt.Orientation.Horizontal)
        window.setWindowTitle(title)
        window.setChildrenCollapsible(False)
        container = QWidget.createWindowContainer(viewport, window)
        container.setMinimumSize(240, 240)
        container.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        window.addWidget(container)
        window.addWidget(panel)
        window.setStretchFactor(0, 1)
        width = min(1500, screen.width())
        window.resize(width, min(800, screen.height()))
        window.setSizes([width - 540, 540])
    else:
        print("Native viewport embedding is unavailable. Opening separate windows.", flush=True)
        window = panel
        panel.move(screen.left() + min(width, max(0, screen.width() - panel.width())), screen.top())
    window.show()
    last_tick = time.monotonic()

    def frame() -> None:
        nonlocal last_tick
        if not viewer.Run():
            app.quit()
            return
        if viewer.GetUtilityFlag():
            viewer.SetUtilityFlag(False)
            panel.toggle_play()
        now = time.monotonic()
        before = session.valid
        playing = session.playing
        session.tick(now - last_tick)
        last_tick = now
        if session.valid is not before or session.playing != playing:
            panel.refresh()
        viewer.BeginScene()
        viewer.Render()
        _draw_trajectories(viewer, session, ch, irr, size)
        viewer.EndScene()

    timer = QTimer(window)
    timer.timeout.connect(frame)
    timer.start(16)
    try:
        app.exec()
    finally:
        timer.stop()
        viewer.Quit()


if __name__ == "__main__":
    mode, first, second, *extra = sys.argv[1:]
    if mode == "extract":
        extract(Path(first), Path(second))
    elif mode == "view":
        worker_dir, *flags = extra
        sys.path.insert(0, worker_dir)
        try:
            view(Path(first), float(second), show_paths="--show-paths" in flags)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    else:
        raise ValueError(f"Unknown native viewer mode {mode!r}")
