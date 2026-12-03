"""Solve and inspect an Articraft FCStd in Chrono's native viewer."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from articraft.agent.record import Record
from articraft.sdk import chrono
from articraft.sdk.errors import SDKError
from articraft.sdk.freecad_export import _native_python
from articraft.sdk.freecad_export import _run_native as _run_sdk_native


def _fcstd(source: Path) -> Path:
    source = source.expanduser().resolve()
    if source.is_dir():
        record = Record.load(source / "record.json")
        if record.status != "success" or not record.result:
            raise ValueError(f"No successful export recorded in {source}")
        source /= record.result
    if source.suffix.lower() != ".fcstd" or not source.is_file():
        raise ValueError(f"Expected an exported FCStd file, got {source}")
    return source


def _run_native(runtime: str, mode: str, *args: str | Path) -> None:
    opt = Path(sys.prefix) / "opt"
    prefix = opt / f"articraft-{runtime}"
    python = prefix / "bin" / "python"
    env = os.environ.copy()
    library = str(prefix / "lib")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (library, env.get("PYTHONPATH"))))
    libraries = [library, env.get("LD_LIBRARY_PATH")]
    if mode == "view":
        viewer = str(opt / "articraft-chrono-viewer" / "lib")
        env["ARTICRAFT_CHRONO_VIEWER_LIB"] = viewer
        libraries.insert(0, viewer)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, libraries))
    worker = Path(__file__).with_name("view_native.py").resolve()
    subprocess.run([str(python), str(worker), mode, *map(str, args)], env=env, check=True)


def _prepare(source: Path, assets: Path, samples: int, *, textures: bool = True) -> None:
    model = assets / "mechanism.json"
    _run_sdk_native(
        _native_python("freecad", None), "_freecad_worker.py", "--recover", source, model
    )
    drives = json.loads(model.read_text(encoding="utf-8"))["drives"]
    times = [0.0]
    if drives:
        duration = max(drive["duration"] for drive in drives)
        times = [duration * index / (samples - 1) for index in range(samples)]
    # Only independent commands cross into the viewer. Its own Chrono system solves each pose.
    (assets / "commands.json").write_text(
        json.dumps(chrono._drive_steps(drives, times), allow_nan=False), encoding="utf-8"
    )
    _run_native("freecad", "extract", source, assets)
    if textures:
        _apply_textures(assets)


def _apply_textures(assets: Path) -> None:
    from articraft.sdk.ambientcg import fetch_texture_set

    scene_path = assets / "scene.json"
    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    images: dict[str, Path | None] = {}
    for parts in scene["meshes"].values():
        for part in parts:
            asset = part["texture_asset"]
            # A standalone FCStd may be untrusted. Accept asset IDs only, never paths or URLs.
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", asset):
                continue
            if asset not in images:
                try:
                    images[asset] = fetch_texture_set(asset).base_color.resolve()
                except (BadZipFile, OSError, RuntimeError) as exc:
                    print(f"Texture {asset} unavailable: {exc}", file=sys.stderr)
                    images[asset] = None
            if (image := images[asset]) is None:
                continue
            try:
                _add_texture_coordinates(assets / part["file"])
            except (OSError, RuntimeError, ValueError) as exc:
                print(f"Texture coordinates unavailable for {part['file']}: {exc}", file=sys.stderr)
                continue
            part["texture"] = str(image)
    scene_path.write_text(json.dumps(scene, allow_nan=False), encoding="utf-8")


def _add_texture_coordinates(path: Path) -> None:
    import numpy as np
    import trimesh
    import xatlas

    mesh = trimesh.load_mesh(path)
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    mapping, faces, uvs = xatlas.parametrize(vertices, np.asarray(mesh.faces, dtype=np.uint32))
    # OBJ can index UVs independently, preserving shared position vertices at atlas seams.
    lines = [f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in vertices]
    lines.extend(f"vt {u:.9g} {v:.9g}\n" for u, v in uvs)
    lines.extend(
        "f " + " ".join(f"{mapping[i] + 1}/{i + 1}" for i in face) + "\n" for face in faces
    )
    staged = path.with_suffix(".tmp")
    staged.write_text("".join(lines), encoding="utf-8")
    staged.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="FCStd artifact or Articraft run directory")
    parser.add_argument("--samples", type=int, default=361, help="Position solves per drive cycle")
    parser.add_argument("--speed", type=float, default=0.25, help="Drive clock speed multiplier")
    parser.add_argument("--show-paths", action="store_true", help="Draw the path mate curves")
    parser.add_argument("--no-textures", action="store_true", help="Use only the saved colors")
    parser.add_argument("--targets", type=Path, help="Use saved target trajectory JSON")
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("--samples must be at least 2")
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be a positive finite number")
    viewer = (
        Path(sys.prefix) / "opt" / "articraft-chrono-viewer" / "lib" / "pychrono" / "_irrlicht.so"
    )
    if not viewer.is_file():
        parser.error(
            "Install the viewer with bash Project_extra_tools/freecad_chrono/install_viewer.sh"
        )
    if not (viewer.parent.parent / "panel" / "PySide6").is_dir():
        parser.error(
            "Install the control panel with uv pip install --target "
            f"{viewer.parent.parent / 'panel'} PySide6-Essentials==6.8.3"
        )

    try:
        from view_targets import load_targets

        selected = args.source.expanduser().resolve()
        source = _fcstd(selected)
        run = selected if selected.is_dir() else None
        if run is None:
            run = next(
                (parent for parent in source.parents if (parent / "record.json").is_file()), None
            )
            if run is not None:
                record = Record.load(run / "record.json")
                if record.status != "success" or not record.result or run / record.result != source:
                    run = None
        with TemporaryDirectory(prefix="articraft-chrono-viewer-") as temporary:
            assets = Path(temporary)
            _prepare(source, assets, args.samples, textures=not args.no_textures)
            model = json.loads((assets / "mechanism.json").read_text())
            try:
                targets = load_targets(source, run, model, args.targets)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                if args.targets is not None:
                    raise ValueError(
                        f"Invalid trajectory targets in {args.targets}: {exc}"
                    ) from exc
                print(f"Saved targets unavailable: {exc}", file=sys.stderr)
                targets = []
            (assets / "targets.json").write_text(json.dumps(targets, allow_nan=False))
            worker = Path(chrono.__file__).resolve().parent
            print(f"Opening {source.name} in Chrono Irrlicht", flush=True)
            flags = ["--show-paths"] if args.show_paths else []
            _run_native("chrono", "view", assets, str(args.speed), worker, *flags)
    except (OSError, SDKError, ValueError, subprocess.CalledProcessError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
