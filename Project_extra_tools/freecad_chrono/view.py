"""Play the solved motion of an Articraft FCStd in Chrono's native viewer."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from scipy.spatial.transform import Rotation

from articraft.agent.record import Record
from articraft.sdk.chrono import ChronoKinematics
from articraft.sdk.errors import SDKError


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
    if mode == "play":
        viewer = str(opt / "articraft-chrono-viewer" / "lib")
        env["ARTICRAFT_CHRONO_VIEWER_LIB"] = viewer
        libraries.insert(0, viewer)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, libraries))
    worker = Path(__file__).with_name("view_native.py").resolve()
    subprocess.run([str(python), str(worker), mode, *map(str, args)], env=env, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="FCStd artifact or Articraft run directory")
    parser.add_argument("--samples", type=int, default=361)
    parser.add_argument("--speed", type=float, default=0.25, help="Playback speed multiplier")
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

    try:
        source = _fcstd(args.source)
        print(f"Solving {source.name} with Chrono", flush=True)
        frames = []
        for sample in ChronoKinematics(source).simulate(samples=args.samples):
            if sample.state is None:
                raise ValueError(
                    f"Chrono failed at {sample.time:.6g} s: {sample.diagnostic}\n"
                    f"Residuals: {sample.residuals}"
                )
            poses = {}
            for name in sample.state.body_poses:
                matrix = sample.state.matrix(name)
                poses[name] = {
                    "position": matrix[:3, 3].tolist(),
                    "rotation": Rotation.from_matrix(matrix[:3, :3])
                    .as_quat(scalar_first=True)
                    .tolist(),
                }
            frames.append({"time": sample.time, "poses": poses})
        if len(frames) < 2:
            raise ValueError("The FCStd has no stored drive to play")
        with TemporaryDirectory(prefix="articraft-chrono-viewer-") as temporary:
            assets = Path(temporary)
            (assets / "motion.json").write_text(json.dumps(frames), encoding="utf-8")
            _run_native("freecad", "extract", source, assets)
            print(f"Opening Chrono Irrlicht with {len(frames)} solved poses", flush=True)
            _run_native("chrono", "play", assets, str(args.speed))
    except (OSError, SDKError, ValueError, subprocess.CalledProcessError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
