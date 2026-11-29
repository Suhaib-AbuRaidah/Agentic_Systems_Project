"""Build a native FCStd document and solve the mechanism it describes."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from build123d import Part

HERE = Path(__file__).resolve().parent


def make_cam() -> Part:
    from build123d import Edge, Face, Wire, extrude
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.Geom import Geom_BSplineCurve
    from OCP.gp import gp_Pnt
    from OCP.TColgp import TColgp_Array1OfPnt
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

    control_points = [
        (20, 16),
        (7, 23),
        (-10, 22),
        (-20, 10),
        (-19, -7),
        (-9, -17),
        (7, -18),
        (21, -15),
        (29, -4),
        (29, 9),
    ]
    count = len(control_points)
    poles = TColgp_Array1OfPnt(1, count)
    knots = TColStd_Array1OfReal(1, count + 1)
    multiplicities = TColStd_Array1OfInteger(1, count + 1)
    for index, (x, y) in enumerate(control_points, 1):
        poles.SetValue(index, gp_Pnt(x, y, 0))
    for index in range(1, count + 2):
        knots.SetValue(index, float(index - 1))
        multiplicities.SetValue(index, 1)
    curve = Geom_BSplineCurve(poles, knots, multiplicities, 3, True)
    rim = Edge(BRepBuilderAPI_MakeEdge(curve).Edge())
    return extrude(Face(Wire([rim])), amount=6, dir=(0, 0, 1))


def export_steps(directory: Path) -> None:
    from build123d import Align, Box, Polygon, Pos, export_step, extrude

    lower_face = (Align.CENTER, Align.CENTER, Align.MIN)
    solids = {
        "Ground": Pos(14, 0, -4) * Box(90, 54, 3, align=lower_face),
        "Cam": make_cam(),
        "Follower": extrude(
            Polygon((0, 0), (10, -5), (30, -5), (30, 5), (10, 5), align=None), amount=6
        ),
    }
    for name, solid in solids.items():
        if not export_step(solid, directory / f"{name}.step"):
            raise RuntimeError(f"Could not export {name} to STEP")


def native_command(package: str, script: Path | str, *args: Path | str) -> None:
    prefix = Path(sys.prefix) / "opt" / f"articraft-{package}"
    python = prefix / "bin" / "python"
    if not python.is_file():
        raise RuntimeError(f"Missing {package} in {prefix}. Run install_native.sh first.")
    library = prefix / "lib"
    env = {
        **os.environ,
        "PYTHONPATH": str(library),
        "LD_LIBRARY_PATH": str(library),
    }
    subprocess.run([python, HERE / script, *args], env=env, check=True)


def run(output: Path, document: Path | None = None) -> None:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for filename in ("trajectory.csv", "validation.json"):
        (output / filename).unlink(missing_ok=True)

    with TemporaryDirectory(prefix="articraft-cam-") as temporary:
        scratch = Path(temporary)
        recovered = scratch / "recovered.json"
        if document is None:
            export_steps(scratch)
            document = output / "bspline_cam.FCStd"
            native_command(
                "freecad", "freecad_document.py", document, recovered, "--steps", scratch
            )
        else:
            document = document.resolve()
            native_command("freecad", "freecad_document.py", document, recovered)
        native_command("chrono", "kinematics.py", recovered, output)
        native_command(
            "freecad",
            "freecad_document.py",
            document,
            output / "validation.json",
            "--trajectory",
            output / "trajectory.csv",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "artifacts" / "bspline")
    parser.add_argument(
        "--document", type=Path, help="Solve an existing FCStd without rebuilding it"
    )
    args = parser.parse_args()
    run(args.output, args.document)


if __name__ == "__main__":
    main()
