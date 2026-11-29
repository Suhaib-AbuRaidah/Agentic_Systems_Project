# FreeCAD and Chrono B-spline cam proof of concept

This standalone experiment builds a non-circular cam, knife-edge follower, and ground in build123d, saves three native solid features in one FreeCAD document, and solves the mechanism described by the reopened file.

## Run

From the repository root on Linux x86-64 with Conda and uv available:

```bash
uv sync --python 3.12 --group dev
bash Project_extra_tools/freecad_chrono/install_native.sh
uv run --no-sync python Project_extra_tools/freecad_chrono/run.py
```

The installer pins FreeCAD 1.1.3 and PyChrono 10.0.0 in separate native prefixes under `.venv/opt/`. The uv entry point starts each native library in its own Python process. The process boundary keeps build123d's OpenCASCADE libraries separate from FreeCAD's. [Project Chrono Python installation](https://api.projectchrono.org/10.0.0/pychrono_installation.html)

The default output is `Project_extra_tools/freecad_chrono/artifacts/bspline/`.

| File | Contents |
| --- | --- |
| `bspline_cam.FCStd` | Native solids, initial body placements, and custom mate properties |
| `trajectory.csv` | 721 solved poses at 0.5° intervals, including follower displacement, tip position in cam coordinates, and distance to the saved CAD profile |
| `validation.json` | FCStd checksum, restored mate and spline data, profile and joint residuals, round-trip continuity, and constraint rank |

Replay the FCStd or run the round-trip test.

```bash
uv run --no-sync python Project_extra_tools/freecad_chrono/run.py \
  --document Project_extra_tools/freecad_chrono/artifacts/bspline/bspline_cam.FCStd \
  --output Project_extra_tools/freecad_chrono/artifacts/bspline/replay
env -u PYTHONPATH uv run --no-sync python -m pytest -q Project_extra_tools/freecad_chrono/test_round_trip.py
```

## Watch an SDK export in Chrono

On Ubuntu or Debian x86-64, build the optional
[Irrlicht viewer](https://api.projectchrono.org/10.0.0/module_irrlicht_installation.html)
with Git, g++, SWIG and the native runtimes installed above.
The installer downloads the Irrlicht development and runtime packages into a temporary directory.

```bash
bash Project_extra_tools/freecad_chrono/install_viewer.sh
uv run --no-sync python Project_extra_tools/freecad_chrono/view.py runs/<run-id>
```

The launcher also accepts an SDK-exported FCStd path. It solves the stored drives with the
Articraft Chrono adapter and plays the resulting poses in Chrono's native Irrlicht window.
FreeCAD tessellates the saved CAD geometry into temporary display meshes.
Drag to orbit the mechanism. Use `--speed 1` for the original drive timing.

## Geometry and mates

The cam is an extrusion of a closed, periodic, non-rational cubic B-spline with continuous first and second derivatives. Temporary STEP files transfer the exact boundary representations. The `Mates` group stores the revolute and prismatic bodies and local frames, cam drive parameters, and point-on-curve links to the lower rim edge and the knife-tip vertex. The FCStd stores a positive-guide initial seed for the follower. [FreeCAD Part scripting](https://github.com/FreeCAD/FreeCAD-documentation/blob/main/wiki/Part_scripting.md) · [FreeCAD custom properties](https://github.com/FreeCAD/FreeCAD-documentation/blob/main/wiki/Scripted_objects.md)

After reopening the FCStd, FreeCAD extracts the linked rim's degree, poles, and knots and converts them into cam-local coordinates for `ChLineBSpline`. Exact knot insertion in a copy of the recovered curve increases the density of Chrono's nearest-point search. Chrono's evaluator is compared against 65 samples of the saved edge, including the seam. [Chrono B-spline API](https://api.projectchrono.org/10.0.0/classchrono_1_1_ch_line_b_spline.html) · [Chrono nearest-point implementation](https://github.com/projectchrono/chrono/blob/10.0.0/src/chrono/geometry/ChLine.cpp)

## Position assembly and profile check

`ChLinkMotorRotationAngle` drives the cam. `ChLinkLockPointSpline` constrains the knife tip to the B-spline. The spline link supplies the out-of-plane row, so the four-row Chrono guide plus the spline link enforce the saved prismatic mate without duplicating that row. Each sample uses the preceding solution as the starting pose for `DoAssembly(POSITION)`. Chrono refreshes the Jacobian before checking rank. Adding back the guide's plane-normal row at the final pose must produce one redundant row. Gravity, collision detection, and physical contact forces are disabled. [Chrono point-on-spline API](https://api.projectchrono.org/10.0.0/classchrono_1_1_ch_link_lock_point_spline.html) · [Chrono position assembly API](https://api.projectchrono.org/10.0.0/classchrono_1_1_ch_system.html)

FreeCAD independently reopens the FCStd and measures every solved tip's distance to its original rim B-rep with `Vertex.distToShape`. The run checks this distance against 0.00001 mm along with joint residuals, positive-branch continuity, and full-turn closure. The test also replays a saved FCStd whose follower starts 1 mm away from the profile and whose drive runs for two seconds.
