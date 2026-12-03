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
uv pip install --target .venv/opt/articraft-chrono-viewer/lib/panel PySide6-Essentials==6.8.3
uv run --no-sync python Project_extra_tools/freecad_chrono/view.py runs/<run-id>
```

The launcher also accepts an SDK-exported FCStd path. It reopens the file, attaches
Chrono's Irrlicht window to the reconstructed assembly, and runs position solves as the stored
independent drives advance. FreeCAD tessellates the saved CAD geometry for display only.
The same bodies carry the meshes and participate in joints and mates. On Linux with X11
or XWayland, the controls and Irrlicht viewport share one window with a resizable divider.
Other window backends use separate windows. PySide6 is installed separately from the
compiler and the existing Irrlicht viewer needs no rebuild.

New FCStd exports carry the authored color and optional ambientCG asset ID for each shape.
The viewer uses the cached base-color map or fetches it on first use, and displays the saved
color if the map is unavailable. Pass `--no-textures` to skip texture lookups. Recompile older
exports from their original Articraft source to include the appearance data.

Select a joint DOF and use the slider or enter a position in radians or metres. The selected DOF
is commanded temporarily while Chrono determines the other positions. Infeasible commands
restore the last accepted configuration and leave the rejected command's diagnostics and
residuals in the panel. The numeric field allows positions beyond the slider's current span
for joints with no saved limits.

**Play** runs the stored drives once. **Step** advances one scheduled position, **Reset** returns
to the first position, and **Drive speed** sets the clock multiplier. Enable **Loop**
to repeat the trajectory forward. A closed cycle, such as a full CAM revolution, continues
at the seam without resetting the bodies. A trajectory with different end poses restarts at
its first pose and starts a new trace segment. Exports without drives open in their solved
reference configuration and can be positioned manually.
Drag in the viewport to orbit or pan, use the wheel to zoom, and press **Space** to play or pause.
Press **I** to open the native settings and enable **Draw link frames** or **Draw COMs**.
Press **U** to open the live system explorer and **Esc** to close the window.

### Trajectories

The viewer reads targets from the run's saved CAM or planar synthesis task and result. It
also accepts a saved spatial verification preview, sample positions from a successful spatial
waypoint task, or a target file passed with `--targets`. For a standalone FCStd, name the preview
`<artifact>.trajectory.json` alongside the file or pass it explicitly.

```json
{
  "base_body": "ground",
  "tcp": {"body": "tool", "xyz_m": [0.02, 0, 0]},
  "target_positions_m": [[0.1, 0, 0], [0.12, 0.03, 0.01], [0.15, 0.04, 0.02]]
}
```

Target points are relative to `base_body` when supplied, or in world coordinates otherwise.
The TCP point is relative to its body. Use a `targets` array of those objects for multiple targets.
Saved equation-based spatial tasks require a preview with sampled positions.

The viewport draws saved targets in dashed orange and live Chrono traces in cyan. Select a body
under **Track body** to highlight its visible silhouette. Choose **No body** to clear the highlight and
keep existing traces. Enter local XYZ coordinates in metres to add a trace. Select a trajectory to
show, hide, or clear it individually. Clearing a trace discards its history and later motion keeps recording.
Clearing a target removes its curve from the current session. The deviation display reports the
current and peak distance to the nearest point on the target polyline. Planar targets use the
target plane, while spatial targets use all three coordinates. `--show-paths` separately draws
the mechanical path mates in yellow.

### Chrono 10.0.0 interactivity

| Capability | Installed Python bindings |
| --- | --- |
| Live system view | Irrlicht exposes `AttachSystem`, camera interaction, the system explorer, and body and link frame overlays. Its Space key toggles `GetUtilityFlag()`, which the viewer uses to pause the position-solve clock. |
| Single-step and joint jog | Core PyChrono exposes position assembly and rotary and linear motor functions for programmatic commands. The bundled Irrlicht binding exposes `AddUserEventReceiver`, but its receiver cannot be instantiated or subclassed into a working callback, and native scrollbar and button handles have no Python widget methods. The PySide6 panel provides these inputs. |
| Body manipulation | The camera and explorer are interactive. Constrained body dragging would require picking a body and turning the drag into a feasible independent position command. Contact-force dragging is outside position-only solving. |
| VSG | The upstream VSG renderer provides camera controls, body and link frame visibility, ImGui panels, and C++ GUI and event extension points. The installed package has no `pychrono.vsg3d` module. |

The official C++ four-bar demo writes a motor speed from a custom Irrlicht scrollbar callback.
The Python motor demo configures motor functions from the script. The VSG paths demo attaches
its renderer to a constrained system and follows the same render-loop pattern. These demos
advance dynamics. The Articraft viewer calls only position assembly.
[Irrlicht API](https://api.projectchrono.org/10.0.0/classchrono_1_1irrlicht_1_1_ch_visual_system_irrlicht.html) ·
[Irrlicht event handling](https://github.com/projectchrono/chrono/blob/10.0.0/src/chrono_irrlicht/ChIrrGUI.cpp) ·
[Four-bar demo](https://github.com/projectchrono/chrono/blob/10.0.0/src/demos/mbs/demo_MBS_fourbar.cpp) ·
[Python motor demo](https://github.com/projectchrono/chrono/blob/10.0.0/src/demos/python/mbs/demo_MBS_motors.py) ·
[VSG API](https://api.projectchrono.org/10.0.0/classchrono_1_1vsg3d_1_1_ch_visual_system_v_s_g.html) ·
[VSG paths demo](https://github.com/projectchrono/chrono/blob/10.0.0/src/demos/vsg/demo_VSG_paths.cpp)

## Geometry and mates

The cam is an extrusion of a closed, periodic, non-rational cubic B-spline with continuous first and second derivatives. Temporary STEP files transfer the exact boundary representations. The `Mates` group stores the revolute and prismatic bodies and local frames, cam drive parameters, and point-on-curve links to the lower rim edge and the knife-tip vertex. The FCStd stores a positive-guide initial seed for the follower. [FreeCAD Part scripting](https://github.com/FreeCAD/FreeCAD-documentation/blob/main/wiki/Part_scripting.md) · [FreeCAD custom properties](https://github.com/FreeCAD/FreeCAD-documentation/blob/main/wiki/Scripted_objects.md)

After reopening the FCStd, FreeCAD extracts the linked rim's degree, poles, and knots and converts them into cam-local coordinates for `ChLineBSpline`. Exact knot insertion in a copy of the recovered curve increases the density of Chrono's nearest-point search. Chrono's evaluator is compared against 65 samples of the saved edge, including the seam. [Chrono B-spline API](https://api.projectchrono.org/10.0.0/classchrono_1_1_ch_line_b_spline.html) · [Chrono nearest-point implementation](https://github.com/projectchrono/chrono/blob/10.0.0/src/chrono/geometry/ChLine.cpp)

## Position assembly and profile check

`ChLinkMotorRotationAngle` drives the cam. `ChLinkLockPointSpline` constrains the knife tip to the B-spline. The spline link supplies the out-of-plane row, so the four-row Chrono guide plus the spline link enforce the saved prismatic mate without duplicating that row. Each sample uses the preceding solution as the starting pose for `DoAssembly(POSITION)`. Chrono refreshes the Jacobian before checking rank. Adding back the guide's plane-normal row at the final pose must produce one redundant row. Gravity, collision detection, and physical contact forces are disabled. [Chrono point-on-spline API](https://api.projectchrono.org/10.0.0/classchrono_1_1_ch_link_lock_point_spline.html) · [Chrono position assembly API](https://api.projectchrono.org/10.0.0/classchrono_1_1_ch_system.html)

FreeCAD independently reopens the FCStd and measures every solved tip's distance to its original rim B-rep with `Vertex.distToShape`. The run checks this distance against 0.00001 mm along with joint residuals, positive-branch continuity, and full-turn closure. The test also replays a saved FCStd whose follower starts 1 mm away from the profile and whose drive runs for two seconds.
