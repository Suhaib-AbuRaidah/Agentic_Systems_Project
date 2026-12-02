# Planar linkage and transmission synthesis

Use `synthesize_planar_mechanism` to fit a path, pose sequence, or motion for a closed-loop linkage or planar transmission. Choose the topology first. The solver fits the graph of revolute, prismatic and fixed joints together with any external gears and racks.

## Task JSON

Write a workspace JSON object with these fields:

| Field | Format |
| --- | --- |
| `units` | `"m"`. Lengths are metres, angles radians. The mechanism moves in ground XY. |
| `bodies` | `[{"id":"ground","ground":true,"pose":[0,0,0],"frames":{"pivot":[0,0,0]}}, ...]`. Give each moving body an approximate assembled `pose:[x,y,yaw]` near the intended branch. |
| `joints` | `[{"id":"hinge","type":"revolute","a":["ground","pivot"],"b":["crank","prox"],"limits":[-1,2]}, ...]`. Include every closing joint. Revolute coordinates are B yaw minus A yaw. Prismatic coordinates are along frame A's local +X. |
| `transmissions` | Optional list of gear and rack-and-pinion constraints on existing joint IDs. |
| `targets` | `[{"body":"coupler","frame":"tip","positions":[[0.1,0.04],[0.11,0.05]],"orientations":[0.2,0.2]}]`. Positions can use a named `point` instead of `frame`. A body's `points` map uses local `[x,y]`. Orientation without a frame refers to the body. |
| `drivers` | Optional `[{"joint":"hinge","values":[0.2,0.4]}]`. Motion-only tasks can omit targets and provide at least two prescribed driver values. A driver without values can specify `"monotonic":"increasing"` or `"decreasing"` when targets exist. |
| `design` | Prefer `{"mode":"explicit"}`. Mark adjustable attachments with `{"pose":[0.08,0,0],"free":["x"],"bounds":{"x":[0.06,0.1]}}`. For points use `xy` instead of `pose`. |
| `geometry_constraints` | Optional body-local distances, e.g. `{"type":"distance","body":"crank","a":["frame","prox"],"b":["frame","dist"],"min":0.04,"max":0.09}`. Use `{"type":"frame_position","body":"rotor","frame":"shaft","xy":[0,0]}` to require a local frame position. |
| `cams` | Definitions from [CAM prepare](44_cam_synthesis.md). They request intermediate poses and allow a joint tree. Profile checks happen during CAM finalization. |
| `options` | `trajectory_tolerance` (default 0.001 m), `orientation_tolerance` (default 0.05 rad), `closure_tolerance` (default 0.000001 m), `angular_closure_tolerance` (default 0.000001 rad), `verify_substeps` (default 2). Preserve the user's limits. |

Sample equations into ordered target rows before calling the tool. Use matching counts for targets and prescribed drives, repeat a fixed yaw at each sample, and use unwrapped angles. For mechanisms with multiple independent inputs, prescribe enough drives to determine the intended motion between samples.

## Transmissions

Use [gear-pair synthesis](54_gear_pair_synthesis.md) to derive constraints and select compatible integer tooth counts for spur meshes.
Use [rack-and-pinion synthesis](55_rack_and_pinion_synthesis.md) to size racks and pinions from the solved travel.

```json
[
  {"id":"mesh","type":"gear","joints":["input","output"],
   "pitch_radius_a":0.02,"pitch_radius_b":{"value":0.03,"bounds":[0.025,0.035]},"phase":0.1},
  {"id":"rack_mesh","type":"rack_and_pinion","joints":["output","slide"],
   "pitch_radius":0.018,"side":1,"pitch_line_offset":0.004,"offset":0.002}
]
```

- **External gear pair.** Supply two distinct revolute joints in input/output order. The output coordinate equals `-(pitch_radius_a / pitch_radius_b) * input + phase`. The centers are the revolute A-frame origins and their separation equals the sum of the pitch radii.
- **Rack-and-pinion.** Supply the pinion revolute joint first and the rack prismatic joint second. Rack travel equals `side * pitch_radius * pinion_angle + offset`. Measured along the guide A frame's +Y, the pitch line lies at `pitch_line_offset` and the pinion center lies at `pitch_line_offset + side * pitch_radius`. Use `side: -1` when the pinion center is on the negative side of the pitch line.
- Scalars are fixed numbers or adjustable values with explicit `{"value": initial, "bounds": [lower, upper]}`. This applies to radii, gear phase, rack travel offset, and rack pitch-line offset. Radii and their bounds must be positive. Phase and offsets default to zero, and `side` defaults to 1.

These equations use the declared joint coordinates at every station. For a moving gear carrier or guide, reference the revolute and prismatic coordinates to the appropriate support frames. Place parallel-axis external gears and straight racks using the solved pitch geometry. See [Spur gears and racks](53_gear_geometry.md) for tooth geometry and alignment.

Read the optimized parameters from `mechanism.transmissions` and their changes from `design_changes`. The result includes signed residuals per transmission in `motion.transmission_residuals` and at intermediate stations. A gear coordinate residual is in radians. A rack coordinate residual and both geometry residuals are in task length units. Transmission residuals use the length and angular closure tolerances and participate in both waypoint and continuation checks.

The generic mobility count includes one motion equation per transmission. It also counts pitch geometry when the two A frames belong to different bodies. Use the sampled Jacobian rank to detect redundant constraints and changes in mobility.

A transmission pitch radius can refer by name to an entry in the task's `pitch_radii` map. Every reference uses the same fixed or adjustable length. Gear transmissions can bound their derived signed ratio and center distance with `ratio_bounds` and `shaft_spacing_bounds`.

## Solve, build and check

Call `synthesize_planar_mechanism` with `{"task_path":"planar_task.json"}`. The tool returns a summary and saves the complete result at `result_path`. Use `mechanism.bodies` in that JSON for CAD dimensions and attachment locations. Keep positions local to each body, and use solved offsets when placing holes, pins and rails. Pass the same result path to each prepared [special-mechanism subtool](56_special_mechanisms.md) for finalization.

In `main.py`, after creating the named rigid bodies and their shapes:

```python
import json
from pathlib import Path
from articraft.sdk import TestContext
from articraft.sdk.planar import apply_planar_joints, planar_motion_states

result = json.loads(Path("planar_output/<id>/result.json").read_text())
apply_planar_joints(object_model, result, layers={"coupler": 0.008})
planar_targets = [coupler.at((tip_x, tip_y, 0))]  # Actual CAD feature, in task target order.
```

For an orientation target, give the BodyFrame the feature's local yaw. Omit `planar_targets` for driver-only tasks. The joint helper keeps all physical joints, selects a spanning tree and rebases SDK joint coordinates to zero at the first solved pose. Optional layers offset bodies along Z.

In `run_tests()`, iterate `planar_motion_states(object_model, result)` for waypoint and
intermediate poses. Use `with ctx.state(state):` to check clearance and joint contact.
Keep the task and synthesis result for mesh-only repairs.

## Verify with Chrono

Select [FCStd for the run](51_freecad_export.md). Use the same rebuild code and target frames.
The compiler registers the prescribed joint values or the independent input inferred during
synthesis. It stores their rebased positions as drive waypoints. Synthesized drives use one
second by default. Supply enough independent inputs for the mechanism's mobility.

The compiler also registers transmission mates from the solved parameters. It reopens
the FCStd and gives Chrono the independent inputs. Chrono solves the passive joints
and closes physical loops. The verifier checks transmission residuals and pitch geometry
on the rebuilt motion. It checks position and yaw against the task targets and checks
the solved branch on driver-only tasks.
`planar_motion_states(...)` supplies Chrono's states to authored tests during that compile.
The default USDZ workflow verifies the saved synthesis poses and exports viewer playback.
