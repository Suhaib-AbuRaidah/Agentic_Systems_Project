# Disc cam synthesis

Use `synthesize_cam_mechanism` when a rotating disc cam must produce a specified follower path or angle sequence. Choose the bodies and joints first. The solver fits adjustable joint frames and points to the requested motion, then computes the disc profile from the swept follower footprints.

## Task JSON

Use the `bodies`, `joints`, `targets`, `drivers`, `design`, `geometry_constraints` and `options` formats in `docs/sdk/common/43_planar_synthesis.md`. A cam with a guided follower can use a joint tree. Include the physical revolute, prismatic and fixed joints. Represent the cam-to-follower contact under `cam.contacts`. Use ground pose `[0, 0, 0]`, angles in radians, and consistent lengths in `"m"` or `"mm"` (`"mm"` by default).

Supply at least one target and match its sample count to the input drive. Prescribe the cam's revolute driver with unwrapped angles, such as 64 samples from 0 to 2π for a full turn. Sample the follower motion law at the same angles. Use bounded `free` coordinates on frames or points to fit initial dimensions. Set `options.trajectory_tolerance` to the requested accuracy in task units.

Add a `cam` object. This example assumes a millimetre task with bodies named `rotor` and `follower`.

```json
{
  "body": "rotor",
  "center": [0, 0],
  "thickness": 9,
  "bore_radius": 5,
  "contacts": [
    {
      "body": "follower",
      "footprint": {"type": "circle", "center": [0, 0], "radius": 6}
    }
  ],
  "profile": {
    "min_radius": 18,
    "max_radius": 100,
    "angular_samples": 720,
    "motion_substeps": 4,
    "contact_tolerance": 0.35,
    "penetration_tolerance": 0.06
  }
}
```

- `center` gives the profile and bore centre in cam-local XY. Thickness extends along local +Z. Make the shaft and joint geometry agree with the bore.
- Each contact footprint is in the named follower's local XY. A circle takes `center` and `radius`, a polygon takes `vertices`, and a capsule takes endpoints `a`, `b` and `radius`. A single `contact` object is also accepted.
- Profile radii bound the radial envelope. `angular_samples` supports 180 to 8192. The solver saves the denser of `motion_substeps` and `options.verify_substeps` for contact checks and playback. `numerical_inset`, `smoothing_sigma_bins` and `max_pressure_angle_deg` are optional. Penetration tolerance bounds intersection area by its square.

The solver supports one external disc with a single-valued radial profile and one or more followers. Contact validation covers the declared footprints at sampled poses. Design the physical guide and preload that maintain contact, and check clearance against the rest of the assembly.

## Solve, build and check

Call `synthesize_cam_mechanism` with `{"task_path":"cam_task.json"}`. Load `result_path` from Python after a successful solve. It holds the complete `cam_geometry.profile_xy_local`, optimized `mechanism.bodies` and `joints`, motion, and validation. The result retains the task units. Convert lengths to metres when building other parts or placing target frames.

Create the rigid bodies named in the result, then attach the disc and apply the solved joint frames in `main.py`.

```python
import json
from pathlib import Path

from articraft.sdk.cam import build_cam_solid
from articraft.sdk.planar import apply_planar_joints

result = json.loads(Path("cam_output/<id>/result.json").read_text())
rotor = object_model.get_rigid_body("rotor")
follower = object_model.get_rigid_body("follower")
rotor.add(build_cam_solid(result), name="cam_disc")
apply_planar_joints(object_model, result)
cam_targets = [follower.at((0, 0, 0))]  # Actual CAD feature, in task target order.
```

`build_cam_solid` extrudes the saved profile with its bore in SDK metres.
`apply_planar_joints` also converts lengths and places the mechanism at the first solved pose.
Declare a `BodyFrame` in `cam_targets` for each target, with local yaw if orientation is specified.
In `run_tests`, iterate `planar_motion_states(object_model, result)` with `ctx.state(state)`
to check contact and clearance on the actual shapes. Keep the task and result files during
mesh-only repairs. The default USDZ workflow verifies the saved synthesis poses and exports
viewer playback.

## Verify with Chrono

Select [FCStd for the run](51_freecad_export.md). Use the same disc, joint helper, and
`cam_targets`. Compile registers the path mate and the independent cam drive.
Declare only the cam shaft in the task's `drivers`. Put follower motion in `targets`.
Merge a [rack-and-pinion fragment](55_rack_and_pinion_synthesis.md) into a task in metres to include its transmission in the solve.

The roller center follows an outward offset of the physical rim by its radius.
The compiler fits a spline to that offset and checks its accuracy before export.
The synthesized disc keeps its original profile. Chrono solves follower motion from the
path mate. Compilation checks the resulting target poses, gap, and penetration.
`planar_motion_states(...)` supplies these solved poses to authored tests during FCStd compilation.

The FCStd workflow supports one circular roller and a unique revolute input between cam and ground.
The joint graph must have two free planar coordinates before adding the roller mate.
Polygon or capsule followers, multiple contacts, separately authored mates or drives, and offsets that
cannot be represented within tolerance are rejected. The legacy synthesis solver still accepts
the footprint types listed above.
