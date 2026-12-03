# Disc CAM synthesis

Use `synthesize_cam_mechanism` to prepare external disc CAMs and finalize their profiles from saved planar motion. Multiple CAMs can share one planar solve with linkages, spur gears, or racks.

## Prepare a CAM task

Write CAM definitions in a workspace JSON file. Use the same length units as the planar task and use radians for motion. Metres allow composition with the gear-pair and rack-and-pinion subtools.

```json
{
  "units": "m",
  "cams": [
    {
      "id": "rise",
      "body": "rotor",
      "shaft_frame": "shaft",
      "center": [0, 0],
      "thickness": 0.009,
      "bore_radius": 0.005,
      "contacts": [
        {"body": "follower", "footprint": {"type": "circle", "center": [0, 0], "radius": 0.006}}
      ],
      "profile": {
        "min_radius": 0.018,
        "max_radius": 0.1,
        "angular_samples": 720,
        "motion_substeps": 4,
        "contact_tolerance": 0.00035,
        "penetration_tolerance": 0.00006
      }
    }
  ]
}
```

- Give each CAM a unique `id`. Its `body` is a moving body in the planar task.
- `center` gives the profile and bore center in cam-local XY. Thickness extends along local +Z.
- Optional `shaft_frame` names a revolute joint frame on the CAM body. Prepare emits a `frame_position` constraint that sets its local XY to `center`.
- Each footprint is in a follower's local XY. A circle uses `center` and `radius`. A polygon uses `vertices`. A capsule uses endpoints `a` and `b` and its `radius`. One `contact` object can replace the `contacts` array.
- `angular_samples` ranges from 180 to 8192. `motion_substeps` requests up to 32 saved intermediate poses per waypoint interval and defaults to 4.
- Optional profile fields include `numerical_inset`, `smoothing_sigma_bins`, and `max_pressure_angle_deg`. The penetration tolerance bounds the square root of overlap area.

For a simple full turn, start with 73 waypoints at 5-degree spacing and four intermediate poses per interval.
Include rise, dwell, and return boundaries. Keep any user-specified waypoint counts or sampling requirements.
Refine the motion sampling when accuracy or contact checks need finer resolution.

Call `synthesize_cam_mechanism` with `{"operation":"prepare","task_path":"cams.json"}`. Load the JSON at `fragment_path` and merge it into the [shared planar task](56_special_mechanisms.md). Append `cams` and `geometry_constraints`, and take the larger `verify_substeps` value across inputs. Keep the joint graph, targets, drives, and any transmission fragments.

### What each stage checks

The planar optimizer enforces the known joint closures, transmission laws, prescribed drives, and design geometry. It fits the motion targets and saves intermediate poses. Supply the follower motion through targets or the other constraints in the joint graph.

Finalize constructs the unknown contour by sweeping the follower footprints through the saved poses and intersecting radial rays with their boundaries. It uses those poses as supplied, without calling IPOPT or computing new continuation states. The resulting profile is checked for radius bounds, bore fit, clearance, penetration, and pressure angle. Curvature estimates are diagnostic.

## Solve and finalize

1. Call `synthesize_planar_mechanism` with the merged task. Prepared CAM declarations allow a joint tree with guided followers.
2. Pass the successful solve to `synthesize_cam_mechanism` with `{"operation":"finalize","task_path":"cams.json","planar_result_path":"planar_output/<id>/result.json"}`.
3. Read the finalization status. `ready` means all CAM profiles passed their sampled checks. For `needs_revision`, inspect `validation.cams` in the result file for a summary.
4. Load `result_path` with `load_cam_result(...)`. It returns the solved mechanism and motion, profiles in `cam_geometries`, and full checks in `validation.cams`.

Finalization saves a small `result.json` that links to the shared planar solve, `cam_profiles.json`, and `cam_diagnostics.json`.
The planar result holds the full motion. The other files hold one copy of each profile and its detailed checks.
The tool returns `profiles_path` and `diagnostics_path` for direct inspection. Keep the files at their recorded relative paths.
`load_cam_result` checks that the linked planar solve matches the one used for finalization. It also loads legacy inline results.

The tool registers the finalized result for compile when it can verify the original planar task. It can infer that path from a recent solve in the workspace. Pass `planar_task_path` explicitly when using another saved solve with a task digest. Finalization can also produce a profile file from solver results supplied directly.

## Construct solids in main.py

Create the rigid bodies and attach each disc with `build_cam_solid`. Use a CAM ID when the result contains multiple profiles. For a one-profile result, the ID is optional.

```python
from articraft.sdk.cam import build_cam_solid, load_cam_result
from articraft.sdk.planar import apply_planar_joints

result = load_cam_result("cam_output/<id>/result.json")
rotor = object_model.get_rigid_body("rotor")
follower = object_model.get_rigid_body("follower")
rotor.add(build_cam_solid(result, cam_id="rise"), name="cam_disc")
apply_planar_joints(object_model, result)
cam_targets = [follower.at((0, 0, 0))]
```

Declare one `BodyFrame` in `cam_targets` per planar target, in task order. Use the actual CAD features and their local yaw. In `run_tests()`, iterate `planar_motion_states(object_model, result)` and check the bodies at those poses. The default USDZ workflow verifies saved poses and exports playback.

## Verify with Chrono

Use [FCStd](51_freecad_export.md) to solve the rebuilt assembly with native mates. Compile adds the synthesized transmissions and one path mate per CAM. The path tracks the center of a circular roller along an outward offset of the disc profile. Compilation checks the resulting target poses and each roller's gap and penetration.

The native workflow supports one circular roller per CAM, including multiple CAMs and CAMs on carriers or transmission-driven shafts. It checks drive independence against the assembled joints, transmissions, and roller paths. With mixed CAM and transmission synthesis, `artifact_format="auto"` selects FCStd. The saved-pose workflow supports other footprint types or multiple followers on one CAM.

## Legacy standalone workflow

The existing `{"task_path":"cam_task.json"}` call accepts the full planar task with a single `cam` object. The units default to millimetres. It still performs one planar solve followed by profile construction. Existing `cam_geometry` and `validation.cam` fields remain available for single-CAM results.
