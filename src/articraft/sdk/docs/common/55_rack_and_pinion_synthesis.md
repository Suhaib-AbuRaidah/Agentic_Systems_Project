# Rack-and-pinion synthesis

Use `synthesize_rack_and_pinion` to prepare planar constraints and size a straight rack for the solved motion. Build the solids in `main.py` with the returned SDK parameters.

## Rack task

Write a rack-specific JSON file in the workspace. Use metres and radians.

```json
{
  "pinions": [
    {"id":"pinion","joint":"input","pitch_radius":0.018,"thickness":0.006}
  ],
  "pairs": [
    {"id":"mesh","pinion":"pinion","rack_joint":"slide","side":1,
     "pitch_line_offset":0.004,"offset":0.002,"rack_thickness":0.006}
  ],
  "modules":[0.002]
}
```

| Field | Meaning |
| --- | --- |
| `pinions[]` | Give each pinion a unique `id` and an existing revolute `joint`. The solid mounts on that joint's B body. |
| `pinions[].pitch_radius` | Positive radius, fixed or adjustable. Omit it for a named shared radius or a fixed tooth count with one module. |
| `pinions[].tooth_count` | Optional fixed integer of at least 3. Overrides the search range for that pinion. |
| `pinions[].thickness`, `bore_diameter` | Optional SDK solid dimensions. The bore defaults to zero. |
| `pairs[]` | Give each mesh a unique `id`, a declared `pinion` ID, and a prismatic `rack_joint` ID. The rack mounts on the prismatic joint's B body. |
| `pairs[].side` | `1` when the pinion lies on the guide's positive Y side of the pitch line. Use `-1` on the other side. Defaults to `1`. |
| `pairs[].pitch_line_offset` | Signed distance along guide A's +Y from the guide origin to the rack pitch line. Defaults to zero. |
| `pairs[].offset` | Rack joint coordinate at zero pinion angle. Defaults to zero. |
| `pairs[].travel` | Optional absolute prismatic coordinate range `[min,max]` to cover in addition to solved travel. Also set physical limits in the planar task when needed. |
| `pairs[].end_margin`, `rack_tooth_count` | End margin beyond each extreme contact point defaults to one tooth pitch. A fixed rack count is optional. |
| `pairs[].rack_thickness`, `base_height` | Optional SDK dimensions. Base height is measured below the tooth roots. |
| `modules`, `tooth_count_range` | Optional stock modules and inclusive pinion count range. The default search uses counts 17 through 80. Omit modules to derive one from the solved radius. |
| `pressure_angle`, `length_tolerance` | Common pressure angle defaults to 20 degrees. Length tolerance defaults to 0.000001 m and respects a tighter planar closure tolerance. |

Pitch radius, pitch-line offset, and coordinate offset can each be numbers or `{"value": initial, "bounds": [lower, upper]}`.
The signed ratio is `side * pitch_radius` in metres per radian. The rack coordinate equals ratio times pinion angle plus `offset`.
Both coordinates follow the joint frame conventions in the [planar guide](43_planar_synthesis.md).
The pinion axis lies at `pitch_line_offset + side * pitch_radius` along guide A's +Y.
Mark the relevant attachment frames adjustable in the planar task if their placement can change.

## Prepare, solve, and finalize

1. Call `synthesize_rack_and_pinion` with `{"operation":"prepare","task_path":"rack.json"}`. Load the JSON at `fragment_path` and merge it into the [shared planar task](56_special_mechanisms.md) by radius key and transmission ID.
2. Add any prepared CAM and gear-pair fragments to the same task in metres, then solve the complete joint graph with `synthesize_planar_mechanism`.
3. Call `synthesize_rack_and_pinion` with `{"operation":"finalize","task_path":"rack.json","planar_result_path":"planar_output/<id>/result.json"}`. The same argument accepts a successful CAM result.
4. Load the construction report from `result_path`. Use it when the status is `ready`. For `repeat_planar_synthesis`, review the discrepancies and merge acceptable `realizable_planar_fragment` values into the task. Rerun the same solver and finalize again.

For a pinion shared with a spur pair, use the same radius ID and revolute joint in both tasks. Declare the pitch radius once. Finalize the gear pairs against the same solve. Pass the gear finalizer's `result_path` directly as `gear_result_path` to the rack finalizer. The rack reuses the pinion's module, tooth count, pressure angle, and initial tooth rotation.

Apply both realizable fragments if a shared gear requires another solve. Finalize the gear pairs again before finalizing the rack.

The finalizer sizes each rack from the pinion contact span at waypoints and intermediate poses. It reports coordinate, pitch-line, and rolling errors if discrete geometry changes the solved relationships. If rolling error persists, check the relative motion of the guide and pinion supports. A prescribed rack count that cannot cover the required span returns `incompatible`.

## Construct in main.py

Pass each `pinions` entry's `build_spur_gear` arguments to the SDK builder. Pass each `racks` entry's `build_gear_rack` arguments to its builder. Supply the physical thickness in `main.py` if omitted.

Rotate each solid about its origin by the returned `rotation_rad`, then translate to `center_xy_m` in the named body's local frame. Convert the rotation to degrees for build123d. Build a shared pinion once.

Use `apply_planar_joints` with the verified result. FCStd compilation registers the solved transmission mate. For a manually authored mate, use `ratio_m_per_rad` and `rebased_offset_m` with joint coordinates zeroed at the first solved pose.

Check tooth clearance throughout the solved motion. See [Spur gears and racks](53_gear_geometry.md) for the geometry conventions.
