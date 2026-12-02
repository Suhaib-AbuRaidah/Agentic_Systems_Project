# Gear-pair synthesis

Use `synthesize_gear_pairs` for external spur pairs. Prepare their constraints, solve the assembled mechanism with the planar solver, then finalize tooth counts and module. Build the resulting solids in `main.py`.

## Gear task

Write a gear-specific JSON file in the run workspace. Use metres and radians.

```json
{
  "gears": [
    {"id":"pinion","joint":"input","thickness":0.006},
    {"id":"wheel","joint":"output","thickness":0.006}
  ],
  "pairs": [
    {"id":"mesh","gears":["pinion","wheel"],"ratio":-0.6666666666666666,
     "shaft_spacing":{"value":0.05,"bounds":[0.045,0.06]}}
  ],
  "modules":[0.001,0.0015,0.002],
  "tooth_count_range":[17,80]
}
```

| Field | Meaning |
| --- | --- |
| `gears[]` | Give each gear a unique `id` and an existing revolute `joint`. Its shaft center is the joint origin and its solid belongs to the joint's B body. |
| `gears[].pitch_radius` | Optional positive pitch radius, fixed or adjustable. |
| `gears[].tooth_count` | Optional fixed integer of at least 3. Overrides `tooth_count_range` for that gear. |
| `gears[].thickness`, `bore_diameter` | Optional solid dimensions. Bore defaults to zero. Supply thickness in `main.py` if omitted here. |
| `pairs[]` | Give each mesh a unique `id` and two `gears` IDs in input/output order. |
| `pairs[].ratio` | Optional signed output radians per input radian. External pairs use a negative ratio. |
| `pairs[].shaft_spacing` | Optional positive center-to-center distance. Standard mesh geometry uses the sum of pitch radii. |
| `pairs[].phase` | Optional coordinate intercept in radians. Output angle equals ratio times input angle plus phase. Defaults to zero. |
| `modules` | Optional list of allowed positive modules in metres. Omit it to derive a custom module from the solved radii and tooth counts. |
| `pressure_angle` | Common tooth pressure angle in radians. Defaults to 20 degrees. |
| `tooth_count_range` | Inclusive integer search range, default `[17,80]`. |
| `tolerances` | Maximum differences for `length` in metres, `ratio` without units, and `angle` in radians. Defaults are `0.000001`, `0.0001`, and `0.000001`. Length and angle also respect tighter planar closure tolerances. |

For radius, ratio, or shaft spacing, use a number to prescribe a value. Use `{"value": initial, "bounds": [lower, upper]}` to let the planar solver adjust it. Provide both radii, or give enough ratio, spacing, and radius data to infer them. For example, ratio and spacing determine both radii.

A fixed tooth count and single module can also supply a missing pitch radius. Mark shaft attachment frames adjustable in the planar task when you want shaft spacing to change.

Use the same gear ID in every pair that shares a physical gear. Each connected mesh group gets one module. Use separate gear IDs for distinct coaxial gears.

## Prepare, solve, and finalize

1. Call `synthesize_gear_pairs` with `{"operation":"prepare","task_path":"gears.json"}`. The tool returns `status: prepared` and a `fragment_path` pointing to the workspace JSON.
2. Merge the fragment's `pitch_radii` map and `transmissions` list into the [shared planar task](56_special_mechanisms.md). Add the bodies, joints, and motion to that task. Use distinct IDs for unrelated constraints. A cooperating transmission can use a gear ID as its pitch radius reference.
3. Run `synthesize_planar_mechanism`. Pass its successful result to `synthesize_gear_pairs` with `{"operation":"finalize","task_path":"gears.json","planar_result_path":"planar_output/<id>/result.json"}`.
4. Load the construction report from `result_path`. Use `ready` construction parameters with the verified planar result. For `repeat_planar_synthesis`, inspect the discrepancies and merge acceptable `realizable_planar_fragment` values by key and transmission ID. Then rerun planar synthesis and finalize again.

Preserve the other constraints when merging a fragment. The realizable fragment fixes the selected pitch radii, including shared references used by other transmissions. `requirement_deviations` identifies any prescribed values or bounds that conflict with the selected geometry. Review those differences before adopting the candidate. `incompatible` means the specified modules, tooth counts, and bores admit no construction.

Finalization reports radius, ratio, and spacing differences against the continuous solve. It also checks motion and spacing residuals at waypoints and intermediate stations. Shared gears receive one initial tooth rotation. Mesh cycles report any initial tooth indexing error.

## Construct in main.py

For each entry in `gears`, pass `build_spur_gear` as keyword arguments to the SDK function of the same name. Use the actual thickness if omitted. Rotate the solid about local +Z by `rotation_rad`, then place it at `center_xy_m` on the named B body.

Use `apply_planar_joints` with the verified result. FCStd compilation registers transmission mates from the result. In a manually authored assembly, use the returned signed `ratio` with the SDK gear mate. The returned `rebased_phase_rad` is for coordinates zeroed at the first solved pose.

Use mesh and clearance checks during compilation. See [Spur gears and racks](53_gear_geometry.md) for the gear solid conventions.
