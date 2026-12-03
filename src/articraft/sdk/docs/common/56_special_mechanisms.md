# Special Mechanisms Construction and Constraints

Use the three independent tools when a planar mechanism needs numerical synthesis or a CAM profile generated from follower motion.

| Tool | Specialized task | Finalized construction data |
| --- | --- | --- |
| `synthesize_cam_mechanism` | [CAM bodies, follower footprints, and profile requirements](44_cam_synthesis.md) | Disc profiles and contact diagnostics |
| `synthesize_gear_pairs` | [External spur pairs, shafts, and tooth geometry requirements](54_gear_pair_synthesis.md) | Module, tooth counts, and local gear placements |
| `synthesize_rack_and_pinion` | [Pinions, guides, and rack travel requirements](55_rack_and_pinion_synthesis.md) | Tooth geometry, rack length, and mounting placements |

For an analytically sized transmission or prescribed CAM shape, build the mechanism directly with SDK solids, joints, mates, and drives. The [analytic gear and rack examples](53_gear_geometry.md) use no synthesis tools.

## One shared solve

1. Write `topology.json` with every physical body and joint, including loop closures, plus the functional targets, limits, adjustable frames, and independent inputs. Use metres and radians in mixed tasks. Generate large target and driver arrays with Python in the workspace.
2. Write a specialized task JSON per relevant tool and call `prepare` with its `task_path`. Put multiple instances in each file. Give unrelated instances distinct IDs. If a gear also meshes with a rack, reuse its ID and revolute joint as the rack's pinion and declare the pitch radius once.
3. Combine the `fragment_path` files into the topology. Merge `pitch_radii` by key and `transmissions` and `cams` by ID, append `geometry_constraints`, and keep the maximum requested `options.verify_substeps`. Check conflicting definitions before solving.
4. Call [`synthesize_planar_mechanism`](43_planar_synthesis.md) with the merged task. It optimizes the entire graph at once. It enforces the joint, transmission, and known design geometry constraints. The CAM swept profile and its feasibility are evaluated during finalization.
5. Call each relevant `finalize` operation with the specialized `task_path` and the same successful `planar_result_path`. Finalize shared gears first and pass their returned `result_path` as `gear_result_path` to the rack finalizer. Use one CAM task with all prepared CAMs so the registered result has every roller path.
6. Check each status. `ready` provides construction data. For `repeat_planar_synthesis`, read the deviations and `realizable_planar_fragment` in the result file. If the candidate meets the requirements, replace the corresponding radii and transmission IDs in the shared task. Preserve the other constraints, run planar synthesis again, and refinalize against its new result. `incompatible` or a CAM `needs_revision` calls for a design or requirement revision. A profile-only correction can reuse the planar result when its geometric constraints and sampling still apply.
7. Build the solids in `main.py` with `build_cam_solid`, `build_spur_gear`, and `build_gear_rack` as applicable. Use the saved construction placements and apply the solved joints with `apply_planar_joints`. Build a shared pinion once. Define the required target `BodyFrame`s in task order as `cam_targets` for a registered CAM result or `planar_targets` for a planar result.
8. Compile with [FCStd](51_freecad_export.md) for independent verification. For a registered synthesis result, the compiler installs its transmission mates, circular roller paths, and independent drives. Author any other physical constraints in `main.py`. For manually constructed assemblies, use the [mate and drive SDK](35_joints.md). Use `planar_motion_states` in authored checks for target clearance, roller contact, and rack travel. Chrono solves the passive coordinates from the reconstructed assembly and the compiler checks the result against the task.

## File handoff example

For a pair of geared shafts with a CAM and a rack sharing one pinion, prepare `cams.json`, `gears.json`, and `racks.json` separately. Assign the three `fragment_path` values to shell variables and pass them to the [merge example](../examples/compose_planar_fragments.py) from the workspace.

```sh
"$ARTICRAFT_PYTHON" docs/sdk/examples/compose_planar_fragments.py \
  topology.json planar.json "$cam_fragment" "$gear_fragment" "$rack_fragment"
```

Pass `planar.json` to the planar tool. Pass its `result_path` as `planar_result_path` in all three finalizations. Pass the gear finalizer's `result_path` directly to the rack finalizer. When the CAM tool finds the matching planar task, it returns `registered_for_compile: true`. Use `load_cam_result` in `main.py` to load the linked mechanism, motion, and profiles. Keep the full numerical data in workspace JSON files. Inspect selected fields in Python and pass paths between tools.

Select FCStd when starting a synthesized CAM or transmission run that needs independent verification. Mixed CAM and transmission results select FCStd automatically. For a transmission-only run in `auto` mode, `apply_planar_drives(object_model, result)` in `main.py` installs the solved mates and independent drives, which also selects FCStd.
