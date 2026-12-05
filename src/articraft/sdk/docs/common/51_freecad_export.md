# FreeCAD export

## Select the output format

The default `auto` mode exports conventional assemblies to USDZ, even with drives.
It selects FCStd when an assembly registers an advanced mate.
Explicit `usdz` rejects advanced mates. Explicit `fcstd` also works for conventional assemblies.

```sh
uv run mechforge generate --artifact-format fcstd "a four-bar linkage"
```

```python
from articraft import generate

result = generate("a four-bar linkage", artifact_format="fcstd")
print(result.artifact)
```

You can also set `ARTICRAFT_ARTIFACT_FORMAT=fcstd` before starting the run.
The `compile` tool takes no arguments and uses the run's format setting.
FCStd artifacts appear under `result/fcstd/`.

Install the native runtimes with conda and a CPython 3.12 uv environment.

```sh
bash Project_extra_tools/freecad_chrono/install_native.sh
```

## Export from Python

Use this SDK helper to export an assembly directly.

```python
from articraft.sdk.freecad_export import export_freecad

path = export_freecad(object_model, "output/machine.FCStd")
```

The exporter runs FreeCAD's Python in a subprocess. The default prefix is
`.venv/opt/articraft-freecad`. Pass `freecad_python` for another interpreter with
`FreeCAD`, `Part`, and `Mesh` available.

The exporter writes one self-contained FCStd file. It reads the joint reference placements
directly from the resolved assembly. Advanced mates and drives are stored as custom properties
for a consumer to interpret. [FreeCAD Part scripting](https://wiki.freecad.org/Part_scripting) · [FreeCAD custom properties](https://wiki.freecad.org/Scripted_objects)

FCStd compilation reopens the file, solves motion with Chrono, and checks the solved poses.
The direct export helper writes the document. Use [ChronoKinematics](52_chrono_kinematics.md)
for a separate solve.

## Document layout

The `Articraft` group stores the assembly name, schema version, and units.
Read `ArticraftName` for authored names. `World` is a fixed identity endpoint.

- `Bodies` contains native `App::Part` objects with reference placements. Each child shape uses body-local coordinates.
- `Joints` contains every physical joint. `ParentBody` and `ChildBody` follow the SDK endpoint order.
- `Mates` contains point-on-curve, gear, and rack-and-pinion definitions.
- `Articulations` stores each `Root` and its `TreeJoints`. Joints outside a selected tree carry `ExcludeFromArticulation`.
- `Drives` stores the joint, DOF, endpoint positions, units, duration, and optional `Waypoints`.

`FixedBody` marks a body disabled in the SDK or directly attached to `WORLD` by a fixed joint.
The original grounding joint is also stored. A floating articulation root is a reference frame.

## Geometry and units

Exact shapes use native `Part::Feature` objects with `GeometryKind` set to `BREP`.
Authored triangle meshes use `Mesh::Feature` objects with `GeometryKind` set to `Mesh`.
Reference features are tagged `ReferenceCurve` or `ReferencePoint`.

Point-on-curve mates link to the exact curve via `CamRim` and to the point via `KnifeTip`.
A single edge links to `Edge1`. A wire or compound links to the whole curve feature.
The curve lives under its owning body. `ChildFrame` stores the body-local point frame.

Placements and linear values use millimeters. Angular values use degrees, and duration uses seconds.
`LimitedAxes`, `LowerLimits`, and `UpperLimits` have matching indices. Other `FreeAxes` are unbounded.
Gear phase uses degrees. Rack ratio uses millimeters per degree and its offset uses millimeters.
An optional `PitchDistance` stores gear center spacing or signed pinion-to-guide separation in millimeters. The rack guide's positive local Y axis sets the sign.
Angular limits and drive positions retain values beyond one revolution.
