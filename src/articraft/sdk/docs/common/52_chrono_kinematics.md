# Chrono kinematics from FCStd

Load the mechanical definition saved by `export_freecad`.

```python
from articraft.sdk.chrono import ChronoKinematics

mechanism = ChronoKinematics("output/machine.FCStd")
pose = mechanism.set_joint_position("input", 0.35)
if pose.state is None:
    raise RuntimeError(pose.diagnostic)
trajectory = mechanism.simulate(samples=361)
```

Install the native prefixes from the [FreeCAD export guide](51_freecad_export.md).
Pass `freecad_python` and `chrono_python` for other compatible interpreters.
The adapter uses separate subprocesses for the two native libraries.

Manual positioning uses the last successful manual pose as a starting point.
Pass `dof="rotZ"` or another free axis when the joint has several free axes.
Positions use radians or meters. Each manual call applies a temporary command.
`solve_positions({"input.rotZ": 0.35})` solves a command map from the exported reference pose.

Simulation starts from the exported reference pose and uses the stored drives.
Supply `samples` for evenly spaced output or `times` for explicit, increasing seconds from zero.
The default duration is the longest drive. An undriven run with no duration returns one assembled pose.

A successful sample has a `PhysicsState` in `state`. Access body transforms with `state.matrix(name)`.
Residuals use meters or radians according to the constraint. A failed sample carries a `diagnostic`.
The trajectory stops at the first failed pose. Joint limits are checked as feasibility bounds.

## Compiler verification

FCStd compilation uses stored drives, including drives prepared from planar or CAM synthesis.
For a synthesized mechanism, compilation solves the reconstructed assembly at the synthesis stations and compares the resulting CAD features with the original targets.
The constraint Jacobian checks that stored drives span the assembly's passive mobility. Unsupported, dependent, missing, or singular drives produce a diagnostic.
For an undriven assembly, the compiler tries feasible independent commands near the reference pose.
To name specific checks for an undriven assembly, put `motion_positions` in `main.py`.

```python
motion_positions = [{"input.rotZ": 0.2}, {"input.rotZ": 0.4}]
```

Use the failed time or command and its named residuals to diagnose the mechanism.
Check joint frames, limits, mate geometry, or the input range before recompiling.
For example, a transmission residual can indicate conflicting commands on coupled joints.
Keep the transmission and drive its independent input.

## Supported constraints

Chrono solves positions with fixed, revolute, and prismatic joints, including closing joints.
It performs kinematic solving without gravity, friction, contact forces, or dynamics.
The compiler separately checks mesh overlaps in the solved configurations.
Generic joints support translation axes with zero or one free rotation.
Three freely rotating axes are supported without angular limits or angular commands.
Two-axis Euler rotation constraints are rejected explicitly.

Path mates use Chrono's point-on-spline link with the exact CAD edge.
Supported profiles are single lines, circles, ellipses, and polynomial or rational splines.
Multi-edge paths and unsupported curve types are rejected by mate name.
[Chrono point-on-spline API](https://api.projectchrono.org/10.0.0/classchrono_1_1_ch_link_lock_point_spline.html)

Gear and rack-and-pinion constraints use the signed transmission equation and stored phase or offset.
For coupled mechanisms, the adapter solves those equations together with the joint and point-on-spline constraints on the reconstructed Chrono bodies.
Dependent coordinates follow from those constraints. Both position assembly and motion preview use the reconstructed mechanism.
When a mate specifies `pitch_distance`, the solve also checks gear center distance or the signed pinion-to-guide distance in the mechanism's XY plane.

The world endpoint and bodies marked fixed remain at their saved poses.
A floating assembly uses its reference root as the coordinate anchor.
[Chrono position assembly API](https://api.projectchrono.org/10.0.0/classchrono_1_1_ch_system.html)

[Planar](43_planar_synthesis.md) and [CAM](44_cam_synthesis.md) synthesis support this backend.
Open-chain trajectory synthesis cannot verify assemblies with advanced mates.
