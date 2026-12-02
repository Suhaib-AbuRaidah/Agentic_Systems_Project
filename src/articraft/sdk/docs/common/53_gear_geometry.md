# Spur gears and racks

Use `build_spur_gear` and `build_gear_rack` for build123d solids made from standard
external spur and straight rack profiles. Match module and pressure angle across the mesh.
Use meters for module, thickness, bore diameter, and rack base height. Use radians for
pressure angle, which defaults to 20 degrees. The spur axis is +Z, with one tooth centered
along +X. The rack teeth face +Y, its pitch line is Y=0, and its length is
`tooth_count * pi * module` along X. Both solids are centered through the thickness at Z=0.
[bd_warehouse gear reference](https://bd-warehouse.readthedocs.io/en/latest/gear.html)

`pitch_diameter` returns the spur pitch diameter in meters. The `spur_center_distance`
and `rack_pitch_offset` helpers accept extra radial `clearance` in meters.
`bd_warehouse` 0.4 has no tooth-thickness or backlash parameter for these profiles.
The existing mates enforce ideal transmission ratios. Check interference and clearance
in the solved assembly, especially with low tooth counts or tight spacing.
[bd_warehouse 0.4 gear source](https://github.com/gumyr/bd_warehouse/blob/v0.4.0/src/bd_warehouse/gear.py)

## External spur pair

Use [gear-pair synthesis](54_gear_pair_synthesis.md) when the gear dimensions must fit a solved planar mechanism.

Use `spur_tooth_alignment` to rotate the local geometry and place a tooth in the mating gap
at zero joint positions. Place both revolute axes parallel to +Z, use `spur_ratio`, and drive
only the input.

```python
from math import degrees, tau

from build123d import Rot
from articraft.sdk import (
    WORLD, JointDOF, RigidBodyAssembly, build_spur_gear,
    spur_center_distance, spur_ratio, spur_tooth_alignment,
)

module, n0, n1 = 0.002, 18, 28
angle0, angle1 = spur_tooth_alignment(n1)
separation = spur_center_distance(module, n0, n1, clearance=0.0002)
model = RigidBodyAssembly("spur_pair")
driver = model.rigid_body("driver")
driven = model.rigid_body("driven")
for body, teeth, angle in ((driver, n0, angle0), (driven, n1, angle1)):
    body.add(Rot(Z=degrees(angle)) * build_spur_gear(
        module=module, tooth_count=teeth, thickness=0.006, bore_diameter=0.006,
    ), name="gear")
model.joint("input", WORLD.at(), driver.at(), dofs=(JointDOF("rotZ"),))
model.joint("output", WORLD.at((separation, 0, 0)), driven.at(), dofs=(JointDOF("rotZ"),))
model.mate("mesh", "gear", "input", "output", ratio=spur_ratio(n0, n1))
model.drive("motor", "input", "rotZ", initial_position=0, final_position=tau, duration=1)
```

For a different centerline direction, pass its angle from +X to `spur_tooth_alignment()`
and place the second joint along the same direction.

## Rack and pinion

Use [rack-and-pinion synthesis](55_rack_and_pinion_synthesis.md) to size a rack from a planar or CAM solve.

Use `rack_tooth_alignment` to align the geometry and `rack_ratio` for the transmission.
Place the pinion above the rack at +Y and guide the rack along +X. Positive +Z pinion
rotation drives the rack toward +X in this layout. Change the ratio sign if you reverse
one joint axis. Size the rack for the whole travel, with teeth beyond the contact region
at both ends.

```python
from math import degrees, tau

from build123d import Pos, Rot
from articraft.sdk import (
    WORLD, JointDOF, RigidBodyAssembly, build_gear_rack, build_spur_gear,
    rack_pitch_offset, rack_ratio, rack_tooth_alignment,
)

module, pinion_teeth, rack_teeth = 0.002, 18, 41
pinion_angle, rack_shift = rack_tooth_alignment(module, pinion_teeth, rack_teeth)
height = rack_pitch_offset(module, pinion_teeth, clearance=0.0002)
ratio = rack_ratio(module, pinion_teeth)
model = RigidBodyAssembly("rack_and_pinion")
pinion = model.rigid_body("pinion")
rack = model.rigid_body("rack")
pinion.add(Rot(Z=degrees(pinion_angle)) * build_spur_gear(
    module=module, tooth_count=pinion_teeth, thickness=0.006, bore_diameter=0.006,
), name="gear")
rack.add(Pos(X=rack_shift) * build_gear_rack(
    module=module, tooth_count=rack_teeth, thickness=0.006,
), name="teeth")
model.joint("input", WORLD.at((0, height, 0)), pinion.at(), dofs=(JointDOF("rotZ"),))
model.joint("slide", WORLD.at(), rack.at(), dofs=(JointDOF("transX"),))
model.mate("mesh", "rack_and_pinion", "input", "slide", ratio=ratio)
model.drive("motor", "input", "rotZ", initial_position=0, final_position=tau, duration=1)
```

In `main.py`, assign `object_model = model` and use `run_tests()` to verify requirements.
Either model selects FCStd automatically during compilation. For a standalone solve, append
the following to either example.

```python
from articraft.sdk.chrono import ChronoKinematics
from articraft.sdk.freecad_export import export_freecad

samples = ChronoKinematics(export_freecad(model, "gears.FCStd")).simulate(samples=181)
assert len(samples) == 181 and all(sample.state is not None for sample in samples)
```

Check the solved poses for tooth interference. See [FreeCAD export](51_freecad_export.md)
and [Chrono kinematics](52_chrono_kinematics.md).
