from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from build123d import Box, Curve, Edge, Line, Spline, Wire

from articraft.sdk import (
    WORLD,
    Drive,
    GearMate,
    Joint,
    JointDOF,
    PathMate,
    RackAndPinionMate,
    RigidBodyAssembly,
    ValidationError,
    export_kinematic_urdf,
)
from articraft.sdk.export import export_assembly


def _mechanism() -> tuple[RigidBodyAssembly, Joint, Joint, Joint]:
    model = RigidBodyAssembly("mechanism")
    ground, cam, gear, rack = [model.rigid_body(name) for name in ("ground", "cam", "gear", "rack")]
    for body in (ground, cam, gear, rack):
        body.add(Box(0.1, 0.1, 0.1), name="solid")
    pinion = model.joint("pinion", ground.at(), cam.at(), dofs=(JointDOF("rotZ", (-1, 1)),))
    wheel = model.joint("wheel", ground.at(), gear.at(), dofs=(JointDOF("rotY"),))
    slide = model.joint("slide", ground.at(), rack.at(), dofs=(JointDOF("transX", (-0.1, 0.1)),))
    return model, pinion, wheel, slide


def test_resolve_preserves_mate_geometry_and_registered_objects() -> None:
    model, pinion, wheel, slide = _mechanism()
    cam, rack = model.get_rigid_body("cam"), model.get_rigid_body("rack")
    point = rack.at((0.02, 0.01, 0.0))
    rim = Spline((0.02, 0, 0), (0.03, 0.01, 0), (0.01, 0.02, 0))
    path = model.mate("follow", "path", point, "cam", curve=rim)
    gear = model.mate("mesh", "gear", pinion, "wheel", ratio=-2, phase=0.3)
    rack_mate = model.mate(
        "rack_mesh", "rack_and_pinion", "pinion", slide, ratio=-0.02, offset=0.01
    )
    drive = model.drive(
        "motor", pinion, "pinion.rotZ", initial_position=0.1, final_position=0.6, duration=2
    )

    assert isinstance(path, PathMate)
    assert path.point is point and path.curve is rim and path.curve_body is cam
    assert isinstance(gear, GearMate)
    assert gear.joint0 is pinion and gear.joint1 is wheel
    assert (gear.ratio, gear.phase) == (-2, 0.3)
    assert isinstance(rack_mate, RackAndPinionMate)
    assert rack_mate.pinion is pinion and rack_mate.rack is slide
    assert (rack_mate.ratio, rack_mate.offset) == (-0.02, 0.01)
    assert isinstance(drive, Drive)
    assert drive.joint is pinion and drive.dof is pinion.dofs[0]
    assert (drive.initial_position, drive.final_position, drive.duration) == (0.1, 0.6, 2.0)
    assert model.mates == [path, gear, rack_mate]
    assert model.drives == [drive]
    assert model.joints == [pinion, wheel, slide]

    resolved = model.resolve()
    assert resolved.mates == (path, gear, rack_mate)
    assert resolved.drives == (drive,)
    assert resolved.reference_state.dof_positions[drive.dof_id] == 0
    assert not resolved.has_closed_loops


def test_drive_leaves_other_joint_positions_available() -> None:
    model, pinion, _, slide = _mechanism()
    drive = model.drive(
        "motor", "pinion", pinion.dofs[0], initial_position=0.2, final_position=0.7, duration=1
    )
    model.drive(
        "rack_test", slide, "transX", initial_position=0.02, final_position=0.06, duration=2
    )

    resolved = model.resolve()
    assert resolved.forward_kinematics().dof_positions[drive.dof_id] == 0
    manual = resolved.forward_kinematics({drive.dof_id: -0.8, "slide.transX": -0.05})
    assert manual.dof_positions[drive.dof_id] == -0.8
    assert manual.dof_positions["slide.transX"] == -0.05


def test_path_validation_accepts_one_connected_curve_and_rejects_invalid_references() -> None:
    model, _, _, _ = _mechanism()
    other, _, _, _ = _mechanism()
    cam, rack = model.get_rigid_body("cam"), model.get_rigid_body("rack")
    edge = Line((0, 0), (1, 0))
    wire = Wire([edge, Line((1, 0), (1, 1))])
    curve = Curve([wire])
    mate = model.mate("path", "path", rack.at(), cam, curve=curve)
    assert isinstance(mate, PathMate) and mate.curve is curve

    with pytest.raises(ValidationError, match="duplicate mate name"):
        model.mate("path", "path", rack.at(), cam, curve=wire)
    with pytest.raises(ValidationError, match="different rigid body"):
        model.mate("self_path", "path", rack.at(), rack, curve=edge)
    with pytest.raises(ValidationError, match="rigid body's"):
        model.mate("world_path", "path", WORLD.at(), cam, curve=edge)
    with pytest.raises(ValidationError, match="another assembly"):
        model.mate("foreign_point", "path", other.get_rigid_body("rack").at(), cam, curve=edge)
    with pytest.raises(ValidationError, match="another assembly"):
        model.mate("foreign_curve", "path", rack.at(), other.get_rigid_body("cam"), curve=edge)
    with pytest.raises(ValidationError, match="must be non-empty"):
        model.mate("empty", "path", rack.at(), cam, curve=Edge())
    disconnected = Curve([edge, Line((2, 0), (3, 0))])
    with pytest.raises(ValidationError, match="connected wire"):
        model.mate("disconnected", "path", rack.at(), cam, curve=disconnected)
    assert model.mates == [mate]


def test_joint_mates_validate_axes_units_and_joint_ownership() -> None:
    model, pinion, wheel, slide = _mechanism()
    _, foreign_pinion, _, _ = _mechanism()
    with pytest.raises(ValidationError, match="distinct revolute"):
        model.mate("same", "gear", pinion, pinion, ratio=1)
    with pytest.raises(ValidationError, match="distinct revolute"):
        model.mate("slide", "gear", pinion, slide, ratio=1)
    with pytest.raises(ValidationError, match="prismatic"):
        model.mate("rack", "rack_and_pinion", pinion, wheel, ratio=1)
    with pytest.raises(ValidationError, match="revolute"):
        model.mate("pinion", "rack_and_pinion", slide, wheel, ratio=1)
    with pytest.raises(ValidationError, match="another assembly"):
        model.mate("foreign", "gear", foreign_pinion, wheel, ratio=1)
    with pytest.raises(ValidationError, match="ratio must be nonzero"):
        model.mate("zero", "rack_and_pinion", pinion, slide, ratio=0)
    with pytest.raises(ValidationError, match="ratio must be finite"):
        model.mate("infinite", "gear", pinion, wheel, ratio=float("inf"))
    with pytest.raises(ValidationError, match="phase must be finite"):
        model.mate("phase", "gear", pinion, wheel, ratio=1, phase=float("nan"))
    with pytest.raises(ValidationError, match="offset must be finite"):
        model.mate("offset", "rack_and_pinion", pinion, slide, ratio=1, offset=float("nan"))
    assert not model.mates


def test_drive_rejects_invalid_targets_values_and_duplicates() -> None:
    model, pinion, _, slide = _mechanism()
    _, foreign_pinion, _, _ = _mechanism()
    motion: dict[str, Any] = {"initial_position": 0.0, "final_position": 0.05, "duration": 1.0}

    def merged(**changes: Any) -> dict[str, Any]:
        return {**motion, **changes}

    with pytest.raises(ValidationError, match="another assembly"):
        model.drive("foreign", foreign_pinion, "rotZ", **motion)
    with pytest.raises(ValidationError, match="has no 'rotX' DOF"):
        model.drive("locked", pinion, "rotX", **motion)
    with pytest.raises(ValidationError, match="outside limits"):
        model.drive("limits", slide, "transX", **merged(final_position=0.2))
    with pytest.raises(ValidationError, match="must be finite"):
        model.drive("nan_start", slide, "transX", **merged(initial_position=float("nan")))
    with pytest.raises(ValidationError, match="duration must be positive"):
        model.drive("duration", pinion, "rotZ", **merged(duration=0))
    drive = model.drive("motor", pinion, "rotZ", **motion)
    with pytest.raises(ValidationError, match="duplicate drive name"):
        model.drive("motor", slide, "transX", **motion)
    with pytest.raises(ValidationError, match="already has a drive"):
        model.drive("duplicate", pinion, "pinion.rotZ", **motion)
    assert model.drives == [drive]


def test_resolve_rejects_removed_joint_references() -> None:
    model, pinion, wheel, _ = _mechanism()
    model.mate("mesh", "gear", pinion, wheel, ratio=-1)
    model.drive("motor", pinion, "rotZ", initial_position=0, final_position=1, duration=1)
    model.joints.remove(pinion)
    with pytest.raises(ValidationError, match="mate 'mesh' references a joint outside"):
        model.resolve()
    model.mates.clear()
    with pytest.raises(ValidationError, match="drive 'motor' references a joint outside"):
        model.resolve()


def test_existing_motion_and_exports_reject_mates_before_writing(tmp_path: Path) -> None:
    model, pinion, wheel, _ = _mechanism()
    model.mate("mesh", "gear", pinion, wheel, ratio=-1)
    resolved = model.resolve()
    with pytest.raises(ValidationError, match=r"Forward kinematics.*'mesh' \(gear\)"):
        resolved.forward_kinematics()
    with pytest.raises(ValidationError, match=r"Physics state validation.*'mesh'"):
        resolved.validate_state(resolved.reference_state)
    with pytest.raises(ValidationError, match=r"USDZ export.*'mesh'"):
        export_assembly(model, tmp_path / "usd")
    with pytest.raises(ValidationError, match=r"URDF export.*'mesh'"):
        export_kinematic_urdf(
            model, tmp_path / "chain.urdf", base="ground", tip=model.get_rigid_body("cam").at()
        )
    assert not list(tmp_path.iterdir())
