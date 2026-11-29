from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import trimesh
from build123d import Pos, Rot
from scipy.spatial.transform import Rotation

from articraft.sdk import (
    WORLD,
    JointDOF,
    RigidBodyAssembly,
    ValidationError,
    build_gear_rack,
    build_spur_gear,
    pitch_diameter,
    rack_pitch_offset,
    rack_ratio,
    rack_tooth_alignment,
    spur_center_distance,
    spur_ratio,
    spur_tooth_alignment,
)
from articraft.sdk._mesh.core import geometry_to_trimesh
from articraft.sdk.assembly import MateKind
from articraft.sdk.chrono import ChronoKinematics
from articraft.sdk.freecad_export import export_freecad


def test_nominal_profiles_and_alignment_in_sdk_units() -> None:
    module = 0.002
    thickness = 0.006
    gear = build_spur_gear(module=module, tooth_count=27, thickness=thickness, bore_diameter=0.006)
    bounds = gear.bounding_box()
    assert gear.is_valid and len(gear.solids()) == 1
    assert pytest.approx(0.029, abs=2e-7) == bounds.max.X
    assert pytest.approx((-0.003, 0.003), abs=2e-7) == (bounds.min.Z, bounds.max.Z)
    assert gear.is_inside((0.028, 0, 0))
    assert not gear.is_inside((-0.028, 0, 0))
    assert not gear.is_inside((0.001, 0, 0))
    assert gear.is_inside((0.004, 0, 0))
    assert pitch_diameter(module, 27) == pytest.approx(0.054)
    assert spur_center_distance(module, 18, 27) == pytest.approx(0.045)
    assert spur_ratio(18, 27) == pytest.approx(-2 / 3)
    angle0, angle1 = spur_tooth_alignment(28, centerline_angle=0.3)
    assert angle0 == pytest.approx(0.3)
    assert abs(math.remainder(angle0 + math.pi - angle1, math.tau / 28)) == pytest.approx(
        math.pi / 28
    )

    rack = build_gear_rack(
        module=module,
        tooth_count=5,
        thickness=thickness,
        pressure_angle=math.radians(25),
        base_height=0.008,
    )
    bounds = rack.bounding_box()
    assert rack.is_valid and len(rack.solids()) == 1
    assert pytest.approx(5 * math.pi * module) == bounds.size.X
    assert pytest.approx((-0.0105, module), abs=2e-7) == (bounds.min.Y, bounds.max.Y)
    assert pytest.approx((-0.003, 0.003), abs=2e-7) == (bounds.min.Z, bounds.max.Z)
    angle, shift = rack_tooth_alignment(module, 18, 5)
    assert rack.is_inside((0, 0.0017, 0))
    assert not (Pos(X=shift) * rack).is_inside((0, 0.0017, 0))
    assert math.remainder(angle + math.pi / 2, math.tau / 18) == pytest.approx(0, abs=1e-12)
    assert rack_pitch_offset(module, 18) == rack_ratio(module, 18) == pytest.approx(0.018)


@pytest.mark.parametrize(
    ("values", "field"),
    [
        ({"module": 0}, "module"),
        ({"tooth_count": True}, "tooth_count"),
        ({"tooth_count": 2}, "tooth_count"),
        ({"thickness": -1}, "thickness"),
        ({"pressure_angle": math.pi / 2}, "pressure_angle"),
        ({"bore_diameter": 0.04}, "bore_diameter"),
    ],
)
def test_invalid_spur_dimensions(values: dict[str, float], field: str) -> None:
    options = {"module": 0.002, "tooth_count": 18, "thickness": 0.006}
    with pytest.raises(ValidationError, match=field):
        build_spur_gear(**(options | values))  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("kind", ["gear", "rack_and_pinion"])
def test_native_gear_mesh_stays_clear_through_full_input_turn(
    tmp_path: Path, kind: MateKind
) -> None:
    opt = Path(sys.prefix) / "opt"
    freecad = opt / "articraft-freecad"
    python = freecad / "bin" / "python"
    if not python.is_file() or not (opt / "articraft-chrono" / "bin" / "python").is_file():
        pytest.skip("Install FreeCAD and PyChrono runtimes for native gear verification")

    module, clearance, n0 = 0.002, 0.0002, 18
    model = RigidBodyAssembly("gear_mesh")
    pinion, mate = (model.rigid_body(name) for name in ("pinion", "mate"))
    thickness = 0.006
    if kind == "gear":
        n1 = 28
        angle0, angle1 = spur_tooth_alignment(n1)
        radius = spur_center_distance(module, n0, n1, clearance=clearance)
        centre0, centre1, axis = (0, 0, 0), (radius, 0, 0), "rotZ"
        ratio = spur_ratio(n0, n1)
        other = Rot(Z=math.degrees(angle1)) * build_spur_gear(
            module=module, tooth_count=n1, thickness=thickness
        )
    else:
        n1 = 41
        angle0, shift = rack_tooth_alignment(module, n0, n1)
        radius = rack_pitch_offset(module, n0, clearance=clearance)
        centre0, centre1, axis = (0, radius, 0), (0, 0, 0), "transX"
        ratio = rack_ratio(module, n0)
        other = Pos(X=shift) * build_gear_rack(module=module, tooth_count=n1, thickness=thickness)
    gear = Rot(Z=math.degrees(angle0)) * build_spur_gear(
        module=module, tooth_count=n0, thickness=thickness, bore_diameter=0.006
    )
    pinion.add(gear, name="teeth")
    mate.add(other, name="teeth")
    model.joint("input", WORLD.at(centre0), pinion.at(), dofs=(JointDOF("rotZ"),))
    model.joint("output", WORLD.at(centre1), mate.at(), dofs=(JointDOF(axis),))
    model.mate("mesh", kind, "input", "output", ratio=ratio)
    model.drive("motor", "input", "rotZ", initial_position=0, final_position=math.tau, duration=1)

    file = export_freecad(model, tmp_path / "gears.FCStd")
    volumes = _reopen_volumes(python, file)
    assert volumes == pytest.approx({"pinion": gear.volume, "mate": other.volume}, rel=1e-6)
    samples = ChronoKinematics(file).simulate(samples=181)
    assert len(samples) == 181, samples[-1].diagnostic
    check = trimesh.collision.CollisionManager()
    check.add_object("pinion", geometry_to_trimesh(gear, 1e-5))
    follower = trimesh.collision.CollisionManager()
    follower.add_object("mate", geometry_to_trimesh(other, 1e-5))
    for sample in samples:
        state = sample.state
        assert state is not None, (sample.diagnostic, sample.residuals)
        assert max(sample.residuals.values()) < 1e-7
        expected_angle = math.tau * sample.time
        assert state.dof_positions["input.rotZ"] == pytest.approx(expected_angle)
        assert state.dof_positions[f"output.{axis}"] == pytest.approx(ratio * expected_angle)
        check.set_transform("pinion", state.matrix("pinion"))
        follower.set_transform("mate", state.matrix("mate"))
        assert not check.in_collision_other(follower), sample.time

    # At the same centre spacing, a half-pitch error causes real tooth interference.
    assert samples[0].state is not None
    state = samples[0].state
    check.set_transform("pinion", state.matrix("pinion"))
    misaligned = state.matrix("mate").copy()
    if kind == "gear":
        misaligned[:3, :3] @= Rotation.from_rotvec([0, 0, math.pi / n1]).as_matrix()
    else:
        misaligned[0, 3] += math.pi * module / 2
    follower.set_transform("mate", misaligned)
    assert check.in_collision_other(follower)


def _reopen_volumes(python: Path, file: Path) -> dict[str, float]:
    lib = str(python.parent.parent / "lib")
    code = """
import json
import sys
import FreeCAD as app
import Part

doc = app.openDocument(sys.argv[1])
volumes = {}
for body in doc.Bodies.Group:
    (feature,) = body.Group
    assert feature.GeometryKind == "BREP"
    assert feature.Shape.isValid() and len(feature.Shape.Solids) == 1
    volumes[body.ArticraftName] = feature.Shape.Volume / 1e9
app.closeDocument(doc.Name)
print(json.dumps(volumes))
"""
    result = subprocess.run(
        [str(python), "-c", code, str(file)],
        env={**os.environ, "PYTHONPATH": lib, "LD_LIBRARY_PATH": lib},
        check=False,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)
