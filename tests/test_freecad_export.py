from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
from build123d import Box, Cylinder, Line, Pos, Spline, Wire

from articraft.sdk import WORLD, JointDOF, JointFrame, RigidBodyAssembly
from articraft.sdk._mesh.core import MeshGeometry
from articraft.sdk.assembly import ResolvedRigidBodyAssembly
from articraft.sdk.freecad_export import export_freecad


def _assembly() -> RigidBodyAssembly:
    model = RigidBodyAssembly("cam_machine")
    ground, cam, rack, wheel = [
        model.rigid_body(name) for name in ("ground", "cam", "rack", "wheel")
    ]
    ground.add(Box(0.05, 0.06, 0.006), name="plate")
    cam.add(Pos(0.04, 0.005, 0) * Cylinder(0.015, 0.006), name="cam solid")
    rack.add(
        MeshGeometry([(0.002, 0.003, 0), (0.012, 0.003, 0), (0.002, 0.013, 0)], [(0, 1, 2)]),
        name="authored mesh",
    )
    wheel.add(Cylinder(0.01, 0.005), name="wheel")
    # FreeCAD's text BREP save loses this valid Boolean solid on reopen.
    link = Box(0.27, 0.018, 0.01)
    for x in (-0.135, 0.135):
        link += Pos(x, 0, 0) * Cylinder(0.016, 0.01)
    for x in (-0.135, 0.135):
        link -= Pos(x, 0, 0) * Cylinder(0.0068, 0.024)
    wheel.add(link, name="bored link")
    mount = model.joint(
        "mount", WORLD.at(JointFrame((0.1, 0.2, 0.3), (0, 0, math.pi / 2))), ground.at()
    )
    shaft = model.joint(
        "shaft",
        ground.at((0.02, 0, 0)),
        cam.at((0.01, 0, 0)),
        dofs=(JointDOF("rotZ", (-3 * math.tau, 4 * math.tau)),),
    )
    guide = model.joint(
        "guide", ground.at((0.01, 0, 0)), rack.at(), dofs=(JointDOF("transX", (-0.005, 0.02)),)
    )
    spin = model.joint("spin", ground.at((0, 0.04, 0)), wheel.at(), dofs=(JointDOF("rotY"),))
    model.articulation("main", root=mount, joints=(mount, shaft, guide, spin))
    frame = cam.at(JointFrame((0, 0.01, 0), (0, 0.3, 0)))
    model.joint(
        "closing",
        frame,
        model.frame_in(frame, rack),
        dofs=(JointDOF("rotX", (-0.5, 0.75)), JointDOF("transZ")),
    )
    rim = Pos(0.01, 0.002, 0) * Spline((0, 0, 0), (0.006, 0.009, 0), (0.016, 0.015, 0))
    model.mate("contact", "path", rack.at((0.002, 0.003, 0)), cam, curve=rim)
    wire = Wire([Line((0, 0), (0, 0.01)), Line((0, 0.01), (0.01, 0.01))])
    model.mate("wire_contact", "path", rack.at(), cam, curve=wire)
    model.mate("gears", "gear", shaft, spin, ratio=-2, phase=2.5 * math.tau)
    model.mate("rack_mesh", "rack_and_pinion", shaft, guide, ratio=-0.02, offset=-0.003)
    model.drive(
        "motor", shaft, "rotZ", initial_position=-math.tau, final_position=2 * math.tau, duration=2
    )
    model.drive(
        "advance", guide, "transX", initial_position=-0.002, final_position=0.01, duration=0.5
    )
    return model


def test_native_fcstd_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prefix = Path(sys.prefix) / "opt" / "articraft-freecad"
    python = prefix / "bin" / "python"
    if not python.is_file():
        pytest.skip("Install the optional FreeCAD Python runtime for native round-trip coverage")

    def reject_solve(*args: object, **kwargs: object) -> None:
        pytest.fail("The FreeCAD exporter called the existing kinematic solver")

    monkeypatch.setattr(ResolvedRigidBodyAssembly, "forward_kinematics", reject_solve)
    model = _assembly()
    path = tmp_path / "machine.FCStd"
    assert export_freecad(model, path, freecad_python=python) == path
    assert list(tmp_path.iterdir()) == [path]
    env = {**os.environ, "PYTHONPATH": str(prefix / "lib"), "LD_LIBRARY_PATH": str(prefix / "lib")}
    reopened = subprocess.run(
        [str(python), "-c", _RECOVER, str(path)],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert reopened.returncode == 0, reopened.stdout + reopened.stderr


_RECOVER = """\
import math
import sys
import FreeCAD as app

def close(actual, expected):
    assert math.isclose(actual, expected, abs_tol=1e-8), (actual, expected)

def xyz(actual, expected):
    for value, target in zip(actual, expected, strict=True):
        close(value, target)

def by_name(group):
    return {obj.ArticraftName: obj for obj in group.Group}

doc = app.openDocument(sys.argv[1])
root = doc.Articraft
assert (root.ArticraftName, root.SchemaVersion) == ('cam_machine', 1)
assert (root.LengthUnit, root.AngleUnit, root.TimeUnit) == ('mm', 'deg', 's')
assert root.HasClosedLoops
bodies = by_name(doc.Bodies)
assert set(bodies) == {'ground', 'cam', 'rack', 'wheel'}
assert doc.World.FixedBody and bodies['ground'].FixedBody and not bodies['cam'].FixedBody
xyz(bodies['cam'].Placement.Base, (100, 210, 300))
xyz(bodies['cam'].Placement.Rotation.multVec(app.Vector(1, 0, 0)), (0, 1, 0))

cam = next(obj for obj in bodies['cam'].Group if obj.Label == 'cam solid')
assert cam.GeometryKind == 'BREP' and cam.TypeId == 'Part::Feature' and cam.Shape.isValid()
(solid,) = cam.Shape.Solids
close(solid.CenterOfMass.x, 40)
close(solid.CenterOfMass.y, 5)
close(cam.Shape.Volume, math.pi * 15**2 * 6)
assert 'Cylinder' in {type(face.Surface).__name__ for face in cam.Shape.Faces}
link = next(obj for obj in bodies['wheel'].Group if obj.Label == 'bored link').Shape
assert not link.isNull() and link.isValid()
assert len(link.Faces) == 8 and link.tessellate(0.5)[1]
mesh = next(obj for obj in bodies['rack'].Group if obj.Label == 'authored mesh')
assert mesh.TypeId == 'Mesh::Feature' and mesh.GeometryKind == 'Mesh' and mesh.Mesh.CountFacets == 1
assert {tuple(v) for v in mesh.Mesh.Topology[0]} == {(2, 3, 0), (12, 3, 0), (2, 13, 0)}

j = by_name(doc.Joints)
assert set(j) == {'mount', 'shaft', 'guide', 'spin', 'closing'}
assert j['mount'].ParentBody == doc.World and j['mount'].ChildBody == bodies['ground']
xyz(j['mount'].ParentFrame.Base, (100, 200, 300))
assert j['shaft'].MateType == 'Revolute' and j['shaft'].FreeAxes == ['rotZ']
assert j['shaft'].ChildBody == bodies['cam'] and j['shaft'].ParentBody == bodies['ground']
xyz(j['shaft'].ParentFrame.Base, (20, 0, 0))
xyz(j['shaft'].ChildFrame.Base, (10, 0, 0))
close(j['shaft'].LowerLimits[0], -1080)
close(j['shaft'].UpperLimits[0], 1440)
assert j['guide'].LimitedAxes == ['transX']
close(j['guide'].LowerLimits[0], -5)
close(j['guide'].UpperLimits[0], 20)
assert j['spin'].FreeAxes == ['rotY'] and j['spin'].LimitedAxes == []
closing = j['closing']
assert closing.ExcludeFromArticulation and closing.MateType == 'D6'
assert closing.FreeAxes == ['transZ', 'rotX'] and closing.LimitedAxes == ['rotX']
xyz(closing.ParentFrame.Rotation.multVec(app.Vector(0, 0, 1)), (math.sin(0.3), 0, math.cos(0.3)))
articulation = by_name(doc.Articulations)['main']
assert articulation.Root == j['mount']
assert set(obj.ArticraftName for obj in articulation.TreeJoints) == set(j) - {'closing'}

mates = by_name(doc.Mates)
assert set(mates) == {'contact', 'wire_contact', 'gears', 'rack_mesh'}
point = mates['contact']
assert point.MateType == 'PointOnCurve' and point.ParentBody == bodies['cam'] and point.ChildBody == bodies['rack']
curve, (rim,) = point.CamRim
assert curve in bodies['cam'].Group and curve.GeometryKind == 'ReferenceCurve'
edge = curve.Shape.getElement(rim)
assert type(edge.Curve).__name__ == 'BSplineCurve'
xyz(edge.Vertexes[0].Point, (10, 2, 0))
vertex, (tip,) = point.KnifeTip
assert vertex in bodies['rack'].Group
xyz(vertex.Shape.getElement(tip).Point, (2, 3, 0))
xyz(point.ChildFrame.Base, (2, 3, 0))
wire, names = mates['wire_contact'].CamRim
assert names == [] and wire.Shape.ShapeType == 'Wire' and len(wire.Shape.Edges) == 2
gear = mates['gears']
assert gear.Joint0 == j['shaft'] and gear.Joint1 == j['spin']
close(gear.Ratio, -2)
close(gear.Phase, 900)
rack = mates['rack_mesh']
assert rack.Joint0 == j['shaft'] and rack.Joint1 == j['guide']
close(rack.Ratio, -20 * math.pi / 180)
close(rack.Offset, -3)

drives = by_name(doc.Drives)
motor = drives['motor']
assert (motor.TargetJoint, motor.DOF, motor.PositionUnit) == (j['shaft'], 'rotZ', 'deg')
close(motor.InitialPosition, -360)
close(motor.FinalPosition, 720)
close(motor.DriveDurationSeconds, 2)
advance = drives['advance']
assert (advance.TargetJoint, advance.DOF, advance.PositionUnit) == (j['guide'], 'transX', 'mm')
close(advance.InitialPosition, -2)
close(advance.FinalPosition, 10)
close(advance.DriveDurationSeconds, 0.5)
app.closeDocument(doc.Name)
"""
