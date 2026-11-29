"""Write and reopen the FreeCAD document in a headless FreeCAD process."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import FreeCAD as app
import Part

PROFILE_TOL_MM = 1e-5


def property_value(obj: Any, kind: str, name: str, value: Any, description: str = "") -> None:
    obj.addProperty(f"App::Property{kind}", name, "Kinematics", description)
    setattr(obj, name, value)


def mate(document: Any, group: Any, kind: str, parent: Any, child: Any) -> Any:
    obj = document.addObject("App::FeaturePython", kind)
    property_value(obj, "String", "MateType", kind)
    property_value(obj, "Link", "ParentBody", parent)
    property_value(obj, "Link", "ChildBody", child)
    group.addObject(obj)
    return obj


def add_joint_frames(obj: Any, parent_world: Any, child_world: Any) -> None:
    for name, body, world in (
        ("ParentFrame", obj.ParentBody, parent_world),
        ("ChildFrame", obj.ChildBody, child_world),
    ):
        local = body.Placement.inverse() * world
        property_value(obj, "Placement", name, local, "Body-local frame with +Z as joint axis")


def write_document(path: Path, steps: Path) -> None:
    document = app.newDocument("BSplineCam")
    try:
        bodies = {}
        for name, label in (
            ("Ground", "Ground"),
            ("Cam", "B-spline cam"),
            ("Follower", "Knife-edge follower"),
        ):
            body = document.addObject("Part::Feature", name)
            body.Label = label
            (solid,) = Part.read(str(steps / f"{name}.step")).Solids
            body.Shape = solid
            property_value(body, "Bool", "FixedBody", name == "Ground")
            bodies[name] = body
        ground, cam, follower = (bodies[name] for name in ("Ground", "Cam", "Follower"))
        # Select the lower profile edge and the lower vertex of the knife edge.
        (rim_index,) = [
            i
            for i, edge in enumerate(cam.Shape.Edges, 1)
            if isinstance(edge.Curve, Part.BSplineCurve) and abs(edge.BoundBox.ZMax) < 1e-9
        ]
        (tip_index,) = [
            i for i, vertex in enumerate(follower.Shape.Vertexes, 1) if vertex.Point.Length < 1e-9
        ]
        rim = cam.Shape.Edges[rim_index - 1]
        positive_guide = Part.makeLine(app.Vector(), app.Vector(100, 0, 0))
        (home,) = rim.section(positive_guide).Vertexes
        follower.Placement = app.Placement(home.Point, app.Rotation())

        group = document.addObject("App::DocumentObjectGroup", "Mates")
        property_value(group, "Integer", "SchemaVersion", 2)
        revolute = mate(document, group, "Revolute", ground, cam)
        add_joint_frames(revolute, app.Placement(), app.Placement())
        property_value(revolute, "Angle", "DriveAngle", 360.0)
        property_value(revolute, "Float", "DriveDurationSeconds", 1.0)

        guide = mate(document, group, "Prismatic", ground, follower)
        guide_rotation = app.Rotation(app.Vector(0, 1, 0), 90)
        tip_world = follower.Shape.Vertexes[tip_index - 1].Point
        add_joint_frames(
            guide,
            app.Placement(app.Vector(), guide_rotation),
            app.Placement(tip_world, guide_rotation),
        )

        contact = mate(document, group, "PointOnCurve", cam, follower)
        property_value(contact, "LinkSub", "CamRim", (cam, [f"Edge{rim_index}"]))
        property_value(contact, "LinkSub", "KnifeTip", (follower, [f"Vertex{tip_index}"]))
        property_value(contact, "String", "Branch", "positive", "Root along the guide's +Z axis")
        document.recompute()
        document.saveAs(str(path))
    finally:
        app.closeDocument(document.Name)


def coordinates(vector: Any) -> tuple[float, float, float]:
    return vector.x, vector.y, vector.z


def frame(placement: Any) -> dict[str, Any]:
    return {
        "position_mm": coordinates(placement.Base),
        "rotation_xyzw": tuple(placement.Rotation.Q),
    }


def read_document(path: Path) -> dict[str, Any]:
    document = app.openDocument(str(path))
    try:
        group = document.getObject("Mates")
        if group is None or group.SchemaVersion != 2:
            raise ValueError("Expected an FCStd with B-spline mate schema version 2")
        mates = {obj.MateType: obj for obj in group.Group}
        if len(group.Group) != 3 or set(mates) != {"Revolute", "Prismatic", "PointOnCurve"}:
            raise ValueError("Expected one revolute, one prismatic and one point-on-curve mate")
        revolute, guide, contact = (
            mates[kind] for kind in ("Revolute", "Prismatic", "PointOnCurve")
        )
        ground, cam, follower = revolute.ParentBody, revolute.ChildBody, guide.ChildBody
        if (
            len({body.Name for body in (ground, cam, follower)}) != 3
            or not ground.FixedBody
            or cam.FixedBody
            or follower.FixedBody
            or guide.ParentBody != ground
            or contact.ParentBody != cam
            or contact.ChildBody != follower
        ):
            raise ValueError("Expected a fixed ground and the saved cam/follower mate topology")

        rim_body, (rim_name,) = contact.CamRim
        tip_body, (tip_name,) = contact.KnifeTip
        if rim_body != cam or tip_body != follower:
            raise ValueError("Point-on-curve references must belong to their linked bodies")
        rim = cam.Shape.getElement(rim_name)
        tip = follower.Shape.getElement(tip_name)
        if rim.ShapeType != "Edge" or tip.ShapeType != "Vertex":
            raise ValueError("Point-on-curve must reference a cam edge and a follower vertex")
        curve = rim.Curve
        if (
            not isinstance(curve, Part.BSplineCurve)
            or not curve.isPeriodic()
            or not rim.isClosed()
            or curve.isRational()
        ):
            raise ValueError("The saved cam rim must be a closed, periodic non-rational B-spline")
        first, last = rim.FirstParameter, rim.LastParameter
        if not math.isclose(last - first, curve.LastParameter - curve.FirstParameter):
            raise ValueError("The saved cam rim must cover one full period")
        cam_inverse = cam.Placement.inverse()
        # Chrono seeds its nearest-point search from the pole count. Exact knot
        # insertion increases that search density while preserving the CAD curve.
        inserted = [
            left + (right - left) * i / 4
            for left, right in pairwise(curve.getKnots())
            for i in (1, 2, 3)
        ]
        curve.insertKnots(inserted, [1] * len(inserted))
        # Unwrap the periodic representation into poles and knots over the same domain.
        curve.setNotPeriodic()
        degree = curve.Degree
        knots = [
            knot
            for knot, count in zip(curve.getKnots(), curve.getMultiplicities(), strict=True)
            for _ in range(count)
        ]
        if not (math.isclose(knots[degree], first) and math.isclose(knots[-degree - 1], last)):
            raise ValueError("The saved edge parameter range differs from its B-spline domain")
        bodies = {}
        for body in (ground, cam, follower):
            shape = body.Shape
            if shape.ShapeType != "Solid" or not shape.isValid() or shape.Volume <= 0:
                raise ValueError(f"{body.Name} did not restore as one valid solid")
            bodies[body.Name] = {
                "pose": frame(body.Placement),
                "fixed": body.FixedBody,
                "cad_solid": {"volume_mm3": shape.Volume, "faces": len(shape.Faces)},
            }

        return {
            "document": path.name,
            "document_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "freecad_version": ".".join(app.Version()[:3]),
            "freecad_occt_version": Part.OCC_VERSION,
            "schema_version": group.SchemaVersion,
            "bodies": bodies,
            "revolute": {
                "parent": ground.Name,
                "child": cam.Name,
                "parent_frame": frame(revolute.ParentFrame),
                "child_frame": frame(revolute.ChildFrame),
                "drive_angle_rad": math.radians(revolute.DriveAngle.Value),
                "duration_s": revolute.DriveDurationSeconds,
            },
            "prismatic": {
                "parent": ground.Name,
                "child": follower.Name,
                "parent_frame": frame(guide.ParentFrame),
                "child_frame": frame(guide.ChildFrame),
            },
            "point_on_curve": {
                "cam": cam.Name,
                "follower": follower.Name,
                "rim": rim_name,
                "tip": tip_name,
                "degree": degree,
                "knots": knots,
                "poles_mm": [coordinates(cam_inverse.multVec(pole)) for pole in curve.getPoles()],
                "reference_samples_mm": [
                    coordinates(cam_inverse.multVec(rim.valueAt(first + (last - first) * i / 64)))
                    for i in range(65)
                ],
                "tip_mm": coordinates(follower.Placement.inverse().multVec(tip.Point)),
                "branch": contact.Branch,
            },
        }
    finally:
        app.closeDocument(document.Name)


def check_profile(path: Path, trajectory: Path, report_path: Path) -> None:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["input"]["document_sha256"]:
        raise ValueError("FCStd changed between Chrono assembly and CAD validation")
    document = app.openDocument(str(path))
    try:
        cam, (rim_name,) = document.PointOnCurve.CamRim
        rim = cam.Shape.getElement(rim_name)
        with trajectory.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        distances = []
        for row in rows:
            local_tip = app.Vector(*(float(row[f"tip_cam_{axis}_mm"]) for axis in "xyz"))
            world_tip = cam.Placement.multVec(local_tip)
            distance = Part.Vertex(world_tip).distToShape(rim)[0]
            distances.append(distance)
            row["cad_profile_residual_mm"] = str(distance)
        with trajectory.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        report["cad_profile"] = {
            "method": "FreeCAD Vertex.distToShape(saved rim edge)",
            "samples": len(distances),
            "max_tip_to_rim_mm": max(distances),
            "tolerance_mm": PROFILE_TOL_MM,
        }
        report["checks"]["actual_cad_profile"] = all(
            math.isfinite(value) and value <= PROFILE_TOL_MM for value in distances
        )
        report["passed"] = all(report["checks"].values())
        report_path.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        if not report["passed"]:
            raise SystemExit("Validation failed. See validation.json.")
    finally:
        app.closeDocument(document.Name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path)
    parser.add_argument("recovered", type=Path)
    parser.add_argument("--steps", type=Path)
    parser.add_argument("--trajectory", type=Path)
    args = parser.parse_args()
    if args.trajectory is not None:
        check_profile(args.document, args.trajectory, args.recovered)
        return
    if args.steps is not None:
        with TemporaryDirectory(dir=args.document.parent) as directory:
            temporary = Path(directory) / args.document.name
            write_document(temporary, args.steps)
            temporary.replace(args.document)
    args.recovered.write_text(json.dumps(read_document(args.document)), encoding="utf-8")


if __name__ == "__main__":
    main()
