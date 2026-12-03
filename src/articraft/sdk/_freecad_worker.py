"""Write native FreeCAD objects in the interpreter that owns FreeCAD's OCCT."""

from __future__ import annotations

import json
import math
import sys
from itertools import pairwise
from pathlib import Path
from typing import Any

import FreeCAD as app  # pyright: ignore[reportMissingImports]
import Mesh  # pyright: ignore[reportMissingImports]
import Part  # pyright: ignore[reportMissingImports]


def _properties(obj: Any, *values: tuple[str, str, Any]) -> None:
    for kind, name, value in values:
        obj.addProperty(f"App::Property{kind}", name, "Kinematics")
        setattr(obj, name, value)


def _placement(data: dict[str, Any]) -> Any:
    return app.Placement(app.Vector(*data["xyz"]), app.Rotation(*data["quaternion"]))


def _record(document: Any, group: Any, name: str, prefix: str) -> Any:
    obj = document.addObject("App::FeaturePython", prefix + name)
    obj.Label = name
    _properties(obj, ("String", "ArticraftName", name))
    group.addObject(obj)
    return obj


def _read_brep(path: Path) -> Any:
    shape = Part.read(str(path))
    if shape.isNull() or not shape.isValid():
        raise ValueError(f"FreeCAD could not read valid exact geometry from {path.name}")
    return shape


def _write_objects(document: Any, data: dict[str, Any], scratch: Path) -> None:
    root = document.addObject("App::DocumentObjectGroup", "Articraft")
    root.Label = data["name"]
    _properties(
        root,
        ("String", "ArticraftName", data["name"]),
        ("Integer", "SchemaVersion", 1),
        ("String", "LengthUnit", "mm"),
        ("String", "AngleUnit", "deg"),
        ("String", "TimeUnit", "s"),
        ("Bool", "HasClosedLoops", data["has_closed_loops"]),
    )
    groups = {}
    for name in ("Bodies", "Joints", "Mates", "Drives", "Articulations"):
        group = document.addObject("App::DocumentObjectGroup", name)
        root.addObject(group)
        groups[name] = group

    world = document.addObject("App::FeaturePython", "World")
    _properties(
        world,
        ("String", "ArticraftName", "WORLD"),
        ("Bool", "FixedBody", True),
        ("Placement", "Placement", app.Placement()),
    )
    root.addObject(world)
    bodies = {None: world}
    for item in data["bodies"]:
        name = item["name"]
        body = document.addObject("App::Part", f"Body_{name}")
        body.Label = name
        _properties(
            body,
            ("String", "ArticraftName", name),
            ("Bool", "FixedBody", item["fixed"]),
            ("Bool", "RigidBodyEnabled", item["enabled"]),
            ("Bool", "Kinematic", item["kinematic"]),
        )
        groups["Bodies"].addObject(body)
        bodies[name] = body
        for shape in item["shapes"]:
            if shape["kind"] == "BREP":
                obj = document.addObject("Part::Feature", "ExactGeometry")
                obj.Shape = _read_brep(scratch / shape["file"])
            else:
                obj = document.addObject("Mesh::Feature", "MeshGeometry")
                vertices = shape["vertices"]
                obj.Mesh = Mesh.Mesh([[vertices[i] for i in face] for face in shape["faces"]])
            obj.Label = shape["name"]
            _properties(
                obj,
                ("String", "ArticraftName", shape["name"]),
                ("String", "GeometryKind", shape["kind"]),
            )
            if "display_color" in shape:
                obj.addProperty("App::PropertyFloatList", "ArticraftDisplayColor", "Appearance")
                obj.ArticraftDisplayColor = shape["display_color"]
            if shape.get("texture_asset"):
                obj.addProperty("App::PropertyString", "ArticraftTextureAsset", "Appearance")
                obj.ArticraftTextureAsset = shape["texture_asset"]
            body.addObject(obj)

    joints = {}
    for item in data["joints"]:
        obj = _record(document, groups["Joints"], item["name"], "Joint_")
        joints[item["name"]] = obj
        limits = item["limits"]
        _properties(
            obj,
            ("String", "MateType", item["kind"]),
            ("Link", "ParentBody", bodies[item["parent"]]),
            ("Link", "ChildBody", bodies[item["child"]]),
            ("Placement", "ParentFrame", _placement(item["parent_frame"])),
            ("Placement", "ChildFrame", _placement(item["child_frame"])),
            ("StringList", "FreeAxes", item["axes"]),
            ("StringList", "LimitedAxes", [limit["axis"] for limit in limits]),
            ("FloatList", "LowerLimits", [limit["lower"] for limit in limits]),
            ("FloatList", "UpperLimits", [limit["upper"] for limit in limits]),
            ("Bool", "ExcludeFromArticulation", item["excluded"]),
        )

    for item in data["mates"]:
        obj = _record(document, groups["Mates"], item["name"], "Mate_")
        _properties(obj, ("String", "MateType", item["kind"]))
        if item["kind"] == "PointOnCurve":
            parent, child = bodies[item["parent"]], bodies[item["child"]]
            curve = document.addObject("Part::Feature", "MateCurve")
            curve.Shape = _read_brep(scratch / item["curve"])
            curve.Label = f"{item['name']} curve"
            tip = document.addObject("Part::Feature", "MatePoint")
            frame = _placement(item["child_frame"])
            tip.Shape = Part.Vertex(frame.Base)
            tip.Label = f"{item['name']} point"
            _properties(curve, ("String", "GeometryKind", "ReferenceCurve"))
            _properties(tip, ("String", "GeometryKind", "ReferencePoint"))
            parent.addObject(curve)
            child.addObject(tip)
            # Whole-feature links retain the full wire or compound for multi-edge paths.
            sub = ["Edge1"] if curve.Shape.ShapeType == "Edge" else []
            _properties(
                obj,
                ("Link", "ParentBody", parent),
                ("Link", "ChildBody", child),
                ("Placement", "ChildFrame", frame),
                ("LinkSub", "CamRim", (curve, sub)),
                ("LinkSub", "KnifeTip", (tip, ["Vertex1"])),
            )
        else:
            _properties(
                obj,
                ("Link", "Joint0", joints[item["joint0"]]),
                ("Link", "Joint1", joints[item["joint1"]]),
                ("Float", "Ratio", item["ratio"]),
            )
            if item["kind"] == "Gear":
                _properties(obj, ("Float", "Phase", item["phase"]))
            else:
                _properties(obj, ("Float", "Offset", item["offset"]))
            if item.get("pitch_distance") is not None:
                _properties(obj, ("Float", "PitchDistance", item["pitch_distance"]))

    for item in data["drives"]:
        obj = _record(document, groups["Drives"], item["name"], "Drive_")
        _properties(
            obj,
            ("Link", "TargetJoint", joints[item["joint"]]),
            ("String", "DOF", item["axis"]),
            ("String", "PositionUnit", item["unit"]),
            ("Float", "InitialPosition", item["initial"]),
            ("Float", "FinalPosition", item["final"]),
            ("Float", "DriveDurationSeconds", item["duration"]),
            ("FloatList", "Waypoints", item["waypoints"]),
        )

    for item in data["articulations"]:
        obj = _record(document, groups["Articulations"], item["name"], "Articulation_")
        roots = joints if item["root_is_joint"] else bodies
        _properties(
            obj,
            ("Link", "Root", roots[item["root"]]),
            ("LinkList", "TreeJoints", [joints[name] for name in item["joints"]]),
        )

    # Add local geometry before placing the bodies in assembly coordinates.
    for item in data["bodies"]:
        bodies[item["name"]].Placement = _placement(item["placement"])


def main(transfer: Path, destination: Path) -> None:
    data = json.loads(transfer.read_text(encoding="utf-8"))
    document = app.newDocument(data["name"])
    try:
        _write_objects(document, data, transfer.parent)
        document.recompute()
        # FreeCAD's text BREP round trip can drop valid Boolean solids.
        preferences = app.ParamGet("User parameter:BaseApp/Preferences/Document")
        previous = preferences.GetBool("SaveBinaryBrep")
        preferences.SetBool("SaveBinaryBrep", True)
        try:
            document.saveAs(str(destination))
        finally:
            preferences.SetBool("SaveBinaryBrep", previous)
    finally:
        app.closeDocument(document.Name)

    reopened = app.openDocument(str(destination))
    try:
        for group in ("Bodies", "Joints", "Mates", "Drives", "Articulations"):
            if len(reopened.getObject(group).Group) != len(data[group.lower()]):
                raise ValueError(f"FreeCAD did not restore all {group.lower()}")
        for body in reopened.Bodies.Group:
            for feature in body.Group:
                kind = getattr(feature, "GeometryKind", None)
                if (
                    kind in {"BREP", "ReferenceCurve", "ReferencePoint"} and feature.Shape.isNull()
                ) or (kind == "Mesh" and not feature.Mesh.CountFacets):
                    raise ValueError(
                        f"FreeCAD did not restore geometry {feature.Label!r} on {body.ArticraftName!r}"
                    )
    finally:
        app.closeDocument(reopened.Name)


def _xyz(vector: Any) -> list[float]:
    return [float(value) / 1000 for value in vector]


def _read_placement(placement: Any) -> dict[str, Any]:
    return {"xyz": _xyz(placement.Base), "quaternion": list(placement.Rotation.Q)}


def _si(axis: str, value: float) -> float:
    return math.radians(value) if axis.startswith("rot") else value / 1000


def _path_definition(mate: Any) -> dict[str, Any]:
    feature, sub = mate.CamRim
    shape = feature.Shape.getElement(sub[0]) if sub else feature.Shape
    if len(shape.Edges) != 1:
        raise ValueError(f"Path mate {mate.ArticraftName!r} requires a single exact edge")
    edge = shape.Edges[0]
    first, last = edge.FirstParameter, edge.LastParameter
    curve = edge.Curve
    if isinstance(curve, Part.Line):
        return {
            "poles": [_xyz(edge.valueAt(first)), _xyz(edge.valueAt(last))],
            "knots": [0, 0, 1, 1],
            "degree": 1,
            "closed": False,
        }
    if isinstance(curve, Part.Circle | Part.Ellipse | Part.BezierCurve):
        edge = edge.toNurbs().Edges[0]
        first, last, curve = edge.FirstParameter, edge.LastParameter, edge.Curve
    if not isinstance(curve, Part.BSplineCurve):
        raise ValueError(f"Path mate {mate.ArticraftName!r} has an unsupported exact curve type")
    periodic = curve.isPeriodic() and edge.isClosed()
    if not (math.isclose(curve.FirstParameter, first) and math.isclose(curve.LastParameter, last)):
        curve.segment(first, last)
    # Chrono's closest-point search uses the pole count. Refine without changing geometry.
    inserted = [a + (b - a) * i / 4 for a, b in pairwise(curve.getKnots()) for i in (1, 2, 3)]
    curve.insertKnots(inserted, [1] * len(inserted))
    if curve.isPeriodic():
        curve.setNotPeriodic()
    degree = curve.Degree
    knots = [
        k
        for k, count in zip(curve.getKnots(), curve.getMultiplicities(), strict=True)
        for _ in range(count)
    ]
    if not (math.isclose(knots[degree], first) and math.isclose(knots[-degree - 1], last)):
        raise ValueError(f"Path mate {mate.ArticraftName!r} has an unsupported spline domain")
    return {
        "poles": [_xyz(pole) for pole in curve.getPoles()],
        "knots": knots,
        "degree": degree,
        "closed": periodic,
        "weights": curve.getWeights() if curve.isRational() else None,
        "samples": [_xyz(edge.valueAt(first + (last - first) * i / 64)) for i in range(65)],
    }


def _recover(path: Path) -> dict[str, Any]:
    doc = app.openDocument(str(path))
    try:
        root = doc.getObject("Articraft")
        if (
            root is None
            or getattr(root, "SchemaVersion", None) != 1
            or (root.LengthUnit, root.AngleUnit, root.TimeUnit) != ("mm", "deg", "s")
        ):
            raise ValueError("Expected an Articraft FCStd with schema 1 and mm, deg, s units")

        def endpoint(obj: Any) -> str | None:
            return None if obj == doc.World else obj.ArticraftName

        bodies = {
            obj.ArticraftName: {
                "pose": _read_placement(obj.Placement),
                "fixed": obj.FixedBody,
                "enabled": obj.RigidBodyEnabled,
            }
            for obj in doc.Bodies.Group
        }
        joints = {}
        for obj in doc.Joints.Group:
            if obj.MateType not in {"Fixed", "Revolute", "Prismatic", "D6"}:
                raise ValueError(
                    f"Unsupported joint type {obj.MateType!r} on {obj.ArticraftName!r}"
                )
            joints[obj.ArticraftName] = {
                "parent": endpoint(obj.ParentBody),
                "child": endpoint(obj.ChildBody),
                "frame0": _read_placement(obj.ParentFrame),
                "frame1": _read_placement(obj.ChildFrame),
                "axes": obj.FreeAxes,
                "limits": {
                    axis: [_si(axis, lower), _si(axis, upper)]
                    for axis, lower, upper in zip(
                        obj.LimitedAxes, obj.LowerLimits, obj.UpperLimits, strict=True
                    )
                },
            }
        paths, transmissions = [], []
        for obj in doc.Mates.Group:
            if obj.MateType == "PointOnCurve":
                tip, (vertex,) = obj.KnifeTip
                paths.append(
                    {
                        "name": obj.ArticraftName,
                        "cam": endpoint(obj.ParentBody),
                        "follower": endpoint(obj.ChildBody),
                        "tip": _xyz(tip.Shape.getElement(vertex).Point),
                        **_path_definition(obj),
                    }
                )
            elif obj.MateType in {"Gear", "RackAndPinion"}:
                gear = obj.MateType == "Gear"
                j0, j1 = obj.Joint0.ArticraftName, obj.Joint1.ArticraftName
                first_axes, second_axes = joints[j0]["axes"], joints[j1]["axes"]
                offset = math.radians(obj.Phase) if gear else obj.Offset / 1000
                pitch = obj.PitchDistance / 1000 if hasattr(obj, "PitchDistance") else None
                if (
                    len(first_axes) != 1
                    or len(second_axes) != 1
                    or not first_axes[0].startswith("rot")
                    or second_axes[0].startswith("rot") != gear
                    or obj.Ratio == 0
                    or not math.isfinite(obj.Ratio)
                    or not math.isfinite(offset)
                    or (pitch is not None and (not math.isfinite(pitch) or (gear and pitch <= 0)))
                ):
                    raise ValueError(f"Invalid transmission {obj.ArticraftName!r}")
                transmissions.append(
                    {
                        "name": obj.ArticraftName,
                        "input": f"{j0}.{first_axes[0]}",
                        "output": f"{j1}.{second_axes[0]}",
                        "ratio": obj.Ratio if gear else obj.Ratio * (180 / math.pi / 1000),
                        "offset": offset,
                        **({"pitch_distance": pitch} if pitch is not None else {}),
                    }
                )
            else:
                raise ValueError(f"Unsupported mate type {obj.MateType!r} on {obj.ArticraftName!r}")
        drives = [
            {
                "axis": f"{obj.TargetJoint.ArticraftName}.{obj.DOF}",
                "initial": _si(obj.DOF, obj.InitialPosition),
                "final": _si(obj.DOF, obj.FinalPosition),
                "duration": obj.DriveDurationSeconds,
                "waypoints": [_si(obj.DOF, p) for p in getattr(obj, "Waypoints", ())],
            }
            for obj in doc.Drives.Group
        ]
        gauge = next(
            (
                item.Root.ArticraftName
                for item in doc.Articulations.Group
                if item.Root in doc.Bodies.Group
            ),
            next(iter(bodies)),
        )
        return {
            "bodies": bodies,
            "joints": joints,
            "paths": paths,
            "transmissions": transmissions,
            "drives": drives,
            "gauge": gauge,
        }
    finally:
        app.closeDocument(doc.Name)


if __name__ == "__main__":
    if sys.argv[1] == "--recover":
        Path(sys.argv[3]).write_text(
            json.dumps(_recover(Path(sys.argv[2])), allow_nan=False), encoding="utf-8"
        )
    else:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
