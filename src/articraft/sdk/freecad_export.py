"""Export a rigid body assembly as a self-contained FreeCAD document."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

from build123d.topology import Shape
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_Transform,  # pyright: ignore[reportAttributeAccessIssue]
)
from OCP.BRepTools import BRepTools  # pyright: ignore[reportAttributeAccessIssue]
from OCP.gp import gp_Pnt, gp_Trsf  # pyright: ignore[reportAttributeAccessIssue]
from OCP.TopTools import TopTools_FormatVersion  # pyright: ignore[reportAttributeAccessIssue]
from scipy.spatial.transform import Rotation

from articraft.sdk._mesh.core import MeshGeometry
from articraft.sdk.assembly import (
    WORLD,
    GearMate,
    Joint,
    JointAxis,
    JointEndpoint,
    Mat4,
    PathMate,
    ResolvedRigidBodyAssembly,
    RigidBodyAssembly,
    _frame_matrix,
)
from articraft.sdk.bodies import RigidBody
from articraft.sdk.errors import SDKError

__all__ = ["export_freecad"]

_MM_PER_M = 1000.0


def export_freecad(
    assembly: RigidBodyAssembly,
    path: Path | str,
    *,
    freecad_python: Path | str | None = None,
) -> Path:
    """Save the reference assembly and its mechanical definition to an FCStd file.

    The FreeCAD interpreter runs in a subprocess so it can use its own OCCT libraries.
    By default it uses the native prefix installed by the FreeCAD proof of concept.
    """
    if not isinstance(assembly, RigidBodyAssembly):
        raise TypeError("export_freecad requires a RigidBodyAssembly")
    destination = Path(path)
    if destination.suffix.lower() != ".fcstd":
        raise ValueError("FreeCAD export path must end in .FCStd")
    resolved = assembly.resolve()
    python = _native_python("freecad", freecad_python)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".articraft-freecad-", dir=destination.parent) as temporary:
        scratch = Path(temporary).resolve()
        transfer = scratch / "assembly.json"
        transfer.write_text(
            json.dumps(_definition(resolved, scratch), allow_nan=False), encoding="utf-8"
        )
        staged = scratch / "assembly.FCStd"
        _write_document(python, transfer, staged)
        staged.replace(destination)
    return destination


def _write_document(python: Path, transfer: Path, destination: Path) -> None:
    _run_native(python, "_freecad_worker.py", transfer, destination)
    if not destination.is_file():
        raise SDKError("FreeCAD did not save the export document")


def _native_python(kind: str, override: Path | str | None) -> Path:
    python = (
        Path(sys.prefix) / "opt" / f"articraft-{kind}" / "bin" / "python"
        if override is None
        else Path(override).expanduser().absolute()
    )
    if not python.is_file():
        raise SDKError(
            f"Native {kind} Python interpreter not found at {python}. Pass {kind}_python."
        )
    return python


def _run_native(python: Path, script: str, *args: Path | str) -> None:
    library = str(python.parent.parent / "lib")
    env = dict(os.environ)
    for key in ("PYTHONPATH", "LD_LIBRARY_PATH"):
        env[key] = os.pathsep.join(filter(None, (library, env.get(key))))
    worker = Path(__file__).with_name(script)
    try:
        result = subprocess.run(
            [str(python), str(worker), *map(str, args)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise SDKError(f"Could not start native Python at {python}: {exc}") from exc
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or f"exit code {result.returncode}"
        raise SDKError(f"{script} failed: {detail}")


def _placement(matrix: Mat4) -> dict[str, list[float]]:
    return {
        "xyz": (matrix[:3, 3] * _MM_PER_M).tolist(),
        "quaternion": Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist(),
    }


def _coordinate(axis: JointAxis | str, value: float) -> float:
    return math.degrees(value) if JointAxis(axis).is_rotational else value * _MM_PER_M


def _endpoint_name(endpoint: JointEndpoint) -> str | None:
    return endpoint.name if isinstance(endpoint, RigidBody) else None


def _joint_type(joint: Joint) -> str:
    if joint.is_fixed:
        return "Fixed"
    if joint.is_revolute:
        return "Revolute"
    if joint.is_prismatic:
        return "Prismatic"
    return "D6"


def _definition(resolved: ResolvedRigidBodyAssembly, scratch: Path) -> dict[str, object]:
    scale = gp_Trsf()
    scale.SetScale(gp_Pnt(), _MM_PER_M)
    ids = count()

    def brep(shape: Shape) -> str:
        filename = f"shape_{next(ids)}.brep"
        # Apply the unit conversion to the located topology, including shape offsets.
        scaled = BRepBuilderAPI_Transform(shape.wrapped, scale, True, False).Shape()
        if not BRepTools.Write_s(
            scaled,
            str(scratch / filename),
            False,
            False,
            TopTools_FormatVersion.TopTools_FormatVersion_VERSION_3,
        ):
            raise SDKError(f"Could not write exact geometry to {filename}")
        return filename

    fixed = {
        endpoint
        for item in resolved.joints
        if item.joint.is_fixed and WORLD in (item.joint.body0, item.joint.body1)
        for endpoint in (item.joint.body0, item.joint.body1)
    }
    bodies = []
    for body in resolved.rigid_bodies:
        shapes = []
        for item in body._iter_shapes():
            geometry = item.geometry
            data: dict[str, object] = {"name": item.name}
            display = item.display_material
            if display is not None:
                data["display_color"] = display.base_color
                data["texture_asset"] = display.texture
            if isinstance(geometry, MeshGeometry):
                data.update(
                    kind="Mesh",
                    faces=geometry.faces,
                    vertices=[[coord * _MM_PER_M for coord in v] for v in geometry.vertices],
                )
            else:
                data.update(kind="BREP", file=brep(geometry))
            shapes.append(data)
        bodies.append(
            {
                "name": body.name,
                "placement": _placement(resolved.reference_state.matrix(body)),
                "fixed": body in fixed or not body.body_state.enabled,
                "enabled": body.body_state.enabled,
                "kinematic": body.body_state.kinematic,
                "shapes": shapes,
            }
        )

    joints = []
    for item in resolved.joints:
        joint = item.joint
        joints.append(
            {
                "name": joint.name,
                "kind": _joint_type(joint),
                "parent": _endpoint_name(joint.body0),
                "child": _endpoint_name(joint.body1),
                "parent_frame": _placement(_frame_matrix(joint.frame0)),
                "child_frame": _placement(_frame_matrix(joint.frame1)),
                "axes": [dof.axis for dof in joint.dofs],
                "limits": [
                    {
                        "axis": dof.axis,
                        "lower": _coordinate(dof.axis, dof.limits[0]),
                        "upper": _coordinate(dof.axis, dof.limits[1]),
                    }
                    for dof in joint.dofs
                    if dof.limits is not None
                ],
                "excluded": item.exclude_from_articulation,
            }
        )

    mates = []
    for mate in resolved.mates:
        if isinstance(mate, PathMate):
            mates.append(
                {
                    "name": mate.name,
                    "kind": "PointOnCurve",
                    "curve": brep(mate.curve),
                    "parent": _endpoint_name(mate.curve_body),
                    "child": _endpoint_name(mate.point.body),
                    "child_frame": _placement(_frame_matrix(mate.point.frame)),
                }
            )
        elif isinstance(mate, GearMate):
            mates.append(
                {
                    "name": mate.name,
                    "kind": "Gear",
                    "joint0": mate.joint0.name,
                    "joint1": mate.joint1.name,
                    "ratio": mate.ratio,
                    "phase": math.degrees(mate.phase),
                    "pitch_distance": None
                    if mate.pitch_distance is None
                    else mate.pitch_distance * _MM_PER_M,
                }
            )
        else:
            mates.append(
                {
                    "name": mate.name,
                    "kind": "RackAndPinion",
                    "joint0": mate.pinion.name,
                    "joint1": mate.rack.name,
                    "ratio": math.radians(mate.ratio * _MM_PER_M),
                    "offset": mate.offset * _MM_PER_M,
                    "pitch_distance": None
                    if mate.pitch_distance is None
                    else mate.pitch_distance * _MM_PER_M,
                }
            )

    return {
        "name": resolved.name,
        "has_closed_loops": resolved.has_closed_loops,
        "bodies": bodies,
        "joints": joints,
        "mates": mates,
        "articulations": [
            {
                "name": item.articulation.name,
                "root": item.articulation.root.name,
                "root_is_joint": isinstance(item.articulation.root, Joint),
                "joints": [joint.name for joint in item.joints],
            }
            for item in resolved.articulations
        ],
        "drives": [
            {
                "name": drive.name,
                "joint": drive.joint.name,
                "axis": drive.dof.axis,
                "unit": "deg" if JointAxis(drive.dof.axis).is_rotational else "mm",
                "initial": _coordinate(drive.dof.axis, drive.initial_position),
                "final": _coordinate(drive.dof.axis, drive.final_position),
                "duration": drive.duration,
                "waypoints": [_coordinate(drive.dof.axis, value) for value in drive.waypoints],
            }
            for drive in resolved.drives
        ],
    }
