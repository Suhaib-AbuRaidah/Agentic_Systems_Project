"""Build and verify SDK joints from a saved planar linkage solution."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.spatial.transform import Rotation

from articraft.sdk.assembly import (
    GearMate,
    Joint,
    JointAxis,
    JointDOF,
    PhysicsState,
    RackAndPinionMate,
    ResolvedRigidBodyAssembly,
    RigidBodyAssembly,
    _frame_matrix,
)
from articraft.sdk.frames import BodyFrame, JointFrame
from articraft.sdk.testing import TestContext

if TYPE_CHECKING:
    from articraft.sdk.cam import RollerContact

_AXES = {"revolute": JointAxis.ROT_Z, "prismatic": JointAxis.TRANS_X}


def _metres_per_unit(units: str) -> float:
    return {"m": 1.0, "mm": 0.001}[units]


def _planar_scale(result: Mapping[str, Any]) -> float:
    mechanism = result["mechanism"]
    if "cam_geometry" in result or mechanism.get("cams") or mechanism.get("transmissions"):
        return _metres_per_unit(mechanism.get("units", "m"))
    return 1.0


def _planar_transmissions(
    model: RigidBodyAssembly, result: Mapping[str, Any]
) -> Iterator[tuple[str, Joint, Joint, float, float, float]]:
    records = result["mechanism"].get("transmissions")
    if not records:
        return
    from articraft.sdk._planar_synthesis import transmission_parameters

    scale = _planar_scale(result)
    initial = result["motion"]["joint_coordinates"][0]
    for record in records:
        a, b = (model.get_joint(name) for name in record["joints"])
        ratio, offset, separation = transmission_parameters(
            record, pitch_radii=result["mechanism"].get("pitch_radii")
        )
        offset += ratio * initial[a.name] - initial[b.name]
        if b.is_prismatic:
            ratio *= scale
            offset *= scale
        yield record["id"], a, b, ratio, offset, separation * scale


def apply_planar_joints(
    model: RigidBodyAssembly,
    result: Mapping[str, Any],
    *,
    layers: Mapping[str, float] | None = None,
) -> None:
    """Connect existing bodies using optimized XY frames and optional body Z offsets."""
    if result["status"] != "success":
        raise ValueError("Apply only a successful planar synthesis result")
    mechanism = result["mechanism"]
    scale = _planar_scale(result)
    bodies = {body["id"]: body for body in mechanism["bodies"]}
    ground = next(name for name, body in bodies.items() if body.get("ground"))
    if model.joints or model.articulations or {b.name for b in model.rigid_bodies} != bodies.keys():
        raise ValueError("Create exactly the solver's named bodies before applying planar joints")
    heights = dict(layers or {})
    if heights.keys() - bodies.keys() or heights.get(ground, 0) != 0:
        raise ValueError("Layers must name solver bodies; the ground layer must be zero")
    initial = result["motion"]["joint_coordinates"][0]
    components = {name: {name} for name in bodies}
    tree = []
    for joint in mechanism["joints"]:
        name, kind = joint["id"], joint["type"]
        a, af = joint["a"]
        b, bf = joint["b"]
        x, y, yaw = bodies[b]["frames"][bf]["pose"]
        ax, ay, ayaw = bodies[a]["frames"][af]["pose"]
        x, y, ax, ay = x * scale, y * scale, ax * scale, ay * scale
        coordinate_scale = scale if kind == "prismatic" else 1.0
        zero = initial[name] * coordinate_scale
        # The SDK assembles at zero. Rebase the B frame and limits to sample 0.
        if kind == "revolute":
            yaw -= zero
        elif kind == "prismatic":
            x -= zero * math.cos(yaw)
            y -= zero * math.sin(yaw)
        dofs = []
        if kind in _AXES:
            limits = None
            if "limits" in joint:
                lo, hi = joint["limits"]
                limits = (
                    min(0.0, lo * coordinate_scale - zero),
                    max(0.0, hi * coordinate_scale - zero),
                )
            dofs.append(JointDOF(_AXES[kind], limits=limits))
        model.joint(
            name,
            model.get_rigid_body(a).at(JointFrame((ax, ay, -heights.get(a, 0)), (0, 0, ayaw))),
            model.get_rigid_body(b).at(JointFrame((x, y, -heights.get(b, 0)), (0, 0, yaw))),
            dofs=dofs,
        )
        if b not in components[a]:
            tree.append(name)
            group = components[a] | components[b]
            for body in group:
                components[body] = group
    model.articulation("planar", root=ground, joints=tree)


def _planar_graph(model: RigidBodyAssembly, result: Mapping[str, Any]) -> ResolvedRigidBodyAssembly:
    mechanism = result["mechanism"]
    expected = {j["id"]: j for j in mechanism["joints"]}
    resolved = model.resolve()
    joints = {item.joint.name: item.joint for item in resolved.joints}
    if joints.keys() != expected.keys() or (
        "cam_geometry" not in result
        and not mechanism.get("cams")
        and not mechanism.get("transmissions")
        and not resolved.has_closed_loops
    ):
        raise ValueError("Rebuilt model must contain the original planar joint graph")
    for name, joint in joints.items():
        spec = expected[name]
        axis = _AXES.get(spec["type"])
        ends = [model.get_rigid_body(spec[side][0]) for side in ("a", "b")]
        if (joint.body0, joint.body1) != tuple(ends) or tuple(dof.axis for dof in joint.dofs) != (
            () if axis is None else (axis,)
        ):
            raise ValueError(f"Rebuilt planar joint {name!r} changed endpoints or axis")
    return resolved


def apply_planar_drives(
    model: RigidBodyAssembly,
    result: Mapping[str, Any],
    *,
    cam_joint: str | None = None,
) -> float:
    """Register only the prescribed or inferred independent synthesis coordinates."""
    resolved = _planar_graph(model, result)
    mechanism = result["mechanism"]
    coordinates = result["motion"]["joint_coordinates"]
    sources = {d["joint"]: d["values"] for d in mechanism.get("drivers", ()) if "values" in d}
    if cam_joint is not None and sources.keys() != {cam_joint}:
        raise ValueError(f"Chrono CAM requires only the independent cam drive {cam_joint!r}")
    if not sources:
        sources = {
            name: [point[name] for point in coordinates]
            for name in result["validation"].get("continuation_driver_joint_ids", ())
        }
    if not sources:
        raise ValueError("No independent planar drive was prescribed or inferred by synthesis")
    scale = _metres_per_unit(mechanism.get("units", "m"))
    authored = {drive.dof_id: drive for drive in resolved.drives}
    duration = next(iter(authored.values())).duration if authored else 1.0
    expected = []
    for name, values in sources.items():
        joint = resolved.get_joint(name).joint
        (dof,) = joint.dofs
        rotational = JointAxis(dof.axis).is_rotational
        coordinate_scale = 1.0 if rotational else scale
        zero = coordinates[0][name]
        if rotational:
            # Synthesis compares drive angles modulo a turn. Align the first authored
            # angle to the SDK reference without changing the subsequent winding.
            zero += math.tau * round((values[0] - zero) / math.tau)
        points = tuple((value - zero) * coordinate_scale for value in values)
        key = joint.dof_id(dof)
        if drive := authored.pop(key, None):
            existing = drive.waypoints or (drive.initial_position, drive.final_position)
            x = np.linspace(0, 1, len(points))
            y = np.linspace(0, 1, len(existing))
            stations = np.union1d(x, y)
            if drive.duration != duration or not np.allclose(
                np.interp(stations, x, points),
                np.interp(stations, y, existing),
                rtol=0,
                atol=1e-8,
            ):
                raise ValueError(f"Authored drive on {key!r} disagrees with the synthesis input")
        else:
            expected.append((joint, dof, points))
    if authored:
        raise ValueError(f"Synthesis does not prescribe the extra drives {sorted(authored)}")
    mates = {mate.name: mate for mate in resolved.mates}
    for name, a, b, ratio, offset, pitch in _planar_transmissions(model, result):
        if mate := mates.get(name):
            if isinstance(mate, GearMate):
                endpoints, intercept = (mate.joint0, mate.joint1), mate.phase
            elif isinstance(mate, RackAndPinionMate):
                endpoints, intercept = (mate.pinion, mate.rack), mate.offset
            else:
                raise ValueError(f"Expected a transmission mate named {name!r}")
            if (
                endpoints != (a, b)
                or not math.isclose(mate.ratio, ratio, rel_tol=1e-9)
                or not math.isclose(intercept, offset, abs_tol=1e-8)
                or (
                    mate.pitch_distance is not None
                    and not math.isclose(mate.pitch_distance, pitch, abs_tol=1e-8)
                )
            ):
                raise ValueError(
                    f"Authored mate {name!r} disagrees with the synthesized transmission"
                )
            if mate.pitch_distance is None:
                model.mates[model.mates.index(mate)] = replace(mate, pitch_distance=pitch)
        elif b.is_revolute:
            model.mate(name, "gear", a, b, ratio=ratio, phase=offset, pitch_distance=pitch)
        else:
            model.mate(
                name, "rack_and_pinion", a, b, ratio=ratio, offset=offset, pitch_distance=pitch
            )
    for joint, dof, points in expected:
        model.drive(
            f"synthesis_{joint.name}",
            joint,
            dof,
            initial_position=points[0],
            final_position=points[-1],
            duration=duration,
            waypoints=points,
        )
    return duration


def synthesis_stations(result: Mapping[str, Any]) -> tuple[tuple[float, int | None], ...]:
    """Normalized drive times and their associated target waypoint, if any."""
    motion = result["motion"]
    count = len(motion["joint_coordinates"]) - 1
    stations: list[tuple[float, int | None]] = [(i / count, i) for i in range(count + 1)]
    stations.extend(
        ((sample["interval"] + sample["fraction"]) / count, None)
        for sample in motion["intermediate"]
    )
    return tuple(sorted(stations, key=lambda station: station[0]))


def _planar_states(
    model: RigidBodyAssembly, result: Mapping[str, Any]
) -> Iterator[tuple[int | None, PhysicsState]]:
    resolved = _planar_graph(model, result)
    solved = model._solved_poses
    if solved is not None and solved.synthesis is not None:
        digest, indices = solved.synthesis
        if digest != result["task_digest"]:
            raise ValueError("Requested motion belongs to a different synthesis task")
        yield from zip(indices, solved.motion, strict=True)
        return

    mechanism = result["mechanism"]
    scale = _planar_scale(result)
    expected = {j["id"]: j for j in mechanism["joints"]}
    joints = {item.joint.name: item.joint for item in resolved.joints}

    motion = result["motion"]
    waypoints = motion["body_poses"]
    initial = motion["joint_coordinates"][0]
    reference = resolved.reference_state
    ground = next(body["id"] for body in mechanism["bodies"] if body.get("ground"))
    base = reference.matrix(ground)
    base_inverse = np.linalg.inv(base)
    offsets = {
        body.name: float((base_inverse @ reference.matrix(body))[2, 3])
        for body in resolved.rigid_bodies
    }
    intermediate = iter(motion["intermediate"])
    pending = next(intermediate, None)

    def state(poses: Mapping[str, Sequence[float]], coords: Mapping[str, float]) -> PhysicsState:
        matrices = {
            body: base
            @ _frame_matrix(JointFrame((x * scale, y * scale, offsets[body]), (0, 0, yaw)))
            for body, (x, y, yaw) in poses.items()
        }
        positions = {
            joint.dof_id(dof): (coords[name] - initial[name])
            * (scale if expected[name]["type"] == "prismatic" else 1.0)
            for name, joint in joints.items()
            for dof in joint.dofs
        }
        return resolved.validate_state(PhysicsState(matrices, dof_positions=positions))

    for index, (sample, coordinates) in enumerate(
        zip(waypoints, motion["joint_coordinates"], strict=True)
    ):
        checked = state(sample["bodies"], coordinates)
        if index == 0 and any(
            not np.allclose(checked.matrix(name), reference.matrix(name), atol=1e-6, rtol=0)
            for name in offsets
        ):
            raise ValueError("Rebuilt reference pose must match the first solved planar pose")
        yield index, checked
        while pending is not None and pending["interval"] == index:
            yield None, state(pending["bodies"], pending["joint_coordinates"])
            pending = next(intermediate, None)


def planar_motion_states(
    model: RigidBodyAssembly, result: Mapping[str, Any]
) -> Iterator[PhysicsState]:
    """Yield checked waypoint and intermediate states for authored mesh tests."""
    for _, state in _planar_states(model, result):
        yield state


def load_planar_result(
    task: Path,
    result_path: Path,
    *,
    cam: bool,
    cam_task: Path | None = None,
    workspace: Path | None = None,
) -> dict[str, Any]:
    if cam:
        from articraft.sdk._cam_result import load_cam_result

        result = load_cam_result(result_path, workspace=workspace)
    else:
        result = json.loads(result_path.read_text())
    if hashlib.sha256(task.read_bytes()).hexdigest() != result["task_digest"]:
        name = "Cam" if cam else "Planar"
        raise ValueError(f"{name} task changed since synthesis")
    if cam_task is not None and hashlib.sha256(cam_task.read_bytes()).hexdigest() != result.get(
        "cam_task_digest"
    ):
        raise ValueError("CAM profile task changed since finalization")
    return result


def verify_planar_motion(
    ctx: TestContext,
    task: Path,
    result_path: Path,
    targets: Sequence[BodyFrame],
    *,
    preview_path: Path | None = None,
    cam: bool = False,
    contact: RollerContact | Mapping[str, RollerContact] | None = None,
    cam_task: Path | None = None,
    workspace: Path | None = None,
) -> None:
    """Check the rebuilt planar or cam motion against the original targets."""
    spec = json.loads(task.read_bytes())
    result = load_planar_result(task, result_path, cam=cam, cam_task=cam_task, workspace=workspace)
    label = "cam" if cam else "planar"
    accepted = result["status"] == "success"
    if cam and accepted:
        validation = result["validation"]
        accepted = (
            validation["cam_contact_pass"]
            if "cam_contact_pass" in validation
            else validation["cam"]["cam_contact_pass"]
        )
    if not ctx.check(f"{label} synthesis accepted", accepted):
        return
    scale = _planar_scale(result)
    declared = spec.get("targets", [])
    if len(targets) != len(declared):
        features = ", ".join(
            f"{target['body']}.{target.get('frame', target.get('point', 'body origin'))}"
            for target in declared
        )
        raise ValueError(
            f"main.py {label}_targets has {len(targets)} entries; expected {len(declared)}. "
            f"Declare the actual CAD BodyFrames in task order ({features or 'no targets'}), "
            "then recompile using the saved synthesis result."
        )
    for target, frame in zip(declared, targets, strict=True):
        if not isinstance(frame, BodyFrame) or frame.body is not ctx.model.get_rigid_body(
            target["body"]
        ):
            raise ValueError("Each planar target frame must belong to its declared body")
    ground = next(body["id"] for body in spec["bodies"] if body.get("ground"))
    native = ctx.model._solved_poses is not None and ctx.model._solved_poses.synthesis is not None
    task_ground = np.eye(4)
    if native:
        ground_pose = next(
            body["pose"] for body in result["mechanism"]["bodies"] if body.get("ground")
        )
        x, y, yaw = ground_pose
        task_ground = _frame_matrix(JointFrame((x * scale, y * scale, 0), (0, 0, yaw)))
    position_error = angle_error = 0.0
    transmission_length_error = transmission_angle_error = 0.0
    transmissions = list(_planar_transmissions(ctx.model, result))
    contacts = contact if isinstance(contact, Mapping) else ({"cam": contact} if contact else {})
    gaps = dict.fromkeys(contacts, 0.0)
    penetrations = dict.fromkeys(contacts, 0.0)
    count = 0
    frames = []
    achieved = []
    path_target = next(
        ((t, f) for t, f in zip(declared, targets, strict=True) if "positions" in t), None
    )
    for index, state in _planar_states(ctx.model, result):
        count += 1
        for _, a, b, ratio, offset, separation in transmissions:
            frame_a = state._body_matrix(a.body0) @ _frame_matrix(a.frame0)
            frame_b = state._body_matrix(b.body0) @ _frame_matrix(b.frame0)
            delta = np.linalg.solve(frame_b, frame_a)[:2, 3]
            qa = state.dof_positions[a.dof_id(a.dofs[0])]
            qb = state.dof_positions[b.dof_id(b.dofs[0])]
            coordinate_error = abs(qb - ratio * qa - offset)
            if b.is_revolute:
                transmission_angle_error = max(transmission_angle_error, coordinate_error)
                actual = float(np.linalg.norm(delta))
            else:
                transmission_length_error = max(transmission_length_error, coordinate_error)
                actual = float(delta[1])
            transmission_length_error = max(transmission_length_error, abs(actual - separation))
        for name, roller in contacts.items():
            signed_gap = roller.gap(state)
            gaps[name] = max(gaps[name], signed_gap)
            penetrations[name] = max(penetrations[name], -signed_gap)
        if preview_path is not None:
            bodies = {}
            for name in state.body_poses:
                matrix = state.matrix(name)
                bodies[name] = {
                    "pos": matrix[:3, 3].tolist(),
                    "quat": Rotation.from_matrix(matrix[:3, :3])
                    .as_quat(scalar_first=True)
                    .tolist(),
                }
            frames.append({"bodies": bodies, "dofs": dict(state.dof_positions)})
            if path_target is not None:
                target, frame = path_target
                pose = np.linalg.solve(state.matrix(ground), state.matrix(target["body"]))
                achieved.append((pose @ _frame_matrix(frame.frame))[:3, 3].tolist())
        if index is None:
            continue
        base_inverse = task_ground @ np.linalg.inv(state.matrix(ground))
        if not declared and native:
            # Drive-only tasks have no TCP target. Check the independently solved branch.
            for body, (x, y, yaw) in result["motion"]["body_poses"][index]["bodies"].items():
                pose = base_inverse @ state.matrix(body)
                position_error = max(
                    position_error, float(np.linalg.norm(pose[:2, 3] - np.array([x, y]) * scale))
                )
                angle = math.atan2(pose[1, 0], pose[0, 0]) - yaw
                angle_error = max(angle_error, abs(math.remainder(angle, math.tau)))
        for target, frame in zip(declared, targets, strict=True):
            pose = base_inverse @ state.matrix(target["body"]) @ _frame_matrix(frame.frame)
            if "positions" in target:
                position_error = max(
                    position_error,
                    float(
                        np.linalg.norm(pose[:2, 3] - np.asarray(target["positions"][index]) * scale)
                    ),
                )
            if "orientations" in target:
                angle = math.atan2(pose[1, 0], pose[0, 0]) - target["orientations"][index]
                angle_error = max(angle_error, abs(math.remainder(angle, math.tau)))
    options = (result["mechanism"] if cam else spec).get("options", {})
    position_limit = options.get("trajectory_tolerance", 0.001) * scale
    angle_limit = options.get("orientation_tolerance", 0.05)
    ctx.record_metric(f"{label} waypoint position error", position_error, unit="m")
    ctx.record_metric(f"{label} waypoint orientation error", angle_error, unit="rad")
    ctx.check(
        f"{label} waypoint position",
        position_error <= position_limit,
        f"Maximum waypoint position error {position_error:.6g} m exceeds {position_limit:.6g} m.",
    )
    ctx.check(
        f"{label} waypoint orientation",
        angle_error <= angle_limit,
        f"Maximum waypoint yaw error {angle_error:.6g} rad exceeds {angle_limit:.6g} rad.",
    )
    ctx.check("cam motion" if cam else "planar loop motion", count > 1)
    if transmissions:
        ctx.record_metric("planar transmission length error", transmission_length_error, unit="m")
        ctx.record_metric("planar transmission angle error", transmission_angle_error, unit="rad")
        length_tolerance = result["mechanism"].get("options", {}).get("closure_tolerance", 0.001)
        angle_tolerance = (
            result["mechanism"].get("options", {}).get("angular_closure_tolerance", 0.001)
        )
        ctx.check(
            "planar transmissions",
            transmission_length_error <= length_tolerance * scale
            and transmission_angle_error <= angle_tolerance,
            "Rebuilt joint coordinates or pitch geometry exceed transmission tolerances.",
        )
    for name, roller in contacts.items():
        prefix = "cam roller" if len(contacts) == 1 else f"cam {name} roller"
        gap, penetration = gaps[name], penetrations[name]
        ctx.record_metric(f"{prefix} maximum gap", gap, unit="m")
        ctx.record_metric(f"{prefix} maximum penetration", penetration, unit="m")
        ctx.check(
            f"{prefix} contact on the physical profile",
            gap <= roller.gap_tolerance and penetration <= roller.penetration_tolerance + 1e-8,
            f"Maximum gap {gap:.6g} m and penetration {penetration:.6g} m. "
            f"Limits are {roller.gap_tolerance:.6g} m and {roller.penetration_tolerance:.6g} m.",
        )
    if preview_path is not None and ctx.report().passed:
        preview: dict[str, Any] = {"schema_version": 1, "body_frames": frames}
        if path_target is not None:
            target, frame = path_target
            preview.update(
                base_body=ground,
                target_positions_m=[
                    [x * scale, y * scale, achieved[0][2]] for x, y in target["positions"]
                ],
                achieved_positions_m=achieved,
                tcp={"body": target["body"], "xyz_m": frame.xyz, "rpy_rad": frame.rpy},
            )
        preview_path.write_text(json.dumps(preview, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[trajectory] Checked {count} rebuilt {label} states: "
        f"waypoint error={position_error:.6g} m, orientation error={angle_error:.6g} rad",
        file=sys.stderr,
        flush=True,
    )
