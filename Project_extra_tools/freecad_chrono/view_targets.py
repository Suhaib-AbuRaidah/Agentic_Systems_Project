"""Read saved synthesis targets without running the synthesis workspace."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from articraft.sdk._cam_result import load_cam_result
from articraft.sdk._synthesis import task_digest
from articraft.sdk.planar import _metres_per_unit
from articraft.sdk.trajectory import _read_tcp


def _preview(data: dict[str, Any], model: dict[str, Any]) -> list[dict[str, Any]]:
    entries = data.get("targets", [data])
    targets = []
    for item in entries:
        tcp = item["tcp"]
        body, base = tcp["body"], item.get("base_body")
        if body not in model["bodies"] or (base is not None and base not in model["bodies"]):
            raise ValueError(f"Trajectory bodies {body!r} and {base!r} must exist in the FCStd")
        point = np.asarray(tcp["xyz_m"], dtype=float)
        points = np.asarray(item["target_positions_m"], dtype=float)
        if (
            point.shape != (3,)
            or points.ndim != 2
            or points.shape[1] != 3
            or not len(points)
            or not np.isfinite(point).all()
            or not np.isfinite(points).all()
        ):
            raise ValueError("Trajectory target requires finite XYZ values in metres")
        targets.append(
            {
                "name": item.get("name", body),
                "body": body,
                "point": point.tolist(),
                "base": base,
                "points": points.tolist(),
                "planar": item.get("planar", False),
            }
        )
    return targets


def load_targets(
    source: Path, run: Path | None, model: dict[str, Any], explicit: Path | None
) -> list[dict[str, Any]]:
    """Return base-local target points and their body-local tracking references."""
    if explicit is not None:
        return _preview(json.loads(explicit.read_text()), model)
    preview = source.with_suffix(".trajectory.json")
    if preview.is_file():
        data = json.loads(preview.read_text())
        if isinstance(data, dict) and ("target_positions_m" in data or "targets" in data):
            return _preview(data, model)
    if run is None or not (run / "trajectory_request.json").is_file():
        return []
    request = json.loads((run / "trajectory_request.json").read_text())
    workspace = (run / "workspace").resolve()
    task = (workspace / request["task"]).resolve()
    result_path = (workspace / request["output"] / "result.json").resolve()
    for path in (task, result_path):
        path.relative_to(workspace)
    if not task.is_file() or not result_path.is_file():
        return []
    result = load_cam_result(result_path, workspace=workspace)
    spec = json.loads(task.read_text())
    if request.get("kind") not in ("planar", "cam"):
        published = run / "result" / "trajectories" / f"{source.stem}.json"
        if published.is_file():
            return _preview(json.loads(published.read_text()), model)
        points = spec.get("waypoints", {}).get("positions_m")
        if points is None or not result.get("functional_success", False):
            return []
        urdf = (task.parent / spec["urdf"]).resolve()
        urdf.relative_to(workspace)
        if task_digest(task) != result["task_digest"]:
            raise ValueError("The spatial task changed after the saved synthesis run")
        return _preview(
            {
                "base_body": spec["base_link"],
                "tcp": _read_tcp(spec, urdf),
                "target_positions_m": points,
            },
            model,
        )
    if result["status"] != "success":
        return []
    if hashlib.sha256(task.read_bytes()).hexdigest() != result["task_digest"]:
        raise ValueError("The trajectory task changed after the saved synthesis run")
    mechanism = result["mechanism"]
    bodies = {body["id"]: body for body in mechanism["bodies"]}
    joints = {joint["id"]: (joint["a"][0], joint["b"][0]) for joint in mechanism["joints"]}
    if not bodies.keys() <= model["bodies"].keys() or any(
        (joint := model["joints"].get(name)) is None or (joint["parent"], joint["child"]) != ends
        for name, ends in joints.items()
    ):
        raise ValueError("The saved synthesis joint graph does not match this FCStd")

    scale = _metres_per_unit(mechanism["units"])
    base = next(body for body in bodies.values() if body.get("ground"))
    gx, gy, yaw = base["pose"]
    c, s = math.cos(yaw), math.sin(yaw)
    task_to_base = np.array([[c, -s], [s, c]])
    base_pose = model["bodies"][base["id"]]["pose"]
    base_rotation = Rotation.from_quat(base_pose["quaternion"])
    targets = []
    for target in spec.get("targets", ()):
        if "positions" not in target:
            continue
        body = bodies[target["body"]]
        name = target.get("point") or target.get("frame")
        if "point" in target:
            xy = body["points"][name]["xy"]
        elif "frame" in target:
            xy = body["frames"][name]["pose"][:2]
        else:
            xy = (0, 0)
        point = [xy[0] * scale, xy[1] * scale, 0.0]
        pose = model["bodies"][body["id"]]["pose"]
        world = Rotation.from_quat(pose["quaternion"]).apply(point) + pose["xyz"]
        height = float(base_rotation.inv().apply(world - base_pose["xyz"])[2])
        positions = (np.asarray(target["positions"]) - [gx, gy]) @ task_to_base * scale
        targets.append(
            {
                "name": f"{body['id']}.{name}" if name else body["id"],
                "base_body": base["id"],
                "tcp": {"body": body["id"], "xyz_m": point},
                "target_positions_m": [[x, y, height] for x, y in positions],
                "planar": True,
            }
        )
    return _preview({"targets": targets}, model)
