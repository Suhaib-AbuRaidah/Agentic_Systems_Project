"""Prepare and finalize disc cams around a shared planar solve."""

from __future__ import annotations

import copy
import math
from collections import Counter
from dataclasses import dataclass

from articraft.sdk._cam_synthesis import CamProfileSpec, read_cam_profile, synthesize_profile
from articraft.sdk._planar_synthesis import SpecificationError, frame_spec
from articraft.sdk.special_mechanisms._common import named_records


@dataclass(frozen=True)
class CamTask:
    units: str
    millimetre: float
    records: list[dict]
    profiles: dict[str, CamProfileSpec]
    shaft_positions: list[dict]

    @property
    def substeps(self) -> int:
        return max(profile.params["substeps"] for profile in self.profiles.values())

    def validate_graph(self, mechanism: dict) -> None:
        bodies = {body["id"]: body for body in mechanism["bodies"]}
        pivots = {
            tuple(joint[side])
            for joint in mechanism["joints"]
            if joint["type"] == "revolute"
            for side in ("a", "b")
        }
        for cam in self.profiles.values():
            if cam.body not in bodies or bodies[cam.body].get("ground"):
                raise SpecificationError(
                    f"Cam body {cam.body!r} must be a moving body in the joint graph"
                )
            for follower, _ in cam.footprints:
                if follower not in bodies:
                    raise SpecificationError(f"Unknown CAM follower body {follower!r}")
        for constraint in self.shaft_positions:
            ref = (constraint["body"], constraint["frame"])
            if ref not in pivots:
                raise SpecificationError(
                    f"CAM shaft frame {ref[0]}.{ref[1]} must be a revolute joint endpoint"
                )


def _read_task(specification: dict) -> CamTask:
    if not isinstance(specification, dict):
        raise SpecificationError("CAM task must be an object")
    units = specification.get("units", "m")
    if units not in ("m", "mm"):
        raise SpecificationError("CAM synthesis units must be m or mm")
    millimetre = 0.001 if units == "m" else 1.0
    records, profiles, shaft_positions = [], {}, {}
    for name, record in named_records(specification.get("cams"), "cams"):
        cam = read_cam_profile(record, millimetre)
        if "shaft_frame" in record:
            frame = record["shaft_frame"]
            if not isinstance(frame, str) or not frame:
                raise SpecificationError(
                    f"CAM {name!r}.shaft_frame must be a frame name on the cam body"
                )
            key = (cam.body, frame)
            xy = cam.center.tolist()
            if key in shaft_positions and shaft_positions[key]["xy"] != xy:
                raise SpecificationError(
                    f"CAM shaft frame {cam.body}.{frame} has conflicting centers"
                )
            shaft_positions[key] = {
                "type": "frame_position",
                "body": cam.body,
                "frame": frame,
                "xy": xy,
            }
        records.append(copy.deepcopy(record))
        profiles[name] = cam
    return CamTask(units, millimetre, records, profiles, list(shaft_positions.values()))


def prepare_cam_mechanism(specification: dict) -> dict:
    """Return CAM shaft placement constraints and dense sampling requirements."""
    task = _read_task(specification)
    return {
        "status": "prepared",
        "planar_fragment": {
            "units": task.units,
            "cams": task.records,
            "geometry_constraints": task.shaft_positions,
            "options": {"verify_substeps": task.substeps},
        },
        "post_solve_checks": [
            "swept radial envelope",
            "profile and bore feasibility",
            "contact gap and penetration",
            "pressure angle and curvature",
        ],
    }


def validate_cam_graph(specification: dict, mechanism: dict) -> int:
    """Check prepared body and shaft references against the complete planar graph."""
    task = _read_task(specification)
    task.validate_graph(mechanism)
    return task.substeps


def finalize_cam_mechanism(
    specification: dict, planar_result: dict, *, allow_unverified: bool = False
) -> dict:
    """Construct each CAM envelope from the external solve's saved body poses."""
    task = _read_task(specification)
    if not isinstance(planar_result, dict):
        raise SpecificationError("Finalize with a planar synthesis result")
    status = planar_result.get("status")
    if status != "success" and not (allow_unverified and status == "infeasible_or_unverified"):
        raise SpecificationError("Finalize with a successful planar synthesis result")
    mechanism = planar_result["mechanism"]
    if mechanism.get("units", "m") != task.units:
        raise SpecificationError("CAM task and planar result must use the same length units")
    prepared_ids = {record["id"] for record in mechanism.get("cams", ())}
    if prepared_ids and prepared_ids != task.profiles.keys():
        raise SpecificationError("Finalize all CAM IDs from the shared planar result together")
    task.validate_graph(mechanism)
    motion = planar_result["motion"]
    if not allow_unverified:
        intervals = {(item["interval"], item["fraction"]) for item in motion["intermediate"]}
        step_counts = Counter(interval for interval, fraction in intervals if 0 < fraction < 1)
        if any(step_counts[i] < task.substeps for i in range(len(motion["body_poses"]) - 1)):
            raise SpecificationError(
                f"Planar result needs {task.substeps} saved intermediate poses per interval. "
                "Set options.verify_substeps and run planar synthesis again."
            )
        bodies = {body["id"]: body for body in mechanism["bodies"]}
        tolerance = mechanism.get("options", {}).get("closure_tolerance", 0.001 * task.millimetre)
        for constraint in task.shaft_positions:
            body, frame = constraint["body"], constraint["frame"]
            center = frame_spec(bodies[body]["frames"][frame])["pose"][:2]
            if math.dist(center, constraint["xy"]) > tolerance:
                raise SpecificationError(
                    f"Solved CAM shaft frame {body}.{frame} does not match the prepared center"
                )
    result = {
        **planar_result,
        "mechanism": {**mechanism, "units": task.units, "cams": task.records},
        "validation": dict(planar_result["validation"]),
        "optimization": dict(planar_result["optimization"]),
    }
    geometries, validation = {}, {}
    contact_count = sum(len(profile.footprints) for profile in task.profiles.values())
    for name, profile in task.profiles.items():
        geometry, checks = synthesize_profile(profile, result, task.millimetre, contact_count)
        if len(task.profiles) > 1:
            geometry["build123d_recipe"] = f"build_cam_solid(result, cam_id={name!r})"
        geometries[name] = geometry
        validation[name] = checks
    passed = all(check["cam_contact_pass"] for check in validation.values())
    result.update(
        status=status if passed else "infeasible_or_unverified",
        cam_geometries=geometries,
        cam_finalization={
            "method": "radial swept envelope of contact footprints",
            "profile_sample_counts": {
                name: len(geometry["profile_radii"]) for name, geometry in geometries.items()
            },
        },
    )
    result["validation"].update(cams=validation, cam_contact_pass=passed)
    if len(geometries) == 1:
        result["cam_geometry"] = next(iter(geometries.values()))
        result["validation"]["cam"] = next(iter(validation.values()))
        result["mechanism"].setdefault("cam", task.records[0])
    else:
        result.pop("cam_geometry", None)
        result["validation"].pop("cam", None)
        result["mechanism"].pop("cam", None)
    return result
