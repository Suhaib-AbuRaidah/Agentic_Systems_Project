"""Inverse synthesis of a sampled external disc cam on a planar joint graph."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points
from shapely.validation import explain_validity

from articraft.sdk._planar_synthesis import (
    PlanarModel,
    SpecificationError,
    as_float_list,
    rot_numpy,
)


def _xy(value: Any, where: str) -> NDArray[np.float64]:
    return np.asarray(as_float_list(value, 2, where), dtype=float)


def _transform_points(xy: NDArray[np.float64], pose: list[float]) -> NDArray[np.float64]:
    """Map points from body-local XY into world XY."""
    return np.asarray(xy, dtype=float) @ rot_numpy(float(pose[2])).T + np.asarray(pose[:2])


def _footprint_local(contact_spec: dict[str, Any]) -> dict[str, Any]:
    """Read a rigid body-local contact footprint."""
    fp = contact_spec.get("footprint")
    if not isinstance(fp, dict):
        raise SpecificationError("Each contact requires a footprint object")
    typ = fp.get("type")
    if typ == "circle":
        center = _xy(fp.get("center", [0, 0]), "cam.contact.footprint.center")
        r = float(fp.get("radius", 0))
        if not math.isfinite(r) or r <= 0:
            raise SpecificationError("Circular contacting footprint radius must be positive")
        return {"type": "circle", "center": center, "radius": r}
    if typ == "polygon":
        v = np.asarray(fp.get("vertices", []), dtype=float)
        if v.ndim != 2 or v.shape[1] != 2 or len(v) < 3 or not np.all(np.isfinite(v)):
            raise SpecificationError("Polygon footprint needs at least 3 finite XY vertices")
        poly = Polygon(v)
        if not poly.is_valid or poly.area <= 0:
            raise SpecificationError(f"Invalid contacting polygon: {explain_validity(poly)}")
        return {"type": "polygon", "vertices": np.asarray(poly.exterior.coords[:-1])}
    if typ == "capsule":
        a = _xy(fp.get("a"), "cam.contact.footprint.a")
        b = _xy(fp.get("b"), "cam.contact.footprint.b")
        r = float(fp.get("radius", 0))
        if not math.isfinite(r) or r <= 0:
            raise SpecificationError("Capsule contact footprint radius must be positive")
        poly = LineString([a, b]).buffer(r, quad_segs=12)
        return {"type": "polygon", "vertices": np.asarray(poly.exterior.coords[:-1])}
    raise SpecificationError("cam.contact.footprint.type must be circle, polygon, or capsule")


def _footprint_in_cam_coords(
    local_fp: dict[str, Any],
    cam_pose: list[float],
    follower_pose: list[float],
    cam_center: NDArray[np.float64],
) -> dict[str, Any]:
    """Return footprint transformed into cam-centered, cam-local coordinates."""
    Rinv = rot_numpy(-float(cam_pose[2]))
    t_c = np.asarray(cam_pose[:2], dtype=float)
    if local_fp["type"] == "circle":
        world = _transform_points(local_fp["center"], follower_pose)
        c = Rinv @ (world - t_c) - cam_center
        return {"type": "circle", "center": c, "radius": local_fp["radius"]}
    world = _transform_points(local_fp["vertices"], follower_pose)
    v = (world - t_c) @ Rinv.T - cam_center
    return {"type": "polygon", "vertices": v}


def _ray_first_hit_polygon(
    directions: NDArray[np.float64], vertices: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Vectorized 2D ray/segment intersections, earliest positive hit per ray."""
    P = np.asarray(vertices, dtype=float)
    nxt = np.roll(P, -1, axis=0)
    edge = nxt - P
    answer = np.full(len(directions), np.inf)
    ux = directions[:, 0]
    uy = directions[:, 1]
    for a, v in zip(P, edge, strict=True):
        denom = ux * v[1] - uy * v[0]
        ok = np.abs(denom) > 1e-12
        div = np.where(ok, denom, 1.0)
        t = (a[0] * v[1] - a[1] * v[0]) / div
        s = (a[0] * uy - a[1] * ux) / div
        valid = ok & (t >= 0) & (s >= -1e-10) & (s <= 1 + 1e-10)
        answer = np.minimum(answer, np.where(valid, t, np.inf))
    return answer


def _ray_first_hit(
    directions: NDArray[np.float64], footprint: dict[str, Any]
) -> NDArray[np.float64]:
    if footprint["type"] == "circle":
        c = footprint["center"]
        r = footprint["radius"]
        B = directions @ c
        disc = B * B - (float(c @ c) - r * r)
        # A ray heading away from the disk must not count.
        valid = (disc >= 0) & (B >= 0)
        d = np.sqrt(np.maximum(0, disc))
        return np.where(valid, np.maximum(0, B - d), np.inf)
    return _ray_first_hit_polygon(directions, footprint["vertices"])


def _shapely_footprint(footprint: dict[str, Any]) -> Polygon:
    if footprint["type"] == "circle":
        return Point(footprint["center"]).buffer(footprint["radius"], quad_segs=32)
    return Polygon(footprint["vertices"])


def _profile_params(cam_spec: dict[str, Any], millimetre: float) -> dict[str, Any]:
    p = cam_spec.get("profile")
    if not isinstance(p, dict):
        raise SpecificationError("Cam synthesis requires a profile object")
    n = p.get("angular_samples", 720)
    if type(n) is not int or not 180 <= n <= 8192:
        raise SpecificationError("cam.profile.angular_samples must be between 180 and 8192")
    sub = p.get("motion_substeps", 4)
    if type(sub) is not int or not 0 <= sub <= 32:
        raise SpecificationError("cam.profile.motion_substeps must be 0..32")
    base = float(p.get("min_radius", 0))
    upper = float(p.get("max_radius", 0))
    if not all(math.isfinite(x) for x in [base, upper]) or not 0 < base < upper:
        raise SpecificationError("Provide 0 < min_radius < max_radius in cam.profile")
    sig = float(p.get("smoothing_sigma_bins", 0))
    if not 0 <= sig <= 12:
        raise SpecificationError("smoothing_sigma_bins must be between 0 and 12")
    contact_tol = float(p.get("contact_tolerance", 0.3 * millimetre))
    penetration_tol = float(p.get("penetration_tolerance", 0.1 * millimetre))
    if (
        not math.isfinite(contact_tol)
        or not math.isfinite(penetration_tol)
        or contact_tol <= 0
        or penetration_tol < 0
    ):
        raise SpecificationError(
            "contact_tolerance must be positive; penetration_tolerance nonnegative"
        )
    inset = float(p.get("numerical_inset", 5.0 * upper * (math.tau / n) ** 2))
    if not math.isfinite(inset) or inset < 0:
        raise SpecificationError("numerical_inset must be nonnegative and finite")
    pressure_limit = p.get("max_pressure_angle_deg")
    if pressure_limit is not None and not 0 <= float(pressure_limit) <= 90:
        raise SpecificationError("max_pressure_angle_deg must be between 0 and 90")
    return {
        "n": n,
        "substeps": sub,
        "min_radius": base,
        "max_radius": upper,
        "smoothing": sig,
        "contact_tolerance": contact_tol,
        "penetration_tolerance": penetration_tol,
        "inset": inset,
        "pressure_limit": float(pressure_limit) if pressure_limit is not None else None,
    }


def _cam_normal_and_curvature(
    radii: NDArray[np.float64], angles: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    step = float(angles[1] - angles[0])
    r = np.asarray(radii)
    rp = (np.roll(r, -1) - np.roll(r, 1)) / (2 * step)
    rpp = (np.roll(r, -1) - 2 * r + np.roll(r, 1)) / (step * step)
    num = r * r + 2 * rp * rp - r * rpp
    curv = num / np.maximum(1e-12, (r * r + rp * rp) ** 1.5)
    # profile XY coordinates with CCW angles; outward normal from tangent.
    dx = rp * np.cos(angles) - r * np.sin(angles)
    dy = rp * np.sin(angles) + r * np.cos(angles)
    den = np.maximum(1e-12, np.hypot(dx, dy))
    normals = np.column_stack((dy / den, -dx / den))
    return normals, curv


def _validate_contact(
    cam_polygon: Polygon,
    data: list[tuple[dict[str, Any], dict[str, Any], str]],
    cam_id: str,
    profile_center: NDArray[np.float64],
    params: dict[str, Any],
    radial_r: NDArray[np.float64],
    angles: NDArray[np.float64],
    millimetre: float,
) -> dict[str, Any]:
    """Numerical non-interference/contact checks for every dense motion station."""
    boundary = cam_polygon.exterior
    signed = []
    penetrations = []
    contact_locations = []
    fposes = []
    cposes = []
    gap_values = []
    for sample, footprint, contact_id in data:
        geo = _shapely_footprint(footprint)
        gap = float(cam_polygon.distance(geo))
        intersect = cam_polygon.intersection(geo)
        area = float(intersect.area)
        # Depth proxy is not a penetration distance for a polygon; area is
        # reported separately and must be kept below a small area tolerance.
        signed.append(gap if area < 1e-12 * millimetre**2 else -math.sqrt(area))
        gap_values.append(gap)
        penetrations.append(area)
        # Determine nearest pair on cam boundary and follower surface.
        cpt, _ = nearest_points(boundary, geo.boundary)
        contact_locations.append([float(cpt.x), float(cpt.y)])
        fposes.append(np.asarray(sample["bodies"][contact_id], dtype=float))
        cposes.append(np.asarray(sample["bodies"][cam_id], dtype=float))
    # Normals and pressure angle estimates are evaluated only when follower
    # contact-point velocity is significant, avoiding false dwell warnings.
    normals, curvature = _cam_normal_and_curvature(radial_r, angles)
    estimate = []
    for i in range(1, len(data) - 1):
        if data[i - 1][2] != data[i][2] or data[i + 1][2] != data[i][2]:
            continue
        if penetrations[i] > 1e-9 * millimetre**2:
            continue
        cam_pose = cposes[i]
        fol_pose = fposes[i]
        p_local = np.asarray(contact_locations[i]) + profile_center
        p_world = _transform_points(p_local, cam_pose)
        point_in_fol = rot_numpy(-fol_pose[2]) @ (p_world - fol_pose[:2])
        dp = (fposes[i + 1][:2] - fposes[i - 1][:2]) / 2
        omega = (fposes[i + 1][2] - fposes[i - 1][2]) / 2
        relative = rot_numpy(fol_pose[2]) @ point_in_fol
        v = dp + omega * np.array([-relative[1], relative[0]])
        if np.linalg.norm(v) < 1e-7 * millimetre:
            continue
        a = math.atan2(contact_locations[i][1], contact_locations[i][0]) % (2 * math.pi)
        j = round(a / (2 * math.pi) * len(angles)) % len(angles)
        n = rot_numpy(cam_pose[2]) @ normals[j]
        cosang = min(1.0, abs(float(n @ v)) / np.linalg.norm(v))
        estimate.append(math.degrees(math.acos(cosang)))
    # Signed profile curvature can be negative for re-entrant contours. These
    # values are diagnostics, not proof of physical contact or machinability.
    nonzero = np.abs(curvature) > 1e-9
    minimum_curv = float(np.min(1 / np.abs(curvature[nonzero]))) if np.any(nonzero) else None
    peak_pressure = max(estimate) if estimate else None
    # tolerance in length units: polygon contact overlap allowable area scales
    # quadratically with penetration length tolerance.
    tol = params["penetration_tolerance"]
    contacts_ok = max(gap_values, default=float("inf")) <= params["contact_tolerance"]
    penetrations_ok = max(penetrations, default=float("inf")) <= tol * tol
    by_body = {}
    for (_, _, body), gap, area in zip(data, gap_values, penetrations, strict=True):
        row = by_body.setdefault(body, {"max_gap": 0.0, "max_overlap_area": 0.0, "sample_count": 0})
        row["max_gap"] = max(row["max_gap"], float(gap))
        row["max_overlap_area"] = max(row["max_overlap_area"], float(area))
        row["sample_count"] += 1
    return {
        "contact_pass": bool(contacts_ok and penetrations_ok),
        "per_partner_contact_validation": by_body,
        "max_contact_gap_length_units": max(gap_values, default=None),
        "mean_contact_gap_length_units": float(np.mean(gap_values)),
        "max_overlap_area_length_units_squared": max(penetrations, default=None),
        "min_signed_clearance_proxy": min(signed, default=None),
        "peak_pressure_angle_degrees_estimate": peak_pressure,
        "pressure_angle_sample_count": len(estimate),
        "min_abs_profile_curvature_radius_length_units_estimate": minimum_curv,
        "reentrant_curvature_fraction": float(np.mean(curvature < 0)),
        "contact_clearances_length_units": [float(x) for x in signed],
        "contact_xy_cam_local": contact_locations,
    }


@dataclass(frozen=True)
class CamProfileSpec:
    body: str
    center: NDArray[np.float64]
    footprints: list[tuple[str, dict[str, Any]]]
    bore: float
    thickness: float
    params: dict[str, Any]


def read_cam_profile(cam: dict[str, Any], millimetre: float) -> CamProfileSpec:
    """Validate a profile request before either synthesis stage."""
    cam_id = cam.get("body")
    contacts = cam.get("contacts")
    if contacts is None:
        contacts = [cam.get("contact")]
    if (
        not isinstance(contacts, list)
        or not contacts
        or any(not isinstance(c, dict) for c in contacts)
    ):
        raise SpecificationError(
            "cam.contacts must be a nonempty array of body/footprint definitions"
        )
    if not isinstance(cam_id, str) or not cam_id:
        raise SpecificationError("Cam requires a body ID")
    for contact in contacts:
        other_id = contact.get("body")
        if not isinstance(other_id, str) or not other_id or other_id == cam_id:
            raise SpecificationError(
                "Every cam.contacts[*].body must name a different body from the cam"
            )
    center = _xy(cam.get("center", [0, 0]), "cam.center")
    contact_fp = [(c["body"], _footprint_local(c)) for c in contacts]
    bore = float(cam.get("bore_radius", 0))
    thickness = float(cam.get("thickness", 8 * millimetre))
    if not math.isfinite(bore) or bore < 0 or not math.isfinite(thickness) or thickness <= 0:
        raise SpecificationError("Cam thickness must be positive and bore_radius nonnegative")
    return CamProfileSpec(
        cam_id, center, contact_fp, bore, thickness, _profile_params(cam, millimetre)
    )


def synthesize_profile(
    cam: CamProfileSpec, kin: dict[str, Any], millimetre: float, contact_count: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct and check one envelope from saved mechanism poses."""
    spec = kin["mechanism"]
    cam_id, center, contact_fp, params = cam.body, cam.center, cam.footprints, cam.params
    motion = kin["motion"]
    detailed = [dict(sample, position=sample["sample"]) for sample in motion["body_poses"]]
    detailed.extend(
        dict(sample, position=sample["interval"] + sample["fraction"])
        for sample in motion["intermediate"]
    )
    detailed.sort(key=lambda sample: sample["position"])
    continuation = {
        "driver_source": kin["validation"].get("continuation_driver_source"),
        "sample_count": len(detailed),
        "failures": kin["validation"].get("continuation_failures", []),
    }
    angles = np.linspace(0, 2 * math.pi, params["n"], endpoint=False)
    directions = np.column_stack([np.cos(angles), np.sin(angles)])
    maximum = np.full(len(angles), np.inf)
    footprints = []
    origin_contacts = []
    for other_id, fp in contact_fp:
        for d in detailed:
            f = _footprint_in_cam_coords(fp, d["bodies"][cam_id], d["bodies"][other_id], center)
            origin_shape = _shapely_footprint(f)
            if origin_shape.covers(Point(0, 0)):
                origin_contacts.append({"body": other_id, "sample_position": d["position"]})
            maximum = np.minimum(maximum, _ray_first_hit(directions, f))
            footprints.append((d, f, other_id))
    # No obstacle covers some radial sectors (e.g., partial-cycle synthesis):
    # close those cam sectors at minimum radius, not at an imaginary envelope.
    missing = ~np.isfinite(maximum)
    lower_bad = np.where((maximum < params["min_radius"] - 1e-9 * millimetre) & (~missing))[0]
    clipped = np.minimum(maximum, params["max_radius"])
    r = np.where(missing, params["min_radius"], clipped)
    if params["smoothing"] > 0:
        # Gaussian smoothing only moves the curve INWARD relative to the
        # clearance ceiling, guaranteeing no worse angular-ray interference.
        smoothed = gaussian_filter1d(r, params["smoothing"], mode="wrap")
        r = np.minimum(smoothed, r)
    # Inset the discretized envelope to compensate for straight polygon edges
    # that otherwise cut through an analytic convex follower footprint.
    # Scales quadratically with angular grid spacing; contact verification
    # below rejects any design where the inset loses active contact.
    r = np.maximum(r - params["inset"], params["min_radius"])
    xy = np.column_stack([r * np.cos(angles), r * np.sin(angles)])
    profile_points = xy + center
    polygon = Polygon(xy)
    geometry_ok = bool(polygon.is_valid and polygon.area > 1e-6 * millimetre**2)
    if not geometry_ok:
        note = explain_validity(polygon)
    else:
        note = "valid closed star-shaped polygon under radial discretization"
    bore, thickness = cam.bore, cam.thickness
    min_radius = float(np.min(r))
    bore_ok = bore < min_radius - 1e-6 * millimetre
    contact = (
        _validate_contact(polygon, footprints, cam_id, center, params, r, angles, millimetre)
        if geometry_ok
        else {"contact_pass": False}
    )
    geometric_feasible = geometry_ok and bore_ok and not origin_contacts and len(lower_bad) == 0
    check = bool(geometric_feasible and contact["contact_pass"] and not continuation["failures"])
    # Independent 2D contact constraints remove at most one mobility each.
    # The rank estimate is only advisory, not a full contact Jacobian rank test.
    raw_mobility = kin["validation"]["sampled_mobility_rank_min"]
    cam_bodies = {record["body"] for record in spec["cams"]}
    cam_joints = {
        joint["id"] for joint in spec["joints"] if cam_bodies & {joint["a"][0], joint["b"][0]}
    }
    noncam_drivers = sum(
        "values" in driver and driver["joint"] not in cam_joints
        for driver in spec.get("drivers", [])
    )
    possible_remaining = raw_mobility - contact_count - noncam_drivers
    geometry = {
        "representation": "closed_planar_polyline_disc",
        "coordinates": "body_local_XY",
        "units": spec["units"],
        "cam_body": cam_id,
        "center_local_xy": center.tolist(),
        "profile_xy_local": profile_points.tolist(),
        "profile_radii": r.tolist(),
        "profile_angles_radians": angles.tolist(),
        "thickness": thickness,
        "bore_radius": bore,
        "rotation_axis_local": [float(center[0]), float(center[1]), 0.0, 0.0, 0.0, 1.0],
        "build123d_recipe": "from articraft.sdk.cam import build_cam_solid; solid = build_cam_solid(result)",
        "cad_notes": "Profile is a sampled polyline for CAD reconstruction.",
    }
    validation = {
        "cam_contact_pass": check,
        "profile_polygon_valid": geometry_ok,
        "profile_polygon_validity_note": note,
        "cam_bore_fits": bore_ok,
        "min_profile_radius": min_radius,
        "max_profile_radius": float(np.max(r)),
        "fraction_of_angles_with_no_swept_contact_constraint": float(np.mean(missing)),
        "angles_with_contact_inside_min_radius": len(lower_bad),
        "contact_partner_overlaps_cam_axis_at_motion_samples": bool(origin_contacts),
        "number_of_contact_partners": len(contact_fp),
        "estimated_undriven_mobility_after_contacts": possible_remaining,
        "cam_axis_overlap_sample_positions": origin_contacts[:12],
        "cam_profile_area_length_units_squared": float(polygon.area),
        "contact_tolerance_length_units": params["contact_tolerance"],
        "penetration_tolerance_length_units": params["penetration_tolerance"],
        "dense_motion": continuation,
        "contact": contact,
        "warnings": [],
    }
    if possible_remaining > 1:
        validation["warnings"].append(
            "Contact relationships may leave unactuated degrees of freedom; target trajectory fit does not prove uniquely driven motion"
        )
    if not geometry_ok:
        validation["warnings"].append("Cam profile has self-crossing/invalid polygon")
    if not bore_ok:
        validation["warnings"].append(
            "Specified shaft bore radius exceeds smallest generated radial distance"
        )
    if origin_contacts:
        validation["warnings"].append(
            "Contact partner envelope covers the cam rotation center; cannot create an external radial cam"
        )
    if len(lower_bad):
        validation["warnings"].append(
            "Required contact intrudes into cam.profile.min_radius; adjust initial geometry/bounds"
        )
    if float(np.mean(missing)) > 0.02:
        validation["warnings"].append(
            "Parts of cam perimeter are not constrained by prescribed motion; require more motion coverage or use cautious CAD interpretation"
        )
    if not contact["contact_pass"]:
        validation["warnings"].append(
            "Contact gaps or penetration exceed tolerance; target may be incompatible with a single external cam"
        )
    if continuation["failures"]:
        validation["warnings"].append("Dense continuation violates lower-pair joint closure")
    peak = contact.get("peak_pressure_angle_degrees_estimate")
    limit = params["pressure_limit"]
    if peak is not None and limit is not None and peak > limit:
        validation["warnings"].append("Estimated pressure angle exceeds the specified limit")
        validation["cam_contact_pass"] = False
    return geometry, validation


def synthesize_cam_mechanism(specification: dict[str, Any]) -> dict[str, Any]:
    """Run the legacy standalone workflow with one planar solve."""
    from articraft.sdk.special_mechanisms.cam import (
        finalize_cam_mechanism,
        prepare_cam_mechanism,
        validate_cam_graph,
    )

    if not isinstance(specification, dict) or not isinstance(specification.get("cam"), dict):
        raise SpecificationError("Input requires a cam object and the planar joint graph")
    if not specification.get("targets"):
        raise SpecificationError("Cam synthesis requires at least one motion target")
    units = specification.get("units", "mm")
    if units not in ("m", "mm"):
        raise SpecificationError("Cam synthesis units must be m or mm")
    millimetre = 0.001 if units == "m" else 1.0
    cam_task = {"units": units, "cams": [{**specification["cam"], "id": "cam"}]}
    fragment = prepare_cam_mechanism(cam_task)["planar_fragment"]
    solver = PlanarModel(
        {
            **specification,
            "units": units,
            "geometry_constraints": [
                *specification.get("geometry_constraints", []),
                *fragment["geometry_constraints"],
            ],
        }
    )
    validate_cam_graph(cam_task, solver.spec)
    if solver.bodies[solver.ground]["pose"] != [0, 0, 0]:
        raise SpecificationError("Set the ground pose to [0, 0, 0]")
    options = solver.options
    for name, default in (
        ("trajectory_tolerance", 1.0 * millimetre),
        ("closure_tolerance", 0.001 * millimetre),
        ("driver_tolerance", 0.001 * millimetre),
        ("orientation_tolerance", 0.05),
        ("angular_closure_tolerance", 0.001),
        ("angular_driver_tolerance", 0.001),
    ):
        value = options.setdefault(name, default)
        if not math.isfinite(value) or value <= 0:
            raise SpecificationError(f"{name} must be positive and finite")
    substeps = options.get("verify_substeps", 2)
    if type(substeps) is not int or not 0 <= substeps <= 32:
        raise SpecificationError("verify_substeps must be an integer from 0 to 32")
    options["verify_substeps"] = max(substeps, fragment["options"]["verify_substeps"])
    kin = solver.solve()
    if kin["status"] == "solver_failed":
        return kin
    finalized = finalize_cam_mechanism(cam_task, kin, allow_unverified=True)
    finalized["optimization"]["cam_profile_method"] = finalized["cam_finalization"]["method"]
    finalized["optimization"]["cam_profile_design_parameters"] = len(
        finalized["cam_geometry"]["profile_radii"]
    )
    return finalized
