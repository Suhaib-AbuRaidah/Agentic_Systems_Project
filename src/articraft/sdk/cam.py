"""Build a cam disc from the profile saved by cam synthesis."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import shapely
from build123d import Circle, Compound, Edge, Part, Polygon, Pos, extrude
from shapely.geometry import Point
from shapely.geometry import Polygon as Profile

from articraft.sdk.assembly import PhysicsState, RigidBodyAssembly
from articraft.sdk.bodies import RigidBody
from articraft.sdk.frames import BodyFrame
from articraft.sdk.planar import _metres_per_unit, apply_planar_drives


def build_cam_solid(result: Mapping[str, Any], *, cam_id: str | None = None) -> Part:
    """Extrude an accepted body-local cam profile in metres, including its bore."""
    if result["status"] != "success":
        raise ValueError("Build geometry from a successful cam synthesis result")
    geometries = result.get("cam_geometries")
    if cam_id is not None:
        if not geometries or cam_id not in geometries:
            raise ValueError(f"Unknown synthesized CAM {cam_id!r}")
        geometry = geometries[cam_id]
    elif "cam_geometry" in result:
        geometry = result["cam_geometry"]
    else:
        raise ValueError("Select a CAM by ID when building a result with multiple profiles")
    scale = _metres_per_unit(geometry["units"])
    points = _profile_points(geometry)
    sketch: Compound = Polygon(*points, align=None)
    if bore := geometry["bore_radius"]:
        x, y = geometry["center_local_xy"]
        sketch = sketch - (Pos(x * scale, y * scale) * Circle(bore * scale))
    return extrude(sketch.face(), amount=geometry["thickness"] * scale)


def _profile_points(geometry: Mapping[str, Any]) -> list[tuple[float, float]]:
    scale = _metres_per_unit(geometry["units"])
    return [(x * scale, y * scale) for x, y in geometry["profile_xy_local"]]


@dataclass(frozen=True)
class RollerContact:
    cam: str
    centre: BodyFrame
    profile: Profile
    radius: float
    gap_tolerance: float
    penetration_tolerance: float

    def gap(self, state: PhysicsState) -> float:
        local = np.linalg.solve(
            state.matrix(self.cam), state.matrix(cast(RigidBody, self.centre.body))
        )
        x, y, *_ = local @ np.array((*self.centre.xyz, 1))
        point = Point(x, y)
        distance = point.distance(self.profile.boundary)
        return (-distance if self.profile.covers(point) else distance) - self.radius


def apply_cam_motion(
    model: RigidBodyAssembly, result: Mapping[str, Any]
) -> tuple[float, RollerContact]:
    """Add the passive roller path and drive for a single CAM result."""
    if len(result.get("cam_geometries", ())) > 1:
        raise ValueError("Use apply_cam_motions for a result with multiple CAM profiles")
    duration, contacts = apply_cam_motions(model, result)
    return duration, next(iter(contacts.values()))


def apply_cam_motions(
    model: RigidBodyAssembly, result: Mapping[str, Any]
) -> tuple[float, dict[str, RollerContact]]:
    """Add one roller path per CAM and the independent prescribed drives."""
    mechanism = result["mechanism"]
    cams = (
        {spec["id"]: spec for spec in mechanism["cams"]}
        if "cams" in mechanism
        else {"cam": mechanism["cam"]}
    )
    rollers = {}
    for name, cam_spec in cams.items():
        contacts = cam_spec.get("contacts")
        if contacts is None:
            contacts = [cam_spec["contact"]]
        if len(contacts) != 1 or contacts[0]["footprint"]["type"] != "circle":
            raise ValueError("Chrono CAM supports one circular roller footprint per cam")
        rollers[name] = contacts[0]
    validation = result["validation"]
    drives = {driver["joint"] for driver in mechanism.get("drivers", ()) if "values" in driver}
    mobility = len(drives) + len(cams)
    if not drives or {
        validation["sampled_mobility_rank_min"],
        validation["sampled_mobility_rank_max"],
    } != {mobility}:
        raise ValueError(
            "Chrono CAM needs prescribed drives and one free planar coordinate per roller before adding contact"
        )
    if model.mates:
        raise ValueError(
            "Chrono CAM adds the synthesized roller path and supports no additional mates"
        )

    ground = next(body["id"] for body in mechanism["bodies"] if body.get("ground"))
    reachable = drives.copy()
    couplings = [set(item["joints"]) for item in mechanism.get("transmissions", ())]
    while True:
        connected = reachable.union(*(pair for pair in couplings if reachable & pair))
        if connected == reachable:
            break
        reachable = connected

    geometries = (
        result["cam_geometries"] if "cam_geometries" in result else {"cam": result["cam_geometry"]}
    )
    checks = validation["cams"] if "cams" in validation else {"cam": validation["cam"]}
    reference = model.resolve().reference_state
    paths = {}
    for name, geometry in geometries.items():
        cam_name = geometry["cam_body"]
        inputs = [
            joint["id"]
            for joint in mechanism["joints"]
            if joint["type"] == "revolute" and {joint["a"][0], joint["b"][0]} == {ground, cam_name}
        ]
        if len(inputs) != 1:
            raise ValueError(
                "Chrono CAM requires a unique revolute input between each cam and ground"
            )
        if inputs[0] not in reachable:
            raise ValueError(
                f"Chrono CAM shaft {inputs[0]!r} requires a prescribed drive or transmission"
            )
        paths[name] = _cam_contact(
            model, reference, geometry, rollers[name], checks[name], mechanism.get("options", {})
        )
    duration = apply_planar_drives(model, result, passive_contacts=len(paths))
    for name, (contact, cam, curve) in paths.items():
        mate_name = (
            "synthesized_roller_path" if len(paths) == 1 else f"synthesized_roller_path_{name}"
        )
        model.mate(mate_name, "path", contact.centre, cam, curve=curve)
    return duration, {name: contact for name, (contact, _, _) in paths.items()}


def _cam_contact(
    model: RigidBodyAssembly,
    reference: PhysicsState,
    geometry: Mapping[str, Any],
    roller: Mapping[str, Any],
    contact_spec: Mapping[str, Any],
    options: Mapping[str, Any],
) -> tuple[RollerContact, RigidBody, Edge]:
    cam_name = geometry["cam_body"]
    profile = Profile(_profile_points(geometry))
    scale = _metres_per_unit(geometry["units"])
    footprint = roller["footprint"]
    radius = footprint["radius"] * scale
    gap_tolerance = contact_spec["contact_tolerance_length_units"] * scale
    penetration_tolerance = contact_spec["penetration_tolerance_length_units"] * scale
    budget = min(gap_tolerance, options.get("trajectory_tolerance", 0.001) * scale)
    budget = min(budget, penetration_tolerance) if penetration_tolerance else budget

    cam = model.get_rigid_body(cam_name)
    follower = model.get_rigid_body(roller["body"])
    plane = geometry["thickness"] * scale / 2
    relation = np.linalg.solve(reference.matrix(follower), reference.matrix(cam))
    z = float((relation @ (0, 0, plane, 1))[2])
    x, y = footprint.get("center", (0, 0))
    contact = RollerContact(
        cam_name,
        follower.at((x * scale, y * scale, z)),
        profile,
        radius,
        gap_tolerance,
        penetration_tolerance,
    )
    return contact, cam, _roller_path(profile, radius, plane, budget)


def _roller_path(profile: Profile, radius: float, z: float, tolerance: float) -> Edge:
    # Keep the physical rim as synthesized. Round outward offsets trace the roller centre.
    offset = profile.buffer(radius, quad_segs=32)
    if offset.geom_type != "Polygon" or offset.interiors or not offset.is_valid:
        raise ValueError("The CAM roller offset must have one simple exterior boundary")
    for count in (180, 360, 720, 1440):
        xy = shapely.get_coordinates(
            shapely.line_interpolate_point(
                offset.exterior, np.arange(count) / count, normalized=True
            )
        )
        curve = Edge.make_spline([(x, y, z) for x, y in xy], periodic=True, tol=1e-9)
        adaptor = curve.geom_adaptor()
        stations = np.linspace(adaptor.FirstParameter(), adaptor.LastParameter(), count * 8)
        sampled = np.array([adaptor.Value(u).Coord()[:2] for u in stations])
        points = shapely.points(sampled)
        gap = shapely.distance(profile, points) - radius
        if np.max(np.abs(gap)) <= tolerance:
            return curve
    raise ValueError(f"Cannot represent the CAM roller offset within {tolerance:.6g} m")
