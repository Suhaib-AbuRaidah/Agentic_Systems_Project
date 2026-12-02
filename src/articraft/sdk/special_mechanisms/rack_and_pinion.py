"""Prepare planar constraints and finalize straight racks with spur pinions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from articraft.sdk._planar_synthesis import (
    SpecificationError,
    as_float_list,
    transmission_scalar,
    transmission_value,
)
from articraft.sdk.gears import rack_pitch_offset, rack_ratio, rack_tooth_alignment
from articraft.sdk.special_mechanisms._common import (
    Bounds,
    Scalar,
    composed_residuals,
    fixed_number,
    module_choices,
    named_records,
    pressure_angle,
    scalar_bounds,
    solved_motion,
    teeth_range,
)


@dataclass(frozen=True)
class Pinion:
    joint: str
    radius: Scalar | None
    teeth: tuple[int, int] | None
    thickness: float | None
    bore: float | None


@dataclass(frozen=True)
class RackPair:
    pinion: str
    joint: str
    side: int
    pitch_line: Scalar
    offset: Scalar
    teeth: int | None
    thickness: float | None
    base_height: float | None
    margin: float | None
    travel: Bounds | None


@dataclass(frozen=True)
class RackTask:
    pinions: dict[str, Pinion]
    pairs: dict[str, RackPair]
    modules: list[float]
    pressure: float | None
    tolerance: float

    def fragment(self, fixed_radii: dict[str, float] | None = None) -> dict:
        return {
            "pitch_radii": (
                {
                    name: pinion.radius
                    for name, pinion in self.pinions.items()
                    if pinion.radius is not None
                }
                if fixed_radii is None
                else fixed_radii
            ),
            "transmissions": [
                {
                    "id": name,
                    "type": "rack_and_pinion",
                    "joints": [self.pinions[pair.pinion].joint, pair.joint],
                    "pitch_radius": pair.pinion,
                    "side": pair.side,
                    "pitch_line_offset": pair.pitch_line,
                    "offset": pair.offset,
                }
                for name, pair in self.pairs.items()
            ],
        }


def _dimension(record: dict, field: str) -> float | None:
    return fixed_number(record[field], field, positive=True) if field in record else None


def _nonnegative(raw: Any, field: str) -> float:
    value = fixed_number(raw, field)
    if value < 0:
        raise SpecificationError(f"{field} must be nonnegative")
    return value


def _read_task(spec: dict) -> RackTask:
    if not isinstance(spec, dict) or spec.get("units", "m") != "m":
        raise SpecificationError("Rack-and-pinion tasks must be objects in metres")
    modules = module_choices(spec["modules"]) if "modules" in spec else []
    default_teeth = (
        teeth_range(spec["tooth_count_range"], "tooth_count_range")
        if "tooth_count_range" in spec
        else None
    )
    pinions = {}
    for name, record in named_records(spec.get("pinions"), "pinions"):
        joint = record.get("joint")
        if not isinstance(joint, str) or not joint:
            raise SpecificationError(f"Pinion {name!r} needs a revolute joint ID")
        count = record.get("tooth_count")
        teeth = (
            teeth_range([count, count], f"{name}.tooth_count")
            if "tooth_count" in record
            else default_teeth
        )
        radius = None
        if "pitch_radius" in record:
            radius = transmission_scalar(record["pitch_radius"], f"{name}.pitch_radius", sign=1)
        elif len(modules) == 1 and teeth is not None and teeth[0] == teeth[1]:
            radius = rack_ratio(modules[0], teeth[0])
        bore = (
            _nonnegative(record["bore_diameter"], "bore_diameter")
            if "bore_diameter" in record
            else None
        )
        pinions[name] = Pinion(joint, radius, teeth, _dimension(record, "thickness"), bore)

    pairs = {}
    for name, record in named_records(spec.get("pairs"), "pairs"):
        pinion, joint = record.get("pinion"), record.get("rack_joint")
        if not isinstance(pinion, str) or pinion not in pinions:
            raise SpecificationError(f"Rack pair {name!r} needs a declared pinion ID")
        if not isinstance(joint, str) or not joint or joint == pinions[pinion].joint:
            raise SpecificationError(f"Rack pair {name!r} needs a distinct prismatic joint ID")
        side, count = record.get("side", 1), record.get("rack_tooth_count")
        if type(side) is not int or side not in (-1, 1):
            raise SpecificationError(f"{name}.side must be -1 or 1")
        if "rack_tooth_count" in record and (type(count) is not int or count < 1):
            raise SpecificationError(f"{name}.rack_tooth_count must be a positive integer")
        travel = None
        if "travel" in record:
            lo, hi = as_float_list(record["travel"], 2, f"{name}.travel")
            if hi < lo:
                raise SpecificationError(f"{name}.travel must be ordered")
            travel = (lo, hi)
        pairs[name] = RackPair(
            pinion,
            joint,
            side,
            transmission_scalar(record.get("pitch_line_offset", 0), f"{name}.pitch_line_offset"),
            transmission_scalar(record.get("offset", 0), f"{name}.offset"),
            count,
            _dimension(record, "rack_thickness"),
            _dimension(record, "base_height"),
            _nonnegative(record["end_margin"], "end_margin") if "end_margin" in record else None,
            travel,
        )
    if unused := pinions.keys() - {pair.pinion for pair in pairs.values()}:
        raise SpecificationError(
            f"Every pinion must belong to a rack pair; unused: {sorted(unused)}"
        )
    pressure = pressure_angle(spec["pressure_angle"]) if "pressure_angle" in spec else None
    tolerance = fixed_number(spec.get("length_tolerance", 1e-6), "length_tolerance", positive=True)
    return RackTask(pinions, pairs, modules, pressure, tolerance)


def prepare_rack_and_pinion(specification: dict) -> dict:
    """Generate a rack fragment to merge with other planar constraints."""
    return {"status": "prepared", "planar_fragment": _read_task(specification).fragment()}


@dataclass(frozen=True)
class Mount:
    body: str
    x: float
    y: float
    yaw: float

    def xy(self, x: float, y: float) -> tuple[float, float]:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.x + c * x - s * y, self.y + s * x + c * y

    def world(self, poses: dict) -> tuple[float, float, float]:
        x, y, yaw = poses[self.body]
        c, s = math.cos(yaw), math.sin(yaw)
        return x + c * self.x - s * self.y, y + s * self.x + c * self.y, yaw + self.yaw


@dataclass(frozen=True)
class Station:
    theta: float
    slide: float
    contact_x: float
    contact_y: float
    relative_yaw: float


@dataclass(frozen=True)
class SolvedRack:
    mount: Mount
    pitch_line: float
    offset: float
    stations: list[Station]
    travel: Bounds
    contact_span: Bounds


def _solved_racks(
    task: RackTask, result: dict
) -> tuple[dict[str, float], dict[str, Mount], dict[str, SolvedRack]]:
    if not isinstance(result, dict) or result.get("status") != "success":
        raise SpecificationError("Finalize with a successful planar or CAM synthesis result")
    mechanism = result["mechanism"]
    if mechanism.get("units", "m") != "m":
        raise SpecificationError("Rack-and-pinion finalization needs a solve in metres")
    joints = {joint["id"]: joint for joint in mechanism["joints"]}
    bodies = {body["id"]: body for body in mechanism["bodies"]}
    records = {record["id"]: record for record in mechanism.get("transmissions", [])}
    source_radii = mechanism.get("pitch_radii", {})
    radii = {}
    pinion_mounts = {}
    racks = {}

    def mount(joint: str, kind: str) -> Mount:
        if joints.get(joint, {}).get("type") != kind:
            raise SpecificationError(f"Planar result is missing {kind} joint {joint!r}")
        body, frame = joints[joint]["b"]
        return Mount(body, *bodies[body]["frames"][frame]["pose"])

    for name, pinion in task.pinions.items():
        if name not in source_radii:
            raise SpecificationError(f"Planar result is missing shared pitch radius {name!r}")
        radii[name] = fixed_number(transmission_value(source_radii[name]), name, positive=True)
        pinion_mounts[name] = mount(pinion.joint, "revolute")

    stations = list(solved_motion(result))
    for expected in task.fragment()["transmissions"]:
        name = expected["id"]
        pair = task.pairs[name]
        record = records.get(name, {})
        for field, value in expected.items():
            if field == "id":
                continue
            actual = record.get(field)
            if isinstance(value, dict) and isinstance(actual, dict):
                matches = actual.get("bounds") == value["bounds"]
            else:
                matches = actual == value
            if not matches:
                raise SpecificationError(
                    f"Planar result does not match prepared rack pair {name!r} ({field})"
                )
        a, b = expected["joints"]
        pinion, rack = pinion_mounts[pair.pinion], mount(b, "prismatic")
        samples = []
        for poses, q, _ in stations:
            px, py, _ = pinion.world(poses)
            rx, ry, yaw = rack.world(poses)
            c, s = math.cos(yaw), math.sin(yaw)
            dx, dy = px - rx, py - ry
            samples.append(
                Station(q[a], q[b], c * dx + s * dy, -s * dx + c * dy, poses[pinion.body][2] - yaw)
            )
        travel = (min(p.slide for p in samples), max(p.slide for p in samples))
        contact = (min(p.contact_x for p in samples), max(p.contact_x for p in samples))
        if pair.travel is not None:
            # Project the requested travel through the observed pinion locations along the guide.
            guide_x = [p.contact_x + p.slide for p in samples]
            travel = (min(travel[0], pair.travel[0]), max(travel[1], pair.travel[1]))
            contact = (
                min(contact[0], min(guide_x) - pair.travel[1]),
                max(contact[1], max(guide_x) - pair.travel[0]),
            )
        racks[name] = SolvedRack(
            rack,
            transmission_value(record["pitch_line_offset"]),
            transmission_value(record["offset"]),
            samples,
            travel,
            contact,
        )
    return radii, pinion_mounts, racks


def _rack_placement(
    pair: RackPair, rack: SolvedRack, module: float, teeth: int, rotation: float
) -> tuple[int, int, float, float]:
    """Return the count, minimum compatible count, axial center and end margin."""
    pitch = math.pi * module
    margin = pitch if pair.margin is None else pair.margin
    lo, hi = rack.contact_span
    mid = (lo + hi) / 2
    reference = rack.stations[0]
    flip = 0.0 if pair.side == 1 else math.pi

    def center(n: int) -> float:
        pinion_angle, shift = rack_tooth_alignment(module, teeth, n)
        relative_angle = math.remainder(
            rotation + reference.relative_yaw - flip - pinion_angle, math.tau / teeth
        )
        phase_x = reference.contact_x + pair.side * (
            shift + rack_ratio(module, teeth) * relative_angle
        )
        return phase_x + pitch * round((mid - phase_x) / pitch)

    def covers(n: int, x: float) -> bool:
        return n * pitch / 2 + 1e-12 >= margin + max(x - lo, hi - x)

    minimum = max(1, math.ceil((hi - lo + 2 * margin) / pitch))
    if not covers(minimum, center(minimum)):
        minimum += 1
    count = minimum if pair.teeth is None else pair.teeth
    return count, minimum, center(count), margin


def _pinion_options(
    name: str, task: RackTask, radius: float, mount: Mount, shared: dict | None, tolerance: float
) -> list[tuple[int, float, float | None, dict]]:
    pinion = task.pinions[name]
    if shared is not None:
        if (
            shared["joint"] != pinion.joint
            or shared["body"] != mount.body
            or (math.dist(shared["center_xy_m"], (mount.x, mount.y)) > tolerance)
        ):
            raise SpecificationError(f"Shared pinion {name!r} differs from its solved gear mount")
        kwargs = dict(shared["build_spur_gear"])
        count, module = kwargs["tooth_count"], kwargs["module"]
        if (pinion.teeth is not None and not pinion.teeth[0] <= count <= pinion.teeth[1]) or (
            task.modules and module not in task.modules
        ):
            raise SpecificationError(
                f"Shared pinion {name!r} has an incompatible tooth count or module"
            )
        for key, expected in (
            ("pressure_angle", task.pressure),
            ("bore_diameter", pinion.bore),
            ("thickness", pinion.thickness),
        ):
            if expected is not None:
                if key in kwargs and not math.isclose(kwargs[key], expected):
                    raise SpecificationError(f"Shared pinion {name!r} has a different {key}")
                kwargs[key] = expected
        return [(count, module, shared["rotation_rad"], kwargs)]

    options = []
    bore = pinion.bore or 0.0
    low, high = pinion.teeth or (17, 80)
    for count in range(low, high + 1):
        minimum_module = bore / (count - 2.5)
        modules = task.modules or [max(2 * radius / count, minimum_module * (1 + 1e-12))]
        for module in modules:
            if bore >= module * (count - 2.5):
                continue
            kwargs = {
                "module": module,
                "tooth_count": count,
                "bore_diameter": bore,
                "pressure_angle": task.pressure if task.pressure is not None else math.radians(20),
            }
            if pinion.thickness is not None:
                kwargs["thickness"] = pinion.thickness
            options.append((count, module, None, kwargs))
    return options


def _report_rack(
    pair: RackPair, rack: SolvedRack, teeth: int, module: float, rotation: float
) -> tuple[dict | None, int]:
    count, minimum, x, margin = _rack_placement(pair, rack, module, teeth, rotation)
    if count < minimum:
        return None, minimum
    ratio = pair.side * rack_ratio(module, teeth)
    height = rack.pitch_line + pair.side * rack_pitch_offset(module, teeth)
    reference = rack.stations[0]
    kwargs = {
        "module": module,
        "tooth_count": count,
        **{
            key: value
            for key, value in (("thickness", pair.thickness), ("base_height", pair.base_height))
            if value is not None
        },
    }
    return {
        "body": rack.mount.body,
        "joint": pair.joint,
        "center_xy_m": list(rack.mount.xy(x, rack.pitch_line)),
        "rotation_rad": rack.mount.yaw + (math.pi if pair.side == -1 else 0),
        "build_gear_rack": kwargs,
        "length_m": count * math.pi * module,
        "travel_range_m": list(rack.travel),
        "contact_span_m": list(rack.contact_span),
        "end_margin_m": margin,
        "ratio_m_per_rad": ratio,
        "offset_m": rack.offset,
        "rebased_offset_m": rack.offset + ratio * reference.theta - reference.slide,
        "pitch_line_offset_m": rack.pitch_line,
        "pinion_axis_offset_m": height,
        "max_coordinate_error_m": max(
            abs(p.slide - ratio * p.theta - rack.offset) for p in rack.stations
        ),
        "max_pitch_line_error_m": max(abs(p.contact_y - height) for p in rack.stations),
        "max_rolling_error_m": max(
            abs(
                p.contact_x
                - reference.contact_x
                + ratio * (p.relative_yaw - reference.relative_yaw)
            )
            for p in rack.stations
        ),
    }, minimum


def _shared_pinions(task: RackTask, result: dict, gear_selection: dict | None) -> dict:
    shared_ids = {
        name
        for name, pinion in task.pinions.items()
        for record in result["mechanism"]["transmissions"]
        if record["type"] == "gear"
        and any(
            record[f"pitch_radius_{side}"] == name and record["joints"][i] == pinion.joint
            for i, side in enumerate(("a", "b"))
        )
    }
    if not shared_ids and gear_selection is None:
        return {}
    if gear_selection is None or gear_selection.get("status") not in {
        "ready",
        "repeat_planar_synthesis",
    }:
        raise SpecificationError(
            "Finalize the shared gear pairs and provide their construction result"
        )
    if (digest := result.get("task_digest")) and gear_selection.get("planar_task_digest") != digest:
        raise SpecificationError("Finalize shared gear pairs against the same synthesis result")
    gears = gear_selection["gears"]
    if missing := shared_ids - gears.keys():
        raise SpecificationError(
            f"Gear-pair construction data is missing shared pinions: {sorted(missing)}"
        )
    return {name: gears[name] for name in task.pinions.keys() & gears.keys()}


def finalize_rack_and_pinion(
    specification: dict, planar_result: dict, gear_selection: dict | None = None
) -> dict:
    """Select common tooth geometry and size racks for the full solved motion."""
    task = _read_task(specification)
    radii, mounts, racks = _solved_racks(task, planar_result)
    options = planar_result["mechanism"].get("options", {})
    tolerance = min(task.tolerance, options.get("closure_tolerance", task.tolerance))
    shared = _shared_pinions(task, planar_result, gear_selection)
    fixed_radii, pinions, pairs = {}, {}, {}
    shared_status = gear_selection["status"] if shared and gear_selection is not None else None
    repeat = shared_status == "repeat_planar_synthesis"
    requirements = []
    for name, pinion in task.pinions.items():
        radius, mount = radii[name], mounts[name]
        names = [pid for pid, pair in task.pairs.items() if pair.pinion == name]
        first_pair, first_rack = task.pairs[names[0]], racks[names[0]]
        bounds = scalar_bounds(pinion.radius) if pinion.radius is not None else (0.0, math.inf)
        best = None
        best_score = (True, True, math.inf)
        minimum_counts = {}
        for count, module, shared_rotation, kwargs in _pinion_options(
            name, task, radius, mount, shared.get(name), tolerance
        ):
            realized = rack_ratio(module, count)
            angle, _ = rack_tooth_alignment(module, count, 1)
            rotation = (
                shared_rotation
                if shared_rotation is not None
                else math.remainder(
                    angle
                    + (math.pi if first_pair.side == -1 else 0)
                    - first_rack.stations[0].relative_yaw,
                    math.tau / count,
                )
            )
            pair_reports = {}
            error = abs(realized - radius)
            violation = max(bounds[0] - realized, realized - bounds[1], 0.0)
            for pid in names:
                report, minimum = _report_rack(task.pairs[pid], racks[pid], count, module, rotation)
                if report is None:
                    minimum_counts[pid] = min(minimum_counts.get(pid, minimum), minimum)
                    break
                report["build_gear_rack"]["pressure_angle"] = kwargs["pressure_angle"]
                report["pinion"] = name
                report["ratio_delta_m_per_rad"] = task.pairs[pid].side * (realized - radius)
                error = max(
                    error,
                    report["max_coordinate_error_m"],
                    report["max_pitch_line_error_m"],
                    report["max_rolling_error_m"],
                )
                pair_reports[pid] = report
            score = (violation > tolerance, error > tolerance, round(error, 15))
            if len(pair_reports) == len(names) and score < best_score:
                best_score, best = score, (realized, rotation, kwargs, pair_reports, error)
        if best is None:
            return {
                "status": "incompatible",
                "pinion": name,
                "minimum_rack_tooth_counts": minimum_counts,
                "reason": "The allowed pinion geometry cannot accommodate the bores or rack travel.",
            }
        realized, rotation, kwargs, pair_reports, error = best
        fixed_radii[name] = realized
        pinions[name] = {
            "body": mount.body,
            "joint": pinion.joint,
            "center_xy_m": [mount.x, mount.y],
            "rotation_rad": rotation,
            "build_spur_gear": kwargs,
            "pitch_radius_m": realized,
            "pitch_radius_delta_m": realized - radius,
        }
        pairs.update(pair_reports)
        repeat |= error > tolerance
        if best_score[0]:
            requirements.append(
                {"parameter": f"{name}.pitch_radius", "bounds": list(bounds), "realized": realized}
            )
    composed = composed_residuals(
        planar_result,
        fixed_radii,
        set(task.pairs),
        {"length": tolerance, "angle": options.get("angular_closure_tolerance", 1e-6)},
    )
    repeat |= bool(requirements) or any(not item["within_tolerance"] for item in composed.values())
    return {
        "status": "repeat_planar_synthesis" if repeat else "ready",
        "length_tolerance_m": tolerance,
        "pinions": pinions,
        "racks": pairs,
        "requirement_deviations": requirements,
        "composed_transmissions": composed,
        **({"shared_gear_status": shared_status} if shared_status is not None else {}),
        "realizable_planar_fragment": task.fragment(fixed_radii),
    }
