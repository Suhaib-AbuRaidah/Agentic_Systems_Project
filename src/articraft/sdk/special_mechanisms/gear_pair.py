"""Prepare planar constraints and finalize external spur gears."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from dataclasses import dataclass

from articraft.sdk._planar_synthesis import (
    SpecificationError,
    transmission_parameters,
    transmission_scalar,
    transmission_value,
)
from articraft.sdk.gears import (
    pitch_diameter,
    spur_center_distance,
    spur_ratio,
    spur_tooth_alignment,
)
from articraft.sdk.special_mechanisms._common import (
    Bounds,
    Scalar,
    composed_residuals,
    fixed_number,
    module_choices,
    named_records,
    pressure_angle,
    scalar_bounds,
    teeth_range,
)


@dataclass(frozen=True)
class Gear:
    joint: str
    radius: Scalar | None
    teeth: tuple[int, int]
    thickness: float | None
    bore: float


@dataclass(frozen=True)
class Pair:
    a: str
    b: str
    ratio: Scalar | None
    spacing: Scalar | None
    phase: float


@dataclass
class GearTask:
    gears: dict[str, Gear]
    pairs: dict[str, Pair]
    radii: dict[str, Scalar]
    modules: list[float]
    pressure_angle: float
    tolerances: dict[str, float]

    def fragment(self, fixed_radii: dict[str, float] | None = None) -> dict:
        records = []
        for name, pair in self.pairs.items():
            record = {
                "id": name,
                "type": "gear",
                "joints": [self.gears[pair.a].joint, self.gears[pair.b].joint],
                "pitch_radius_a": pair.a,
                "pitch_radius_b": pair.b,
                "phase": pair.phase,
            }
            if fixed_radii is None:
                if pair.ratio is not None:
                    record["ratio_bounds"] = list(scalar_bounds(pair.ratio))
                if pair.spacing is not None:
                    record["shaft_spacing_bounds"] = list(scalar_bounds(pair.spacing))
            records.append(record)
        return {
            "pitch_radii": self.radii if fixed_radii is None else fixed_radii,
            "transmissions": records,
        }

    def components(self) -> Iterator[tuple[list[str], list[str]]]:
        neighbors: dict[str, list[tuple[str, str]]] = {name: [] for name in self.gears}
        for name, pair in self.pairs.items():
            neighbors[pair.a].append((pair.b, name))
            neighbors[pair.b].append((pair.a, name))
        seen = set()
        for start in self.gears:
            if start in seen:
                continue
            gears = [start]
            pairs = {}
            seen.add(start)
            for gear in gears:
                for other, name in neighbors[gear]:
                    pairs[name] = None
                    if other not in seen:
                        seen.add(other)
                        gears.append(other)
            yield gears, list(pairs)


def _radius_seed(value: float, lo: float, hi: float, name: str) -> Scalar:
    if hi <= 0 or not all(math.isfinite(x) for x in (value, lo, hi)):
        raise SpecificationError(
            f"Cannot infer a positive pitch radius for {name!r}; give its initial radius"
        )
    if lo <= 0:
        lo = math.ulp(hi)
    if math.isclose(lo, hi, rel_tol=1e-14):
        return min(max(value, lo), hi)
    if not lo <= value <= hi:
        value = (lo + hi) / 2
    return {"value": value, "bounds": [lo, hi]}


def _infer_radii(
    gears: dict[str, Gear], pairs: dict[str, Pair], fixed_module: float | None
) -> dict[str, Scalar]:
    radii = {name: gear.radius for name, gear in gears.items() if gear.radius is not None}
    # Algebra supplies seeds and bounds. Joint placement and motion are solved by PlanarModel.
    while len(radii) < len(gears):
        before = len(radii)
        for pair in pairs.values():
            a, b = pair.a, pair.b
            if a in radii and b in radii:
                continue
            if pair.ratio is not None and pair.spacing is not None:
                gain = -transmission_value(pair.ratio)
                slo, shi = scalar_bounds(pair.spacing)
                rlo, rhi = scalar_bounds(pair.ratio)
                distance = transmission_value(pair.spacing)
                if a not in radii:
                    radii[a] = _radius_seed(
                        distance * gain / (1 + gain),
                        slo * (-rhi) / (1 - rhi),
                        shi * (-rlo) / (1 - rlo),
                        a,
                    )
                if b not in radii:
                    radii[b] = _radius_seed(
                        distance / (1 + gain), slo / (1 - rlo), shi / (1 - rhi), b
                    )
            elif (a in radii) != (b in radii):
                source, target = (a, b) if a in radii else (b, a)
                value, (lo, hi) = transmission_value(radii[source]), scalar_bounds(radii[source])
                if pair.ratio is not None:
                    gain = -transmission_value(pair.ratio)
                    rlo, rhi = scalar_bounds(pair.ratio)
                    if source == a:
                        radii[target] = _radius_seed(value / gain, lo / -rlo, hi / -rhi, target)
                    else:
                        radii[target] = _radius_seed(value * gain, lo * -rhi, hi * -rlo, target)
                elif pair.spacing is not None:
                    slo, shi = scalar_bounds(pair.spacing)
                    radii[target] = _radius_seed(
                        transmission_value(pair.spacing) - value, slo - hi, shi - lo, target
                    )
        if len(radii) == before:
            for name, gear in gears.items():
                if (
                    name not in radii
                    and fixed_module is not None
                    and gear.teeth[0] == gear.teeth[1]
                ):
                    radii[name] = pitch_diameter(fixed_module, gear.teeth[0]) / 2
                    break
        if len(radii) == before:
            missing = ", ".join(name for name in gears if name not in radii)
            raise SpecificationError(
                f"Provide pitch radii or enough pair ratio and spacing data for {missing}"
            )
    return radii


def _read_task(spec: dict) -> GearTask:
    if not isinstance(spec, dict):
        raise SpecificationError("Gear specification must be an object")
    if spec.get("units", "m") != "m":
        raise SpecificationError("Gear tasks use metres")
    tooth_range = teeth_range(spec.get("tooth_count_range", [17, 80]), "tooth_count_range")
    gears = {}
    for name, record in named_records(spec.get("gears"), "gears"):
        joint = record.get("joint")
        if not isinstance(joint, str) or not joint:
            raise SpecificationError(f"Gear {name!r} needs a revolute joint ID")
        teeth = tooth_range
        if "tooth_count" in record:
            count = record["tooth_count"]
            teeth = teeth_range([count, count], f"{name}.tooth_count")
        gears[name] = Gear(
            joint,
            transmission_scalar(record["pitch_radius"], f"{name}.pitch_radius", sign=1)
            if "pitch_radius" in record
            else None,
            teeth,
            fixed_number(record["thickness"], f"{name}.thickness", positive=True)
            if "thickness" in record
            else None,
            fixed_number(record.get("bore_diameter", 0), f"{name}.bore_diameter"),
        )
        if gears[name].bore < 0:
            raise SpecificationError(f"{name}.bore_diameter must be nonnegative")
    pairs = {}
    used = set()
    for name, record in named_records(spec.get("pairs"), "pairs"):
        endpoints = record.get("gears")
        if (
            not isinstance(endpoints, list)
            or len(endpoints) != 2
            or any(not isinstance(gear, str) or gear not in gears for gear in endpoints)
            or gears[endpoints[0]].joint == gears[endpoints[1]].joint
        ):
            raise SpecificationError(f"Pair {name!r} needs two gears on distinct declared joints")
        a, b = endpoints
        used.update((a, b))
        pairs[name] = Pair(
            a,
            b,
            transmission_scalar(record["ratio"], f"{name}.ratio", sign=-1)
            if "ratio" in record
            else None,
            transmission_scalar(record["shaft_spacing"], f"{name}.shaft_spacing", sign=1)
            if "shaft_spacing" in record
            else None,
            fixed_number(record.get("phase", 0), f"{name}.phase"),
        )
    if unused := gears.keys() - used:
        raise SpecificationError(
            f"Every gear must belong to a pair; unused gears: {sorted(unused)}"
        )
    modules = module_choices(spec["modules"]) if "modules" in spec else []
    pressure = pressure_angle(spec.get("pressure_angle", math.radians(20)))
    raw_tolerances = spec.get("tolerances", {})
    if not isinstance(raw_tolerances, dict):
        raise SpecificationError("tolerances must be an object")
    tolerances = {
        name: fixed_number(raw_tolerances.get(name, default), f"tolerances.{name}", positive=True)
        for name, default in (("length", 1e-6), ("ratio", 1e-4), ("angle", 1e-6))
    }
    fixed_module = modules[0] if len(modules) == 1 else None
    return GearTask(
        gears, pairs, _infer_radii(gears, pairs, fixed_module), modules, pressure, tolerances
    )


def prepare_gear_pairs(specification: dict) -> dict:
    """Generate a gear fragment to merge into a planar synthesis task."""
    return {"status": "prepared", "planar_fragment": _read_task(specification).fragment()}


@dataclass(frozen=True)
class SolvedMesh:
    ratio: float
    spacing: float
    coordinates: list[tuple[float, float]]
    distances: list[float]
    centerline: float


def _intersect(a: Bounds, b: Bounds) -> Bounds:
    return max(a[0], b[0]), min(a[1], b[1])


def _with_tolerance(value: Scalar, tolerance: float) -> Bounds:
    lo, hi = scalar_bounds(value)
    return lo - tolerance, hi + tolerance


def _distance_to_bounds(value: float, bounds: Bounds) -> float:
    return max(0.0, bounds[0] - value, value - bounds[1])


def _read_solution(
    task: GearTask, result: dict
) -> tuple[dict[str, float], dict[str, SolvedMesh], dict[str, dict]]:
    if not isinstance(result, dict) or result.get("status") != "success":
        raise SpecificationError("Finalize with a successful planar synthesis result")
    mechanism = result["mechanism"]
    if mechanism.get("units", "m") != "m":
        raise SpecificationError("Gear subtools use planar results in metres")
    records = {record["id"]: record for record in mechanism.get("transmissions", [])}
    source_radii = mechanism.get("pitch_radii", {})
    radii = {}
    for name in task.gears:
        if name not in source_radii:
            raise SpecificationError(f"Planar result is missing prepared pitch radius {name!r}")
        radii[name] = fixed_number(transmission_value(source_radii[name]), name, positive=True)
    joints = {joint["id"]: joint for joint in mechanism["joints"]}
    for gear in task.gears.values():
        if joints.get(gear.joint, {}).get("type") != "revolute":
            raise SpecificationError(f"Planar result is missing revolute joint {gear.joint!r}")
    bodies = {body["id"]: body for body in mechanism["bodies"]}
    motion = result["motion"]
    coordinates = [
        *motion["joint_coordinates"],
        *(p["joint_coordinates"] for p in motion["intermediate"]),
    ]

    def gear_frame(name: str) -> tuple[str, list[float], tuple[float, float]]:
        body, frame = joints[task.gears[name].joint]["b"]
        bx, by, theta = bodies[body]["pose"]
        x, y, _ = bodies[body]["frames"][frame]["pose"]
        c, s = math.cos(theta), math.sin(theta)
        return body, [x, y, theta], (bx + c * x - s * y, by + s * x + c * y)

    frames = {name: gear_frame(name) for name in task.gears}
    mounts = {
        name: {"body": body, "center_xy": data[:2], "body_yaw": data[2]}
        for name, (body, data, _) in frames.items()
    }
    meshes = {}
    for expected in task.fragment()["transmissions"]:
        name = expected["id"]
        record = records.get(name, {})
        for field in ("type", "joints", "pitch_radius_a", "pitch_radius_b", "phase"):
            if record.get(field) != expected[field]:
                raise SpecificationError(
                    f"Planar result does not match prepared gear pair {name!r} ({field})"
                )
        a, b = expected["joints"]
        ratio, _, distance = transmission_parameters(record, pitch_radii=source_radii)
        pair = task.pairs[name]
        x0, y0 = frames[pair.a][2]
        x1, y1 = frames[pair.b][2]
        residuals = [
            *(r[name] for r in motion["transmission_residuals"]),
            *(sample["transmission_residuals"][name] for sample in motion["intermediate"]),
        ]
        meshes[name] = SolvedMesh(
            ratio,
            distance,
            [(q[a], q[b]) for q in coordinates],
            [distance + r["geometry_length_units"] for r in residuals],
            math.atan2(y1 - y0, x1 - x0),
        )
    return radii, meshes, mounts


def _mesh_intervals(
    pair: Pair, mesh: SolvedMesh, tolerances: dict[str, float], *, preserve_motion: bool
) -> tuple[Bounds, Bounds]:
    length, ratio_tol, angle = (tolerances[name] for name in ("length", "ratio", "angle"))
    ratio = _with_tolerance(pair.ratio, ratio_tol) if pair.ratio is not None else (-math.inf, 0.0)
    spacing = _with_tolerance(pair.spacing, length) if pair.spacing is not None else (0.0, math.inf)
    if preserve_motion:
        ratio = _intersect(ratio, _with_tolerance(mesh.ratio, ratio_tol))
        spacing = _intersect(
            spacing,
            (
                max(mesh.spacing, *mesh.distances) - length,
                min(mesh.spacing, *mesh.distances) + length,
            ),
        )
        for qa, qb in mesh.coordinates:
            center = qb - pair.phase
            if abs(qa) > 1e-14:
                ends = ((center - angle) / qa, (center + angle) / qa)
                ratio = _intersect(ratio, (min(ends), max(ends)))
            elif abs(center) > angle:
                ratio = (0.0, -math.inf)
    return ratio, spacing


def _alignment(
    task: GearTask, pair_names: list[str], meshes: dict[str, SolvedMesh], counts: dict[str, int]
) -> tuple[dict[str, float], dict[str, float]]:
    """Index one tooth rotation per gear and measure mesh phase errors around cycles."""
    rotations: dict[str, float] = {}
    signs: dict[str, int] = {}
    pending = list(pair_names)
    while pending:
        for name in list(pending):
            a, b = task.pairs[name].a, task.pairs[name].b
            if rotations and a not in rotations and b not in rotations:
                continue
            ref_a, ref_b = spur_tooth_alignment(counts[b], centerline_angle=meshes[name].centerline)
            ratio = spur_ratio(counts[a], counts[b])
            if b in rotations:
                if a not in rotations:
                    rotations[a] = ref_a + (rotations[b] - ref_b) / ratio
                    signs[a] = -signs[b]
            else:
                rotations.setdefault(a, ref_a)
                signs.setdefault(a, 1)
                rotations[b] = ref_b + ratio * (rotations[a] - ref_a)
                signs[b] = -signs[a]
            pending.remove(name)
    errors = {}
    shift = None
    residuals = {}
    for name in pair_names:
        a, b = task.pairs[name].a, task.pairs[name].b
        ref_a, ref_b = spur_tooth_alignment(counts[b], centerline_angle=meshes[name].centerline)
        phase = (rotations[b] - ref_b) - spur_ratio(counts[a], counts[b]) * (rotations[a] - ref_a)
        residuals[name] = phase * counts[b]
        if shift is None and signs[a] == signs[b]:
            shift = -math.remainder(residuals[name], math.tau) / (signs[a] + signs[b])
    shift = shift or 0.0
    for g in rotations:
        rotations[g] += signs[g] * shift / counts[g]
    for name in pair_names:
        a, b = task.pairs[name].a, task.pairs[name].b
        phase = residuals[name] + (signs[a] + signs[b]) * shift
        errors[name] = abs(math.remainder(phase, math.tau) / counts[b])
    return rotations, errors


def _fit_module(counts: dict[str, int], radii: dict[str, float]) -> float:
    return 2 * sum(n * radii[g] for g, n in counts.items()) / sum(n * n for n in counts.values())


def _choose_counts(
    task: GearTask,
    names: list[str],
    pair_names: list[str],
    radii: dict[str, float],
    meshes: dict[str, SolvedMesh],
    *,
    preserve_motion: bool,
) -> tuple[float, dict[str, int]] | None:
    length = task.tolerances["length"]
    constraints = {g: [] for g in names}
    for name in pair_names:
        pair = task.pairs[name]
        ratio, spacing = _mesh_intervals(
            pair, meshes[name], task.tolerances, preserve_motion=preserve_motion
        )
        constraints[pair.a].append((pair, ratio, spacing))
        constraints[pair.b].append((pair, ratio, spacing))
    intervals = {}
    for g in names:
        radius = task.gears[g].radius
        limit = _with_tolerance(radius, length) if radius is not None else (0.0, math.inf)
        intervals[g] = (
            _intersect(limit, _with_tolerance(radii[g], length)) if preserve_motion else limit
        )
    counts: dict[str, int] = {}

    def visit(index: int, module_range: Bounds) -> tuple[float, dict[str, int]] | None:
        if index == len(names):
            if preserve_motion:
                _, errors = _alignment(task, pair_names, meshes, counts)
                if max(errors.values()) > task.tolerances["angle"]:
                    return None
            ideal = _fit_module(counts, radii)
            lo, hi = module_range
            if task.modules:
                chosen = min(
                    task.modules[bisect_left(task.modules, lo) : bisect_right(task.modules, hi)],
                    key=lambda value: abs(value - ideal),
                )
            else:
                chosen = min(max(ideal, lo), hi)
            return chosen, counts.copy()
        g = names[index]
        gear = task.gears[g]
        rlo, rhi = intervals[g]
        start, end = gear.teeth
        if module_range[1] < math.inf:
            bound = min(end + 1, 2 * max(0.0, rlo) / module_range[1])
            start = max(start, math.ceil(bound - 1e-12))
        if module_range[0] > 0:
            end = math.floor(min(end, 2 * rhi / module_range[0] + 1e-12))
        for n in range(start, end + 1):
            lo = max(2 * rlo / n, math.nextafter(gear.bore / (n - 2.5), math.inf))
            limits = _intersect(module_range, (lo, 2 * rhi / n))
            counts[g] = n
            for pair, ratio, spacing in constraints[g]:
                if pair.a in counts and pair.b in counts:
                    na, nb = counts[pair.a], counts[pair.b]
                    if not ratio[0] <= spur_ratio(na, nb) <= ratio[1]:
                        limits = (1.0, 0.0)
                        break
                    limits = _intersect(
                        limits, (2 * spacing[0] / (na + nb), 2 * spacing[1] / (na + nb))
                    )
            lo, hi = limits
            if lo <= hi and (
                not task.modules or bisect_left(task.modules, lo) < bisect_right(task.modules, hi)
            ):
                solution = visit(index + 1, limits)
                if solution is not None:
                    return solution
            del counts[g]
        return None

    module_range = (task.modules[0], task.modules[-1]) if task.modules else (0.0, math.inf)
    return visit(0, module_range)


def _nearest_counts(
    task: GearTask, names: list[str], radii: dict[str, float]
) -> tuple[float, dict[str, int]] | None:
    # If all admissible combinations miss a tolerance, offer a nearby realizable design.
    # Candidate custom modules come from matching individual optimized pitch radii.
    modules = task.modules or sorted(
        {
            max(2 * radii[g] / n, math.nextafter(task.gears[g].bore / (n - 2.5), math.inf))
            for g in names
            for n in range(task.gears[g].teeth[0], task.gears[g].teeth[1] + 1)
        }
    )
    best = None
    best_error = math.inf
    for seed in modules:
        module = seed
        counts = {}
        for g in names:
            gear = task.gears[g]
            lo, hi = gear.teeth
            minimum = max(lo, math.floor(gear.bore / module + 2.5) + 1)
            if minimum > hi:
                break
            counts[g] = min(hi, max(minimum, round(2 * radii[g] / module)))
        if len(counts) < len(names):
            continue
        if not task.modules:
            module = max(
                _fit_module(counts, radii),
                *(
                    math.nextafter(task.gears[g].bore / (n - 2.5), math.inf)
                    for g, n in counts.items()
                ),
            )
        error = sum((pitch_diameter(module, n) / 2 - radii[g]) ** 2 for g, n in counts.items())
        if error < best_error:
            best, best_error = (module, counts), error
    return best


def finalize_gear_pairs(specification: dict, planar_result: dict) -> dict:
    """Fit realizable spur geometry to a successful planar solve."""
    task = _read_task(specification)
    radii, meshes, mounts = _read_solution(task, planar_result)
    options = planar_result["mechanism"].get("options", {})
    task.tolerances["length"] = min(
        task.tolerances["length"], options.get("closure_tolerance", math.inf)
    )
    task.tolerances["angle"] = min(
        task.tolerances["angle"], options.get("angular_closure_tolerance", math.inf)
    )
    length, ratio_tol, angle = (task.tolerances[name] for name in ("length", "ratio", "angle"))
    fixed_radii = {}
    gears = {}
    pairs = {}
    requirements = []
    repeat = False

    def check_requirement(name: str, value: float, bounds: Bounds, tolerance: float) -> None:
        if _distance_to_bounds(value, bounds) > tolerance:
            requirements.append({"parameter": name, "bounds": list(bounds), "realized": value})

    for names, pair_names in task.components():
        candidate = _choose_counts(task, names, pair_names, radii, meshes, preserve_motion=True)
        if candidate is None:
            candidate = _choose_counts(
                task, names, pair_names, radii, meshes, preserve_motion=False
            )
        if candidate is None:
            candidate = _nearest_counts(task, names, radii)
        if candidate is None:
            return {
                "status": "incompatible",
                "gears": names,
                "reason": "No supplied module and allowed tooth counts accommodate the gear bores.",
            }
        module, counts = candidate
        rotations, phase_errors = _alignment(task, pair_names, meshes, counts)
        for name, teeth in counts.items():
            gear, mount = task.gears[name], mounts[name]
            radius = fixed_radii[name] = pitch_diameter(module, teeth) / 2
            delta = radius - radii[name]
            repeat |= abs(delta) > length
            if gear.radius is not None:
                check_requirement(
                    f"{name}.pitch_radius", radius, scalar_bounds(gear.radius), length
                )
            kwargs = {
                "module": module,
                "tooth_count": teeth,
                "pressure_angle": task.pressure_angle,
                "bore_diameter": gear.bore,
            }
            if gear.thickness is not None:
                kwargs["thickness"] = gear.thickness
            gears[name] = {
                "body": mount["body"],
                "joint": gear.joint,
                "center_xy_m": mount["center_xy"],
                "rotation_rad": math.remainder(
                    rotations[name] - mount["body_yaw"], math.tau / teeth
                ),
                "build_spur_gear": kwargs,
                "pitch_radius_m": radius,
                "pitch_radius_delta_m": delta,
            }
        for name in pair_names:
            pair, mesh = task.pairs[name], meshes[name]
            na, nb = counts[pair.a], counts[pair.b]
            ratio = spur_ratio(na, nb)
            spacing = spur_center_distance(module, na, nb)
            da = max(abs(qb - ratio * qa - pair.phase) for qa, qb in mesh.coordinates)
            ds = max(abs(spacing - distance) for distance in mesh.distances)
            ratio_delta, spacing_delta = ratio - mesh.ratio, spacing - mesh.spacing
            repeat |= (
                abs(ratio_delta) > ratio_tol
                or max(ds, abs(spacing_delta)) > length
                or max(da, phase_errors[name]) > angle
            )
            if pair.ratio is not None:
                check_requirement(f"{name}.ratio", ratio, scalar_bounds(pair.ratio), ratio_tol)
            if pair.spacing is not None:
                check_requirement(
                    f"{name}.shaft_spacing", spacing, scalar_bounds(pair.spacing), length
                )
            qa0, qb0 = mesh.coordinates[0]
            pairs[name] = {
                "gears": [pair.a, pair.b],
                "joints": [task.gears[pair.a].joint, task.gears[pair.b].joint],
                "ratio": ratio,
                "shaft_spacing_m": spacing,
                "phase_rad": pair.phase,
                "rebased_phase_rad": pair.phase + ratio * qa0 - qb0,
                "ratio_delta": ratio_delta,
                "shaft_spacing_delta_m": spacing_delta,
                "max_coordinate_error_rad": da,
                "max_shaft_spacing_error_m": ds,
                "initial_tooth_alignment_error_rad": phase_errors[name],
            }
    composed = composed_residuals(planar_result, fixed_radii, set(task.pairs), task.tolerances)
    repeat |= bool(requirements) or any(not item["within_tolerance"] for item in composed.values())
    return {
        "status": "repeat_planar_synthesis" if repeat else "ready",
        "tolerances": task.tolerances,
        "gears": gears,
        "pairs": pairs,
        "requirement_deviations": requirements,
        "composed_transmissions": composed,
        "realizable_planar_fragment": task.fragment(fixed_radii),
        **({"planar_task_digest": digest} if (digest := planar_result.get("task_digest")) else {}),
    }
