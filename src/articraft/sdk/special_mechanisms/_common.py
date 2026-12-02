"""Input and solved-motion helpers shared by special-mechanism subtools."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

from articraft.sdk._planar_synthesis import (
    SpecificationError,
    transmission_parameters,
    transmission_scalar,
    transmission_value,
)

Scalar = float | dict
Bounds = tuple[float, float]


def scalar_bounds(value: Scalar) -> Bounds:
    if isinstance(value, dict):
        lo, hi = value["bounds"]
        return lo, hi
    return value, value


def fixed_number(raw: Any, field: str, *, positive: bool = False) -> float:
    if isinstance(raw, dict):
        raise SpecificationError(f"{field} needs a fixed number")
    return transmission_value(transmission_scalar(raw, field, sign=int(positive)))


def named_records(raw: Any, field: str) -> Iterator[tuple[str, dict]]:
    if not isinstance(raw, list) or not raw:
        raise SpecificationError(f"{field} must be a nonempty array")
    seen = set()
    for record in raw:
        name = record.get("id") if isinstance(record, dict) else None
        if not isinstance(name, str) or not name or name.strip() != name or name in seen:
            raise SpecificationError(f"{field} needs unique nonempty IDs")
        seen.add(name)
        yield name, record


def teeth_range(raw: Any, field: str) -> tuple[int, int]:
    if (
        not isinstance(raw, list)
        or len(raw) != 2
        or any(type(count) is not int for count in raw)
        or not 3 <= raw[0] <= raw[1]
    ):
        raise SpecificationError(f"{field} needs ordered integer tooth counts of at least 3")
    return raw[0], raw[1]


def module_choices(raw: Any) -> list[float]:
    if not isinstance(raw, list) or not raw:
        raise SpecificationError("modules must be a nonempty array of positive lengths")
    return sorted({fixed_number(value, "module", positive=True) for value in raw})


def pressure_angle(raw: Any) -> float:
    value = fixed_number(raw, "pressure_angle", positive=True)
    if value >= math.pi / 2:
        raise SpecificationError("pressure_angle must be less than pi/2 radians")
    return value


def solved_motion(result: dict) -> Iterator[tuple[dict, dict, dict]]:
    """Yield body poses, joint coordinates and residuals. The first station is the reference."""
    motion = result["motion"]
    for pose, coordinates, residuals in zip(
        motion["body_poses"],
        motion["joint_coordinates"],
        motion["transmission_residuals"],
        strict=True,
    ):
        yield pose["bodies"], coordinates, residuals
    for sample in motion["intermediate"]:
        yield sample["bodies"], sample["joint_coordinates"], sample["transmission_residuals"]


def composed_residuals(
    result: dict,
    fixed_radii: dict[str, float],
    exclude: set[str],
    tolerances: dict[str, float],
) -> dict:
    """Measure how replacing shared radii affects the other solved transmissions."""
    mechanism = result["mechanism"]
    before = mechanism.get("pitch_radii", {})
    after = before | fixed_radii
    stations = list(solved_motion(result))
    composed = {}
    for record in mechanism["transmissions"]:
        name = record["id"]
        if name in exclude or not any(
            isinstance(record.get(field), str) and record[field] in fixed_radii
            for field in ("pitch_radius", "pitch_radius_a", "pitch_radius_b")
        ):
            continue
        old_ratio, _, old_spacing = transmission_parameters(record, pitch_radii=before)
        ratio, _, spacing = transmission_parameters(record, pitch_radii=after)
        a, _ = record["joints"]
        field = "coordinate_radians" if record["type"] == "gear" else "coordinate_length_units"
        coord_error = max(abs(r[name][field] + (old_ratio - ratio) * q[a]) for _, q, r in stations)
        geometry_error = max(
            abs(r[name]["geometry_length_units"] + old_spacing - spacing) for _, _, r in stations
        )
        tolerance = tolerances["angle" if record["type"] == "gear" else "length"]
        composed[name] = {
            field: coord_error,
            "geometry_length_units": geometry_error,
            "within_tolerance": coord_error <= tolerance and geometry_error <= tolerances["length"],
        }
    return composed
