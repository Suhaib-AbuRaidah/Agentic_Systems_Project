"""Standard external spur gears and straight racks in Articraft units."""

from __future__ import annotations

import math
from operator import index

from build123d import Align, Face, Mode, Pos, Solid, Wire

from articraft.sdk._values import _finite, _non_negative, _positive
from articraft.sdk.errors import ValidationError

__all__ = [
    "build_gear_rack",
    "build_spur_gear",
    "pitch_diameter",
    "rack_pitch_offset",
    "rack_ratio",
    "rack_tooth_alignment",
    "spur_center_distance",
    "spur_ratio",
    "spur_tooth_alignment",
]


def _teeth(tooth_count: int, *, minimum: int = 1) -> int:
    try:
        count = index(tooth_count)
    except TypeError as exc:
        raise ValidationError("tooth_count must be an integer") from exc
    if isinstance(tooth_count, bool) or count < minimum:
        raise ValidationError(f"tooth_count must be an integer of at least {minimum}")
    return count


def _pressure_degrees(angle: float) -> float:
    angle = _positive(angle, "pressure_angle")
    if angle >= math.pi / 2:
        raise ValidationError("pressure_angle must be less than pi/2 radians")
    return math.degrees(angle)


def pitch_diameter(module: float, tooth_count: int) -> float:
    """Return the pitch diameter in metres for a module in metres."""
    return _positive(module, "module") * _teeth(tooth_count)


def spur_center_distance(
    module: float, driver_teeth: int, driven_teeth: int, *, clearance: float = 0.0
) -> float:
    """Return the sum of the pitch radii plus optional extra centre spacing, in metres."""
    return (
        pitch_diameter(module, driver_teeth) + pitch_diameter(module, driven_teeth)
    ) / 2 + _non_negative(clearance, "clearance")


def rack_pitch_offset(module: float, pinion_teeth: int, *, clearance: float = 0.0) -> float:
    """Return the pinion-axis distance from the rack pitch line, in metres."""
    return pitch_diameter(module, pinion_teeth) / 2 + _non_negative(clearance, "clearance")


def spur_ratio(driver_teeth: int, driven_teeth: int) -> float:
    """Return driven radians per driver radian for parallel, same-sign revolute axes."""
    return -_teeth(driver_teeth) / _teeth(driven_teeth)


def rack_ratio(module: float, pinion_teeth: int) -> float:
    """Return metres per radian for a +X rack under a +Z pinion."""
    return pitch_diameter(module, pinion_teeth) / 2


def spur_tooth_alignment(
    driven_teeth: int, *, centerline_angle: float = 0.0
) -> tuple[float, float]:
    """Return driver and driven geometry rotations in radians.

    Measure the centreline from +X to the line from driver to driven, about +Z.
    At these rotations a centred driver tooth faces a driven gap.
    """
    angle = _finite(centerline_angle, "centerline_angle")
    pitch = math.tau / _teeth(driven_teeth)
    return angle, math.remainder(angle + math.pi - pitch / 2, pitch)


def rack_tooth_alignment(module: float, pinion_teeth: int, rack_teeth: int) -> tuple[float, float]:
    """Return pinion geometry rotation (rad) and rack geometry shift along +X (m).

    The pinion is above the rack pitch line at X=0, with the rack teeth pointing +Y.
    """
    angle = math.remainder(-math.pi / 2, math.tau / _teeth(pinion_teeth))
    shift = math.pi * _positive(module, "module") / 2
    return angle, shift if _teeth(rack_teeth) % 2 else 0.0


def _extrude_centered(face: Face, thickness_mm: float) -> Solid:
    solid = Solid.extrude(face, (0, 0, thickness_mm))
    if not solid.is_valid or solid.volume <= 0:
        raise ValidationError("The specified gear profile did not produce a valid solid")
    return Pos(Z=-thickness_mm / 2000) * solid.scale(0.001)


def build_spur_gear(
    *,
    module: float,
    tooth_count: int,
    thickness: float,
    pressure_angle: float = math.radians(20),
    bore_diameter: float = 0.0,
) -> Solid:
    """Build an involute spur solid centred at the origin, with a tooth on +X.

    Dimensions are in metres and the pressure angle is in radians.
    """
    from bd_warehouse.gear import SpurGearPlan

    module_mm = _positive(module, "module") * 1000
    count = _teeth(tooth_count, minimum=3)
    thickness_mm = _positive(thickness, "thickness") * 1000
    bore_mm = _non_negative(bore_diameter, "bore_diameter") * 1000
    pressure = _pressure_degrees(pressure_angle)
    if bore_mm >= module_mm * (count - 2.5):
        raise ValidationError("bore_diameter must be smaller than the root diameter")
    try:
        profile = SpurGearPlan(
            module=module_mm,
            tooth_count=count,
            pressure_angle=pressure,
            align=Align.NONE,
            mode=Mode.PRIVATE,
        ).face()
        if bore_mm:
            profile = profile.make_holes([Wire.make_circle(bore_mm / 2)])
        return _extrude_centered(profile, thickness_mm)
    except (RuntimeError, ValueError) as exc:
        raise ValidationError(f"Could not build spur gear: {exc}") from exc


def build_gear_rack(
    *,
    module: float,
    tooth_count: int,
    thickness: float,
    pressure_angle: float = math.radians(20),
    base_height: float | None = None,
) -> Solid:
    """Build a straight rack along X, with its pitch line at Y=0 and teeth toward +Y.

    Dimensions are in metres and the pressure angle is in radians. Thickness
    is centred about Z=0. Base height is measured below the tooth roots.
    """
    from bd_warehouse.gear import RackGearPlan

    module_mm = _positive(module, "module") * 1000
    count = _teeth(tooth_count)
    thickness_mm = _positive(thickness, "thickness") * 1000
    height_mm = None if base_height is None else _positive(base_height, "base_height") * 1000
    pressure = _pressure_degrees(pressure_angle)
    try:
        profile = RackGearPlan(
            module=module_mm,
            tooth_count=count,
            pressure_angle=pressure,
            base_height=height_mm,
            mode=Mode.PRIVATE,
        ).face()
        return _extrude_centered(profile, thickness_mm)
    except (RuntimeError, ValueError) as exc:
        raise ValidationError(f"Could not build gear rack: {exc}") from exc
