"""Build a cam disc from the profile saved by cam synthesis."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from build123d import Circle, Compound, Part, Polygon, Pos, extrude

from articraft.sdk.planar import _metres_per_unit


def build_cam_solid(result: Mapping[str, Any]) -> Part:
    """Extrude an accepted body-local cam profile in metres, including its bore."""
    if result["status"] != "success":
        raise ValueError("Build geometry from a successful cam synthesis result")
    geometry = result["cam_geometry"]
    scale = _metres_per_unit(geometry["units"])
    points = [(x * scale, y * scale) for x, y in geometry["profile_xy_local"]]
    sketch: Compound = Polygon(*points, align=None)
    if bore := geometry["bore_radius"]:
        x, y = geometry["center_local_xy"]
        sketch = sketch - (Pos(x * scale, y * scale) * Circle(bore * scale))
    return extrude(sketch.face(), amount=geometry["thickness"] * scale)
