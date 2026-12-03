"""Read a compiled URDF bundle for the browser's existing tree viewer."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


def _frame(origin: ET.Element | None) -> dict[str, list[float]]:
    return {
        key: [
            float(v) for v in (origin.get(key, "0 0 0") if origin is not None else "0 0 0").split()
        ]
        for key in ("xyz", "rpy")
    }


def read_urdf_version(path: Path, assets: dict[str, Path]) -> dict[str, Any]:
    bundle = path.parent.resolve()
    version = path.stem
    resources: dict[Path, str] = {}

    def resource(filename: str) -> str:
        local = (bundle / filename).resolve()
        if Path(filename).is_absolute() or not local.is_relative_to(bundle) or not local.is_file():
            raise ValueError(f"Invalid or missing URDF asset {filename!r} in {path.name}")
        if local not in resources:
            url = f"/assets/{version}/{len(resources)}"
            resources[local] = url
            assets[url] = local
        return resources[local]

    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"Could not open URDF file: {path}") from exc
    if root.tag != "robot":
        raise ValueError(f"Expected a URDF robot in {path}")
    parts = []
    for link in root.findall("link"):
        name = link.attrib["name"]
        shapes = []
        for index, visual in enumerate(link.findall("visual")):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            rgba = visual.find("material/color")
            tint = rgba.get("rgba", "0.8 0.8 0.8 1") if rgba is not None else "0.8 0.8 0.8 1"
            red, green, blue, alpha = map(float, tint.split())
            image = visual.find("material/texture")
            shapes.append(
                {
                    "usd_name": str(index),
                    "origin": _frame(visual.find("origin")),
                    "scale": list(map(float, mesh.get("scale", "1 1 1").split())),
                    "mesh_url": resource(mesh.attrib["filename"]),
                    "texture_url": resource(image.attrib["filename"])
                    if image is not None
                    else None,
                    "appearance": {
                        "base_color": [red, green, blue],
                        "opacity": alpha,
                        "metallic": 0.0,
                        "roughness": 0.6,
                    },
                }
            )
        parts.append({"name": name, "usd_name": name, "shapes": shapes, "mass": None})

    joints = []
    for joint in root.findall("joint"):
        kind = joint.attrib["type"]
        axis = joint.find("axis")
        limit = joint.find("limit")
        limits = None
        if limit is not None:
            lower = float(limit.get("lower", "0"))
            upper = float(limit.get("upper", "0"))
            if math.isfinite(lower) and math.isfinite(upper):
                limits = {"lower": lower, "upper": upper}
        parent, child = joint.find("parent"), joint.find("child")
        if parent is None or child is None:
            raise ValueError(f"Incomplete URDF joint {joint.attrib['name']!r}")
        joints.append(
            {
                "name": joint.attrib["name"],
                "type": kind,
                "parent": parent.attrib["link"],
                "child": child.attrib["link"],
                "origin": _frame(joint.find("origin")),
                "child_origin": _frame(None),
                "axis": list(map(float, axis.get("xyz", "1 0 0").split()))
                if axis is not None
                else [1, 0, 0],
                "motion_limits": limits,
                "closes_loop": False,
                "previewable": kind in {"fixed", "revolute", "continuous", "prismatic"},
            }
        )
    return {
        "id": version,
        "filename": path.name,
        "format": "urdf",
        "model": {
            "name": root.attrib["name"],
            "parts": parts,
            "articulations": joints,
            "can_pose": all(joint["previewable"] for joint in joints),
            "solver": "tree",
        },
    }
