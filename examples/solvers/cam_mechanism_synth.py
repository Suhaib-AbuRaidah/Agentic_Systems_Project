#!/usr/bin/env python3
"""Run the cam solver: `uv run python examples/solvers/cam_mechanism_synth.py`."""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from articraft.sdk._cam_synthesis import SpecificationError, synthesize_cam_mechanism
from articraft.sdk._planar_synthesis import rot_numpy
from articraft.sdk.cam import build_cam_solid

__all__ = [
    "SpecificationError",
    "build_cam_solid",
    "cam_schema",
    "cam_self_test",
    "example_cam_spec",
    "main",
    "synthesize_cam_mechanism",
]


def cam_schema() -> dict[str, Any]:
    return json.loads(Path(__file__).with_name("cam_mechanism_schema.json").read_text())


def _smooth_step_5(t: float) -> float:
    t = max(0.0, min(1.0, float(t)))
    return 10 * t**3 - 15 * t**4 + 6 * t**5


def _rise_dwell_return(angle: float, lift: float = 10.0) -> float:
    a = float(angle) % (2 * math.pi)
    if a < math.pi:
        return lift * _smooth_step_5(a / math.pi)
    if a < 1.45 * math.pi:
        return lift
    return lift * (1 - _smooth_step_5((a - 1.45 * math.pi) / (0.55 * math.pi)))


def example_cam_spec(kind: str = "translating", samples: int = 64) -> dict[str, Any]:
    """Examples all use the SAME mechanism graph and contact solver code.

    translating: cam and independent vertical prismatic carriage with roller
    oscillating:  cam and pivoted rigid arm with a roller on its distal point
    flat:         cam and vertical carriage with a rectangular contact shoe
    """
    if kind not in ("translating", "oscillating", "flat", "dual"):
        raise ValueError("Example kind must be translating, oscillating, flat, or dual")
    angles = np.linspace(0, 2 * math.pi, int(samples))
    ground = {
        "id": "ground",
        "ground": True,
        "pose": [0, 0, 0],
        "frames": {"cam_pivot": {"pose": [0, 0, 0], "free": []}},
    }
    cam = {"id": "rotor", "pose": [0, 0, 0], "frames": {"shaft": {"pose": [0, 0, 0], "free": []}}}
    contacts = {
        "body": "motion_link",
        "footprint": {"type": "circle", "center": [0, 0], "radius": 6},
    }
    cam_profile = {
        "angular_samples": 720,
        "motion_substeps": 4,
        "min_radius": 18,
        "max_radius": 100,
        "contact_tolerance": 0.35,
        "penetration_tolerance": 0.06,
    }
    if kind in ("translating", "flat", "dual"):
        ground["frames"]["guide"] = {"pose": [0, 0, math.pi / 2], "free": []}
        link = {
            "id": "motion_link",
            "pose": [0, 65, 0],
            "frames": {"guide": {"pose": [0, 0, math.pi / 2], "free": []}},
            "points": {"tool_reference": {"xy": [0, 0], "free": []}},
        }
        targets = []
        for a in angles:
            target_y = 65 + _rise_dwell_return(a, 12)
            targets.append([0, float(target_y)])
        if kind == "flat":
            contacts["footprint"] = {
                "type": "polygon",
                "vertices": [[-22, -4], [22, -4], [22, 0], [-22, 0]],
            }
        if kind == "translating":
            # Demonstrate real dimensional synthesis: the initial ground guide
            # is misplaced by 2 mm and declared a bounded DESIGN VARIABLE.
            ground["frames"]["guide"]["pose"][0] = 2.0
            ground["frames"]["guide"]["free"] = ["x"]
            ground["frames"]["guide"]["bounds"] = {"x": [-3, 3]}
    else:
        ground["frames"]["pivot"] = {"pose": [130, 0, 0], "free": []}
        link = {
            "id": "motion_link",
            "pose": [130, 0, math.pi],
            "frames": {"pivot": {"pose": [0, 0, 0], "free": []}},
            "points": {"tool_reference": {"xy": [70, 0], "free": []}},
        }
        contacts["footprint"] = {"type": "circle", "center": [70, 0], "radius": 7}
        phi = math.pi + 0.14 * np.sin(angles)
        targets = [
            (np.array([130.0, 0.0]) + rot_numpy(t) @ np.array([70.0, 0.0])).tolist() for t in phi
        ]
    joints = [
        {"id": "input", "type": "revolute", "a": ["ground", "cam_pivot"], "b": ["rotor", "shaft"]}
    ]
    if kind in ("translating", "flat", "dual"):
        joints.append(
            {
                "id": "guided",
                "type": "prismatic",
                "a": ["ground", "guide"],
                "b": ["motion_link", "guide"],
            }
        )
    else:
        joints.append(
            {
                "id": "guided",
                "type": "revolute",
                "a": ["ground", "pivot"],
                "b": ["motion_link", "pivot"],
            }
        )
    if kind == "dual":
        # A single cam simultaneously contacts TWO independently guided bodies.
        ground["frames"]["lower_guide"] = {"pose": [0, 0, -math.pi / 2], "free": []}
        second = {
            "id": "second_contact_link",
            "pose": [0, -65, 0],
            "frames": {"guide": {"pose": [0, 0, -math.pi / 2], "free": []}},
            "points": {"tool_reference": {"xy": [0, 0], "free": []}},
        }
        joints.append(
            {
                "id": "second_guided",
                "type": "prismatic",
                "a": ["ground", "lower_guide"],
                "b": ["second_contact_link", "guide"],
            }
        )
        other_path = [[0, -65 - _rise_dwell_return(a + math.pi, 12)] for a in angles]
        bodies = [ground, cam, link, second]
        all_targets = [
            {"body": "motion_link", "point": "tool_reference", "positions": targets},
            {"body": "second_contact_link", "point": "tool_reference", "positions": other_path},
        ]
        contacts = [
            contacts,
            {
                "body": "second_contact_link",
                "footprint": {"type": "circle", "center": [0, 0], "radius": 6},
            },
        ]
    else:
        bodies = [ground, cam, link]
        all_targets = [{"body": "motion_link", "point": "tool_reference", "positions": targets}]
        contacts = [contacts]
    return {
        "units": "mm",
        "bodies": bodies,
        "joints": joints,
        "targets": all_targets,
        "drivers": [{"joint": "input", "values": angles.tolist()}],
        "design": {"mode": "explicit"},
        "options": {
            "max_iter": 400,
            "trajectory_tolerance": 0.2,
            "closure_tolerance": 0.001,
            "verify_substeps": 1,
            "regularization": 1e-8,
            "smoothness": 1e-8,
            "max_step_angle_radians": 0.55,
            "max_step_translation_fraction": 0.55,
        },
        "cam": {
            "body": "rotor",
            "center": [0, 0],
            "thickness": 9,
            "bore_radius": 5,
            "contacts": contacts,
            "profile": cam_profile,
        },
    }


def cam_self_test() -> bool:
    failures = []
    for kind in ("translating", "oscillating", "flat", "dual"):
        try:
            spec = example_cam_spec(kind, 48)
            spec["cam"]["profile"]["angular_samples"] = 512
            spec["cam"]["profile"]["motion_substeps"] = 3
            r = synthesize_cam_mechanism(spec)
            v = r["validation"].get("cam", {})
            report = {
                "example": kind,
                "status": r["status"],
                "path_error": r["validation"]["target_position_max_length_units"],
                "joint_closure_error": r["validation"]["closure_max_length_units"],
                "cam_max_gap": v.get("contact", {}).get("max_contact_gap_length_units"),
                "cam_max_overlap_area": v.get("contact", {}).get(
                    "max_overlap_area_length_units_squared"
                ),
                "cam_profile_valid": v.get("profile_polygon_valid"),
                "contact_pass": v.get("cam_contact_pass"),
            }
            print(json.dumps(report))
            if r["status"] != "success":
                print("  warnings:", v.get("warnings", []), file=sys.stderr)
                failures.append(kind)
        except Exception:
            traceback.print_exc()
            failures.append(kind)
    return not failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--input", help="Path to JSON file, or - for stdin")
    g.add_argument("--schema", action="store_true", help="Print machine-readable JSON Schema")
    g.add_argument(
        "--example",
        choices=["translating", "oscillating", "flat", "dual"],
        help="Print a complete example input (no solver execution)",
    )
    g.add_argument(
        "--demo",
        choices=["translating", "oscillating", "flat", "dual"],
        help="Solve one example and emit complete output JSON",
    )
    g.add_argument("--self-test", action="store_true", help="Run the cam regression examples")
    parser.add_argument("--output", default="-", help="Result JSON output path (default: stdout)")
    parser.add_argument(
        "--step", help="Optional output STEP file of ONLY the cam solid; requires build123d"
    )
    args = parser.parse_args(argv)
    if args.self_test:
        return 0 if cam_self_test() else 1
    if args.schema:
        result = cam_schema()
    elif args.example:
        result = example_cam_spec(args.example)
    else:
        if args.demo:
            spec = example_cam_spec(args.demo)
        else:
            with sys.stdin if args.input == "-" else Path(args.input).open(encoding="utf-8") as f:
                spec = json.load(f)
        try:
            result = synthesize_cam_mechanism(spec)
        except (SpecificationError, ValueError) as exc:
            print(f"Specification error: {exc}", file=sys.stderr)
            return 2
        except Exception as exc:
            print(f"Solver failure: {exc}", file=sys.stderr)
            return 3
    if args.step:
        if result.get("status") != "success":
            print("STEP export requires status==success", file=sys.stderr)
            return 1
        try:
            from build123d import Unit, export_step

            export_step(build_cam_solid(result), args.step, unit=Unit.M)
        except Exception as exc:
            print(f"STEP export failure: {exc}", file=sys.stderr)
            return 4
    encoded = json.dumps(result, indent=2, allow_nan=False)
    if args.output == "-":
        print(encoded)
    else:
        Path(args.output).write_text(encoded + "\n", encoding="utf-8")
        print(f"Wrote {args.output}", file=sys.stderr)
    return int(result.get("status", "success") != "success")


if __name__ == "__main__":
    raise SystemExit(main())
