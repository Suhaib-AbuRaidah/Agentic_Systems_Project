from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

from articraft.agent.workspace._synthesis_report import write_synthesis_report


def main(task: Path, output: Path) -> None:
    from articraft.sdk._planar_synthesis import PlanarModel

    raw = task.read_bytes()
    spec = json.loads(raw)
    units = spec.get("units", "m")
    has_cams = "cams" in spec
    solver = PlanarModel(spec)
    if (units != "m" and not (has_cams and units == "mm")) or solver.bodies[solver.ground][
        "pose"
    ] != [0, 0, 0]:
        raise ValueError("Use metres and radians, with the ground pose at [0, 0, 0]")
    if not (has_cams or solver.transmissions) and len(solver.joints) < len(solver.bodies):
        raise ValueError("Planar synthesis requires a closed joint loop or a transmission")
    if (
        solver.K > 200
        or len(solver.bodies) > 20
        or len(solver.joints) + len(solver.transmissions) > 40
    ):
        raise ValueError("At most 200 samples, 20 bodies, and 40 joints and transmissions combined")
    options = solver.options
    options.setdefault("trajectory_tolerance", 1.0 if units == "mm" else 0.001)
    for name in (
        "closure_tolerance",
        "driver_tolerance",
        "angular_closure_tolerance",
        "angular_driver_tolerance",
    ):
        options.setdefault(
            name, 0.001 if units == "mm" and not name.startswith("angular") else 1e-6
        )
    for name in (
        "trajectory_tolerance",
        "orientation_tolerance",
        "closure_tolerance",
        "driver_tolerance",
        "angular_closure_tolerance",
        "angular_driver_tolerance",
    ):
        if name in options and (not math.isfinite(options[name]) or options[name] <= 0):
            raise ValueError(f"{name} must be positive and finite")
    for name, default, limit in (
        ("verify_substeps", 2, 32 if has_cams else 20),
        ("max_iter", 700, 2000),
    ):
        n = options.get(name, default)
        minimum = 0 if has_cams and name == "verify_substeps" else 1
        if type(n) is not int or not minimum <= n <= limit:
            raise ValueError(f"{name} must be an integer from {minimum} to {limit}")
    if has_cams:
        from articraft.sdk.special_mechanisms.cam import validate_cam_graph

        needed = validate_cam_graph(spec, solver.spec)
        options["verify_substeps"] = max(options.get("verify_substeps", 2), needed, 1)
    print(
        f"[trajectory] Solving planar linkage with {len(solver.bodies)} bodies, "
        f"{len(solver.transmissions)} transmissions, "
        f"{len(solver.variables)} design variables, and {solver.K} samples",
        file=sys.stderr,
        flush=True,
    )
    report = solver.solve()
    if task.read_bytes() != raw:
        raise ValueError("Planar task changed during synthesis")
    report["task_digest"] = hashlib.sha256(raw).hexdigest()
    write_synthesis_report(output, report)
    stats = report["optimization"]
    print(
        f"[trajectory] Planar result: {report['status']}, "
        f"{stats.get('iterations', 0)} IPOPT iterations; "
        f"validation={report.get('validation', {})}",
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
