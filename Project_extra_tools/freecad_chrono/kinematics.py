"""Solve the restored cam mechanism with Chrono position assembly."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pychrono as chrono
from numpy.typing import NDArray

Vector = NDArray[np.float64]
MM = 0.001
INTERVALS = 720
POSITION_TOL_M = 1e-8
ANGLE_TOL_RAD = 1e-8
RANK_TOL = 1e-9
SPLINE_TRANSFER_TOL_MM = 1e-8
MAX_STEP_MM = 1.0


def vector(value: Any, scale: float = 1.0) -> Any:
    return chrono.ChVector3d(*(float(coord) * scale for coord in value))


def array(value: Any) -> Vector:
    return np.array((value.x, value.y, value.z))


def frame(data: dict[str, Any]) -> Any:
    x, y, z, w = data["rotation_xyzw"]
    return chrono.ChFramed(vector(data["position_mm"], MM), chrono.ChQuaterniond(w, x, y, z))


def pose(body: Any) -> Any:
    return chrono.ChFramed(body.GetPos(), body.GetRot())


def axis(frame: Any, direction: tuple[int, int, int] = (0, 0, 1)) -> Vector:
    return array(frame.GetRot().Rotate(vector(direction)))


def native_spline(contact: dict[str, Any]) -> tuple[Any, float]:
    poles = chrono.vector_ChVector3d()
    for pole in contact["poles_mm"]:
        poles.append(vector(pole, MM))
    knots = chrono.ChVectorDynamicd(len(contact["knots"]))
    for index, knot in enumerate(contact["knots"]):
        knots[index] = knot
    line = chrono.ChLineBSpline()
    # Enable periodic nearest-point search first. Setup then restores the
    # saved poles and knots, which SetClosed itself would regenerate.
    line.SetClosed(True)
    line.Setup(contact["degree"], poles, knots)
    reference = np.array(contact["reference_samples_mm"])
    actual = np.array(
        [array(line.Evaluate(i / (len(reference) - 1))) / MM for i in range(len(reference))]
    )
    difference = float(np.max(np.linalg.norm(actual - reference, axis=1)))
    if difference > SPLINE_TRANSFER_TOL_MM:
        raise ValueError(f"PyChrono spline differs from the saved FCStd by {difference:.6g} mm")
    return line, difference


def solve(data: dict[str, Any]) -> tuple[list[dict[str, float]], dict[str, Any]]:
    system = chrono.ChSystemNSC()
    system.SetGravitationalAcceleration(chrono.ChVector3d())
    system.SetSolver(chrono.ChSolverSparseLU())
    bodies = {}
    for name, body_data in data["bodies"].items():
        body = chrono.ChBody()
        initial = frame(body_data["pose"])
        body.SetName(name)
        body.SetFixed(body_data["fixed"])
        body.SetPos(initial.GetPos())
        body.SetRot(initial.GetRot())
        body.EnableCollision(False)
        system.AddBody(body)
        bodies[name] = body

    revolute, prismatic, contact = (
        data[key] for key in ("revolute", "prismatic", "point_on_curve")
    )
    ground, cam, follower = (
        bodies[name] for name in (revolute["parent"], contact["cam"], contact["follower"])
    )
    pivot_parent, pivot_child = frame(revolute["parent_frame"]), frame(revolute["child_frame"])
    slide_parent, slide_child = frame(prismatic["parent_frame"]), frame(prismatic["child_frame"])
    duration, drive_angle = revolute["duration_s"], revolute["drive_angle_rad"]
    if not math.isfinite(duration) or duration <= 0 or not math.isclose(drive_angle, math.tau):
        raise ValueError(
            "The saved cam drive must prescribe one positive turn over a positive duration"
        )

    pivot_world, slide_world = pose(ground) * pivot_parent, pose(ground) * slide_parent
    pivot = array(pivot_world.GetPos())
    normal, guide = axis(pivot_world), axis(slide_world)
    tip = vector(contact["tip_mm"], MM)
    tip_line_origin = array(
        slide_world.TransformPointLocalToParent(slide_child.TransformPointParentToLocal(tip))
    )
    local_normal = axis(pivot_child)
    poles = np.array(contact["poles_mm"]) * MM
    plane_offset = float(np.dot(poles[0] - array(pivot_child.GetPos()), local_normal))
    normal_alignment = np.dot(normal, axis(slide_world, (1, 0, 0)))
    if (
        abs(abs(normal_alignment) - 1) > ANGLE_TOL_RAD
        or max(abs((poles - poles[0]) @ local_normal)) > POSITION_TOL_M
        or abs(np.dot(tip_line_origin - pivot, normal) - plane_offset) > POSITION_TOL_M
    ):
        raise ValueError(
            "The restored guide X axis must be normal to the cam plane and its tip must slide in that plane"
        )
    branch = {"positive": 1, "negative": -1}[contact["branch"]]
    line, transfer_error = native_spline(contact)

    motor = chrono.ChLinkMotorRotationAngle()
    motor.SetName("DrivenRevolute")
    motor.Initialize(cam, ground, True, pivot_child, pivot_parent)
    motor.SetAngleFunction(chrono.ChFunctionRamp(0.0, drive_angle / duration))
    system.AddLink(motor)

    # The spline link fixes both normal directions. Its plane-normal row
    # supplies the omitted guide X row, so the combined mates stay independent.
    slider = chrono.ChLinkMateGeneric(False, True, False, True, True, True)
    slider.SetName("PrismaticWithoutDuplicatePlaneRow")
    slider.Initialize(follower, ground, True, slide_child, slide_parent)
    system.AddLink(slider)

    curve = chrono.ChLinkLockPointSpline()
    curve.SetName("PointOnCurve")
    curve.Initialize(follower, cam, True, chrono.ChFramed(tip, chrono.QUNIT), chrono.ChFramed())
    curve.SetTrajectory(line)
    curve.SetTolerance(1e-10)
    system.AddLink(curve)

    rows: list[dict[str, float]] = []
    residuals: dict[str, float] = {}
    max_redundancies = 0
    solve_count = 0
    min_branch_margin = math.inf
    for index in range(INTERVALS + 1):
        time = duration * index / INTERVALS
        target = drive_angle * index / INTERVALS
        system.SetChTime(time)
        status = system.DoAssembly(chrono.POSITION, 30, 1e-12, 1e-12, 1e-12)
        if status == chrono.ExitFlag_NOT_CONVERGED:
            raise RuntimeError(
                f"Chrono point-on-spline position assembly did not converge at sample {index} ({math.degrees(target):.3f} deg)"
            )
        solve_count += system.GetSolverSolveCount()
        # An already-assembled pose can exit before loading the spline Jacobian.
        system.LoadConstraintJacobians()
        redundant = system.RemoveRedundantConstraints(False, RANK_TOL)
        if redundant:
            raise RuntimeError(
                f"Chrono found {redundant} redundant rows at sample {index} ({math.degrees(target):.3f} deg)"
            )
        max_redundancies = max(max_redundancies, redundant)

        cam_joint, follower_joint = pose(cam) * pivot_child, pose(follower) * slide_child
        cam_x = axis(cam_joint, (1, 0, 0))
        actual_angle = math.atan2(
            np.dot(cam_x, axis(pivot_world, (0, 1, 0))), np.dot(cam_x, axis(pivot_world, (1, 0, 0)))
        )
        tip_global = follower.TransformPointLocalToParent(tip)
        tip_world = array(tip_global)
        local_tip = array(cam.TransformPointParentToLocal(tip_global)) / MM
        slide = float(np.dot(tip_world - tip_line_origin, guide))
        slide_error = array(follower_joint.GetPos()) - array(slide_world.GetPos())
        min_branch_margin = min(min_branch_margin, float(branch * np.dot(tip_world - pivot, guide)))
        error = {
            "revolute_anchor_m": np.linalg.norm(array(cam_joint.GetPos()) - pivot),
            "revolute_axis": np.linalg.norm(axis(cam_joint) - normal),
            "drive_rad": abs(math.remainder(actual_angle - target, math.tau)),
            "prismatic_transverse_m": np.linalg.norm(
                slide_error - np.dot(slide_error, guide) * guide
            ),
            "prismatic_orientation": max(
                np.linalg.norm(axis(follower_joint, direction) - axis(slide_world, direction))
                for direction in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
            ),
        }
        for name, value in error.items():
            if not math.isfinite(value):
                raise RuntimeError(f"Non-finite {name} residual at sample {index}")
            residuals[name] = max(residuals.get(name, 0.0), float(value))
        rows.append(
            {
                "time_s": time,
                "target_cam_deg": math.degrees(target),
                "solved_cam_deg": math.degrees(actual_angle),
                "follower_position_mm": slide / MM,
                "tip_cam_x_mm": float(local_tip[0]),
                "tip_cam_y_mm": float(local_tip[1]),
                "tip_cam_z_mm": float(local_tip[2]),
            }
        )

    dof = system.GetNumCoordsVelLevel()
    bilateral = system.GetNumConstraintsBilateral()
    unilateral = system.GetNumConstraintsUnilateral()
    mate_rows = {
        "driven_revolute": motor.GetNumConstraintsBilateral(),
        "prismatic": slider.GetNumConstraintsBilateral(),
        "point_on_curve": curve.GetNumConstraintsBilateral(),
    }
    duplicate = chrono.ChLinkMateGeneric(True, False, False, False, False, False)
    duplicate.SetName("RedundantGuidePlane")
    duplicate.Initialize(follower, ground, True, slide_child, slide_parent)
    system.AddLink(duplicate)
    duplicate_rows = system.RemoveRedundantConstraints(False, RANK_TOL)

    angles = np.unwrap(np.radians([row["solved_cam_deg"] for row in rows]))
    samples = np.array([row["follower_position_mm"] for row in rows])
    for row, angle, position in zip(rows, angles, samples, strict=True):
        row["solved_cam_deg"] = math.degrees(angle)
        row["follower_displacement_mm"] = float(position - samples[0])

    max_step = float(np.max(np.abs(np.diff(samples))))
    closure = float(abs(samples[-1] - samples[0]))
    checks = {
        "constraint_residuals": all(
            value <= (POSITION_TOL_M if name.endswith("_m") else ANGLE_TOL_RAD)
            for name, value in residuals.items()
        ),
        "spline_transfer": transfer_error <= SPLINE_TRANSFER_TOL_MM,
        "continuous_branch": min_branch_margin > POSITION_TOL_M
        and max_step <= MAX_STEP_MM
        and closure <= POSITION_TOL_M / MM,
        "full_cam_rotation": bool(
            np.all(np.diff(angles) > 0) and abs(angles[-1] - angles[0] - math.tau) <= ANGLE_TOL_RAD
        ),
        "constraint_rank": dof == bilateral == 12
        and unilateral == max_redundancies == 0
        and duplicate_rows == 1,
        "native_linear_solves": solve_count > 0,
    }
    report = {
        "passed": False,  # Set after the independent FCStd profile check.
        "checks": checks,
        "input": data,
        "solver": {
            "method": "ChSystemNSC.DoAssembly(POSITION)",
            "linear_solver": "ChSolverSparseLU",
            "drive": "ChLinkMotorRotationAngle",
            "guide": "ChLinkMateGeneric, with the plane-normal row supplied by the spline link",
            "point_on_curve": "ChLinkLockPointSpline on a ChLineBSpline",
            "sample_count": len(rows),
            "native_linear_solve_count": solve_count,
        },
        "tolerances": {
            "position_m": POSITION_TOL_M,
            "angle_rad": ANGLE_TOL_RAD,
            "rank_qr": RANK_TOL,
            "spline_transfer_mm": SPLINE_TRANSFER_TOL_MM,
            "adjacent_step_mm": MAX_STEP_MM,
        },
        "max_constraint_residuals": residuals,
        "spline_transfer_max_sample_error_mm": transfer_error,
        "redundancy": {
            "active_dof_before_constraints": dof,
            "bilateral_rows": bilateral,
            "unilateral_rows": unilateral,
            "rows_by_mate": mate_rows,
            "maximum_redundant_rows": max_redundancies,
            "restoring_guide_plane_redundant_rows": duplicate_rows,
        },
        "trajectory": {
            "cam_turn_deg": math.degrees(angles[-1] - angles[0]),
            "follower_stroke_mm": float(np.ptp(samples)),
            "max_adjacent_step_mm": max_step,
            "end_to_start_gap_mm": closure,
            "min_selected_branch_margin_mm": min_branch_margin / MM,
        },
    }
    return rows, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recovered", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows, report = solve(json.loads(args.recovered.read_text(encoding="utf-8")))
    (package,) = (Path(sys.prefix) / "conda-meta").glob("pychrono-*.json")
    native_package = json.loads(package.read_text(encoding="utf-8"))
    report["solver"]["pychrono_version"] = native_package["version"]
    report["solver"]["pychrono_build"] = native_package["build"]
    with (args.output / "trajectory.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "validation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
