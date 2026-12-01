from __future__ import annotations

import json
import math
from pathlib import Path

from build123d import (
    Align,
    Circle,
    Cylinder,
    Pos,
    Rectangle,
    extrude,
)

from articraft.sdk import Material, RigidBodyAssembly, TestContext, TestReport
from articraft.sdk.planar import apply_planar_joints, planar_motion_states

GROUND = 0.100
CRANK = 0.030
COUPLER = 0.090
ROCKER = 0.070
EYE_RADIUS = 0.0080
BORE_RADIUS = 0.0035
WEB_WIDTH = 0.0100
PLATE_THICKNESS = 0.0040
CRANK_LAYER = 0.0040
ROCKER_LAYER = 0.0040
COUPLER_LAYER = 0.0140
GROUND_LAYER = -0.0140
PIN_RADIUS = BORE_RADIUS

PLANAR_RESULT_PATH = Path("planar_output/b23248fae2f2/result.json")
PLANAR_RESULT = json.loads(PLANAR_RESULT_PATH.read_text(encoding="utf-8"))


def link_plate(length: float, layer: float):
    """Rounded, bored two-eye link with the requested pivot-center spacing."""
    profile = (
        Rectangle(length, WEB_WIDTH, align=(Align.MIN, Align.CENTER))
        + Circle(EYE_RADIUS)
        + Pos(X=length) * Circle(EYE_RADIUS)
        - Circle(BORE_RADIUS)
        - Pos(X=length) * Circle(BORE_RADIUS)
    )
    return Pos(Z=layer - PLATE_THICKNESS / 2) * extrude(profile, amount=PLATE_THICKNESS)


def z_pin(x: float, bottom: float, top: float, radius: float = PIN_RADIUS):
    """A vertical pin stem; its ends deliberately enter the supporting link."""
    return Pos(X=x, Z=bottom) * Cylinder(
        radius,
        top - bottom,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    )


def build_object_model() -> RigidBodyAssembly:
    model = RigidBodyAssembly("four_bar_crank_rocker")

    ground = model.rigid_body("ground")
    ground.add(link_plate(GROUND, GROUND_LAYER), name="ground_rail", material=Material.STEEL)
    # Fixed bearing pins extend from the low ground rail through the crank and rocker eyes.
    ground.add(z_pin(0.0, -0.017, 0.007), name="input_bearing_pin", material=Material.STEEL)
    ground.add(z_pin(GROUND, -0.017, 0.007), name="output_bearing_pin", material=Material.STEEL)

    crank = model.rigid_body("crank")
    crank.add(link_plate(CRANK, CRANK_LAYER), name="link_plate", material=Material.ALUMINUM)
    # The crank's distal pin carries the elevated coupler eye at the moving joint.
    crank.add(z_pin(CRANK, 0.006, 0.018), name="crank_coupler_pin", material=Material.STEEL)

    coupler = model.rigid_body("coupler")
    coupler.add(link_plate(COUPLER, COUPLER_LAYER), name="link_plate", material=Material.ALUMINUM)

    rocker = model.rigid_body("rocker")
    rocker.add(link_plate(ROCKER, ROCKER_LAYER), name="link_plate", material=Material.ALUMINUM)
    rocker.add(z_pin(ROCKER, 0.006, 0.018), name="coupler_rocker_pin", material=Material.STEEL)

    # The synthesis result supplies every revolute pivot, the loop-closing constraint,
    # the grounded root, and the one-input articulation. The four physical joints stay
    # in the graph; only three belong to its spanning-tree articulation.
    apply_planar_joints(model, PLANAR_RESULT)
    return model


object_model = build_object_model()


def _rocker_swing_deg(samples: int = 2400) -> float:
    """Circle-intersection check of the continuous open-crank branch."""
    fixed = (GROUND, 0.0)
    angles: list[float] = []
    for index in range(samples + 1):
        theta = 2.0 * math.pi * index / samples
        bx, by = CRANK * math.cos(theta), CRANK * math.sin(theta)
        vx, vy = fixed[0] - bx, fixed[1] - by
        d = math.hypot(vx, vy)
        along = (COUPLER**2 - ROCKER**2 + d**2) / (2.0 * d)
        height = math.sqrt(max(0.0, COUPLER**2 - along**2))
        ux, uy = vx / d, vy / d
        px, py = -uy, ux
        candidates = (
            (bx + along * ux + height * px, by + along * uy + height * py),
            (bx + along * ux - height * px, by + along * uy - height * py),
        )
        cx, cy = max(candidates, key=lambda point: point[1])
        angles.append(math.atan2(cy, cx - GROUND))
    return math.degrees(max(angles) - min(angles))


def run_tests() -> TestReport:
    ctx = TestContext(object_model, mesh_tolerance=0.00025)
    resolved = object_model.resolve()
    ctx.check("four_bar_is_a_closed_loop", resolved.has_closed_loops, "all four revolute pivots are authored")
    excluded = [item.joint.name for item in resolved.joints if item.exclude_from_articulation]
    ctx.check("one_joint_closes_the_four_bar", len(excluded) == 1, f"loop-closing joint: {excluded}")

    ctx.expect_metric("ground_pivot_spacing", GROUND, minimum=0.0999, maximum=0.1001, unit="m")
    ctx.expect_metric("crank_center_spacing", CRANK, minimum=0.0299, maximum=0.0301, unit="m")
    ctx.expect_metric("coupler_center_spacing", COUPLER, minimum=0.0899, maximum=0.0901, unit="m")
    ctx.expect_metric("rocker_center_spacing", ROCKER, minimum=0.0699, maximum=0.0701, unit="m")
    swing = _rocker_swing_deg()
    ctx.expect_metric(
        "rocker_sweep_per_crank_turn",
        swing,
        minimum=51.7,
        maximum=51.9,
        unit="deg",
        details="dense circle-intersection evaluation of the same open branch",
    )
    ctx.record_metric("crank_input_travel", 2.0 * math.pi, unit="rad")

    # The crank/rocker occupy the lower plate layer and can approach one another;
    # the ground rail lies below the coupler. Check these non-jointed pairs over all
    # synthesized waypoints and substeps rather than just their reference pose.
    for index, state in enumerate(planar_motion_states(object_model, PLANAR_RESULT)):
        with ctx.state(state):
            ctx.expect_no_collision(
                "crank", "rocker",
                shape_a="link_plate", shape_b="link_plate",
                name=f"crank_rocker_clearance_{index:03d}",
            )
            ctx.expect_no_collision(
                "ground", "coupler",
                shape_a="ground_rail", shape_b="link_plate",
                name=f"ground_coupler_clearance_{index:03d}",
            )

    # The three connection pairs are retained by the explicit bearing pins and
    # revolute constraints. Verify representative pin-axis coincidence at rest.
    ctx.expect_coaxial(
        object_model.get_rigid_body("ground").at((0.0, 0.0, 0.0)),
        object_model.get_rigid_body("crank").at((0.0, 0.0, 0.0)),
        axis="z",
        name="ground_crank_pivot_axis_at_origin",
    )
    ctx.expect_coaxial(
        object_model.get_rigid_body("ground").at((GROUND, 0.0, 0.0)),
        object_model.get_rigid_body("rocker").at((0.0, 0.0, 0.0)),
        axis="z",
        name="rocker_ground_pivot_axis_at_output",
    )

    ctx.attach_artifact(
        "qa/previews/four_bar_overview.png",
        name="four-bar overview",
        caption="Ground rail, separated link layers, bearing pins, and the assembled linkage.",
    )
    ctx.attach_artifact(
        "qa/previews/four_bar_motion.png",
        name="four-bar crank motion",
        caption="Representative poses across the complete crank revolution and rocker swing.",
    )
    return ctx.report()
