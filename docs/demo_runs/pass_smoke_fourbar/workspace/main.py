"""A synthesized, full-rotation planar four-bar linkage.

The 120 mm ground span, 40 mm crank, 110 mm coupler, and 90 mm rocker are
kept at exact CAD center distances.  Axial link layers and through-pin details
keep the plates visually distinct while the physical revolute ring preserves
the four-bar constraint graph.
"""
from __future__ import annotations

import json
from pathlib import Path

from build123d import Align, Box, Cylinder, Pos

from articraft.sdk import (
    JointAxis,
    JointDOF,
    Material,
    RigidBodyAssembly,
    TestContext,
    TestReport,
)
from articraft.sdk.planar import apply_planar_joints, planar_motion_states

RESULT_PATH = Path("planar_output/6bc3bb2eb99b/result.json")
RESULT = json.loads(RESULT_PATH.read_text())
MECHANISM = RESULT["mechanism"]
LENGTHS = {"ground": 0.120, "crank": 0.040, "coupler": 0.110, "rocker": 0.090}
BAR_WIDTHS = {"ground": 0.022, "crank": 0.014, "coupler": 0.014, "rocker": 0.014}
PLATE_THICKNESS = 0.006
HOLE_RADIUS = 0.0045
# Radial running clearance keeps captured shafts inside the through-bores at all
# tessellated poses rather than intersecting the moving link plates.
PIN_RADIUS = HOLE_RADIUS - 0.0001
PIN_HEAD_RADIUS = 0.0062
TRACE_POINT = (0.055, 0.018, 0.0)
# Ground is at z=0.  Crank and rocker share a tier; the coupler bridges above
# them, as in a conventional stacked linkage.
LAYERS = {"crank": 0.012, "rocker": 0.012, "coupler": 0.024}


def capsule_link(length: float, width: float, thickness: float):
    """Rounded link plate with exact, through-drilled pivot bores.

    The two end circles are centered at x=0 and x=length, so the pin spacing
    remains the requested center distance regardless of end-lobe diameter.
    """
    radius = width / 2
    plate = (
        Box(length, width, thickness, align=(Align.MIN, Align.CENTER, Align.CENTER))
        + Pos(0, 0, 0) * Cylinder(radius, thickness)
        + Pos(length, 0, 0) * Cylinder(radius, thickness)
    )
    for x in (0.0, length):
        plate -= Pos(x, 0, 0) * Cylinder(HOLE_RADIUS, thickness + 0.004)
    return plate


def pin_with_head(x: float, reach: float):
    """A small shoulder pin, with its head overlapping the host plate.

    Positive reach sends the stem upward from a lower-tier host; negative reach
    sends it downward from the upper coupler to the rocker at the distal pin.
    The stem stays narrower than the link bores, while the shoulder intersects
    the host plate around its bore.
    """
    head_height = 0.0035
    if reach >= 0:
        start_z, end_z, head_center_z = -0.005, reach, -0.0035
    else:
        start_z, end_z, head_center_z = 0.005, reach, 0.0035
    stem = Pos(x, 0, (start_z + end_z) / 2) * Cylinder(
        PIN_RADIUS, abs(end_z - start_z)
    )
    head = Pos(x, 0, head_center_z) * Cylinder(PIN_HEAD_RADIUS, head_height)
    return stem + head


def trace_stylus():
    """Short supported lug places a visible marker at the named coupler point."""
    stem = Pos(0.055, 0.012, 0.001) * Box(0.006, 0.016, 0.003)
    button = Pos(0.055, 0.018, 0.003) * Cylinder(0.0030, 0.003)
    return stem + button


def build_object_model() -> RigidBodyAssembly:
    model = RigidBodyAssembly("four_bar_linkage")

    ground = model.rigid_body("ground")
    ground_plate = capsule_link(LENGTHS["ground"], BAR_WIDTHS["ground"], PLATE_THICKNESS)
    ground.add(ground_plate, name="ground_bar_with_bores", material=Material.STEEL)
    # Two headed pins are integral to the ground member and pass through the
    # crank/rocker clearance bores.
    ground.add(pin_with_head(0.0, 0.018), name="input_pivot_pin", material=Material.STEEL)
    ground.add(pin_with_head(LENGTHS["ground"], 0.018), name="output_pivot_pin", material=Material.STEEL)

    crank = model.rigid_body("crank")
    crank_plate = capsule_link(LENGTHS["crank"], BAR_WIDTHS["crank"], PLATE_THICKNESS)
    crank.add(crank_plate, name="crank_arm", material=Material.ALUMINUM)
    # The connecting pin is retained by the crank shoulder and runs through
    # the coupler's distal clearance bore.
    crank.add(pin_with_head(LENGTHS["crank"], 0.018), name="crank_coupler_pin", material=Material.STEEL)

    coupler = model.rigid_body("coupler")
    coupler_plate = capsule_link(LENGTHS["coupler"], BAR_WIDTHS["coupler"], PLATE_THICKNESS)
    coupler.add(coupler_plate, name="coupler_bar", material=Material.ALUMINUM)
    coupler.add(pin_with_head(LENGTHS["coupler"], -0.018), name="coupler_rocker_pin", material=Material.STEEL)
    coupler.add(trace_stylus(), name="coupler_trace_stylus", material=Material.STEEL)

    rocker = model.rigid_body("rocker")
    rocker_plate = capsule_link(LENGTHS["rocker"], BAR_WIDTHS["rocker"], PLATE_THICKNESS)
    rocker.add(rocker_plate, name="rocker_arm", material=Material.ALUMINUM)

    apply_planar_joints(model, RESULT, layers=LAYERS)
    return model


object_model = build_object_model()
# The synthesis target is also the physical marked point used for the closed-loop
# trajectory verification during compilation.
planar_targets = [object_model.get_rigid_body("coupler").at(TRACE_POINT)]


def run_tests() -> TestReport:
    ctx = TestContext(object_model, mesh_tolerance=0.0005)
    resolved = object_model.resolve()

    ctx.check(
        "four_physical_joints_close_a_four_bar_ring",
        resolved.has_closed_loops and len(resolved.joints) == 4,
        f"closed={resolved.has_closed_loops}, joints={len(resolved.joints)}",
    )
    excluded = [joint.joint.name for joint in resolved.joints if joint.exclude_from_articulation]
    ctx.check(
        "one_closing_joint_remains_physical",
        len(excluded) == 1 and excluded[0] == "rocker_ground",
        f"expected rocker_ground as the one loop closer, got {excluded}",
    )

    # Read the exact solid extents so these span checks measure the constructed
    # center-to-center dimensions, not just the task's constants.
    for name, body, shape_name in (
        ("ground", "ground", "ground_bar_with_bores"),
        ("crank", "crank", "crank_arm"),
        ("coupler", "coupler", "coupler_bar"),
        ("rocker", "rocker", "rocker_arm"),
    ):
        shape = object_model.get_rigid_body(body).shape(shape_name)
        extent_x = shape.bounding_box().size.X
        center_distance = extent_x - BAR_WIDTHS[name]
        expected = LENGTHS[name]
        ctx.expect_metric(
            f"{name}_pivot_center_distance",
            center_distance,
            minimum=expected - 1e-6,
            maximum=expected + 1e-6,
            unit="m",
            details="capsule end bores lie on the specified pivot centers",
        )

    # The saved continuation covers one complete revolution with 5-degree
    # waypoints and additional 1-degree intermediate states. Test every state
    # and every pair of distinct links; the same named check accumulates a
    # failure if any pose collides.
    states = list(planar_motion_states(object_model, RESULT))
    pairs = (
        ("ground", "crank"),
        ("ground", "coupler"),
        ("ground", "rocker"),
        ("crank", "coupler"),
        ("crank", "rocker"),
        ("coupler", "rocker"),
    )
    for index, state in enumerate(states):
        with ctx.state(state):
            for first, second in pairs:
                ctx.expect_no_collision(
                    first,
                    second,
                    name=f"cycle_clearance_{first}_{second}",
                )

    target_points = MECHANISM["targets"][0]["positions"]
    start, finish = target_points[0], target_points[-1]
    closure_error = ((finish[0] - start[0]) ** 2 + (finish[1] - start[1]) ** 2) ** 0.5
    ctx.expect_metric(
        "coupler_point_loop_closure_error",
        closure_error,
        maximum=1e-9,
        unit="m",
        details=f"synthesized 360-degree endpoint discrepancy over {len(target_points)} samples",
    )
    ctx.record_metric("full_cycle_pose_samples", float(len(states)), unit="poses")
    ctx.record_metric("crank_full_turn", 2 * 3.141592653589793, unit="rad")

    ctx.attach_artifact(
        "qa/previews/linkage_overall.png",
        name="four-bar overall",
        caption="Layered link plates, bored pivots, pin heads, and supported coupler trace lug.",
    )
    ctx.attach_artifact(
        "qa/previews/linkage_cycle.png",
        name="four-bar full-cycle views",
        caption="Five crank positions show the full-turn crank motion and loop closure.",
    )
    return ctx.report()
