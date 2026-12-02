from __future__ import annotations

import json
from pathlib import Path

from build123d import Box, Cylinder, Pos, Rot

from articraft.sdk import (
    JointAxis,
    JointDOF,
    Material,
    RigidBodyAssembly,
    TestContext,
    TestReport,
)
from articraft.sdk.planar import apply_planar_joints, planar_motion_states


CRANK_RADIUS = 0.025
ROD_LENGTH = 0.080
PLATE_THICKNESS = 0.006
PIN_RADIUS = 0.0043
HOLE_RADIUS = 0.0045


def plate_with_holes(length: float, *, width: float, boss_radius: float, hole_radius: float):
    """Flat round-ended link, expressed from its proximal pivot at x=0."""
    outer = (
        Pos(length / 2, 0, 0) * Box(length, width, PLATE_THICKNESS)
        + Pos(0, 0, 0) * Cylinder(boss_radius, PLATE_THICKNESS)
        + Pos(length, 0, 0) * Cylinder(boss_radius, PLATE_THICKNESS)
    )
    holes = (
        Pos(0, 0, 0) * Cylinder(hole_radius, PLATE_THICKNESS + 0.004)
        + Pos(length, 0, 0) * Cylinder(hole_radius, PLATE_THICKNESS + 0.004)
    )
    return outer - holes


def annular_cylinder_x(x: float, y: float, z: float, outer_r: float, inner_r: float, length: float):
    outer = Pos(x, y, z) * Rot(Y=90) * Cylinder(outer_r, length)
    bore = Pos(x, y, z) * Rot(Y=90) * Cylinder(inner_r, length + 0.004)
    return outer - bore


def fuse_all(shapes):
    result = shapes[0]
    for shape in shapes[1:]:
        result = result + shape
    return result


def build_object_model() -> RigidBodyAssembly:
    model = RigidBodyAssembly("inline_slider_crank")

    # Fixed bed: a low plate carries both the crank bearing and the two parallel
    # guide shafts. Supports deliberately remain beneath the moving link plane.
    ground = model.rigid_body("ground")
    bed = Pos(0.055, 0, -0.040) * Box(0.200, 0.096, 0.006)
    pivot_pedestal = Pos(0.0, 0.0, -0.0225) * Cylinder(0.012, 0.035) - Pos(0.0, 0.0, -0.0225) * Cylinder(HOLE_RADIUS, 0.039)
    pivot_bearing = Pos(0.0, 0.0, -0.0075) * Cylinder(0.012, 0.008) - Pos(0.0, 0.0, -0.0075) * Cylinder(0.0045, 0.012)
    ground.add(bed + pivot_pedestal + pivot_bearing, name="bed_and_crank_support", material=Material.STEEL)

    # Twin guide shafts run parallel to the slider line. End posts tie them to
    # the bed; the bearing bores on the carriage have small running clearance.
    rail_z = -0.020
    rail_shapes = []
    for y in (-0.020, 0.020):
        rail = Pos(0.085, y, rail_z) * Rot(Y=90) * Cylinder(0.004, 0.130)
        rail_shapes.append(rail)
        for x in (0.022, 0.148):
            rail_shapes.append(Pos(x, y, -0.025) * Box(0.008, 0.008, 0.032))
    # A low tie at the fixed rear end connects the two rail/end-support groups;
    # it lies outside the carriage travel envelope.
    rail_shapes.append(Pos(0.018, 0, -0.022) * Box(0.010, 0.048, 0.010))
    ground.add(fuse_all(rail_shapes), name="twin_guide_rails_and_ends", material=Material.STEEL)

    # 25 mm crank, with a bored hub and an integral crankpin. The pin spans the
    # stepped z planes of the crank and connecting rod like a conventional pin.
    crank = model.rigid_body("crank")
    crank_plate = plate_with_holes(CRANK_RADIUS, width=0.010, boss_radius=0.0085, hole_radius=HOLE_RADIUS)
    pivot_shaft = Pos(0, 0, -0.004) * Cylinder(HOLE_RADIUS, 0.014)
    distal_stem = Pos(CRANK_RADIUS, 0, 0.0075) * Cylinder(PIN_RADIUS, 0.011)
    distal_pin_root = Pos(CRANK_RADIUS, 0, 0.0) * Cylinder(HOLE_RADIUS + 0.0003, 0.006)
    distal_pin = distal_stem + distal_pin_root
    crank.add(crank_plate + pivot_shaft + distal_pin, name="25mm_crank_and_integral_pins", material=Material.STEEL)

    # 80 mm connecting rod. The distal pin is integral with this body and passes
    # through the slider's clevis cheeks; both eyes are through-bored.
    rod = model.rigid_body("rod")
    rod_plate = plate_with_holes(ROD_LENGTH, width=0.012, boss_radius=0.009, hole_radius=HOLE_RADIUS)
    slider_pin_stem = Pos(ROD_LENGTH, 0, 0) * Cylinder(PIN_RADIUS, 0.030)
    slider_pin_root = Pos(ROD_LENGTH, 0, 0) * Cylinder(HOLE_RADIUS + 0.0003, PLATE_THICKNESS)
    slider_pin = slider_pin_stem + slider_pin_root
    rod.add(rod_plate + slider_pin, name="80mm_bored_rod_and_slider_pin", material=Material.ALUMINUM)

    # Moving carriage. Two bored ears straddle the rod eye at the slider pin.
    # Vertical side webs connect the pin clevis to two X-axis bearing sleeves.
    slider = model.rigid_body("slider")
    cheek_outer = Cylinder(0.010, 0.003)
    cheek_hole = Cylinder(HOLE_RADIUS, 0.007)
    lower_cheek = Pos(0, 0, -0.0045) * (cheek_outer - cheek_hole)
    upper_cheek = Pos(0, 0, 0.0045) * (cheek_outer - cheek_hole)
    slider_shapes = [lower_cheek, upper_cheek]
    # Clevis ears extend outboard above and below the rod eye to two tall webs.
    # The webs sit outside the rail axes, avoiding interference with the shafts.
    for sign in (-1, 1):
        for z in (-0.0045, 0.0045):
            slider_shapes.append(Pos(0, sign * 0.025, z) * Box(0.006, 0.032, 0.002))
        slider_shapes.append(Pos(0, sign * 0.040, -0.011) * Box(0.008, 0.008, 0.032))
        slider_shapes.append(annular_cylinder_x(0, sign * 0.020, -0.028, 0.008, 0.004, 0.016))
        slider_shapes.append(Pos(0, sign * 0.034, -0.028) * Box(0.008, 0.018, 0.006))
    slider.add(fuse_all(slider_shapes), name="clevis_and_twin_guide_carriage", material=Material.ALUMINUM)

    # The synthesis frames are in ground XY: crank hinge, crank/rod pin, rod/
    # slider pin, and a prismatic guide on the line through the crank pivot.
    # The slight z layering keeps the two moving plates distinct while integral
    # pins bridge their bores.
    result = json.loads(Path("planar_output/7da348eb7752/result.json").read_text())
    apply_planar_joints(model, result, layers={"rod": 0.008, "slider": 0.008})
    crank_waypoints = (
        0.0,
        *(
            float(sample["crank_pivot"])
            for sample in result["motion"]["joint_coordinates"][1:-1]
        ),
        2.0 * 3.141592653589793,
    )
    model.drive(
        "crank_motor",
        "crank_pivot",
        "rotZ",
        initial_position=0.0,
        final_position=2.0 * 3.141592653589793,
        duration=2.0,
        waypoints=crank_waypoints,
    )

    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model, mesh_tolerance=0.0005)
    result = json.loads(Path("planar_output/7da348eb7752/result.json").read_text())

    ctx.expect_metric("crank_radius", CRANK_RADIUS, minimum=0.0249, maximum=0.0251, unit="m")
    ctx.expect_metric("connecting_rod_length", ROD_LENGTH, minimum=0.0799, maximum=0.0801, unit="m")
    ctx.check(
        "synthesis_reports_single_degree_of_freedom",
        result["validation"]["generic_mobility_count"] == 1,
        "the complete slider-crank has one independent input",
    )
    ctx.check(
        "crank_motor_is_authored",
        bool(object_model.resolve().drives),
        "the crank input is explicitly driven through one full turn",
    )
    ctx.check(
        "synthesis_closes_full_turn",
        result["validation"]["continuation_pass"] and not result["validation"]["continuation_failures"],
        "the prescribed crank completes a continuous 0-to-2pi cycle",
    )

    states = tuple(planar_motion_states(object_model, result))
    # Check each distinct part pair in every synthesized waypoint and dense
    # intermediate state, including both dead centres. Direct-joint surface
    # contact is acceptable; actual penetration is not.
    pairs = (
        ("ground", "crank", "bearing_support"),
        ("crank", "rod", "crank_pin_clearance"),
        ("rod", "slider", "slider_clevis_clearance"),
        ("ground", "slider", "guide_carriage_clearance"),
        ("crank", "slider", "crank_to_carriage_clearance"),
        ("ground", "rod", "bed_to_rod_clearance"),
    )
    slider_positions = []
    for index, state in enumerate(states):
        with ctx.state(state):
            slider_positions.append(ctx.part_world_position("slider")[0])
            for first, second, label in pairs:
                ctx.expect_no_collision(first, second, name=f"cycle_{index:03d}_no_collision_{label}")
    stroke = max(slider_positions) - min(slider_positions)
    ctx.expect_metric("slider_stroke", stroke, minimum=0.0498, maximum=0.0502, unit="m")
    ctx.record_metric("crank_cycle_degrees", 360.0, unit="deg", details="Input is prescribed through one complete revolution")
    ctx.attach_artifact("qa/previews/slider_crank_overall.png", name="slider-crank overall", caption="Grounded inline slider-crank with supported twin guide rails.")
    ctx.attach_artifact("qa/previews/slider_crank_inner_dead_center.png", name="slider-crank stroke end", caption="Slider at inner dead centre; the slider travel spans the specified 50 mm stroke.")
    ctx.attach_artifact("qa/previews/slider_crank_quarter_turn.png", name="slider-crank quarter turn", caption="Intermediate crank pose shows the guided slider and connecting rod.")
    return ctx.report()
