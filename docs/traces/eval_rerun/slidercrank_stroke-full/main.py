from __future__ import annotations

import json
from pathlib import Path

from build123d import Box, Circle, Cylinder, Pos, Rectangle, extrude

from articraft.sdk import (
    Material,
    RigidBodyAssembly,
    TestContext,
    TestReport,
)
from articraft.sdk.planar import apply_planar_joints, planar_motion_states

CRANK_RADIUS = 0.025
ROD_LENGTH = 0.080
STROKE = 2.0 * CRANK_RADIUS

# The optimized dimensions and motion are retained as the source of the closed-loop
# joint graph, rather than approximating the connecting-rod and slider coordinates.
_RESULT_PATH = Path("planar_output/c5af28c16c91/result.json")
if not _RESULT_PATH.exists():
    _candidates = sorted(Path("planar_output").glob("*/result.json"))
    if not _candidates:
        raise FileNotFoundError("Planar synthesis result is missing")
    _RESULT_PATH = _candidates[-1]
PLANAR_RESULT = json.loads(_RESULT_PATH.read_text())


def flat_link(length: float, eye_radius: float, bore_radius: float,
              web_width: float, thickness: float):
    """Extruded center-to-center link with two true through-bores."""
    profile = (
        Circle(eye_radius)
        + Pos(X=length) * Circle(eye_radius)
        + Pos(X=length / 2.0) * Rectangle(length, web_width)
        - Circle(bore_radius)
        - Pos(X=length) * Circle(bore_radius)
    )
    return extrude(profile, amount=thickness)


def slider_plate(thickness: float):
    """Carriage plate with an integral eye and an accurately cut pin bore."""
    profile = (
        Rectangle(0.030, 0.020)
        + Circle(0.008)
        - Circle(0.0035)
    )
    return extrude(profile, amount=thickness)


def build_object_model() -> RigidBodyAssembly:
    model = RigidBodyAssembly("inline_slider_crank")

    # Fixed bed, crank bearing, twin guide bars, and four rail pedestals form one
    # connected frame. The guide centerline and crank shaft are both on Y=0.
    ground = model.rigid_body("ground")
    frame = ground
    frame.add(
        Pos(X=0.045, Z=-0.015) * Box(0.178, 0.080, 0.006),
        name="bed_plate",
        material=Material.STEEL,
    )
    frame.add(
        Pos(Z=-0.0025) * Cylinder(0.009, 0.020),
        name="crank_bearing_housing",
        material=Material.STEEL,
    )
    frame.add(
        Pos(Z=0.0075) * Cylinder(0.0025, 0.023),
        name="fixed_crank_shaft",
        material=Material.STEEL,
    )

    rail_x = 0.078
    rail_length = 0.112
    rail_z = 0.0035
    for side, y in (("left", -0.012), ("right", 0.012)):
        frame.add(
            Pos(X=rail_x, Y=y, Z=rail_z) * Box(rail_length, 0.005, 0.004),
            name=f"guide_rail_{side}",
            material=Material.STEEL,
        )
        for end, x in (("near", 0.032), ("far", 0.122)):
            frame.add(
                Pos(X=x, Y=y, Z=-0.0045) * Box(0.012, 0.008, 0.016),
                name=f"rail_pedestal_{side}_{end}",
                material=Material.STEEL,
            )

    # Crank at a low axial level. Its distal pin extends through the rod eye,
    # with radial running clearance; the ground shaft similarly passes through
    # the crank's root bore without intersecting the rotating plate.
    crank = model.rigid_body("crank")
    crank.add(
        Pos(Z=0.0) * flat_link(CRANK_RADIUS, 0.006, 0.0040, 0.0075, 0.006),
        name="crank_arm_and_bored_eyes",
        material=Material.ALUMINUM,
    )
    crank.add(
        Pos(X=CRANK_RADIUS, Z=0.0065) * Cylinder(0.0055, 0.003),
        name="crank_pin_collar",
        material=Material.STEEL,
    )
    crank.add(
        Pos(X=CRANK_RADIUS, Z=0.0125) * Cylinder(0.0024, 0.009),
        name="crank_rod_pin_shaft",
        material=Material.STEEL,
    )

    # Connecting rod is axially offset from the crank so their broad plates
    # never sweep through one another. The distal pin is integral with the rod
    # and runs through the slider eye's clearanced bore.
    rod = model.rigid_body("rod")
    rod.add(
        flat_link(ROD_LENGTH, 0.007, 0.0035, 0.009, 0.006),
        name="connecting_rod_with_bushed_eyes",
        material=Material.ALUMINUM,
    )
    rod.add(
        Pos(X=ROD_LENGTH, Z=0.005) * Cylinder(0.0052, 0.002),
        name="slider_pin_collar",
        material=Material.STEEL,
    )
    rod.add(
        Pos(X=ROD_LENGTH, Z=0.01225) * Cylinder(0.0024, 0.0135),
        name="slider_pin_shaft",
        material=Material.STEEL,
    )

    # The carriage has a bored upper clevis/plate, two C-channel runners that
    # capture the fixed rails with clearance, and support webs tying runners to
    # the plate. All are one moving rigid body.
    slider = model.rigid_body("slider")
    slider.add(
        Pos(Z=-0.006) * slider_plate(0.012),
        name="slider_eye_and_carriage_plate",
        material=Material.ALUMINUM,
    )
    for side, y in (("left", -0.012), ("right", 0.012)):
        # Local z values account for the +32 mm body layer applied below.
        runner_outer = Pos(Y=y, Z=-0.023) * Box(0.034, 0.012, 0.010)
        groove = Pos(Y=y, Z=-0.02825) * Box(0.036, 0.0065, 0.0055)
        slider.add(
            runner_outer - groove,
            name=f"captured_runner_{side}",
            material=Material.ALUMINUM,
        )
        slider.add(
            Pos(Y=y, Z=-0.014) * Box(0.008, 0.008, 0.020),
            name=f"carriage_web_{side}",
            material=Material.ALUMINUM,
        )

    # The planar helper creates all four physical joints and the spanning tree
    # from the synthesis graph, including its rod-slider loop-closing pin.
    apply_planar_joints(
        model,
        PLANAR_RESULT,
        layers={"crank": 0.010, "rod": 0.020, "slider": 0.032},
    )
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model, mesh_tolerance=0.00025)
    ctx.allow_isolated_part(
        "crank",
        reason="The crank is supported and retained on the fixed shaft by its revolute pivot joint.",
    )
    ctx.allow_isolated_part(
        "rod",
        reason="The connecting rod is retained at both eyes by the crank-rod and rod-slider revolute joints.",
    )
    ctx.allow_isolated_part(
        "slider",
        reason="The carriage is constrained to the fixed guide by its prismatic joint and captured runners.",
    )
    resolved = object_model.resolve()
    ctx.check(
        "slider_crank_is_a_closed_four_joint_loop",
        resolved.has_closed_loops,
        "The rod-slider pin must close the crank, rod, slider, and fixed-frame graph.",
    )
    ctx.record_metric("crank_radius", CRANK_RADIUS, unit="m")
    ctx.record_metric("connecting_rod_pin_spacing", ROD_LENGTH, unit="m")

    states = tuple(planar_motion_states(object_model, PLANAR_RESULT))
    slider_positions = []
    for state in states:
        with ctx.state(state):
            slider_positions.append(ctx.part_world_position("slider")[0])
    measured_stroke = max(slider_positions) - min(slider_positions)
    ctx.expect_metric(
        "slider_stroke",
        measured_stroke,
        minimum=0.0499,
        maximum=0.0501,
        unit="m",
        details="Slider pin travel over the complete 0..2pi crank cycle.",
    )
    clearance_pairs = (
        ("crank", "rod", "crank_rod_clearance"),
        ("rod", "slider", "rod_slider_clearance"),
        ("crank", "ground", "crank_frame_clearance"),
        ("rod", "ground", "rod_frame_clearance"),
        ("slider", "ground", "runner_and_frame_clearance"),
    )
    for sample_index, state in enumerate(states):
        with ctx.state(state):
            for part_a, part_b, check_name in clearance_pairs:
                ctx.expect_no_collision(
                    part_a,
                    part_b,
                    name=f"{check_name}_sample_{sample_index:03d}",
                )

    # The saved path includes one full turn; these values also prove both dead-center
    # slider extrema are present in the checked poses.
    ctx.expect_metric(
        "slider_near_dead_center_limits",
        max(slider_positions) - min(slider_positions),
        minimum=STROKE - 0.0001,
        maximum=STROKE + 0.0001,
        unit="m",
    )
    ctx.attach_artifact(
        "qa/previews/slider_crank_overall.png",
        name="slider-crank assembly view",
        caption="Overall model with the fixed guide, crank bearing, crank, rod, and carriage.",
    )
    ctx.attach_artifact(
        "qa/previews/slider_crank_top.png",
        name="slider-crank planar layout",
        caption="Plan view showing the inline crank pivot and slider axis.",
    )
    ctx.attach_artifact(
        "qa/previews/slider_crank_motion.png",
        name="slider-crank full-turn motion",
        caption="Five positions across the full 360-degree crank cycle.",
    )
    return ctx.report()
