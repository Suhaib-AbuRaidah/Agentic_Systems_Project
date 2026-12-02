from __future__ import annotations

import json
from pathlib import Path

from build123d import Align, Box, Cylinder, Pos

from articraft.sdk import Material, RigidBodyAssembly, TestContext, TestReport
from articraft.sdk.planar import apply_planar_joints, planar_motion_states

CRANK_RADIUS = 0.030
ROD_LENGTH = 0.100
PLATE_THICKNESS = 0.004
PIN_RADIUS = 0.003
EYE_HOLE_RADIUS = 0.0045
PLANAR_RESULT = json.loads(Path("planar_output/4f744446f434/result.json").read_text())


def capsule_link(length: float, width: float, thickness: float, z0: float, hole_radius: float):
    """A forged-looking flat link, with rounded eyes and clean through-bores."""
    end_radius = width / 2
    bridge = Pos(length / 2, 0, z0) * Box(
        length, width, thickness, align=(Align.CENTER, Align.CENTER, Align.MIN)
    )
    left_eye = Pos(0, 0, z0) * Cylinder(
        end_radius, thickness, align=(Align.CENTER, Align.CENTER, Align.MIN)
    )
    right_eye = Pos(length, 0, z0) * Cylinder(
        end_radius, thickness, align=(Align.CENTER, Align.CENTER, Align.MIN)
    )
    blank = bridge + left_eye + right_eye
    cutter_length = thickness + 0.002
    left_bore = Pos(0, 0, z0 - 0.001) * Cylinder(
        hole_radius, cutter_length, align=(Align.CENTER, Align.CENTER, Align.MIN)
    )
    right_bore = Pos(length, 0, z0 - 0.001) * Cylinder(
        hole_radius, cutter_length, align=(Align.CENTER, Align.CENTER, Align.MIN)
    )
    return blank - left_bore - right_bore


def build_object_model() -> RigidBodyAssembly:
    model = RigidBodyAssembly("inline_slider_crank")

    ground = model.rigid_body("ground")
    # Broad bed and two raised, parallel guide rails. Their top faces support the carriage shoes.
    ground.add(
        Pos(0.070, 0.0, -0.014) * Box(0.230, 0.078, 0.008),
        name="bed_plate",
        material=Material.STEEL,
    )
    for side, y in (("near", -0.018), ("far", 0.018)):
        ground.add(
            Pos(0.100, y, -0.007) * Box(0.150, 0.008, 0.006),
            name=f"{side}_guide_rail",
            material=Material.STEEL,
        )

    # Fixed crank bearing: a pedestal, a broad thrust face, and an exposed spindle.
    ground.add(
        Pos(0, 0, -0.010) * Cylinder(0.0075, 0.004, align=(Align.CENTER, Align.CENTER, Align.MIN)),
        name="crank_bearing_pedestal",
        material=Material.STEEL,
    )
    ground.add(
        Pos(0, 0, -0.006) * Cylinder(0.009, 0.002, align=(Align.CENTER, Align.CENTER, Align.MIN)),
        name="crank_thrust_flange",
        material=Material.STEEL,
    )
    ground.add(
        Pos(0, 0, -0.006) * Cylinder(0.003, 0.009, align=(Align.CENTER, Align.CENTER, Align.MIN)),
        name="fixed_crank_spindle",
        material=Material.STEEL,
    )

    crank = model.rigid_body("crank")
    crank.add(
        capsule_link(CRANK_RADIUS, 0.018, PLATE_THICKNESS, -0.004, 0.005),
        name="crank_arm_with_bored_eyes",
        material=Material.STEEL,
    )
    # This integral crank pin enters the rod eye with radial running clearance.
    crank.add(
        Pos(CRANK_RADIUS, 0, -0.002) * Cylinder(
            PIN_RADIUS, 0.008, align=(Align.CENTER, Align.CENTER, Align.MIN)
        ),
        name="crank_end_pin",
        material=Material.STEEL,
    )

    rod = model.rigid_body("rod")
    rod.add(
        capsule_link(ROD_LENGTH, 0.014, PLATE_THICKNESS, 0.0, EYE_HOLE_RADIUS),
        name="connecting_rod_with_bored_eyes",
        material=Material.ALUMINUM,
    )

    slider = model.rigid_body("slider")
    # Carriage shoes ride on the two fixed guide rails. Side webs support the upper crosshead.
    for side, y in (("near", -0.018), ("far", 0.018)):
        slider.add(
            Pos(0, y, -0.004) * Box(0.030, 0.010, 0.004),
            name=f"{side}_carriage_shoe",
            material=Material.STEEL,
        )
        slider.add(
            Pos(0, y, 0.0) * Box(0.024, 0.008, 0.006, align=(Align.CENTER, Align.CENTER, Align.MIN)),
            name=f"{side}_crosshead_web",
            material=Material.STEEL,
        )
    slider.add(
        Pos(0, 0, 0.004) * Box(0.028, 0.052, 0.010, align=(Align.CENTER, Align.CENTER, Align.MIN)),
        name="crosshead_block",
        material=Material.STEEL,
    )
    # The short integral pin descends into the rod's slider-end eye with clearance.
    slider.add(
        Pos(0, 0, 0.001) * Cylinder(
            PIN_RADIUS, 0.006, align=(Align.CENTER, Align.CENTER, Align.MIN)
        ),
        name="crosshead_rod_pin",
        material=Material.STEEL,
    )

    apply_planar_joints(model, PLANAR_RESULT)
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model, mesh_tolerance=0.00025)

    # Critical nominal dimensions are explicit and also represented by the synthesized graph.
    ctx.expect_metric("crank_throw", CRANK_RADIUS, minimum=0.029999, maximum=0.030001, unit="m")
    ctx.expect_metric("connecting_rod_pin_spacing", ROD_LENGTH, minimum=0.099999, maximum=0.100001, unit="m")
    ctx.check(
        "synthesized_link_dimensions_match_request",
        PLANAR_RESULT["body_local_dimensions"][1]["distance"] == CRANK_RADIUS
        and PLANAR_RESULT["body_local_dimensions"][2]["distance"] == ROD_LENGTH,
        "The crank throw and rod pin spacing come from the accepted planar synthesis.",
    )

    states = tuple(planar_motion_states(object_model, PLANAR_RESULT))
    slider_x = []
    crank_angles = []
    collision_samples = []
    pairs = (
        ("ground", "crank"),
        ("ground", "rod"),
        ("ground", "slider"),
        ("crank", "rod"),
        ("crank", "slider"),
        ("rod", "slider"),
    )
    for index, state in enumerate(states):
        with ctx.state(state):
            slider_x.append(ctx.part_world_position("slider")[0])
            for a, b in pairs:
                if not ctx.expect_no_collision(
                    a, b, name=f"cycle_clearance_{index:03d}_{a}_{b}"
                ):
                    collision_samples.append((index, a, b))
        if index < len(PLANAR_RESULT["motion"]["joint_coordinates"]):
            crank_angles.append(PLANAR_RESULT["motion"]["joint_coordinates"][index]["crank_hinge"])

    stroke = max(slider_x) - min(slider_x)
    ctx.expect_metric("slider_stroke", stroke, minimum=0.05999, maximum=0.06001, unit="m")
    ctx.check(
        "crank_sweeps_a_full_turn",
        min(crank_angles) <= 1e-6 and max(crank_angles) >= 6.283185 - 1e-6,
        f"Crank angle samples span {min(crank_angles):.6f} to {max(crank_angles):.6f} rad.",
    )
    ctx.check(
        "all_link_pairs_clear_through_cycle",
        not collision_samples,
        f"Checked {len(states)} synthesized and continuation states across the full turn; "
        f"collisions={collision_samples[:5]}.",
    )
    ctx.record_metric("cycle_state_count", len(states), unit="poses")
    ctx.record_metric("slider_center_min", min(slider_x), unit="m")
    ctx.record_metric("slider_center_max", max(slider_x), unit="m")
    ctx.attach_artifact(
        "qa/previews/slider_crank_overall.png",
        name="inline slider-crank overall",
        caption="Overall assembly with the crank, bored connecting rod, guided crosshead, and fixed bearing structure.",
    )
    ctx.attach_artifact(
        "qa/previews/slider_crank_motion.png",
        name="slider-crank full-turn motion",
        caption="Motion strip showing the slider-crank over its complete crank revolution.",
    )
    return ctx.report()
