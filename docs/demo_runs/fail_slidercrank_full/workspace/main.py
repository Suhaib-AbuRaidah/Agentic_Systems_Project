from __future__ import annotations

import json
from math import tau
from pathlib import Path

from build123d import (
    Align,
    Box,
    Circle,
    Cylinder,
    Pos,
    Rectangle,
    Rot,
    extrude,
)

from articraft.sdk import Material, RigidBodyAssembly, TestContext, TestReport
from articraft.sdk.planar import apply_planar_joints, planar_motion_states

CRANK_RADIUS = 0.025
ROD_LENGTH = 0.080
PLATE_THICKNESS = 0.004
EYE_RADIUS = 0.006
PIN_RADIUS = 0.0029
EYE_BORE = 0.0032

PLANAR_RESULT = json.loads(Path("planar_output/f9bf4cb63d19/result.json").read_text())


def centered_cylinder(radius: float, height: float, x: float, y: float, z: float):
    return Pos(x, y, z) * Cylinder(radius, height)


def plate_with_eyes(
    length: float,
    width: float,
    radius_start: float,
    radius_end: float,
    thickness: float,
    z0: float,
    *,
    bore_start: float | None = None,
    bore_end: float | None = None,
):
    """A flat forged-link outline with round ends and accurately bored eyes."""
    profile = (
        Circle(radius_start)
        + Pos(X=length / 2) * Rectangle(length, width)
        + Pos(X=length) * Circle(radius_end)
    )
    if bore_start is not None:
        profile = profile - Circle(bore_start)
    if bore_end is not None:
        profile = profile - Pos(X=length) * Circle(bore_end)
    return Pos(Z=z0) * extrude(profile, amount=thickness)


def build_object_model() -> RigidBodyAssembly:
    model = RigidBodyAssembly("inline_slider_crank")

    # Fixed frame: the X guide is collinear with the crank pivot. The two
    # underslung guide rails support the carriage without crossing the links.
    ground = model.rigid_body("ground")
    ground.add(
        Pos(X=0.055, Z=-0.030) * Box(0.180, 0.080, 0.008),
        name="base_plate",
        material=Material.STEEL,
    )
    ground.add(
        Pos(Z=-0.010) * Box(0.014, 0.014, 0.032),
        name="crank_bearing_pedestal",
        material=Material.STEEL,
    )
    ground.add(
        centered_cylinder(0.006, 0.002, 0.0, 0.0, 0.0049),
        name="crank_thrust_flange",
        material=Material.STEEL,
    )
    ground.add(
        centered_cylinder(0.0029, 0.038, 0.0, 0.0, -0.007),
        name="crank_pivot_shaft",
        material=Material.STEEL,
    )

    for side, y in (("left", -0.014), ("right", 0.014)):
        # End pedestals carry the twin hardened guide rails. Rails start beyond
        # the crank sweep and remain under the complete 50 mm carriage travel.
        ground.add(
            Pos(0.025, y, (-0.026 + 0.0015) / 2) * Box(0.008, 0.008, 0.0275),
            name=f"{side}_rail_support_near",
            material=Material.STEEL,
        )
        ground.add(
            Pos(0.135, y, (-0.026 + 0.0015) / 2) * Box(0.008, 0.008, 0.0275),
            name=f"{side}_rail_support_far",
            material=Material.STEEL,
        )
        ground.add(
            Pos(X=0.084, Y=y, Z=0.003) * Rot(Y=90) * Cylinder(0.0015, 0.112),
            name=f"{side}_linear_guide_rail",
            material=Material.STEEL,
        )

    # Crank plate lives in the lower link layer, with its root bearing eye and
    # a solid distal boss. A stepped pin reaches through the rod's upper layer.
    crank = model.rigid_body("crank")
    crank.add(
        plate_with_eyes(
            CRANK_RADIUS,
            0.008,
            0.007,
            0.006,
            PLATE_THICKNESS,
            -PLATE_THICKNESS / 2,
            bore_start=EYE_BORE,
        ),
        name="crank_plate",
        material=Material.STEEL,
    )
    crank.add(
        Pos(X=CRANK_RADIUS, Z=0.0065) * Cylinder(PIN_RADIUS, 0.015),
        name="crank_to_rod_pin",
        material=Material.STEEL,
    )
    crank.add(
        Pos(X=CRANK_RADIUS, Z=0.01085) * Cylinder(0.0045, 0.0015),
        name="crank_pin_thrust_cap",
        material=Material.STEEL,
    )

    # The rod is an aluminum link with two bored eyes and a slim straight web.
    # It sits one layer above the crank and below the slider carriage pin.
    rod = model.rigid_body("rod")
    rod.add(
        plate_with_eyes(
            ROD_LENGTH,
            0.008,
            EYE_RADIUS,
            EYE_RADIUS,
            PLATE_THICKNESS,
            -PLATE_THICKNESS / 2,
            bore_start=EYE_BORE,
            bore_end=EYE_BORE,
        ),
        name="connecting_rod_plate",
        material=Material.ALUMINUM,
    )

    # The slider body includes a top carriage, two hanging guide shoes, and the
    # lower pin/collar that captures the rod eye. Its shoe bores follow the
    # fixed rails; the relief is kept clear of the connecting-rod sweep.
    slider = model.rigid_body("slider")
    slider.add(
        Pos(Z=-0.0045) * extrude(
            Pos(0.0, 0.0) * Rectangle(0.032, 0.040), amount=0.009
        ),
        name="slider_carriage_top",
        material=Material.ALUMINUM,
    )
    for side, y in (("left", -0.014), ("right", 0.014)):
        shoe = Pos(Y=y, Z=-0.021) * Box(0.030, 0.008, 0.008)
        bore = Pos(Y=y, Z=-0.021) * Rot(Y=90) * Cylinder(0.0017, 0.034)
        slider.add(
            shoe - bore,
            name=f"{side}_rail_shoe",
            material=Material.ALUMINUM,
        )
        for xloc in (-0.009, 0.009):
            slider.add(
                Pos(xloc, y * (0.010 / 0.014), -0.0115) * Box(0.006, 0.006, 0.019),
                name=f"{side}_guide_hanger_{'front' if xloc < 0 else 'rear'}",
                material=Material.ALUMINUM,
            )
    slider.add(
        Pos(Z=-0.00515) * Cylinder(0.0045, 0.0015),
        name="slider_rod_thrust_collar",
        material=Material.STEEL,
    )
    slider.add(
        Pos(Z=-0.00775) * Cylinder(PIN_RADIUS, 0.016),
        name="slider_to_rod_pin",
        material=Material.STEEL,
    )

    # Apply the synthesized four-joint closed loop and the layered plate stack.
    # The joint frames are rebased to the accepted initial pose at crank=0.1 rad.
    apply_planar_joints(
        model,
        PLANAR_RESULT,
        layers={"crank": 0.008, "rod": 0.016, "slider": 0.024},
    )
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model, mesh_tolerance=0.0002)
    resolved = object_model.resolve()
    ctx.check(
        "four_bar_loop_is_physically_closed",
        resolved.has_closed_loops and len(object_model.joints) == 4,
        "The crank, rod, slider and guide form a closed four-constraint loop.",
    )

    motion = PLANAR_RESULT["motion"]
    samples = motion["body_poses"]
    slider_x = [sample["bodies"]["slider"][0] for sample in samples]
    slider_stroke = max(slider_x) - min(slider_x)
    inputs = motion["joint_coordinates"]
    crank_turn = inputs[-1]["crank_pivot"] - inputs[0]["crank_pivot"]
    ctx.expect_metric(
        "slider_stroke",
        slider_stroke,
        minimum=0.050 - 1e-6,
        maximum=0.050 + 1e-6,
        unit="m",
        details="Stroke follows from the synthesized full-turn path.",
    )
    ctx.expect_metric(
        "crank_rotation",
        crank_turn,
        minimum=tau - 1e-8,
        maximum=tau + 1e-8,
        unit="rad",
        details="The input completes one unwrapped 360-degree revolution.",
    )
    ctx.record_metric("crank_radius", CRANK_RADIUS, unit="m")
    ctx.record_metric("connecting_rod_length", ROD_LENGTH, unit="m")

    states = tuple(planar_motion_states(object_model, PLANAR_RESULT))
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
            for first, second in pairs:
                ctx.expect_no_collision(
                    first,
                    second,
                    name=f"cycle_clear_{first}_{second}_{index:03d}",
                )

    # Pin shoulders and the flange retain small running clearances at the eyes;
    # the slider shoes enclose both rails with a 0.2 mm radial running clearance.
    for index in (0, len(states) // 2, len(states) - 1):
        with ctx.state(states[index]):
            ctx.expect_distance(
                "ground",
                "crank",
                shape_a="crank_thrust_flange",
                shape_b="crank_plate",
                min_distance=0.00009,
                max_distance=0.00011,
                name=f"crank_bearing_axial_clearance_{index}",
            )
            ctx.expect_distance(
                "crank",
                "rod",
                shape_a="crank_pin_thrust_cap",
                shape_b="connecting_rod_plate",
                min_distance=0.00009,
                max_distance=0.00011,
                name=f"crank_rod_axial_clearance_{index}",
            )
            ctx.expect_distance(
                "rod",
                "slider",
                shape_a="connecting_rod_plate",
                shape_b="slider_rod_thrust_collar",
                min_distance=0.00009,
                max_distance=0.00011,
                name=f"rod_slider_axial_clearance_{index}",
            )
            ctx.expect_distance(
                "ground",
                "slider",
                shape_a="left_linear_guide_rail",
                shape_b="left_rail_shoe",
                min_distance=0.00019,
                max_distance=0.00021,
                name=f"rail_shoe_running_clearance_{index}",
            )
    ctx.attach_artifact(
        "qa/previews/slider_crank_overall.png",
        name="slider-crank overall",
        caption="Full assembly showing base, inline rails, crank, rod and slider.",
    )
    ctx.attach_artifact(
        "qa/previews/slider_crank_joint_detail.png",
        name="pin-joint detail",
        caption="Layered eye plates and retaining pin shoulders at the crank-rod connection.",
    )
    ctx.attach_artifact(
        "qa/previews/slider_crank_motion.png",
        name="full-cycle motion",
        caption="Five positions through a complete 360-degree input turn.",
    )
    return ctx.report()
