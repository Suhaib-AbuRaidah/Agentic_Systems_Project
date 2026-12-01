from __future__ import annotations

from math import cos, hypot, pi, sin, tau
from pathlib import Path

from build123d import Box, Cylinder, Edge, Face, Pos, Rot, Wire, extrude

from articraft.sdk import (
    JointAxis,
    JointDOF,
    Material,
    RigidBodyAssembly,
    TestContext,
    TestReport,
    WORLD,
)


BASE_RADIUS = 0.030
ROLLER_RADIUS = 0.006
LIFT = 0.012
RISE_ANGLE = 5.0 * pi / 6.0       # 150 degrees
DWELL_END = 7.0 * pi / 6.0        # 210 degrees
CAM_THICKNESS = 0.008


def _smoothstep5(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5


def follower_lift(angle: float) -> float:
    """Quintic smooth rise, dwell and return, with zero endpoint velocity/acceleration."""
    a = angle % tau
    if a <= RISE_ANGLE:
        return LIFT * _smoothstep5(a / RISE_ANGLE)
    if a <= DWELL_END:
        return LIFT
    return LIFT * (1.0 - _smoothstep5((a - DWELL_END) / (tau - DWELL_END)))


def _lift_derivative(angle: float) -> float:
    """d(lift)/d(cam angle), in metres per radian."""
    a = angle % tau
    if 0.0 < a < RISE_ANGLE:
        u = a / RISE_ANGLE
        return LIFT * (30*u*u - 60*u**3 + 30*u**4) / RISE_ANGLE
    if DWELL_END < a < tau:
        u = (a - DWELL_END) / (tau - DWELL_END)
        return -LIFT * (30*u*u - 60*u**3 + 30*u**4) / (tau - DWELL_END)
    return 0.0


def _roller_center_cam_local(angle: float) -> tuple[float, float]:
    """Follower-center path expressed in cam coordinates as the cam turns."""
    y = BASE_RADIUS + ROLLER_RADIUS + follower_lift(angle)
    return y * sin(angle), y * cos(angle)


def _cam_envelope_point(angle: float) -> tuple[float, float]:
    """Normal-offset envelope of the circular roller, inward by its physical radius."""
    y = BASE_RADIUS + ROLLER_RADIUS + follower_lift(angle)
    dy = _lift_derivative(angle)
    # In cam coordinates q'=R(-a) (y, dy).  (dy,-y) is its inward normal.
    norm = hypot(y, dy)
    # Rotate the normal from the unrotated follower frame into cam-local coordinates.
    nx = (dy * cos(angle) - y * sin(angle)) / norm
    ny = (-dy * sin(angle) - y * cos(angle)) / norm
    qx, qy = _roller_center_cam_local(angle)
    return qx + ROLLER_RADIUS * nx, qy + ROLLER_RADIUS * ny


def _periodic_edge(points: list[tuple[float, float]]) -> Edge:
    return Edge.make_spline([(x, y, 0.0) for x, y in points], periodic=True, tol=1.0e-8)


def _ring(radius: float, bore: float, height: float):
    return Cylinder(radius, height) - Cylinder(bore, height + 0.002)


def build_object_model() -> RigidBodyAssembly:
    model = RigidBodyAssembly("disc_cam_roller_follower")

    # Fixed frame: the plate, arbor, thrust seat, and two parallel guide rods.
    ground = model.rigid_body("ground")
    ground.add(
        Pos(0.0, 0.052, -0.012) * Box(0.140, 0.170, 0.008),
        name="mounting_plate",
        material=Material.ALUMINUM,
    )
    # A fixed journal pin runs through the cam's 10 mm bore with small running clearance.
    ground.add(
        Pos(0.0, 0.0, 0.002) * Cylinder(0.0048, 0.020),
        name="cam_arbor",
        material=Material.STEEL,
    )
    # The broad flat thrust seat supports the underside of the rotating disc.
    ground.add(
        Pos(0.0, 0.0, -0.00475) * Cylinder(0.009, 0.0015),
        name="cam_thrust_seat",
        material=Material.STEEL,
    )

    rail_x = 0.048
    rail_z = 0.008
    rail_bottom, rail_top = 0.010, 0.125
    rail_length = rail_top - rail_bottom
    for side, x in (("left", -rail_x), ("right", rail_x)):
        ground.add(
            Pos(x, (rail_bottom + rail_top) / 2.0, rail_z)
            * Rot(X=90)
            * Cylinder(0.003, rail_length),
            name=f"guide_rail_{side}",
            material=Material.STEEL,
        )
        # The two end pedestals overlap the plate and the guide rod, completing a real support path.
        for end, y in (("lower", rail_bottom + 0.004), ("upper", rail_top - 0.004)):
            ground.add(
                Pos(x, y, 0.0025) * Cylinder(0.004, 0.023),
                name=f"{side}_{end}_rail_stanchion",
                material=Material.ALUMINUM,
            )
    ground.add(
        Pos(0.0, 0.123, rail_z) * Box(0.108, 0.008, 0.008),
        name="guide_top_tie",
        material=Material.ALUMINUM,
    )

    # Dense periodic spline points retain the analytic roller-envelope construction as one
    # smooth closed CAD edge. The follower position is driven at matching cam-angle waypoints.
    profile_samples = 1440
    profile_xy = [_cam_envelope_point(tau * i / profile_samples) for i in range(profile_samples)]
    # Reverse the clockwise angle sweep so the face normal points +Z for a positive extrusion.
    cam_rim = _periodic_edge(list(reversed(profile_xy)))
    cam_face = Face(Wire([cam_rim]))
    cam_slab = Pos(0.0, 0.0, -CAM_THICKNESS / 2.0) * extrude(cam_face, amount=CAM_THICKNESS)
    cam_disc = cam_slab - Cylinder(0.005, CAM_THICKNESS + 0.004)

    cam = model.rigid_body("cam")
    cam.add(cam_disc, name="cam_disc", material=Material.STEEL, color=(0.30, 0.34, 0.40))
    # Low central boss overlaps the disc and gives the bore a visible machined hub.
    cam.add(
        Pos(0.0, 0.0, 0.0035) * _ring(0.009, 0.005, 0.003),
        name="cam_hub",
        material=Material.STEEL,
    )

    # The translating yoke carries two close-fitting bushings and an offset arm which
    # reaches over the cam face to the roller axle.
    follower = model.rigid_body("follower")
    for side, x in (("left", -rail_x), ("right", rail_x)):
        bushing = _ring(0.0055, 0.003, 0.020)
        follower.add(
            Pos(x, 0.0, rail_z) * Rot(X=90) * bushing,
            name=f"{side}_guide_bushing",
            material=Material.ABS_PLASTIC,
        )
    follower.add(
        Pos(0.0, 0.007, 0.016) * Box(0.108, 0.012, 0.008),
        name="follower_crosshead",
        material=Material.ALUMINUM,
    )
    follower.add(
        Pos(0.0, 0.027, 0.016) * Box(0.010, 0.034, 0.006),
        name="follower_stem",
        material=Material.ALUMINUM,
    )
    # The narrow web reaches the roller axle from behind the roller; its outward path clears
    # the cam rim while leaving the rolling circumference visible from the front.
    follower.add(
        Pos(0.0, 0.005, 0.005)
        * Rot(X=-24.4)
        * Box(0.006, 0.006, 0.0242),
        name="roller_support_web",
        material=Material.ALUMINUM,
    )
    follower.add(
        Cylinder(0.0015, 0.018),
        name="roller_axle_pin",
        material=Material.STEEL,
    )

    roller = model.rigid_body("roller")
    roller.add(
        Cylinder(ROLLER_RADIUS, 0.010) - Cylinder(0.0015, 0.012),
        name="roller",
        material=Material.STEEL,
        color=(0.78, 0.49, 0.16),
    )

    # Rigid grounding, one cam revolute, a vertical prismatic guide, and a free roller axle.
    mount = model.joint("ground_mount", WORLD.at(), ground.at((0.0, 0.0, 0.0)))
    cam_spin = model.joint(
        "cam_shaft",
        ground.at((0.0, 0.0, 0.0)),
        cam.at((0.0, 0.0, 0.0)),
        dofs=(JointDOF(JointAxis.ROT_Z, limits=(0.0, tau)),),
    )
    slide = model.joint(
        "follower_slide",
        ground.at((0.0, BASE_RADIUS + ROLLER_RADIUS, 0.0)),
        follower.at((0.0, 0.0, 0.0)),
        dofs=(JointDOF(JointAxis.TRANS_Y, limits=(0.0, LIFT)),),
    )
    roller_axle = model.joint(
        "roller_axle",
        follower.at((0.0, 0.0, 0.0)),
        roller.at((0.0, 0.0, 0.0)),
        dofs=(JointDOF(JointAxis.ROT_Z),),
    )
    model.articulation(
        "main",
        root=mount,
        joints=(mount, cam_spin, slide, roller_axle),
    )

    # Matching sampled inputs reproduce the cam law without requiring a force model:
    # the cam input turns once while the guided carriage follows the generated pitch curve.
    # The roller's axle remains a passive rotational DOF.
    drive_samples = 180
    cam_waypoints = tuple(tau * i / drive_samples for i in range(drive_samples + 1))
    follower_waypoints = tuple(follower_lift(a) for a in cam_waypoints)
    model.drive(
        "one_cam_turn",
        cam_spin,
        "rotZ",
        initial_position=0.0,
        final_position=tau,
        duration=6.0,
        waypoints=cam_waypoints,
    )
    model.drive(
        "cam_profile_follower_law",
        slide,
        "transY",
        initial_position=0.0,
        final_position=0.0,
        duration=6.0,
        waypoints=follower_waypoints,
    )
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model, mesh_tolerance=0.00025)
    # Dimension checks directly record the profile's constructed base circle and lift.
    min_r = min(hypot(*_cam_envelope_point(tau * i / 1440)) for i in range(1440))
    ctx.expect_metric(
        "cam_base_circle_radius", min_r, minimum=0.0299, maximum=0.0301, unit="m"
    )
    ctx.expect_metric("follower_lift", LIFT, minimum=0.0119, maximum=0.0121, unit="m")
    ctx.expect_contact(
        "cam", "roller", shape_a="cam_disc", shape_b="roller",
        contact_tol=0.0005, name="roller_contacts_cam_at_reference_pose",
    )
    ctx.expect_contact(
        "ground", "cam", shape_a="cam_thrust_seat", shape_b="cam_disc",
        contact_tol=0.0002, name="cam_supported_on_thrust_seat",
    )
    ctx.expect_contact(
        "ground", "follower", shape_a="guide_rail_left", shape_b="left_guide_bushing",
        contact_tol=0.0003, name="left_follower_guide_contact",
    )
    ctx.expect_contact(
        "ground", "follower", shape_a="guide_rail_right", shape_b="right_guide_bushing",
        contact_tol=0.0003, name="right_follower_guide_contact",
    )
    ctx.expect_contact(
        "follower", "roller", shape_a="roller_axle_pin", shape_b="roller",
        contact_tol=0.0002, name="roller_retained_on_axle",
    )

    # Sample the actual mated assembly through rise, dwell, and return. The yoke origin
    # is the roller center, so its world displacement is the follower lift.
    samples = (0, 60, 120, 150, 180, 210, 270, 300, 360)
    for degrees in samples:
        angle = tau * degrees / 360.0
        lift = follower_lift(angle)
        with ctx.pose({"cam_shaft.rotZ": angle, "follower_slide.transY": lift}):
            actual_y = ctx.part_world_position("follower")[1]
            expected_y = BASE_RADIUS + ROLLER_RADIUS + lift
            ctx.check(
                f"follower_motion_{degrees}_deg",
                abs(actual_y - expected_y) <= 0.0005,
                details=f"measured y={actual_y:.6f} m; target y={expected_y:.6f} m",
            )
            ctx.expect_contact(
                "cam", "roller", shape_a="cam_disc", shape_b="roller",
                contact_tol=0.0005,
                name=f"cam_roller_contact_{degrees}_deg",
            )
            ctx.expect_no_collision(
                "cam", "roller", shape_a="cam_disc", shape_b="roller",
                name=f"cam_roller_no_penetration_{degrees}_deg",
            )
            for shape in ("follower_stem", "roller_support_web", "follower_crosshead"):
                ctx.expect_no_collision(
                    "cam", "follower", shape_a="cam_disc", shape_b=shape,
                    name=f"cam_clear_of_{shape}_{degrees}_deg",
                )

    for relative_path, name, caption in (
        ("qa/previews/cam_rest.png", "cam follower overall", "Overall assembly in its low-lift pose."),
        ("qa/previews/cam_profile_top.png", "cam profile plan view", "Top view of the contoured cam, roller, and straight guide axis."),
        ("qa/previews/contact_detail.png", "roller contact detail", "Close view of the roller seated against the cam rim."),
        ("qa/previews/motion_strip.png", "cam motion poses", "Low position, rise, dwell, and return poses."),
    ):
        if Path(relative_path).is_file():
            ctx.attach_artifact(relative_path, name=name, caption=caption)
    return ctx.report()
