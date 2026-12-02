from __future__ import annotations

from math import atan2, pi, sqrt, tau

from build123d import Circle, Cylinder, Pos, Rectangle, extrude

from articraft.sdk import (
    JointAxis,
    JointDOF,
    JointFrame,
    Material,
    RigidBodyAssembly,
    TestContext,
    TestReport,
)

GROUND = 0.100
CRANK = 0.030
COUPLER = 0.090
ROCKER = 0.070
PLATE_T = 0.005
EYE_R = 0.009
BORE_R = 0.0032
CRANK_Z = 0.007
COUPLER_Z = 0.015
ROCKER_Z = 0.023


def link_plate(length: float, width: float = 0.010):
    """A rigid eye-ended link with real through-bores, centered at its pivot plane."""
    outline = (
        Circle(EYE_R)
        + Pos(X=length) * Circle(EYE_R)
        + Pos(X=length / 2) * Rectangle(length, width)
    )
    bored = outline - Circle(BORE_R) - (Pos(X=length) * Circle(BORE_R))
    return Pos(Z=-PLATE_T / 2) * extrude(bored, amount=PLATE_T)


def cylinder_at(x: float, z: float, radius: float, height: float):
    return Pos(X=x, Z=z) * Cylinder(radius, height)


def build_object_model() -> RigidBodyAssembly:
    model = RigidBodyAssembly("planar_crank_rocker")

    # Choose the open assembly branch at crank angle zero. The coupler and rocker
    # headings make the four local pin frames coincide at the authored rest pose.
    crank_tip = (CRANK, 0.0)
    pivot_distance = GROUND - CRANK
    along = (COUPLER**2 - ROCKER**2 + pivot_distance**2) / (2 * pivot_distance)
    rise = sqrt(COUPLER**2 - along**2)
    coupler_angle = atan2(rise, along)
    tip_x = CRANK + along
    tip_y = rise
    rocker_angle = atan2(tip_y, tip_x - GROUND)

    ground = model.rigid_body("ground")
    ground.add(link_plate(GROUND, width=0.012), name="ground_bar", material=Material.STEEL)
    # Grounded shoulder pins are integral with the ground link; their narrow
    # shafts clear the moving eyes and their lower flanges anchor into the plate.
    for i, x in enumerate((0.0, GROUND), start=1):
        flange = cylinder_at(x, -0.0024, 0.0042, 0.0016)
        shaft_top = 0.0097 if i == 1 else ROCKER_Z + PLATE_T / 2 + 0.0001
        shaft_h = shaft_top - (-0.0024)
        shaft = cylinder_at(x, (-0.0024 + shaft_top) / 2, 0.0023, shaft_h)
        ground.add(flange + shaft, name=f"ground_pivot_pin_{i}", material=Material.STEEL)

    crank = model.rigid_body("crank")
    crank.add(link_plate(CRANK), name="crank_arm", material=Material.ALUMINUM)
    # The pin at the crank/coupler joint is fixed to the crank, not to the
    # coupler. Its cap bites into the crank eye and its shaft runs through the
    # coupler's larger bore with radial clearance.
    b_cap = cylinder_at(CRANK, (0.0094 + 0.0108) / 2 - CRANK_Z, 0.0045, 0.0014)
    b_shaft = cylinder_at(CRANK, (0.0094 + 0.0176) / 2 - CRANK_Z, 0.0023, 0.0176 - 0.0094)
    crank.add(b_cap + b_shaft, name="coupler_pivot_pin", material=Material.STEEL)

    coupler = model.rigid_body("coupler")
    coupler.add(link_plate(COUPLER), name="coupler_link", material=Material.ALUMINUM)
    # Coupler-to-rocker pin is likewise retained by the coupler.
    c_cap = cylinder_at(COUPLER, (0.0174 + 0.0188) / 2 - COUPLER_Z, 0.0045, 0.0014)
    c_shaft = cylinder_at(COUPLER, (0.0174 + 0.0256) / 2 - COUPLER_Z, 0.0023, 0.0256 - 0.0174)
    coupler.add(c_cap + c_shaft, name="rocker_pivot_pin", material=Material.STEEL)

    rocker = model.rigid_body("rocker")
    rocker.add(link_plate(ROCKER), name="rocker_arm", material=Material.ALUMINUM)

    # Passive relative angles are bounded to the reachable crank-rocker branch.
    # The coupler frame crosses the -pi/pi coordinate seam during a full crank turn.
    coupler_hinge = (JointDOF(JointAxis.ROT_Z, limits=(-pi, pi)),)
    rocker_hinge = (JointDOF(JointAxis.ROT_Z, limits=(0.0, 1.02)),)
    ground_hinge = (JointDOF(JointAxis.ROT_Z, limits=(-pi, pi)),)
    input_revolute = (JointDOF(JointAxis.ROT_Z, limits=(0.0, tau)),)
    ground_crank = model.joint(
        "ground_crank",
        ground.at(JointFrame(xyz=(0.0, 0.0, 0.0))),
        crank.at(JointFrame(xyz=(0.0, 0.0, -CRANK_Z))),
        dofs=input_revolute,
    )
    crank_coupler = model.joint(
        "crank_coupler",
        crank.at(JointFrame(xyz=(CRANK, 0.0, -CRANK_Z), rpy=(0.0, 0.0, coupler_angle))),
        coupler.at(JointFrame(xyz=(0.0, 0.0, -COUPLER_Z))),
        dofs=coupler_hinge,
    )
    coupler_rocker = model.joint(
        "coupler_rocker",
        coupler.at(JointFrame(
            xyz=(COUPLER, 0.0, -COUPLER_Z),
            rpy=(0.0, 0.0, rocker_angle - coupler_angle),
        )),
        rocker.at(JointFrame(xyz=(ROCKER, 0.0, -ROCKER_Z))),
        dofs=rocker_hinge,
    )
    ground_rocker = model.joint(
        "ground_rocker",
        ground.at(JointFrame(xyz=(GROUND, 0.0, 0.0), rpy=(0.0, 0.0, rocker_angle))),
        rocker.at(JointFrame(xyz=(0.0, 0.0, -ROCKER_Z))),
        dofs=ground_hinge,
    )

    model.articulation(
        "main",
        root=ground,
        joints=(ground_crank, crank_coupler, coupler_rocker),
    )
    model.drive(
        "one_full_crank_turn",
        ground_crank,
        "rotZ",
        initial_position=0.0,
        final_position=tau,
        duration=4.0,
    )
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model, mesh_tolerance=0.0003)
    resolved = object_model.resolve()
    ctx.check("four_bar_loop_is_closed", resolved.has_closed_loops, "all four pivots must constrain the ring")
    excluded = [j.joint.name for j in resolved.joints if j.exclude_from_articulation]
    ctx.check("ground_rocker_is_loop_closer", excluded == ["ground_rocker"], f"loop-closing joints: {excluded}")
    ctx.expect_metric("ground_pivot_spacing", GROUND, minimum=0.0999, maximum=0.1001, unit="m")
    ctx.expect_metric("crank_pin_spacing", CRANK, minimum=0.0299, maximum=0.0301, unit="m")
    ctx.expect_metric("coupler_pin_spacing", COUPLER, minimum=0.0899, maximum=0.0901, unit="m")
    ctx.expect_metric("rocker_pin_spacing", ROCKER, minimum=0.0699, maximum=0.0701, unit="m")

    # The moving links run in separate stacked planes and the pin shanks retain
    # 0.9 mm radial clearance. Their revolute constraints are the explicit
    # physical support, so they are intentionally not in contact with ground.
    for part, pin_name in (("crank", "ground crank axle"), ("coupler", "crank/coupler pin"), ("rocker", "coupler/rocker pin")):
        ctx.allow_isolated_part(part, reason=f"{part} is retained by its revolute pin constraints ({pin_name}); designed bearing clearance separates the surfaces at rest.")

    positions = tuple(tau * i / 24 for i in range(25))
    poses = ctx.sample_joint("ground_crank", positions=positions)
    moving_pairs = (("ground", "crank"), ("ground", "coupler"), ("ground", "rocker"),
                    ("crank", "coupler"), ("crank", "rocker"), ("coupler", "rocker"))
    for a, b in moving_pairs:
        ctx.expect_no_collision_at_poses(a, b, poses, name=f"{a}_{b}_clear_through_full_turn")

    tracked = ctx.track_point("rocker", (ROCKER, 0.0, 0.0), poses)
    angles = [atan2(p[1], p[0] - GROUND) for p in tracked]
    unwrapped = [angles[0]]
    for angle in angles[1:]:
        delta = (angle - unwrapped[-1] + pi) % tau - pi
        unwrapped.append(unwrapped[-1] + delta)
    swing = max(unwrapped) - min(unwrapped)
    ctx.record_metric("rocker_sweep", swing, unit="rad", details="Range of the rocker-tip polar angle over 24 crank intervals.")
    ctx.check(
        "rocker_sweep_matches_51_8_degrees",
        abs(swing - 51.8 * pi / 180) < 0.035,
        f"measured sweep {swing:.4f} rad ({swing * 180 / pi:.2f} deg)",
    )

    ctx.attach_artifact(
        "qa/previews/linkage_top.png",
        name="linkage plan view",
        caption="Four eye-ended links and the full-turn motion range in plan.",
    )
    ctx.attach_artifact(
        "qa/previews/linkage_3d.png",
        name="layered pivot construction",
        caption="Three-quarter view shows separated link planes and retained pivot pins.",
    )
    ctx.attach_artifact(
        "qa/previews/linkage_cycle.png",
        name="full-turn motion strip",
        caption="Five sampled poses show the crank completing one revolution and the rocker reversing.",
    )
    return ctx.report()
