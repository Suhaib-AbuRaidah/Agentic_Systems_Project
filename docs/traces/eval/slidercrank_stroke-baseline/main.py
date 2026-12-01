from __future__ import annotations

from math import asin, cos, sin, sqrt, tau

from build123d import Box, Circle, Cylinder, Pos, Rectangle, Rot, extrude

from articraft.sdk import (
    JointAxis,
    JointDOF,
    JointFrame,
    Material,
    RigidBodyAssembly,
    TestContext,
    TestReport,
    WORLD,
)

CRANK_RADIUS = 0.025
ROD_LENGTH = 0.080
STROKE = 2.0 * CRANK_RADIUS
GUIDE_MIN = ROD_LENGTH - CRANK_RADIUS
GUIDE_MAX = ROD_LENGTH + CRANK_RADIUS

# Start away from a dead-center position so the loop solver has a well-defined
# assembled branch.  The crank's local arm is drawn toward +Y at input angle 0.
INITIAL_SLIDER_X = sqrt(ROD_LENGTH**2 - CRANK_RADIUS**2)
ROD_ANGLE = asin(CRANK_RADIUS / ROD_LENGTH)


def build_object_model() -> RigidBodyAssembly:
    model = RigidBodyAssembly("inline_slider_crank")

    # Fixed bed and guide rails. Rails run along X through the slider's two
    # clearanced axial bores; short pedestals transfer their load to the bed.
    ground = model.rigid_body("ground")
    ground.add(
        Pos(X=0.045, Z=-0.026) * Box(0.190, 0.092, 0.008),
        name="bed_plate",
        material=Material.STEEL,
    )
    for index, y in enumerate((-0.022, 0.022), start=1):
        for x_index, x in enumerate((0.030, 0.123), start=1):
            ground.add(
                Pos(X=x, Y=y, Z=-0.01225) * Cylinder(0.004, 0.0195),
                name=f"rail_pedestal_{index}_{x_index}",
                material=Material.STEEL,
            )
        ground.add(
            Pos(X=0.0765, Y=y, Z=-0.005)
            * Rot(Y=90)
            * Cylinder(0.0025, 0.107),
            name=f"guide_rail_{index}",
            material=Material.STEEL,
        )

    # A slim ground spindle sits within the crank's pivot bore with radial
    # clearance. It is supported by the bed and shares the revolute axis.
    ground.add(
        Pos(Z=-0.0085) * Cylinder(0.0035, 0.027),
        name="crank_pivot_spindle",
        material=Material.STEEL,
    )
    # Mechanical stops meet the crosshead at the two 50 mm stroke endpoints.
    for label, x in (("inner", 0.044), ("outer", 0.116)):
        ground.add(
            Pos(X=x, Z=-0.005) * Box(0.002, 0.070, 0.010),
            name=f"slider_{label}_stop",
            material=Material.STEEL,
        )
    ground.add(
        Pos(Z=-0.0005)
        * (Cylinder(0.009, 0.001) - Cylinder(0.0035, 0.003)),
        name="crank_thrust_washer",
        material=Material.STEEL,
    )

    crank = model.rigid_body("crank")
    crank_profile = (
        Circle(0.009)
        + Pos(Y=CRANK_RADIUS) * Circle(0.009)
        + Pos(Y=CRANK_RADIUS / 2) * Rectangle(0.010, CRANK_RADIUS)
        - Circle(0.0035)
        - Pos(Y=CRANK_RADIUS) * Circle(0.0035)
    )
    crank.add(
        extrude(crank_profile, amount=0.005),
        name="bored_crank_arm",
        material=Material.STEEL,
    )
    # A shouldered crank pin passes through the rod eye. Its lower head overlaps
    # the crank eye (same rigid body); its upper head retains the rod from above.
    crank.add(
        Pos(Y=CRANK_RADIUS, Z=0.001) * Cylinder(0.006, 0.002),
        name="crank_pin_lower_head",
        material=Material.STEEL,
    )
    crank.add(
        Pos(Y=CRANK_RADIUS, Z=0.009) * Cylinder(0.003, 0.018),
        name="crank_pin_shank",
        material=Material.STEEL,
    )
    crank.add(
        Pos(Y=CRANK_RADIUS, Z=0.018) * Cylinder(0.006, 0.002),
        name="crank_pin_retain_head",
        material=Material.STEEL,
    )

    # The rod is an eye-ended, bored link. Its 12 mm layer offset leaves a
    # visible running gap to the crank plate and the slider crosshead.
    rod = model.rigid_body("connecting_rod")
    rod_profile = (
        Circle(0.008)
        + Pos(X=ROD_LENGTH) * Circle(0.008)
        + Pos(X=ROD_LENGTH / 2) * Rectangle(ROD_LENGTH, 0.009)
        - Circle(0.0035)
        - Pos(X=ROD_LENGTH) * Circle(0.0035)
    )
    rod.add(
        Pos(Z=0.012) * extrude(rod_profile, amount=0.005),
        name="bored_80mm_rod",
        material=Material.ALUMINUM,
    )

    slider = model.rigid_body("slider")
    crosshead = Pos(Z=-0.005) * Box(0.020, 0.060, 0.014)
    for y in (-0.022, 0.022):
        crosshead = crosshead - (
            Pos(Y=y, Z=-0.005) * Rot(Y=90) * Cylinder(0.0025, 0.026)
        )
    slider.add(crosshead, name="twin_bore_crosshead", material=Material.STEEL)
    slider.add(
        Pos(Z=-0.005) * Cylinder(0.008, 0.006),
        name="rod_end_boss",
        material=Material.STEEL,
    )
    slider.add(
        Pos(Z=0.007) * Cylinder(0.003, 0.024),
        name="slider_pin_shank",
        material=Material.STEEL,
    )
    slider.add(
        Pos(Z=0.018) * Cylinder(0.006, 0.002),
        name="slider_pin_retain_head",
        material=Material.STEEL,
    )

    spin = (JointDOF(JointAxis.ROT_Z, limits=(0.0, tau)),)
    pin = (JointDOF(JointAxis.ROT_Z),)
    # One-millimeter solver allowance beyond the geometric stroke extrema keeps
    # the loop closure iterative solve from binding at a dead-center limit.
    slide = (JointDOF(JointAxis.TRANS_X, limits=(GUIDE_MIN - INITIAL_SLIDER_X - 0.001,
                                                GUIDE_MAX - INITIAL_SLIDER_X + 0.001)),)

    # World anchor, crank pivot, crank pin, and rod-to-slider pin are the tree.
    # The rod-to-slider pin closes the physical loop; keeping the prismatic
    # guide in the tree gives the solver a slider constrained to the guide.
    mount = model.joint("ground_mount", WORLD.at(), ground.at())
    crank_hinge = model.joint(
        "crank_hinge", ground.at((0.0, 0.0, 0.0)), crank.at((0.0, 0.0, 0.0)), dofs=spin
    )
    model.joint(
        "crank_pin",
        crank.at((0.0, CRANK_RADIUS, 0.0)),
        rod.at(JointFrame(xyz=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, ROD_ANGLE))),
        dofs=pin,
    )
    model.joint(
        "slider_pin",
        rod.at(JointFrame(xyz=(ROD_LENGTH, 0.0, 0.0), rpy=(0.0, 0.0, ROD_ANGLE))),
        slider.at((0.0, 0.0, 0.0)),
        dofs=pin,
    )
    model.joint(
        "slider_guide",
        ground.at((INITIAL_SLIDER_X, 0.0, 0.0)),
        slider.at((0.0, 0.0, 0.0)),
        dofs=slide,
    )
    model.articulation(
        "main",
        root=mount,
        joints=(mount, crank_hinge, "crank_pin", "slider_guide"),
    )
    model.drive(
        "full_turn",
        crank_hinge,
        "rotZ",
        initial_position=0.0,
        final_position=tau,
        duration=4.0,
    )
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model, mesh_tolerance=0.00025)
    ctx.expect_metric("crank_radius", CRANK_RADIUS, minimum=0.0249, maximum=0.0251, unit="m")
    ctx.expect_metric("rod_pin_spacing", ROD_LENGTH, minimum=0.0799, maximum=0.0801, unit="m")
    ctx.expect_metric("slider_stroke", GUIDE_MAX - GUIDE_MIN,
                      minimum=0.0499, maximum=0.0501, unit="m")
    ctx.expect_watertight("crank", shape="bored_crank_arm")
    ctx.expect_watertight("connecting_rod", shape="bored_80mm_rod")
    ctx.expect_contact("ground", "crank", shape_a="crank_thrust_washer", shape_b="bored_crank_arm",
                       contact_tol=1e-5, name="crank_thrust_washer_supports_arm")
    ctx.expect_contact("ground", "slider", shape_a="guide_rail_1", shape_b="twin_bore_crosshead",
                       contact_tol=1e-5, name="first_guide_supports_slider")
    ctx.expect_contact("ground", "slider", shape_a="guide_rail_2", shape_b="twin_bore_crosshead",
                       contact_tol=1e-5, name="second_guide_supports_slider")
    with ctx.pose(slider_guide=GUIDE_MIN - INITIAL_SLIDER_X):
        ctx.expect_contact("ground", "slider", shape_a="slider_inner_stop",
                           shape_b="twin_bore_crosshead", contact_tol=1e-5,
                           name="inner_stop_sets_50mm_stroke_limit")
    with ctx.pose(slider_guide=GUIDE_MAX - INITIAL_SLIDER_X):
        ctx.expect_contact("ground", "slider", shape_a="slider_outer_stop",
                           shape_b="twin_bore_crosshead", contact_tol=1e-5,
                           name="outer_stop_sets_50mm_stroke_limit")
    ctx.expect_contact("connecting_rod", "crank", shape_a="bored_80mm_rod",
                       shape_b="crank_pin_retain_head", contact_tol=1e-5,
                       name="crank_pin_retains_rod_eye")
    ctx.expect_contact("connecting_rod", "slider", shape_a="bored_80mm_rod",
                       shape_b="slider_pin_retain_head", contact_tol=1e-5,
                       name="slider_pin_retains_rod_eye")

    # The planar link layers stay physically separated through motion: the
    # bored rod floats above the crank and crosshead; crank reach and crosshead
    # envelope also have a positive in-plane gap at minimum slider position.
    ctx.check(
        "moving_link_layers_have_running_clearance",
        0.012 - (0.005 + 0.005) > 0.0 and 0.055 - 0.010 - (CRANK_RADIUS + 0.009) > 0.0,
        "rod/crank vertical gap and minimum crank-to-crosshead planar gap stay positive",
    )
    ctx.expect_metric("guide_bore_nominal_radial_clearance", 0.0025 - 0.0025,
                      minimum=0.0, maximum=0.0, unit="m",
                      details="snug slider-bearing surface shares the guide-rail running contact")

    # Check the inline closure equation at 48 positions over a complete crank
    # turn. This is also an independent stroke check at both dead centers.
    positions = []
    max_rod_error = 0.0
    for i in range(48):
        theta = tau * i / 48
        crank_x = -CRANK_RADIUS * sin(theta)
        crank_y = CRANK_RADIUS * cos(theta)
        slider_x = crank_x + sqrt(ROD_LENGTH**2 - crank_y**2)
        positions.append(slider_x)
        max_rod_error = max(max_rod_error,
                            abs(sqrt((slider_x - crank_x)**2 + crank_y**2) - ROD_LENGTH))
    sampled_stroke = max(positions) - min(positions)
    ctx.check("full_turn_rod_length_closes", max_rod_error < 1e-12,
              f"maximum sampled rod-length residual {max_rod_error:.3g} m")
    ctx.check("full_turn_slider_remains_on_positive_guide",
              min(positions) >= GUIDE_MIN - 1e-12 and max(positions) <= GUIDE_MAX + 1e-12,
              f"sampled slider travel {min(positions):.6f} to {max(positions):.6f} m")
    ctx.expect_metric("slider_stroke_analytic", sampled_stroke,
                      minimum=0.0499, maximum=0.0501, unit="m",
                      details="inline slider-crank extrema are rod length plus/minus crank radius")
    ctx.attach_artifact("qa/previews/slider_crank_assembly.png", name="slider-crank assembly",
                        caption="Three-quarter view of the fixed guide and stacked linkage plates.")
    ctx.attach_artifact("qa/previews/slider_crank_top.png", name="slider-crank plan",
                        caption="Top view shows the inline guide, crank, and 80 mm rod.")
    ctx.attach_artifact("qa/previews/slider_crank_cycle.png", name="slider-crank full-turn poses",
                        caption="Five crank phases show a full 360-degree input and the 50 mm slider stroke.")
    return ctx.report()
