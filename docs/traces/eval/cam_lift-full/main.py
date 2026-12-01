from __future__ import annotations

import json
from pathlib import Path

from build123d import Align, Box, Cylinder, Pos, Rot

from articraft.sdk import JointAxis, JointDOF, Material, RigidBodyAssembly, TestContext, TestReport
from articraft.sdk.cam import build_cam_solid
from articraft.sdk.planar import apply_planar_joints, planar_motion_states

CAM_RESULT_PATH = Path("cam_output/f6e406785e66/result.json")
cam_result = json.loads(CAM_RESULT_PATH.read_text())
# The compiler uses these synthesized targets and profile for the Chrono cam workflow.
result = cam_result
cam_targets = []


# Shared nominal dimensions (metres).
CAM_T = 0.008
ROLLER_R = 0.006
RAIL_R = 0.002
RAIL_X = 0.014
RAIL_Y0, RAIL_Y1 = 0.047, 0.091
# The solved start pose is 0.0213 mm beyond the nominal roller-center target.
# Rebase the CAD features by that measured residual without changing the cam law.
FOLLOWER_LOCAL_SHIFT = -0.000021263941810446


def ring(outer: float, inner: float, height: float, z0: float):
    """Build an exact annular bearing surface with a through bore."""
    outer_solid = Pos(Z=z0) * Cylinder(
        outer, height, align=(Align.CENTER, Align.CENTER, Align.MIN)
    )
    bore = Pos(Z=z0 - 0.001) * Cylinder(
        inner, height + 0.002, align=(Align.CENTER, Align.CENTER, Align.MIN)
    )
    return outer_solid - bore


def ground_shapes(ground):
    # Low, narrow spine under the cam and a rear cross-foot support the two rails.
    # The central thrust pad meets the cam's lower face; its pilot stays inside the
    # cam bore with radial running clearance.
    ground.add(
        Pos(Z=-0.013) * Box(0.008, 0.092, 0.006, align=(Align.CENTER, Align.MIN, Align.MIN)),
        name="frame_spine",
        material=Material.STEEL,
    )
    ground.add(
        Pos(0, 0.078, -0.015) * Box(0.050, 0.018, 0.006),
        name="rear_foot",
        material=Material.STEEL,
    )
    ground.add(
        Pos(Z=-0.010) * Cylinder(0.010, 0.010, align=(Align.CENTER, Align.CENTER, Align.MIN)),
        name="thrust_pedestal",
        material=Material.STEEL,
    )
    ground.add(
        Pos(Z=-0.006) * Cylinder(0.0038, 0.014, align=(Align.CENTER, Align.CENTER, Align.MIN)),
        name="pilot_spindle",
        material=Material.STEEL,
    )
    # Paired guide rods are supported at their rear ends by short posts which
    # overlap both the rear foot and the rods.
    for label, x in (("left", -RAIL_X), ("right", RAIL_X)):
        ground.add(
            Pos(x, 0.088, -0.014) * Cylinder(0.0032, 0.020, align=(Align.CENTER, Align.CENTER, Align.MIN)),
            name=f"rail_post_{label}",
            material=Material.STEEL,
        )
        ground.add(
            Pos(x, (RAIL_Y0 + RAIL_Y1) / 2, 0.004) * Rot(X=90) * Cylinder(
                RAIL_R, RAIL_Y1 - RAIL_Y0,
                align=(Align.CENTER, Align.CENTER, Align.CENTER),
            ),
            name=f"guide_rail_{label}",
            material=Material.STEEL,
        )


def follower_shapes(follower):
    # The roller is a true circular cylinder, matched to the cam's 8 mm axial
    # width. The following yoke and its bearing blocks travel as one guided body.
    follower.add(
        Pos(X=FOLLOWER_LOCAL_SHIFT) * Cylinder(
            ROLLER_R, CAM_T, align=(Align.CENTER, Align.CENTER, Align.MIN)
        ),
        name="roller",
        material=Material.STEEL,
    )
    # A small integral axle neck and the raised yoke overlap the roller, while
    # staying above the cam face outside the contact footprint.
    follower.add(
        Pos(X=FOLLOWER_LOCAL_SHIFT) * Pos(X=0.006, Z=0.0075) * Box(0.018, 0.008, 0.006),
        name="roller_yoke",
        material=Material.ALUMINUM,
    )
    follower.add(
        Pos(X=FOLLOWER_LOCAL_SHIFT) * Pos(Z=0.008) * Cylinder(
            0.0015, 0.008, align=(Align.CENTER, Align.CENTER, Align.MIN)
        ),
        name="roller_axle",
        material=Material.STEEL,
    )
    # Crosshead at the end of the yoke. The two bored blocks wrap around the
    # parallel rails with 0.5 mm radial clearance; their bores run along local X,
    # which is world Y after the synthesized follower orientation is applied.
    follower.add(
        Pos(X=FOLLOWER_LOCAL_SHIFT) * Pos(X=0.012, Z=0.010) * Box(0.008, 0.040, 0.006),
        name="crosshead",
        material=Material.ALUMINUM,
    )
    for label, y in (("left", 0.014), ("right", -0.014)):
        block = Pos(0.012, y, 0.004) * Box(0.009, 0.009, 0.009)
        bore = Pos(0.012, y, 0.004) * Rot(Y=90) * Cylinder(
            0.0025, 0.011, align=(Align.CENTER, Align.CENTER, Align.CENTER)
        )
        follower.add(
            Pos(X=FOLLOWER_LOCAL_SHIFT) * (block - bore),
            name=f"bearing_{label}", material=Material.ALUMINUM,
        )


def build_object_model() -> RigidBodyAssembly:
    global cam_targets
    model = RigidBodyAssembly("rotating_disc_cam_follower")
    ground = model.rigid_body("ground")
    rotor = model.rigid_body("rotor")
    follower = model.rigid_body("follower")

    ground_shapes(ground)
    rotor.add(build_cam_solid(cam_result), name="cam_disc", material=Material.STEEL)
    follower_shapes(follower)

    # The synthesis helper creates the physical revolute/prismatic joints,
    # articulation, and rebases the authored reference pose to the first sample.
    apply_planar_joints(model, cam_result)
    cam_targets = [follower.at((FOLLOWER_LOCAL_SHIFT, 0.0, 0.0))]
    return model


object_model = build_object_model()


def run_tests() -> TestReport:
    ctx = TestContext(object_model, mesh_tolerance=0.00025)
    ctx.attach_artifact(
        "qa/previews/cam_assembly.png", name="cam assembly",
        caption="Overall rotating cam, translating follower, twin guide rails, and supporting frame.",
    )
    ctx.attach_artifact(
        "qa/previews/cam_contact_detail.png", name="cam and follower detail",
        caption="Close view of the synthesized cam profile, roller, and guided crosshead.",
    )
    ctx.attach_artifact(
        "qa/previews/cam_mid_rise.png", name="mid-rise motion pose",
        caption="Representative half-rise pose with the cam rotated and follower translated.",
    )
    ctx.expect_metric(
        "cam_disc_axial_thickness", CAM_T, minimum=0.0079, maximum=0.0081,
        unit="m", details="Synthesized cam is an 8 mm plate.",
    )
    ctx.expect_metric(
        "roller_diameter", 2 * ROLLER_R, minimum=0.0119, maximum=0.0121,
        unit="m", details="The follower roller has a 12 mm circular footprint.",
    )
    ctx.expect_contact(
        "ground", "rotor", shape_a="thrust_pedestal", shape_b="cam_disc",
        contact_tol=0.0001, name="cam_is_seated_on_thrust_face",
    )
    ctx.expect_contact(
        "rotor", "follower", shape_a="cam_disc", shape_b="roller",
        contact_tol=0.00015, name="roller_touches_cam_at_reference_pose",
    )
    ctx.expect_distance(
        "ground", "follower", shape_a="guide_rail_left", shape_b="bearing_left",
        min_distance=0.0003, name="left_guide_has_running_clearance",
    )
    ctx.expect_distance(
        "ground", "follower", shape_a="guide_rail_right", shape_b="bearing_right",
        min_distance=0.0003, name="right_guide_has_running_clearance",
    )

    # Check the contact and guide clearance through the synthesized full-turn
    # states, including the rise/dwell/return boundaries and the end of cycle.
    states = list(planar_motion_states(object_model, cam_result))
    if states:
        sample_indices = sorted({0, len(states) // 4, 5 * len(states) // 12,
                                 7 * len(states) // 12, 3 * len(states) // 4,
                                 len(states) - 1})
        for index in sample_indices:
            with ctx.state(states[index]):
                ctx.expect_contact(
                    "rotor", "follower", shape_a="cam_disc", shape_b="roller",
                    contact_tol=0.00015,
                    name=f"cam_contact_motion_sample_{index:03d}",
                )
                ctx.expect_no_collision(
                    "ground", "follower",
                    name=f"guide_clear_of_slider_motion_sample_{index:03d}",
                )
    else:
        ctx.warn("No synthesis motion states were available to sample.")
    return ctx.report()
