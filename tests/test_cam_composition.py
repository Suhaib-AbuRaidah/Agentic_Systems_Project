from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest
from build123d import Box
from harness import run
from test_gear_pair_synthesis import merge_fragment
from test_planar_transmissions import joint
from test_rack_and_pinion_synthesis import add_rack_branch, rack_task

from articraft.agent.tools import ToolContext, get
from articraft.agent.workspace.local import LocalWorkspace
from articraft.sdk import RigidBodyAssembly
from articraft.sdk._planar_synthesis import PlanarModel, SpecificationError
from articraft.sdk.cam import apply_cam_motions, build_cam_solid, load_cam_result
from articraft.sdk.planar import apply_planar_joints
from articraft.sdk.special_mechanisms.cam import finalize_cam_mechanism, prepare_cam_mechanism
from articraft.sdk.special_mechanisms.gear_pair import finalize_gear_pairs, prepare_gear_pairs
from articraft.sdk.special_mechanisms.rack_and_pinion import (
    finalize_rack_and_pinion,
    prepare_rack_and_pinion,
)


def composed_task(waypoints: int = 48) -> tuple[dict, dict, dict, dict]:
    angles = [i * math.tau / (waypoints - 1) for i in range(waypoints)]
    planar = {
        "units": "m",
        "bodies": [{"id": "ground", "ground": True, "frames": {}}],
        "joints": [],
        "targets": [],
        "drivers": [{"joint": "shaft_a", "values": angles}],
        "transmissions": [],
        "design": {"mode": "explicit"},
        "options": {"closure_tolerance": 1e-7, "regularization": 0, "smoothness": 0},
    }
    cams = []
    ground = planar["bodies"][0]["frames"]
    for suffix, x, phase in (("a", 0, 0), ("b", 0.14, 0.7)):
        rotor, follower = f"rotor_{suffix}", f"follower_{suffix}"
        shaft, guide = f"shaft_{suffix}", f"guide_{suffix}"
        ground[shaft] = [x, 0, 0]
        ground[guide] = [x, 0, math.pi / 2]
        positions = [[x, 0.064 + 0.006 * math.sin(angle + phase)] for angle in angles]
        planar["bodies"].extend(
            [
                {"id": rotor, "pose": [x, 0, 0], "frames": {"shaft": [0, 0, 0]}},
                {
                    "id": follower,
                    "pose": [*positions[0], 0],
                    "frames": {"slide": [0, 0, math.pi / 2]},
                    "points": {"roller": [0, 0]},
                },
            ]
        )
        planar["joints"].extend(
            [
                joint(shaft, "revolute", ["ground", shaft], [rotor, "shaft"]),
                joint(guide, "prismatic", ["ground", guide], [follower, "slide"]),
            ]
        )
        planar["targets"].append({"body": follower, "point": "roller", "positions": positions})
        cams.append(
            {
                "id": suffix,
                "body": rotor,
                "shaft_frame": "shaft",
                "thickness": 0.008 if suffix == "a" else 0.011,
                "bore_radius": 0.005,
                "contacts": [
                    {"body": follower, "footprint": {"type": "circle", "radius": 0.006}},
                ],
                "profile": {
                    "min_radius": 0.02,
                    "max_radius": 0.09,
                    "motion_substeps": 2 if suffix == "a" else 4,
                    "contact_tolerance": 0.00035,
                    "penetration_tolerance": 0.00006,
                },
            }
        )
    gear_task = {
        "gears": [
            {"id": f"gear_{suffix}", "joint": f"shaft_{suffix}", "tooth_count": 35}
            for suffix in ("a", "b")
        ],
        "pairs": [{"id": "gear_mesh", "gears": ["gear_a", "gear_b"]}],
        "modules": [0.004],
    }
    add_rack_branch(planar, radius=0.07)
    rack = rack_task(pinion="gear_a", shaft="shaft_a", radius=None)
    return planar, {"cams": cams}, gear_task, rack


def test_shared_special_mechanism_tool_workflow(tmp_path: Path) -> None:
    planar, cams, gear, rack = composed_task(waypoints=73)
    rotor = next(body for body in planar["bodies"] if body["id"] == "rotor_b")
    rotor["frames"]["mount"] = [0, 0, 0]
    planar["bodies"].append({"id": "disc_b", "pose": [0.14, 0, 0], "frames": {"mount": [0, 0, 0]}})
    planar["joints"].append(joint("mount", "fixed", ["rotor_b", "mount"], ["disc_b", "mount"]))
    cams["cams"][1]["body"] = "disc_b"
    del cams["cams"][1]["shaft_frame"]
    env = LocalWorkspace(output_dir=tmp_path)
    run_dir = env.create_run("mixed-mechanism")
    workspace = run_dir / "workspace"
    main = (workspace / "main.py").read_bytes()
    context = ToolContext(env, run_dir, workspace)
    prepared = []
    tasks = (
        ("synthesize_gear_pairs", "gears.json", gear),
        ("synthesize_rack_and_pinion", "racks.json", rack),
        ("synthesize_cam_mechanism", "cams.json", cams),
    )
    (workspace / "topology.json").write_text(json.dumps(planar))
    for tool, path, task in tasks:
        (workspace / path).write_text(json.dumps(task))
        reply = run(get(tool).run(context, {"operation": "prepare", "task_path": path}))
        assert reply["status"] == "prepared" and "planar_fragment" not in reply
        prepared.append(reply["fragment_path"])
    subprocess.run(
        [
            sys.executable,
            "docs/sdk/examples/compose_planar_fragments.py",
            "topology.json",
            "planar.json",
            *prepared,
        ],
        cwd=workspace,
        check=True,
    )
    solved = run(get("synthesize_planar_mechanism").run(context, {"task_path": "planar.json"}))
    assert solved["status"] == "success", solved
    assert "motion" not in solved
    original = (workspace / solved["result_path"]).read_bytes()
    results = {}
    for tool, path, _ in tasks:
        args = {
            "operation": "finalize",
            "task_path": path,
            "planar_result_path": solved["result_path"],
        }
        if path == "racks.json":
            args["gear_result_path"] = results["gears.json"]["result_path"]
        finalized = run(get(tool).run(context, args))
        assert finalized["status"] == "ready", finalized
        results[path] = finalized
    cam_report = results["cams.json"]
    assert cam_report["registered_for_compile"] and "cam_geometries" not in cam_report
    assert (workspace / "main.py").read_bytes() == main
    assert (workspace / solved["result_path"]).read_bytes() == original
    saved = workspace / cam_report["result_path"]
    manifest = json.loads(saved.read_text())
    assert not {"motion", "cam_geometry", "cam_geometries"} & manifest.keys()
    assert (saved.parent / manifest["planar_result_path"]).resolve() == workspace / solved[
        "result_path"
    ]
    result = load_cam_result(saved, workspace=workspace)
    assert result["motion"] == json.loads(original)["motion"]
    assert len(result["motion"]["body_poses"]) == 73
    assert len(result["motion"]["intermediate"]) == 288
    assert result["cam_geometries"].keys() == {"a", "b"}
    assert (
        json.loads((workspace / cam_report["profiles_path"]).read_text())
        == result["cam_geometries"]
    )
    assert (
        json.loads((workspace / cam_report["diagnostics_path"]).read_text())
        == result["validation"]["cams"]
    )
    rack_report = json.loads((workspace / results["racks.json"]["result_path"]).read_text())
    assert rack_report["pinions"]["gear_a"]["build_spur_gear"]["tooth_count"] == 35

    if not all(
        (Path(sys.prefix) / "opt" / f"articraft-{kind}" / "bin/python").is_file()
        for kind in ("freecad", "chrono")
    ):
        return
    (workspace / "main.py").write_text(
        """
from math import tau

from build123d import Align, Box, Cylinder, Pos

from articraft.sdk import RigidBodyAssembly, TestContext
from articraft.sdk.cam import build_cam_solid, load_cam_result
from articraft.sdk.planar import apply_planar_joints, planar_motion_states

result = load_cam_result("CAM_RESULT_FILE")
object_model = RigidBodyAssembly("mixed")
cam_targets = []
for name in ("ground", "rotor_b", "rack"):
    object_model.rigid_body(name).add(Pos(Z=-0.02) * Box(0.002, 0.002, 0.002), name="support")
for index, (cam, disc) in enumerate((("a", "rotor_a"), ("b", "disc_b")), 1):
    z = Pos(Z=index * 0.02)
    object_model.rigid_body(disc).add(z * build_cam_solid(result, cam_id=cam), name="disc")
    follower = object_model.rigid_body(f"follower_{cam}")
    roller = Cylinder(0.006, 0.008, align=(Align.CENTER, Align.CENTER, Align.MIN))
    follower.add(z * roller, name="roller")
    cam_targets.append(follower.at((0, 0, 0)))
apply_planar_joints(object_model, result)
object_model.mate("gear_mesh", "gear", "shaft_a", "shaft_b", ratio=-1)


def run_tests():
    ctx = TestContext(object_model)
    state = tuple(planar_motion_states(object_model, result))[-1]
    positions = state.dof_positions
    angle = positions["shaft_a.rotZ"]
    ctx.check("passive gear completed a revolution", abs(positions["shaft_b.rotZ"] + tau) < 1e-7)
    ctx.check("passive rack followed the pinion", abs(positions["rack_slide.transX"] - 0.07 * angle) < 1e-7)
    with ctx.state(state):
        ctx.expect_contact("rotor_a", "follower_a", contact_tol=0.00035)
        ctx.expect_contact("disc_b", "follower_b", contact_tol=0.00035)
    return ctx.report()
""".replace("CAM_RESULT_FILE", cam_report["result_path"])
    )
    compiled = env.compile_path(run_dir)
    assert compiled["status"] == "success", compiled.get("error") or compiled.get("test_report")
    checks = compiled["test_report"]["checks"]
    assert "cam a roller contact on the physical profile" in checks
    assert "cam b roller contact on the physical profile" in checks
    with ZipFile(compiled["fcstd"]) as document:
        xml = document.read("Document.xml")
    assert b"Drive_synthesis_shaft_a" in xml and b"Drive_synthesis_shaft_b" not in xml
    assert b"PitchDistance" in xml


def test_multiple_cams_finalize_one_external_solve_with_gear_and_rack(monkeypatch) -> None:
    planar, cams, gear, rack = composed_task()
    fragment = prepare_cam_mechanism(cams)["planar_fragment"]
    assert fragment["options"]["verify_substeps"] == 4
    assert {record["type"] for record in fragment["geometry_constraints"]} == {"frame_position"}
    planar["options"].update(fragment.pop("options"))
    planar.update(fragment)
    merge_fragment(planar, prepare_gear_pairs(gear)["planar_fragment"])
    merge_fragment(planar, prepare_rack_and_pinion(rack)["planar_fragment"])
    solved = PlanarModel(planar).solve()
    assert solved["status"] == "success", solved["validation"]
    assert "cam_geometry" not in solved and "cam_geometries" not in solved

    def prohibit_solve(*args, **kwargs):
        pytest.fail("CAM finalization tried to run the planar optimizer")

    monkeypatch.setattr(PlanarModel, "solve", prohibit_solve)
    with pytest.raises(SpecificationError, match="Finalize all CAM IDs"):
        finalize_cam_mechanism({"cams": cams["cams"][:1]}, solved)
    finalized = finalize_cam_mechanism(cams, solved)
    assert finalized["status"] == "success", finalized["validation"]["cams"]
    assert finalized["motion"] == solved["motion"]
    assert finalized["optimization"] == solved["optimization"]
    assert finalized["validation"]["cam_contact_pass"]
    assert finalized["cam_geometries"].keys() == {"a", "b"}
    assert (
        finalized["cam_geometries"]["a"]["profile_radii"]
        != finalized["cam_geometries"]["b"]["profile_radii"]
    )
    for name, thickness in (("a", 0.008), ("b", 0.011)):
        cam = finalized["validation"]["cams"][name]
        assert cam["dense_motion"]["sample_count"] == len(solved["motion"]["body_poses"]) + len(
            solved["motion"]["intermediate"]
        )
        assert cam["contact"]["peak_pressure_angle_degrees_estimate"] > 0
        assert cam["contact"]["min_abs_profile_curvature_radius_length_units_estimate"] > 0
        assert (
            pytest.approx(thickness)
            == build_cam_solid(finalized, cam_id=name).bounding_box().size.Z
        )
    with pytest.raises(ValueError, match="Select a CAM by ID"):
        build_cam_solid(finalized)

    gears = finalize_gear_pairs(gear, finalized)
    assert gears["status"] == "ready", gears
    rack_result = finalize_rack_and_pinion(rack, finalized, gears)
    assert rack_result["status"] == "ready", rack_result
    assert rack_result["racks"]["rack_mesh"]["travel_range_m"] == pytest.approx(
        [0.002, 0.002 + 0.07 * math.tau]
    )
    model = RigidBodyAssembly("composed")
    for body in finalized["mechanism"]["bodies"]:
        model.rigid_body(body["id"]).add(Box(0.001, 0.001, 0.001), name="test_shape")
    apply_planar_joints(model, finalized)
    _, contacts = apply_cam_motions(model, finalized)
    assert contacts.keys() == {"a", "b"}
    assert sorted(mate.kind for mate in model.mates) == ["gear", "path", "path", "rack_and_pinion"]

    limited = copy.deepcopy(cams)
    limited["cams"][0]["profile"]["max_radius"] = 0.03
    limited["cams"][1]["profile"]["max_pressure_angle_deg"] = 0.1
    rejected = finalize_cam_mechanism(limited, solved)
    assert rejected["status"] == "infeasible_or_unverified"
    assert solved["status"] == "success"
    assert rejected["motion"] == solved["motion"]
    assert rejected["validation"]["cams"]["a"]["contact"]["max_contact_gap_length_units"] > 0.01
    assert (
        "Estimated pressure angle exceeds the specified limit"
        in rejected["validation"]["cams"]["b"]["warnings"]
    )
    sparse = {**solved, "motion": {**solved["motion"], "intermediate": []}}
    with pytest.raises(SpecificationError, match="saved intermediate poses"):
        finalize_cam_mechanism(cams, sparse)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("contacts", [], "nonempty"),
        ("thickness", -0.001, "thickness"),
        ("shaft_frame", 123, "shaft_frame"),
        ("profile", {"min_radius": 2, "max_radius": 1}, "min_radius"),
    ],
)
def test_prepare_validates_cam_and_follower_data(field: str, value, message: str) -> None:
    _, cam, _, _ = composed_task()
    cam["cams"][0][field] = value
    with pytest.raises(SpecificationError, match=message):
        prepare_cam_mechanism(cam)


def test_polygon_and_capsule_envelopes_from_the_same_saved_poses() -> None:
    footprints = [
        {
            "type": "polygon",
            "vertices": [[-0.003, -0.004], [0.003, -0.004], [0.003, 0.004], [-0.003, 0.004]],
        },
        {"type": "capsule", "a": [-0.003, 0], "b": [0.003, 0], "radius": 0.004},
    ]
    task = {
        "cams": [
            {
                "id": shape["type"],
                "body": "rotor",
                "shaft_frame": "axis",
                "contacts": [{"body": "follower", "footprint": shape}],
                "profile": {"min_radius": 0.02, "max_radius": 0.08},
            }
            for shape in footprints
        ]
    }
    fragment = prepare_cam_mechanism(task)["planar_fragment"]
    assert len(fragment["geometry_constraints"]) == 1
    planar = {
        "bodies": [
            {"id": "base", "ground": True, "frames": {"axis": [0, 0, 0], "follower": [0, 0.06, 0]}},
            {"id": "rotor", "frames": {"axis": [0, 0, 0]}},
            {"id": "follower", "pose": [0, 0.06, 0], "frames": {"mount": [0, 0, 0]}},
        ],
        "joints": [
            joint("axis", "revolute", ["base", "axis"], ["rotor", "axis"]),
            joint("mount", "fixed", ["base", "follower"], ["follower", "mount"]),
        ],
        "drivers": [{"joint": "axis", "values": [i * math.tau / 31 for i in range(32)]}],
        "design": {"mode": "explicit"},
        **fragment,
    }
    finalized = finalize_cam_mechanism(task, PlanarModel(planar).solve())
    assert finalized["status"] == "success", finalized["validation"]["cams"]
    for checks in finalized["validation"]["cams"].values():
        assert checks["min_profile_radius"] == pytest.approx(0.056, abs=0.0001)
        assert checks["max_profile_radius"] == pytest.approx(0.056, abs=0.0001)
