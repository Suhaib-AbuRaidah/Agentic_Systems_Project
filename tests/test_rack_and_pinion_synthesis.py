from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from build123d import Box
from harness import WarmEnvironment, run
from test_cam_synthesis import EXAMPLE
from test_gear_pair_synthesis import gear_task, merge_fragment
from test_planar_synthesis import task_spec
from test_planar_transmissions import gear_spec, joint

from articraft.agent.tools import ToolContext, get
from articraft.sdk import RackAndPinionMate, RigidBodyAssembly, build_gear_rack, build_spur_gear
from articraft.sdk._cam_synthesis import synthesize_cam_mechanism
from articraft.sdk._planar_synthesis import SpecificationError, synthesize_planar_mechanism
from articraft.sdk.cam import apply_cam_motion
from articraft.sdk.planar import apply_planar_drives, apply_planar_joints
from articraft.sdk.special_mechanisms.gear_pair import finalize_gear_pairs, prepare_gear_pairs
from articraft.sdk.special_mechanisms.rack_and_pinion import (
    finalize_rack_and_pinion,
    prepare_rack_and_pinion,
)


def add_rack_branch(
    planar: dict,
    *,
    center: tuple[float, float] = (0.0, 0.0),
    radius: float = 0.018,
    side: int = 1,
    yaw: float = 0.0,
    local_frame: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    c, s = math.cos(yaw), math.sin(yaw)
    height = side * (radius + 0.004)
    gx, gy = center[0] - 0.008 * c + height * s, center[1] - 0.008 * s - height * c
    planar["bodies"][0]["frames"]["rack_guide"] = [gx, gy, yaw]
    fx, fy, ftheta = local_frame
    theta = yaw - ftheta
    cr, sr = math.cos(theta), math.sin(theta)
    planar["bodies"].append(
        {
            "id": "rack",
            "pose": [gx + 0.002 * c - cr * fx + sr * fy, gy + 0.002 * s - sr * fx - cr * fy, theta],
            "frames": {"slide": list(local_frame)},
        }
    )
    planar["joints"].append(
        joint("rack_slide", "prismatic", ["ground", "rack_guide"], ["rack", "slide"])
    )
    planar.setdefault("transmissions", [])


def rack_plan() -> dict:
    planar = gear_spec()
    planar["bodies"].pop()
    planar["joints"].pop()
    del planar["bodies"][0]["frames"]["b"]
    planar["transmissions"].clear()
    return planar


def rack_task(
    *, pinion: str = "pinion", shaft: str = "in", side: int = 1, radius: float | None = 0.018
) -> dict:
    return {
        "pinions": [
            {
                "id": pinion,
                "joint": shaft,
                "thickness": 0.006,
                **({"pitch_radius": radius} if radius is not None else {}),
            }
        ],
        "pairs": [
            {
                "id": "rack_mesh",
                "pinion": pinion,
                "rack_joint": "rack_slide",
                "side": side,
                "pitch_line_offset": side * 0.004,
                "offset": 0.002,
                "rack_thickness": 0.006,
                "base_height": 0.005,
            }
        ],
    }


def solve(planar: dict, task: dict) -> dict:
    merge_fragment(planar, prepare_rack_and_pinion(task)["planar_fragment"])
    result = synthesize_planar_mechanism(planar)
    assert result["status"] == "success", result["validation"]
    return result


@pytest.mark.parametrize("side", [-1, 1])
def test_signed_mesh_sizing_with_reversed_guide_and_local_frames(side: int) -> None:
    planar = rack_plan()
    yaw, local = math.pi + 0.24, (0.003, -0.006, 0.21)
    add_rack_branch(planar, side=side, yaw=yaw, local_frame=local)
    planar["bodies"][1]["frames"]["axis"] = [0.004, 0.002, -0.11]
    planar["drivers"][0]["values"] = [0.35, 0.75, 0.55, 1.15]
    spec = rack_task(side=side)
    spec["modules"] = [0.002]
    spec["pairs"][0]["travel"] = [-0.025, 0.025]
    spec["pairs"][0]["end_margin"] = 0.004
    result = solve(planar, spec)
    finalized = finalize_rack_and_pinion(spec, result)
    assert finalized["status"] == "ready", finalized
    pinion, rack = finalized["pinions"]["pinion"], finalized["racks"]["rack_mesh"]
    assert pinion["center_xy_m"] == [0.004, 0.002]
    assert pinion["build_spur_gear"]["tooth_count"] == 18
    assert rack["ratio_m_per_rad"] == pytest.approx(side * 0.018)
    assert rack["pinion_axis_offset_m"] == pytest.approx(side * 0.022)
    assert rack["rebased_offset_m"] == pytest.approx(0, abs=1e-8)
    assert rack["travel_range_m"] == [-0.025, 0.025]
    assert rack["contact_span_m"] == pytest.approx([-0.017, 0.033])
    assert rack["rotation_rad"] == pytest.approx(local[2] + (math.pi if side == -1 else 0))
    dx, dy = (rack["center_xy_m"][i] - local[i] for i in range(2))
    center_x = math.cos(local[2]) * dx + math.sin(local[2]) * dy
    assert -math.sin(local[2]) * dx + math.cos(local[2]) * dy == pytest.approx(side * 0.004)
    lo, hi = rack["contact_span_m"]
    assert center_x - rack["length_m"] / 2 <= lo - rack["end_margin_m"] + 1e-10
    assert center_x + rack["length_m"] / 2 >= hi + rack["end_margin_m"] - 1e-10
    assert rack["max_rolling_error_m"] < 1e-8
    assert build_spur_gear(**pinion["build_spur_gear"]).is_valid
    rack_solid = build_gear_rack(**rack["build_gear_rack"])
    assert rack_solid.is_valid
    assert pytest.approx(rack["length_m"]) == rack_solid.bounding_box().size.X


def test_workspace_tool_outputs_a_rebased_sdk_mate(tmp_path: Path) -> None:
    env = WarmEnvironment(output_dir=tmp_path)
    run_dir = env.create_run("rack-test")
    workspace = run_dir / "workspace"
    main = (workspace / "main.py").read_bytes()
    context = ToolContext(env, run_dir, workspace)
    tool = get("synthesize_rack_and_pinion")
    task = rack_task(radius=None)
    task["modules"] = [0.002]
    task["pinions"][0]["tooth_count"] = 18
    (workspace / "rack.json").write_text(json.dumps(task))
    args = {"operation": "prepare", "task_path": "rack.json"}
    prepared = run(tool.run(context, args))
    assert prepared["status"] == "prepared"
    fragment = json.loads((workspace / prepared["fragment_path"]).read_text())
    assert fragment["pitch_radii"] == pytest.approx({"pinion": 0.018})
    planar = rack_plan()
    add_rack_branch(planar)
    merge_fragment(planar, fragment)
    (workspace / "planar.json").write_text(json.dumps(planar))
    solved = run(get("synthesize_planar_mechanism").run(context, {"task_path": "planar.json"}))
    assert solved["status"] == "success", solved
    finalized = run(
        tool.run(
            context, args | {"operation": "finalize", "planar_result_path": solved["result_path"]}
        )
    )
    assert finalized["status"] == "ready"
    finalized = json.loads((workspace / finalized["result_path"]).read_text())
    model = RigidBodyAssembly("rack_mate")
    for name in ("input", "rack", "ground"):
        model.rigid_body(name).add(Box(0.003, 0.003, 0.002), name="test_shape")
    result = json.loads((workspace / solved["result_path"]).read_text())
    apply_planar_joints(model, result)
    apply_planar_drives(model, result)
    (mate,) = model.mates
    assert isinstance(mate, RackAndPinionMate)
    rack = finalized["racks"]["rack_mesh"]
    assert mate.ratio == pytest.approx(rack["ratio_m_per_rad"])
    assert mate.offset == pytest.approx(rack["rebased_offset_m"], abs=1e-8)
    assert (workspace / "main.py").read_bytes() == main


def test_adjustable_radius_and_both_offsets_are_solved() -> None:
    planar = rack_plan()
    add_rack_branch(planar)
    planar["bodies"][-1]["points"] = {"tip": {"xy": [0, 0], "free": []}}
    planar["targets"] = [
        {
            "body": "rack",
            "point": "tip",
            "positions": [
                [-0.008 + 0.002 + 0.018 * a, -0.022] for a in planar["drivers"][0]["values"]
            ],
        }
    ]
    planar["options"].update(regularization=0, smoothness=0, trajectory_tolerance=1e-7)
    spec = rack_task()
    spec["pinions"][0]["pitch_radius"] = {"value": 0.016, "bounds": [0.012, 0.024]}
    spec["pairs"][0].update(
        pitch_line_offset={"value": 0, "bounds": [-0.004, 0.008]},
        offset={"value": 0, "bounds": [-0.005, 0.008]},
    )
    spec["modules"] = [0.002]
    result = solve(planar, spec)
    finalized = finalize_rack_and_pinion(spec, result)
    assert finalized["status"] == "ready", finalized
    rack = finalized["racks"]["rack_mesh"]
    assert rack["pitch_line_offset_m"] == pytest.approx(0.004, abs=1e-8)
    assert rack["offset_m"] == pytest.approx(0.002, abs=1e-8)
    assert result["mechanism"]["pitch_radii"]["pinion"]["value"] == pytest.approx(0.018, abs=1e-8)


def test_stock_teeth_can_require_a_repeat_with_a_fixed_realizable_radius() -> None:
    planar = rack_plan()
    add_rack_branch(planar, radius=0.019)
    task = rack_task(radius=0.019)
    task["pinions"][0].update(
        pitch_radius={"value": 0.019, "bounds": [0.016, 0.022]}, tooth_count=18
    )
    task["pairs"][0]["pitch_line_offset"] = {"value": 0.004, "bounds": [0.003, 0.007]}
    task["modules"] = [0.002]
    result = solve(planar, task)
    first = finalize_rack_and_pinion(task, result)
    assert first["status"] == "repeat_planar_synthesis", first
    assert first["requirement_deviations"] == []
    assert first["racks"]["rack_mesh"]["max_pitch_line_error_m"] > 1e-4
    optimized = result["mechanism"]["pitch_radii"]["pinion"]["value"]
    assert first["pinions"]["pinion"]["pitch_radius_delta_m"] == pytest.approx(0.018 - optimized)
    merge_fragment(planar, first["realizable_planar_fragment"])
    resolved = synthesize_planar_mechanism(planar)
    final = finalize_rack_and_pinion(task, resolved)
    assert final["status"] == "ready", final
    assert final["racks"]["rack_mesh"]["pitch_line_offset_m"] == pytest.approx(0.005, abs=1e-7)


def test_shared_gear_pinion_preserves_tooth_size_and_reference_rotation() -> None:
    planar = gear_spec()
    add_rack_branch(planar, center=(0.05, 0), radius=0.03, side=-1, yaw=0.6)
    gears = gear_task()
    gears["pressure_angle"] = math.radians(18)
    task = rack_task(pinion="wheel", shaft="out", side=-1, radius=None)
    merge_fragment(planar, prepare_gear_pairs(gears)["planar_fragment"])
    solved = solve(planar, task)
    with pytest.raises(SpecificationError, match="Finalize the shared gear pairs"):
        finalize_rack_and_pinion(task, solved)
    gear_result = finalize_gear_pairs(gears, solved)
    assert gear_result["status"] == "ready", gear_result
    final = finalize_rack_and_pinion(task, solved, gear_result)
    assert final["status"] == "ready", final
    gear, pinion = gear_result["gears"]["wheel"], final["pinions"]["wheel"]
    assert pinion["build_spur_gear"] == gear["build_spur_gear"]
    assert pinion["rotation_rad"] == gear["rotation_rad"]
    assert (
        final["racks"]["rack_mesh"]["build_gear_rack"]["pressure_angle"] == gears["pressure_angle"]
    )
    assert final["composed_transmissions"]["mesh"]["within_tolerance"]
    gears["modules"] = [0.002]
    gears["gears"][0]["tooth_count"] = 18
    gears["gears"][1]["tooth_count"] = 30
    changed_gear = finalize_gear_pairs(gears, solved)
    assert changed_gear["status"] == "repeat_planar_synthesis"
    shared_repeat = finalize_rack_and_pinion(task, solved, changed_gear)
    assert shared_repeat["status"] == "repeat_planar_synthesis"
    assert shared_repeat["shared_gear_status"] == changed_gear["status"]
    assert shared_repeat["racks"]["rack_mesh"]["max_rolling_error_m"] < 1e-8


def test_rack_composes_with_a_closed_slider_crank() -> None:
    planar = task_spec(driver_only=True)
    add_rack_branch(planar)
    task = rack_task(shaft="base")
    result = solve(planar, task)
    final = finalize_rack_and_pinion(task, result)
    assert final["status"] == "ready", final
    assert result["validation"]["sampled_mobility_rank_min"] == 1
    assert final["racks"]["rack_mesh"]["travel_range_m"] == pytest.approx(
        [0.002 + 0.018 * a for a in (-0.6, 1.5)]
    )


def test_rack_composes_with_cam_synthesis_and_native_mate_registration() -> None:
    planar = json.loads(EXAMPLE.read_text())
    planar["units"] = "m"
    for body in planar["bodies"]:
        body["pose"][:2] = [v / 1000 for v in body["pose"][:2]]
        for frame in body["frames"].values():
            frame["pose"][:2] = [v / 1000 for v in frame["pose"][:2]]
            for key, bounds in frame.get("bounds", {}).items():
                frame["bounds"][key] = [v / 1000 for v in bounds]
    planar["targets"][0]["positions"] = [
        [x / 1000, y / 1000] for x, y in planar["targets"][0]["positions"]
    ]
    for key in ("closure_tolerance", "trajectory_tolerance"):
        planar["options"][key] /= 1000
    cam = planar["cam"]
    cam["thickness"] /= 1000
    cam["bore_radius"] /= 1000
    cam["contacts"][0]["footprint"]["radius"] /= 1000
    for key in ("min_radius", "max_radius", "contact_tolerance", "penetration_tolerance"):
        cam["profile"][key] /= 1000
    add_rack_branch(planar)
    spec = rack_task(shaft="input")
    merge_fragment(planar, prepare_rack_and_pinion(spec)["planar_fragment"])
    result = synthesize_cam_mechanism(planar)
    assert result["status"] == "success", result["validation"]
    final = finalize_rack_and_pinion(spec, result)
    assert final["status"] == "ready", final
    assert final["racks"]["rack_mesh"]["travel_range_m"] == pytest.approx(
        [0.002, 0.002 + 0.018 * math.tau]
    )
    model = RigidBodyAssembly("rack_cam")
    for body in planar["bodies"]:
        model.rigid_body(body["id"]).add(Box(0.003, 0.003, 0.002), name="test_shape")
    apply_planar_joints(model, result)
    apply_cam_motion(model, result)
    assert {mate.kind for mate in model.mates} == {"path", "rack_and_pinion"}


def test_fixed_short_rack_reports_required_teeth() -> None:
    planar = rack_plan()
    add_rack_branch(planar)
    task = rack_task()
    task["pinions"][0]["tooth_count"] = 18
    task["modules"] = [0.002]
    task["pairs"][0]["rack_tooth_count"] = 2
    finalized = finalize_rack_and_pinion(task, solve(planar, task))
    assert finalized["status"] == "incompatible"
    assert finalized["minimum_rack_tooth_counts"]["rack_mesh"] > 2


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"side": 0}, "side"),
        ({"travel": [1, 0]}, "ordered"),
        ({"rack_tooth_count": 0}, "positive integer"),
        ({"pinion": "missing"}, "declared pinion"),
    ],
)
def test_rejects_invalid_specialized_input(changes: dict, message: str) -> None:
    task = rack_task()
    task["pairs"][0].update(changes)
    with pytest.raises(SpecificationError, match=message):
        prepare_rack_and_pinion(task)
