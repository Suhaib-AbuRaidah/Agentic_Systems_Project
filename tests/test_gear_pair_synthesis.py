from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from harness import WarmEnvironment, run
from test_planar_transmissions import add_rack, gear_spec, joint

from articraft.agent.tools import ToolContext, get
from articraft.sdk import (
    GearMate,
    RigidBodyAssembly,
    build_spur_gear,
    spur_center_distance,
    spur_ratio,
)
from articraft.sdk._planar_synthesis import (
    PlanarModel,
    SpecificationError,
    synthesize_planar_mechanism,
)
from articraft.sdk.planar import apply_planar_drives, apply_planar_joints
from articraft.sdk.special_mechanisms.gear_pair import finalize_gear_pairs, prepare_gear_pairs


def gear_task() -> dict:
    return {
        "gears": [
            {"id": "pinion", "joint": "in", "thickness": 0.006},
            {"id": "wheel", "joint": "out", "thickness": 0.006},
        ],
        "pairs": [
            {
                "id": "mesh",
                "gears": ["pinion", "wheel"],
                "ratio": -2 / 3,
                "shaft_spacing": 0.05,
                "phase": 0.11,
            }
        ],
    }


def merge_fragment(planar: dict, fragment: dict) -> None:
    planar.setdefault("pitch_radii", {}).update(fragment["pitch_radii"])
    records = {t["id"]: t for t in planar["transmissions"]}
    records.update({t["id"]: t for t in fragment["transmissions"]})
    planar["transmissions"] = list(records.values())


def solve(planar: dict, task: dict) -> dict:
    merge_fragment(planar, prepare_gear_pairs(task)["planar_fragment"])
    result = synthesize_planar_mechanism(planar)
    assert result["status"] == "success", result["validation"]
    return result


def test_registered_subtool_prepares_and_finalizes_a_workspace_task(tmp_path: Path) -> None:
    env = WarmEnvironment(output_dir=tmp_path)
    run_dir = env.create_run("gear-pair")
    workspace = run_dir / "workspace"
    context = ToolContext(env, run_dir, workspace)
    main = (workspace / "main.py").read_bytes()
    tool = get("synthesize_gear_pairs")
    args = {"operation": "prepare", "task_path": "gears.json"}
    (workspace / "gears.json").write_text(json.dumps(gear_task()))
    prepared = run(tool.run(context, args))
    assert prepared["status"] == "prepared"
    fragment = json.loads((workspace / prepared["fragment_path"]).read_text())
    assert fragment["pitch_radii"] == pytest.approx({"pinion": 0.02, "wheel": 0.03})
    planar = gear_spec()
    merge_fragment(planar, fragment)
    (workspace / "planar.json").write_text(json.dumps(planar))
    report = run(get("synthesize_planar_mechanism").run(context, {"task_path": "planar.json"}))
    assert report["status"] == "success", report
    finalized = run(
        tool.run(
            context, args | {"operation": "finalize", "planar_result_path": report["result_path"]}
        )
    )
    assert finalized["status"] == "ready", finalized
    finalized = json.loads((workspace / finalized["result_path"]).read_text())
    assert finalized["requirement_deviations"] == []
    gears = finalized["gears"]
    pinion = gears["pinion"]["build_spur_gear"]
    wheel = gears["wheel"]["build_spur_gear"]
    assert (pinion["tooth_count"], wheel["tooth_count"]) == (18, 27)
    assert pinion["module"] == pytest.approx(wheel["module"])
    assert build_spur_gear(**pinion).is_valid
    assert build_spur_gear(**wheel).is_valid
    pair = finalized["pairs"]["mesh"]
    assert pair["shaft_spacing_m"] == pytest.approx(spur_center_distance(pinion["module"], 18, 27))
    assert pair["ratio"] == spur_ratio(18, 27)
    assert pair["rebased_phase_rad"] == pytest.approx(0, abs=1e-8)
    model = RigidBodyAssembly("gear_pair")
    for name, kwargs in [("ground", pinion), ("input", pinion), ("output", wheel)]:
        model.rigid_body(name).add(build_spur_gear(**kwargs), name="test_shape")
    solved = json.loads((workspace / report["result_path"]).read_text())
    apply_planar_joints(model, solved)
    apply_planar_drives(model, solved)
    (mate,) = model.mates
    assert isinstance(mate, GearMate)
    assert mate.ratio == pytest.approx(pair["ratio"])
    assert mate.phase == pytest.approx(pair["rebased_phase_rad"], abs=1e-8)
    assert (workspace / "main.py").read_bytes() == main

    (workspace / "stock_gears.json").write_text(json.dumps(gear_task() | {"modules": [0.004]}))
    repeat = run(
        tool.run(
            context,
            {
                "operation": "finalize",
                "task_path": "stock_gears.json",
                "planar_result_path": report["result_path"],
            },
        )
    )
    assert repeat["status"] == "repeat_planar_synthesis", repeat
    revision = json.loads((workspace / repeat["result_path"]).read_text())
    assert revision["requirement_deviations"]
    assert revision["realizable_planar_fragment"]["pitch_radii"] != fragment["pitch_radii"]


def test_adjustable_ratio_and_spacing_are_solved_as_bounds() -> None:
    task = gear_task()
    task["pairs"][0].update(
        ratio={"value": -0.75, "bounds": [-0.85, -0.55]},
        shaft_spacing={"value": 0.044, "bounds": [0.04, 0.06]},
    )
    planar = gear_spec()
    planar["targets"] = [
        {
            "body": "output",
            "orientations": [0.11 - 2 / 3 * a for a in planar["drivers"][0]["values"]],
        }
    ]
    planar["options"].update(regularization=0, smoothness=0, orientation_tolerance=1e-7)
    report = solve(planar, task)
    assert {change["path"] for change in report["design_changes"]} == {
        "pitch_radii.pinion",
        "pitch_radii.wheel",
    }
    assert report["mechanism"]["pitch_radii"]["wheel"]["value"] == pytest.approx(0.03)
    assert finalize_gear_pairs(task, report)["status"] == "ready"


def test_one_module_and_fixed_counts_supply_missing_radii() -> None:
    task = gear_task()
    task["pairs"][0].pop("ratio")
    task["pairs"][0].pop("shaft_spacing")
    task["gears"][0]["tooth_count"] = 20
    task["gears"][1]["tooth_count"] = 30
    task["modules"] = [0.002]
    fragment = prepare_gear_pairs(task)["planar_fragment"]
    assert fragment["pitch_radii"] == pytest.approx({"pinion": 0.02, "wheel": 0.03})
    assert finalize_gear_pairs(task, solve(gear_spec(), task))["status"] == "ready"


def test_prescribed_ratio_is_enforced_when_radii_are_adjustable() -> None:
    task = gear_task()
    task["gears"][0]["pitch_radius"] = {"value": 0.021, "bounds": [0.015, 0.035]}
    task["gears"][1]["pitch_radius"] = {"value": 0.033, "bounds": [0.025, 0.045]}
    planar = gear_spec()
    report = solve(planar, task)
    assert report["mechanism"]["pitch_radii"]["pinion"]["value"] == pytest.approx(0.02)
    assert report["mechanism"]["pitch_radii"]["wheel"]["value"] == pytest.approx(0.03)
    task["pairs"][0]["ratio"] = -0.9
    task["gears"][0]["pitch_radius"] = 0.02
    task["gears"][1]["pitch_radius"] = 0.03
    merge_fragment(planar, prepare_gear_pairs(task)["planar_fragment"])
    report = PlanarModel(planar).solve()
    assert report["status"] == "infeasible_or_unverified"
    assert report["validation"]["gear_design_bound_violations"]["ratio"] > 0.2


def test_two_meshes_share_one_optimized_gear_and_one_module() -> None:
    planar = gear_spec()
    planar["bodies"][0]["frames"]["c"] = [0.05, 0.07, 0]
    planar["bodies"].append({"id": "last", "pose": [0.05, 0.07, 0], "frames": {"axis": [0, 0, 0]}})
    planar["joints"].append(joint("last", "revolute", ["ground", "c"], ["last", "axis"]))
    task = gear_task()
    task["gears"][0]["pitch_radius"] = 0.02
    task["gears"][1]["pitch_radius"] = {"value": 0.027, "bounds": [0.024, 0.036]}
    task["gears"].append({"id": "last", "joint": "last", "pitch_radius": 0.04})
    task["pairs"][0].pop("ratio")
    task["pairs"][0].pop("shaft_spacing")
    task["pairs"].append({"id": "second_mesh", "gears": ["wheel", "last"]})
    task["modules"] = [0.002]
    report = solve(planar, task)
    assert [change["path"] for change in report["design_changes"]] == ["pitch_radii.wheel"]
    assert report["validation"]["sampled_mobility_rank_min"] == 1
    finalized = finalize_gear_pairs(task, report)
    assert finalized["status"] == "ready", finalized
    gears = finalized["gears"]
    assert [item["build_spur_gear"]["tooth_count"] for item in gears.values()] == [20, 30, 40]
    assert all(item["build_spur_gear"]["module"] == 0.002 for item in gears.values())
    assert all(
        item["initial_tooth_alignment_error_rad"] < 1e-12 for item in finalized["pairs"].values()
    )


def test_closed_mesh_cycle_resolves_a_single_tooth_rotation_per_gear() -> None:
    planar = gear_spec()
    x, y = 0.025, math.sqrt(3) * 0.025
    planar["bodies"][0]["frames"]["c"] = [x, y, 0]
    planar["bodies"].append({"id": "third", "pose": [x, y, 0], "frames": {"axis": [0, 0, 0]}})
    planar["joints"].append(joint("third", "revolute", ["ground", "c"], ["third", "axis"]))
    planar["drivers"][0]["values"] = [0, 0]
    names = ["in", "out", "third"]
    task = {
        "gears": [
            {"id": name, "joint": name, "pitch_radius": 0.025, "tooth_count": 25} for name in names
        ],
        "pairs": [
            {"id": mesh, "gears": [a, b]}
            for mesh, a, b in zip(
                ["mesh", "second", "closing"], names, ["out", "third", "in"], strict=True
            )
        ],
        "modules": [0.002],
    }
    finalized = finalize_gear_pairs(task, solve(planar, task))
    assert finalized["status"] == "ready", finalized
    assert finalized["gears"].keys() == set(names)
    assert all(
        pair["initial_tooth_alignment_error_rad"] < 1e-12 for pair in finalized["pairs"].values()
    )


def test_discrete_change_requests_resolve_and_preserves_a_composed_rack() -> None:
    planar = gear_spec()
    add_rack(planar, "out", radius=0.029, side=1)
    planar["bodies"][0]["frames"]["b"] = {
        "pose": [0.05, 0, 0],
        "free": ["x"],
        "bounds": {"x": [0.04, 0.06]},
    }
    planar["transmissions"][1]["pitch_radius"] = "wheel"
    ground = planar["bodies"][0]["frames"]
    ground["rail"] = {"pose": ground["rail"], "free": ["y"], "bounds": {"y": [-0.04, -0.025]}}
    planar["options"]["regularization"] = 1e-3
    task = gear_task()
    for record, value, count in zip(task["gears"], [0.021, 0.029], [18, 27], strict=True):
        record.update(pitch_radius={"value": value, "bounds": [0.016, 0.034]}, tooth_count=count)
    task["pairs"][0].pop("ratio")
    task["pairs"][0].pop("shaft_spacing")
    task["modules"] = [0.002]
    report = solve(planar, task)
    finalized = finalize_gear_pairs(task, report)
    assert finalized["status"] == "repeat_planar_synthesis"
    assert finalized["requirement_deviations"] == []
    assert finalized["pairs"]["mesh"]["shaft_spacing_delta_m"] == pytest.approx(-0.005, abs=1e-7)
    assert abs(finalized["pairs"]["mesh"]["ratio_delta"]) > 0.05
    assert not finalized["composed_transmissions"]["rack_mesh"]["within_tolerance"]
    merge_fragment(planar, finalized["realizable_planar_fragment"])
    resolved = synthesize_planar_mechanism(planar)
    assert resolved["status"] == "success", resolved["validation"]
    final = finalize_gear_pairs(task, resolved)
    assert final["status"] == "ready", final
    assert final["composed_transmissions"]["rack_mesh"]["within_tolerance"]
    assert resolved["mechanism"]["pitch_radii"] == pytest.approx({"pinion": 0.018, "wheel": 0.027})


def test_discrete_conflicts_report_prescribed_requirements() -> None:
    task = gear_task()
    task["pairs"][0]["ratio"] = -0.7
    task["gears"][0]["tooth_count"] = 18
    task["gears"][1]["tooth_count"] = 27
    task["modules"] = [0.002]
    report = solve(gear_spec(), task)
    finalized = finalize_gear_pairs(task, report)
    assert finalized["status"] == "repeat_planar_synthesis"
    assert {d["parameter"] for d in finalized["requirement_deviations"]} == {
        "mesh.ratio",
        "mesh.shaft_spacing",
    }


def test_fixed_module_and_bore_can_be_incompatible() -> None:
    task = gear_task()
    task["gears"][0].update(tooth_count=18, bore_diameter=0.04)
    task["modules"] = [0.002]
    report = solve(gear_spec(), task)
    assert finalize_gear_pairs(task, report)["status"] == "incompatible"


@pytest.mark.parametrize(
    ("update", "match"),
    [
        ({"ratio": 0.7}, "negative"),
        ({"shaft_spacing": 0}, "positive"),
        ({"gears": ["pinion", "pinion"]}, "distinct"),
        ({"ratio": {"value": -0.7, "bounds": [-1, 0]}}, "bounds"),
    ],
)
def test_malformed_gear_pairs(update: dict, match: str) -> None:
    task = gear_task()
    task["pairs"][0].update(update)
    with pytest.raises(SpecificationError, match=match):
        prepare_gear_pairs(task)


def test_finalize_rejects_unsolved_and_mismatched_results() -> None:
    task = gear_task()
    with pytest.raises(SpecificationError, match="successful planar"):
        finalize_gear_pairs(task, {"status": "infeasible_or_unverified"})
    report = solve(gear_spec(), task)
    task["pairs"][0]["phase"] += math.pi
    with pytest.raises(SpecificationError, match="does not match prepared gear pair"):
        finalize_gear_pairs(task, report)
