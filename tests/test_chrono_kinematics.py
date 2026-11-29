from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from build123d import Box, Edge, Face, Wire, extrude

from articraft.sdk import (
    WORLD,
    JointDOF,
    PhysicsState,
    RigidBodyAssembly,
    SDKError,
    ValidationError,
)
from articraft.sdk.chrono import ChronoKinematics, KinematicSample
from articraft.sdk.freecad_export import export_freecad


@pytest.fixture(autouse=True)
def _native_runtimes() -> None:
    if not all(
        (Path(sys.prefix) / "opt" / f"articraft-{kind}" / "bin" / "python").is_file()
        for kind in ("freecad", "chrono")
    ):
        pytest.skip("Install the optional FreeCAD and PyChrono runtimes to test native assembly")


def _model(*names: str) -> RigidBodyAssembly:
    model = RigidBodyAssembly("mechanism")
    for name in ("ground", *names):
        model.rigid_body(name).add(Box(0.01, 0.01, 0.01), name="shape")
    return model


def _adapter(model: RigidBodyAssembly, tmp_path: Path) -> ChronoKinematics:
    return ChronoKinematics(export_freecad(model, tmp_path / "mechanism.FCStd"))


def _state(sample: KinematicSample) -> PhysicsState:
    assert sample.state is not None, (sample.diagnostic, sample.residuals)
    assert max(sample.residuals.values(), default=0) < 1e-7
    return sample.state


def test_four_bar_closes_and_reports_passive_limit(tmp_path: Path) -> None:
    model = _model("crank", "coupler", "rocker")
    ground, crank, coupler, rocker = model.rigid_bodies
    revolute = (JointDOF("rotZ"),)
    model.joint("a", ground.at(), crank.at(), dofs=revolute)
    model.joint("b", crank.at((0.03, 0.04, 0)), coupler.at(), dofs=revolute)
    model.joint("c", coupler.at((0.1, 0, 0)), rocker.at((0.03, 0.04, 0)), dofs=revolute)
    model.joint("d", ground.at((0.1, 0, 0)), rocker.at(), dofs=(JointDOF("rotZ", (-0.5, 0.4)),))
    model.articulation("four_bar", root=ground, joints=("a", "b", "c"))
    model.drive("crank_drive", "a", "rotZ", initial_position=0, final_position=0.3, duration=1)
    adapter = _adapter(model, tmp_path)

    state = _state(adapter.set_joint_position("a", 0.25))
    assert state.dof_positions["d.rotZ"] == pytest.approx(0.25)
    assert state.matrix("rocker")[:3, 3] == pytest.approx((0.1, 0, 0))
    assert model.resolve().validate_state(state).dof_positions["a.rotZ"] == pytest.approx(0.25)
    rejected = adapter.set_joint_position("a", 0.7)
    assert rejected.state is None and rejected.diagnostic and "limit:d.rotZ" in rejected.diagnostic
    assert rejected.residuals["limit:d.rotZ"] > 0
    assert _state(adapter.set_joint_position("a", -0.2)).dof_positions["d.rotZ"] == pytest.approx(
        -0.2
    )
    samples = adapter.simulate(samples=7)
    assert len(samples) == 7
    assert [_state(item).dof_positions["d.rotZ"] for item in samples] == pytest.approx(
        np.linspace(0, 0.3, 7)
    )


def test_signed_gear_ratio_phase_and_reverse_manual_command(tmp_path: Path) -> None:
    model = _model("pinion", "wheel")
    ground, pinion, wheel = model.rigid_bodies
    model.joint("mount", WORLD.at((0.2, 0, 0)), ground.at())
    model.joint("input", ground.at(), pinion.at(), dofs=(JointDOF("rotZ"),))
    model.joint("output", ground.at((0.04, 0, 0)), wheel.at(), dofs=(JointDOF("rotY"),))
    model.mate("mesh", "gear", "input", "output", ratio=-2, phase=0.3)
    model.drive(
        "motor", "input", "rotZ", initial_position=0.1, final_position=math.tau + 0.2, duration=2
    )
    adapter = _adapter(model, tmp_path)
    samples = adapter.simulate(samples=11)
    assert len(samples) == 11
    for item in samples:
        state = _state(item)
        expected = 0.1 + (math.tau + 0.1) * item.time / 2
        assert state.dof_positions["input.rotZ"] == pytest.approx(expected)
        assert state.dof_positions["output.rotY"] == pytest.approx(-2 * expected + 0.3)
        assert state.matrix("ground")[:3, 3] == pytest.approx((0.2, 0, 0))
    assert _state(adapter.set_joint_position("output", 0.8)).dof_positions[
        "input.rotZ"
    ] == pytest.approx(-0.25)


def test_rack_signed_metre_per_radian_ratio_and_offset(tmp_path: Path) -> None:
    model = _model("pinion", "rack")
    ground, pinion, rack = model.rigid_bodies
    model.joint("pinion", ground.at(), pinion.at(), dofs=(JointDOF("rotX"),))
    model.joint("slide", ground.at(), rack.at(), dofs=(JointDOF("transY", (-0.05, 0.05)),))
    model.mate("mesh", "rack_and_pinion", "pinion", "slide", ratio=-0.02, offset=0.004)
    model.drive(
        "rack_drive", "slide", "transY", initial_position=0.004, final_position=-0.016, duration=2
    )
    adapter = _adapter(model, tmp_path)
    samples = adapter.simulate(samples=3)
    assert len(samples) == 3
    for item, displacement in zip(samples, (0.004, -0.006, -0.016), strict=True):
        state = _state(item)
        assert state.dof_positions["slide.transY"] == pytest.approx(displacement)
        assert state.dof_positions["pinion.rotX"] == pytest.approx((displacement - 0.004) / -0.02)
    state = _state(adapter.set_joint_position("pinion", -0.4))
    assert state.matrix("rack")[:3, 3] == pytest.approx((0, 0.012, 0))
    with pytest.raises(ValidationError, match="outside limits"):
        adapter.set_joint_position("slide", 0.07)


@pytest.mark.parametrize("profile", ["spline", "ellipse"])
def test_cam_follower_stays_on_exact_non_circular_profile(tmp_path: Path, profile: str) -> None:
    model = _model("cam", "follower")
    ground, cam, follower = model.rigid_bodies
    edge = Edge.make_spline(
        [
            (0.025, 0, 0),
            (0.014, 0.018, 0),
            (-0.009, 0.019, 0),
            (-0.018, 0.004, 0),
            (-0.014, -0.016, 0),
            (0.009, -0.018, 0),
        ],
        periodic=True,
    )
    if profile == "ellipse":
        edge = Edge.make_ellipse(0.025, 0.018)
    cam.add(extrude(Face(Wire([edge])), amount=0.004), name="profile")
    model.joint("spin", ground.at(), cam.at(), dofs=(JointDOF("rotZ"),))
    model.joint("slide", ground.at((0.025, 0, 0)), follower.at(), dofs=(JointDOF("transX"),))
    model.mate("contact", "path", follower.at(), cam, curve=edge)
    model.drive("motor", "spin", "rotZ", initial_position=0, final_position=math.tau, duration=1)
    samples = _adapter(model, tmp_path).simulate(samples=181)
    assert len(samples) == 181, samples[-1].diagnostic
    slides = []
    for sample in samples:
        state = _state(sample)
        point = np.linalg.inv(state.matrix("cam")) @ state.matrix("follower")[:, 3]
        assert edge.distance_to(tuple(point[:3])) < 1e-7
        slides.append(state.dof_positions["slide.transX"])
    assert max(slides) - min(slides) > 0.004
    assert slides[-1] == pytest.approx(slides[0], abs=1e-7)
    assert _state(samples[-1]).dof_positions["spin.rotZ"] == pytest.approx(math.tau)


def test_unsupported_path_reports_mate_name(tmp_path: Path) -> None:
    model = _model("cam", "follower")
    ground, cam, follower = model.rigid_bodies
    model.joint("cam", ground.at(), cam.at())
    model.joint("follower", ground.at(), follower.at())
    wire = Wire([Edge.make_line((0, 0), (0.01, 0)), Edge.make_line((0.01, 0), (0.01, 0.01))])
    model.mate("corner", "path", follower.at(), cam, curve=wire)
    with pytest.raises(SDKError, match=r"Path mate 'corner' requires a single exact edge"):
        _adapter(model, tmp_path)
