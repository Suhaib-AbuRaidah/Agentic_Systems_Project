from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from articraft.sdk._solved_poses import SolvedPoses
from articraft.sdk.assembly import JointAxis, PhysicsState, ResolvedRigidBodyAssembly
from articraft.sdk.chrono import ChronoKinematics, KinematicSample
from articraft.sdk.errors import SDKError, ValidationError


class MotionValidationError(ValidationError):
    """An FCStd configuration could not be assembled with its constraints."""


@dataclass(frozen=True)
class MotionValidation:
    poses: SolvedPoses
    labels: tuple[str, ...]


def validate_motion(
    model: ResolvedRigidBodyAssembly,
    chrono: ChronoKinematics,
    positions: Sequence[Mapping[str, float]] | None = None,
    *,
    times: Sequence[float] | None = None,
) -> MotionValidation:
    def solve(commands: Mapping[str, float]) -> PhysicsState:
        label = f"joint positions {dict(commands)!r}"
        try:
            return _require_state(chrono.solve_positions(commands), label)
        except MotionValidationError:
            raise
        except SDKError as exc:
            raise MotionValidationError(f"Chrono could not solve {label}. {exc}") from exc

    reference = _require_state(chrono.solve_positions({}), "the reference configuration")
    poses = SolvedPoses(reference, (), solve)
    if model.drives:
        labels, states = [], []
        drive_names = ", ".join(drive.name for drive in model.drives)
        for sample in chrono.simulate(
            samples=33, times=times, check_drives=times is not None or bool(model.mates)
        ):
            label = f"t={sample.time:.6g}s (drives {drive_names})"
            states.append(_require_state(sample, label))
            labels.append(label)
        if times is not None and len(states) != len(times):
            raise MotionValidationError("Chrono did not solve every requested synthesis station")
    elif positions is not None:
        if (
            not isinstance(positions, (list, tuple))
            or not positions
            or any(not isinstance(command, Mapping) or not command for command in positions)
        ):
            raise MotionValidationError(
                "motion_positions must be a sequence of joint position maps."
            )
        labels = [f"joint positions {dict(command)!r}" for command in positions]
        states = [solve(command) for command in positions]
    else:
        labels, states = _find_motion(model, poses)
    poses.motion = tuple(states)
    return MotionValidation(poses, tuple(labels))


def _require_state(sample: KinematicSample, label: str) -> PhysicsState:
    if sample.state is not None:
        return sample.state
    largest = sorted(sample.residuals.items(), key=lambda pair: pair[1], reverse=True)[:4]
    residuals = ", ".join(f"{key}={value:.6g}" for key, value in largest)
    raise MotionValidationError(
        f"Chrono could not assemble {label}. {sample.diagnostic}. "
        f"Largest residuals: {residuals or 'unavailable'}. "
        "Check the named joints, mate geometry, joint limits, and independent motion commands."
    )


def _find_motion(
    model: ResolvedRigidBodyAssembly, poses: SolvedPoses
) -> tuple[list[str], list[PhysicsState]]:
    labels: list[str] = []
    states: list[PhysicsState] = []
    first_failure = ""
    start = poses.reference.dof_positions
    moved: set[str] = set()
    candidates = [
        (item.joint.dof_id(dof), JointAxis(dof.axis), dof.limits)
        for item in sorted(model.joints, key=lambda item: item.exclude_from_articulation)
        for dof in item.joint.dofs
        if dof.limits is None or dof.limits[0] < dof.limits[1]
    ]
    for key, axis, limits in candidates:
        if key in moved:
            continue
        initial = start[key]
        lower, upper = limits or (-math.inf, math.inf)
        span = math.pi / 4 if axis.is_rotational else 0.01
        for step in (min(span, upper - initial), -min(span, initial - lower)):
            if abs(step) < 1e-8:
                continue
            for fraction in (1, 0.25, 0.05):
                value = min(upper, max(lower, initial + step * fraction))
                midpoint = (initial + value) / 2
                try:
                    state = poses.at({key: value})
                    middle = poses.at({key: midpoint})
                except MotionValidationError as exc:
                    first_failure = first_failure or str(exc)
                    continue
                if abs(state.dof_positions[key] - initial) <= 1e-8:
                    continue
                labels.extend((f"{key}={midpoint:.6g}", f"{key}={value:.6g}"))
                states.extend((middle, state))
                moved.update(
                    name
                    for name, position in state.dof_positions.items()
                    if abs(position - start[name]) > 1e-8
                )
                break
    if candidates and not states:
        detail = first_failure or "The reference pose produced no measurable movement."
        raise MotionValidationError(
            "No feasible independent motion was found. Set motion_positions in main.py to "
            f"feasible independent joint position maps or define a drive. {detail}"
        )
    return labels, states
