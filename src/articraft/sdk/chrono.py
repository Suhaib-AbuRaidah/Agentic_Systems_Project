"""Solve the mechanical definition in an Articraft FCStd with PyChrono."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from articraft.sdk._values import _finite, _positive
from articraft.sdk.assembly import JointAxis, PhysicsState
from articraft.sdk.errors import ValidationError
from articraft.sdk.freecad_export import _native_python, _run_native

__all__ = ["ChronoKinematics", "KinematicSample"]


@dataclass(frozen=True, slots=True)
class KinematicSample:
    """One position-assembly result. A failed sample carries a diagnostic."""

    time: float
    state: PhysicsState | None
    residuals: dict[str, float]
    diagnostic: str | None = None


class ChronoKinematics:
    """Load an exported FCStd and solve its restored mechanical definition."""

    def __init__(
        self,
        path: Path | str,
        *,
        freecad_python: Path | str | None = None,
        chrono_python: Path | str | None = None,
    ) -> None:
        document = Path(path).resolve(strict=True)
        freecad = _native_python("freecad", freecad_python)
        self._python = _native_python("chrono", chrono_python)
        with TemporaryDirectory(prefix="articraft-chrono-") as temporary:
            recovered = Path(temporary) / "mechanism.json"
            _run_native(freecad, "_freecad_worker.py", "--recover", document, recovered)
            self._model: dict[str, Any] = json.loads(recovered.read_text(encoding="utf-8"))
        self._manual: dict[str, Any] | None = None
        for drive in self._model["drives"]:
            self._target(*drive["axis"].rsplit(".", 1))

    def _target(self, joint: str, dof: JointAxis | str | None) -> tuple[str, Any]:
        spec = self._model["joints"].get(joint)
        if spec is None:
            raise ValidationError(f"Unknown joint {joint!r}")
        axes = spec["axes"]
        if dof is None:
            if len(axes) != 1:
                raise ValidationError(f"Specify a free DOF on joint {joint!r}: {axes!r}")
            dof = axes[0]
        axis = str(dof)
        if axis not in axes:
            raise ValidationError(f"Joint {joint!r} has no free DOF {axis!r}")
        if axis.startswith("rot") and sum(a.startswith("rot") for a in axes) > 1:
            raise ValidationError(
                f"Independent angular commands on multi-axis joint {joint!r} are unsupported"
            )
        return f"{joint}.{axis}", spec["limits"].get(axis)

    def set_joint_position(
        self,
        joint: str,
        position: float,
        *,
        dof: JointAxis | str | None = None,
    ) -> KinematicSample:
        """Solve a temporary joint command in radians or metres from the last manual pose."""
        key, limits = self._target(joint, dof)
        position = _finite(position, field_name="joint position")
        if limits is not None and not limits[0] <= position <= limits[1]:
            raise ValidationError(f"Requested position for {key!r} is outside limits {limits!r}")
        (result,) = self._solve([(0.0, {key: position})], seed=self._manual)
        sample = _sample(result)
        if sample.state is not None:
            self._manual = {"poses": result["poses"], "positions": result["positions"]}
        return sample

    def simulate(
        self,
        *,
        samples: int = 361,
        duration: float | None = None,
        times: Sequence[float] | None = None,
        check_drives: bool = False,
    ) -> tuple[KinematicSample, ...]:
        """Solve stored drives from the reference pose, stopping at the first failure."""
        if not isinstance(samples, int) or isinstance(samples, bool) or samples < 2:
            raise ValidationError("Simulation requires at least two samples")
        drives = self._model["drives"]
        if times is not None:
            schedule = [_finite(value, "simulation time") for value in times]
            if not schedule or schedule[0] != 0 or any(a >= b for a, b in pairwise(schedule)):
                raise ValidationError("Simulation times must start at zero and strictly increase")
            return self._simulate_times(schedule, check_drives=check_drives)
        if duration is None and not drives:
            return tuple(map(_sample, self._solve([(0.0, {})])))
        end = (
            max(drive["duration"] for drive in drives)
            if duration is None
            else _positive(duration, "duration")
        )
        return self._simulate_times(
            [end * index / (samples - 1) for index in range(samples)], check_drives=check_drives
        )

    def _simulate_times(
        self, times: Sequence[float], *, check_drives: bool
    ) -> tuple[KinematicSample, ...]:
        requested = set(times)
        return tuple(
            _sample(result)
            for result in self._solve(
                _drive_steps(self._model["drives"], times), check_drives=check_drives
            )
            if result["time"] in requested or result.get("diagnostic")
        )

    def solve_positions(self, positions: Mapping[str, float]) -> KinematicSample:
        """Solve temporary joint commands from the FCStd reference configuration."""
        commands = {}
        for name, value in positions.items():
            if not isinstance(name, str):
                raise ValidationError("Joint position keys must be joint names or qualified DOFs")
            joint, sep, axis = name.rpartition(".")
            key, limits = self._target(joint if sep else name, axis if sep else None)
            if key in commands:
                raise ValidationError(f"Duplicate position for {key!r}")
            position = _finite(value, field_name="joint position")
            if limits is not None and not limits[0] <= position <= limits[1]:
                raise ValidationError(
                    f"Requested position for {key!r} is outside limits {limits!r}"
                )
            commands[key] = position
        (result,) = self._solve([(0.0, commands)])
        return _sample(result)

    def _solve(
        self,
        steps: list[tuple[float, dict[str, float]]],
        seed: dict[str, Any] | None = None,
        *,
        check_drives: bool = False,
    ) -> list[dict[str, Any]]:
        with TemporaryDirectory(prefix="articraft-chrono-") as temporary:
            request = Path(temporary) / "request.json"
            response = Path(temporary) / "response.json"
            request.write_text(
                json.dumps(
                    {
                        "model": self._model,
                        "steps": steps,
                        "seed": seed,
                        "check_drives": check_drives,
                    },
                    allow_nan=False,
                ),
                encoding="utf-8",
            )
            _run_native(self._python, "_chrono_worker.py", request, response)
            return json.loads(response.read_text(encoding="utf-8"))


def _drive_steps(
    drives: Sequence[dict[str, Any]], times: Sequence[float]
) -> list[tuple[float, dict[str, float]]]:
    knots = {
        drive["duration"] * (index / (len(drive["waypoints"]) - 1))
        for drive in drives
        for index in range(1, len(drive["waypoints"]) - 1)
    }
    return [
        (time, {drive["axis"]: _drive_position(drive, time) for drive in drives})
        for time in sorted(set(times) | {time for time in knots if time < times[-1]})
    ]


def _drive_position(drive: dict[str, Any], time: float) -> float:
    phase = min(time / drive["duration"], 1.0)
    waypoints = drive["waypoints"] or (drive["initial"], drive["final"])
    point = phase * (len(waypoints) - 1)
    lo = min(int(point), len(waypoints) - 2)
    return waypoints[lo] + (waypoints[lo + 1] - waypoints[lo]) * (point - lo)


def _sample(result: dict[str, Any]) -> KinematicSample:
    diagnostic = result.get("diagnostic")
    state = (
        None if diagnostic else PhysicsState(result["matrices"], dof_positions=result["positions"])
    )
    return KinematicSample(result["time"], state, result["residuals"], diagnostic)
