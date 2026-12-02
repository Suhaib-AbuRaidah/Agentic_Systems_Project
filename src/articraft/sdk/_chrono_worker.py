"""Position-level Chrono assembly in the native PyChrono interpreter."""

from __future__ import annotations

import json
import math
import sys
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pychrono as ch  # pyright: ignore[reportMissingImports]

_AXES = ("transX", "transY", "transZ", "rotX", "rotY", "rotZ")
_TOL = 1e-7


def _vector(values: Any) -> Any:
    return ch.ChVector3d(*map(float, values))


def _array(value: Any) -> np.ndarray:
    return np.array((value.x, value.y, value.z))


def _frame(data: dict[str, Any]) -> Any:
    x, y, z, w = data["quaternion"]
    return ch.ChFramed(_vector(data["xyz"]), ch.ChQuaterniond(w, x, y, z))


def _pose(body: Any) -> Any:
    return ch.ChFramed(body.GetPos(), body.GetRot())


def _rotation(frame: Any) -> np.ndarray:
    rotation = frame.GetRotMat()
    return np.column_stack(
        [_array(axis) for axis in (rotation.GetAxisX(), rotation.GetAxisY(), rotation.GetAxisZ())]
    )


def _matrix(frame: Any) -> list[list[float]]:
    matrix = np.eye(4)
    matrix[:3, :3] = _rotation(frame)
    matrix[:3, 3] = _array(frame.GetPos())
    return matrix.tolist()


def _near(angle: float, reference: float) -> float:
    return reference + math.remainder(angle - reference, math.tau)


class _Target(ch.ChFunction):
    def __init__(self, value: Callable[[], float]) -> None:
        super().__init__()
        self.value = value

    def GetVal(self, time: float) -> float:
        return self.value()


def _spline(path: dict[str, Any]) -> Any:
    points = ch.vector_ChVector3d()
    for pole in path["poles"]:
        points.append(_vector(pole))
    knots = ch.ChVectorDynamicd(len(path["knots"]))
    for index, knot in enumerate(path["knots"]):
        knots[index] = knot
    if path.get("weights") is None:
        line = ch.ChLineBSpline()
        line.SetClosed(path["closed"])
        line.Setup(path["degree"], points, knots)
    else:
        weights = ch.ChVectorDynamicd(len(path["weights"]))
        for index, weight in enumerate(path["weights"]):
            weights[index] = weight
        line = ch.ChLineNurbs(path["degree"], points, knots, weights)
        line.SetClosed(path["closed"])
    for index, point in enumerate(path.get("samples", ())):
        if np.linalg.norm(_array(line.Evaluate(index / 64)) - point) > 1e-10:
            raise ValueError(
                f"Chrono cannot reproduce the exact curve of path mate {path['name']!r}"
            )
    return line


def _path_parameter(line: Any, samples: np.ndarray, point: np.ndarray, closed: bool) -> float:
    index = int(np.argmin(np.linalg.norm(samples - point, axis=1)))
    left, right = (index - 1) / 64, (index + 1) / 64
    if not closed:
        left, right = max(0, left), min(1, right)

    def distance(u: float) -> float:
        return float(np.linalg.norm(_array(line.Evaluate(u % 1 if closed else u)) - point))

    for _ in range(30):
        u, v = (2 * left + right) / 3, (left + 2 * right) / 3
        if distance(u) < distance(v):
            right = v
        else:
            left = u
    return (left + right) / 2


def _path_error(line: Any, samples: np.ndarray, point: np.ndarray, closed: bool) -> float:
    u = _path_parameter(line, samples, point, closed)
    return float(np.linalg.norm(_array(line.Evaluate(u % 1 if closed else u)) - point))


def _rank(matrix: np.ndarray) -> int:
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    return int(np.count_nonzero(singular_values > max(1e-9, singular_values.max(initial=0) * 1e-7)))


class _Assembly:
    def __init__(
        self, data: dict[str, Any], seed: dict[str, Any] | None, *, check_drives: bool = False
    ) -> None:
        self.data = data
        self.system = ch.ChSystemNSC()
        self.system.SetGravitationalAcceleration(ch.ChVector3d())
        # Closed loops can have redundant scalar rows even at regular poses.
        self.system.SetSolver(ch.ChSolverSparseQR())
        self.bodies = {}
        self.joints = {}
        self.paths = []
        self.transmissions = data["transmissions"]
        self.check_drives = check_drives
        self.winding = dict((seed or {}).get("positions", {}))
        self.temporary: list[tuple[Any, _Target]] = []
        fixed = {
            name for name, body in data["bodies"].items() if body["fixed"] or not body["enabled"]
        }
        if not fixed and all(
            None not in (j["parent"], j["child"]) for j in data["joints"].values()
        ):
            fixed.add(data["gauge"])
        for name in (None, *data["bodies"]):
            body = ch.ChBody()
            body.SetFixed(name is None or name in fixed)
            body.EnableCollision(False)
            if name is not None:
                body.SetName(name)
                self._set_pose(
                    body, (seed or {}).get("poses", {}).get(name, data["bodies"][name]["pose"])
                )
            self.system.AddBody(body)
            self.bodies[name] = body
        self.moving = [body for body in self.bodies.values() if not body.IsFixed()]
        origin = _array(self.bodies[data["gauge"]].GetPos())
        self.length_scale = max(
            0.01,
            *(
                np.linalg.norm(_array(body.GetPos()) - origin)
                for name, body in self.bodies.items()
                if name is not None
            ),
        )

        for name, joint in data["joints"].items():
            axes = set(joint["axes"])
            angular = axes & set(_AXES[3:])
            if len(angular) == 2 or (len(angular) > 1 and angular & joint["limits"].keys()):
                raise ValueError(f"Unsupported coupled Euler axes or limits on joint {name!r}")
            b0, b1 = self.bodies[joint["parent"]], self.bodies[joint["child"]]
            f0, f1 = _frame(joint["frame0"]), _frame(joint["frame1"])
            link = None
            if len(axes) < 6 and not (b0.IsFixed() and b1.IsFixed()):
                link = ch.ChLinkMateGeneric(*(axis not in axes for axis in _AXES))
                link.SetName(name)
                link.Initialize(b1, b0, True, f1, f0)
                self.system.AddLink(link)
            self.joints[name] = b0, b1, f0, f1
        for path in data["paths"]:
            line = _spline(path)
            tip = _vector(path["tip"])
            cam, follower = self.bodies[path["cam"]], self.bodies[path["follower"]]
            link = ch.ChLinkLockPointSpline()
            link.SetName(path["name"])
            link.Initialize(follower, cam, True, ch.ChFramed(tip, ch.QUNIT), ch.ChFramed())
            link.SetTrajectory(line)
            link.SetTolerance(1e-10)
            if not (cam.IsFixed() and follower.IsFixed()):
                self.system.AddLink(link)
            samples = np.array([_array(line.Evaluate(i / 64)) for i in range(65)])
            self.paths.append((path["name"], line, cam, follower, tip, samples, path["closed"]))

    @staticmethod
    def _set_pose(body: Any, pose: dict[str, Any]) -> None:
        frame = _frame(pose)
        body.SetPos(frame.GetPos())
        body.SetRot(frame.GetRot())

    def reset(self) -> None:
        for name, spec in self.data["bodies"].items():
            self._set_pose(self.bodies[name], spec["pose"])
        self.winding.clear()

    def _relative(self, name: str) -> Any:
        b0, b1, f0, f1 = self.joints[name]
        return (_pose(b0) * f0).GetInverse() * (_pose(b1) * f1)

    def _coordinate(self, key: str) -> float:
        name, axis = key.rsplit(".", 1)
        relation = self._relative(name)
        index = "XYZ".index(axis[-1])
        if axis.startswith("trans"):
            return float(_array(relation.GetPos())[index])
        q = relation.GetRot()
        angle = math.remainder(2 * math.atan2((q.e1, q.e2, q.e3)[index], q.e0), math.tau)
        return _near(angle, self.winding.get(key, 0.0))

    def _motor(self, key: str, target: Callable[[], float]) -> None:
        name, axis = key.rsplit(".", 1)
        b0, b1, f0, f1 = self.joints[name]
        if b0.IsFixed() and b1.IsFixed():
            return
        q = {
            "X": ch.QuatFromAngleY(math.pi / 2),
            "Y": ch.QuatFromAngleX(-math.pi / 2),
            "Z": ch.QUNIT,
        }[axis[-1]]
        align = ch.ChFramed(ch.ChVector3d(), q)
        fn = _Target(target)
        if axis.startswith("rot"):
            motor = ch.ChLinkMotorRotationAngle()
            motor.SetSpindleConstraint(ch.ChLinkMotorRotation.SpindleConstraint_FREE)
            motor.SetAngleFunction(fn)
        else:
            motor = ch.ChLinkMotorLinearPosition()
            motor.SetGuideConstraint(ch.ChLinkMotorLinear.GuideConstraint_FREE)
            motor.SetMotionFunction(fn)
        motor.SetName(key)
        motor.Initialize(b1, b0, True, f1 * align, f0 * align)
        self.system.AddLink(motor)
        self.temporary.append((motor, fn))

    def _couplings(self, commands: dict[str, float]) -> list[tuple[str, str, float, float]]:
        # Assemble in the direction away from the commanded axes, so either
        # side of a transmission can be manipulated.
        adjacency: dict[str, list[str]] = {}
        for item in self.transmissions:
            a, b = item["input"], item["output"]
            adjacency.setdefault(a, []).append(b)
            adjacency.setdefault(b, []).append(a)
        depth = dict.fromkeys(commands, 0)
        pending = deque(commands)
        while pending:
            a = pending.popleft()
            for b in adjacency.get(a, ()):
                if b not in depth:
                    depth[b] = depth[a] + 1
                    pending.append(b)
        equations = []
        for item in self.transmissions:
            a, b = item["input"], item["output"]
            gain, offset = item["ratio"], item["offset"]
            if depth.get(b, math.inf) < depth.get(a, math.inf):
                a, b, gain, offset = b, a, 1 / gain, -offset / gain
            equations.append((a, b, gain, offset))
        return sorted(equations, key=lambda item: depth.get(item[0], math.inf))

    def _configure(self, commands: dict[str, float]) -> None:
        for link, _ in self.temporary:
            self.system.RemoveLink(link)
        self.temporary.clear()
        self.winding.update(commands)
        if self.transmissions or self.check_drives:
            self._seed_winding(commands)
        else:
            for key, value in commands.items():
                self._motor(key, lambda value=value: value)

    def _seed_winding(self, commands: dict[str, float]) -> None:
        # Propagate an initial turn count only. The equations below determine the poses.
        estimates = dict(commands)
        for a, b, gain, offset in self._couplings(commands):
            if b not in self.winding:
                estimates[b] = gain * estimates.get(a, self._coordinate(a)) + offset
                self.winding[b] = estimates[b]

    def _pitch_error(self, mate: dict[str, Any]) -> float:
        a, b = (self.joints[mate[key].rsplit(".", 1)[0]] for key in ("input", "output"))
        axis, guide = _pose(a[0]) * a[2], _pose(b[0]) * b[2]
        relative = guide.GetInverse() * axis
        delta = _array(relative.GetPos())
        distance = delta[1] if ".trans" in mate["output"] else math.hypot(*delta[:2])
        return float(distance - mate["pitch_distance"])

    def _constraint_rows(self, parameters: np.ndarray, commands: dict[str, float]) -> np.ndarray:
        """Position-level rows using the restored Chrono frames and exact spline curves."""
        scale = self.length_scale
        rows = []
        for name, spec in self.data["joints"].items():
            pose = self._relative(name)
            axes = spec["axes"]
            rows.extend(
                float(x) / scale
                for axis, x in zip(_AXES[:3], _array(pose.GetPos()), strict=True)
                if axis not in axes
            )
            q = pose.GetRot()
            sign = 2 if q.e0 >= 0 else -2
            rows.extend(
                sign * x
                for axis, x in zip(_AXES[3:], (q.e1, q.e2, q.e3), strict=True)
                if axis not in axes
            )
            for axis, (lo, hi) in spec["limits"].items():
                if lo == hi:
                    key = f"{name}.{axis}"
                    rows.append(
                        (self._coordinate(key) - lo) / (scale if axis.startswith("trans") else 1)
                    )
        for u, (_, line, cam, follower, tip, _, closed) in zip(parameters, self.paths, strict=True):
            point = cam.TransformPointParentToLocal(follower.TransformPointLocalToParent(tip))
            rows.extend(_array(point - line.Evaluate(u % 1 if closed else u)) / scale)
        for mate in self.transmissions:
            a, b = mate["input"], mate["output"]
            residual = self._coordinate(b) - mate["ratio"] * self._coordinate(a) - mate["offset"]
            rows.append(residual / (scale if ".trans" in b else 1))
            if "pitch_distance" in mate and (
                self.data["joints"][a.rsplit(".", 1)[0]]["parent"]
                != self.data["joints"][b.rsplit(".", 1)[0]]["parent"]
            ):
                rows.append(self._pitch_error(mate) / scale)
        rows.extend(
            (self._coordinate(key) - target) / (scale if ".trans" in key else 1)
            for key, target in commands.items()
        )
        return np.asarray(rows)

    def _coupled_assembly(self, commands: dict[str, float]) -> str | None:
        """Solve physical constraints and only the explicitly commanded coordinate rows."""
        parameters = np.array(
            [
                _path_parameter(
                    line,
                    samples,
                    _array(
                        cam.TransformPointParentToLocal(follower.TransformPointLocalToParent(tip))
                    ),
                    closed,
                )
                for _, line, cam, follower, tip, samples, closed in self.paths
            ]
        )
        body_size = 6 * len(self.moving)
        dofs = body_size + len(parameters)
        check = self.check_drives and bool(commands)
        step = 1e-6
        for _ in range(30):
            start = [_pose(body) for body in self.moving]

            def evaluate(
                delta: np.ndarray, start=start, parameters=parameters
            ) -> tuple[np.ndarray, np.ndarray]:
                for index, (body, pose) in enumerate(zip(self.moving, start, strict=True)):
                    i = index * 6
                    body.SetPos(pose.GetPos() + _vector(self.length_scale * delta[i : i + 3]))
                    body.SetRot(ch.QuatFromRotVec(_vector(delta[i + 3 : i + 6])) * pose.GetRot())
                u = parameters + delta[body_size:]
                return self._constraint_rows(u, commands), u

            residual = self._constraint_rows(parameters, commands)
            converged = np.max(np.abs(residual), initial=0) <= 1e-10
            if converged and not check:
                return None
            jacobian = np.empty((len(residual), dofs))
            perturbation = np.zeros(dofs)
            for column in range(dofs):
                perturbation[column] = step
                plus, _ = evaluate(perturbation)
                perturbation[column] = -step
                minus, _ = evaluate(perturbation)
                jacobian[:, column] = (plus - minus) / (2 * step)
                perturbation[column] = 0
            evaluate(perturbation)
            if converged:
                passive_rank = _rank(jacobian[: -len(commands)])
                rank = _rank(jacobian)
                mobility = dofs - passive_rank
                if rank - passive_rank < len(commands):
                    transmissions = ", ".join(
                        f"transmission:{m['name']}" for m in self.transmissions
                    )
                    return (
                        "Overconstrained drive set or singular drive configuration. "
                        f"The commands {', '.join(commands)} are dependent at this pose "
                        f"(mechanism mobility {mobility}, couplings {transmissions or 'none'})"
                    )
                if rank < dofs:
                    return (
                        "Underconstrained or singular mechanism. "
                        f"{dofs - rank} free coordinates remain after the independent drives"
                    )
                return None
            delta = np.linalg.lstsq(jacobian, -residual, rcond=1e-9)[0]
            delta /= max(1, np.max(np.abs(delta), initial=0))
            objective = float(residual @ residual)
            for _ in range(10):
                trial, u = evaluate(delta)
                if (
                    all(
                        path[-1] or -1e-10 <= value <= 1 + 1e-10
                        for path, value in zip(self.paths, u, strict=True)
                    )
                    and trial @ trial < objective
                ):
                    parameters = u
                    break
                delta *= 0.5
            else:
                evaluate(perturbation)
                break
        return "Coupled Chrono position assembly did not converge. Check for conflicting constraints or a singular configuration"

    def _measure(self, commands: dict[str, float]) -> tuple[dict[str, float], dict[str, float]]:
        residuals, values = {}, {}
        for name, joint in self.data["joints"].items():
            relation = self._relative(name)
            translation = _array(relation.GetPos())
            rotation = _rotation(relation)
            axes = joint["axes"]
            angular = [axis for axis in axes if axis.startswith("rot")]
            for axis in axes:
                if axis.startswith("trans") or len(angular) == 1:
                    values[f"{name}.{axis}"] = self._coordinate(f"{name}.{axis}")
            if len(angular) == 3:
                pitch = math.asin(float(np.clip(-rotation[2, 0], -1, 1)))
                gimbal = abs(math.cos(pitch)) < 1e-8
                roll = (
                    math.atan2(-rotation[1, 2], rotation[1, 1])
                    if gimbal
                    else math.atan2(rotation[2, 1], rotation[2, 2])
                )
                yaw = 0.0 if gimbal else math.atan2(rotation[1, 0], rotation[0, 0])
                values.update(
                    {
                        f"{name}.{axis}": val
                        for axis, val in zip(_AXES[3:], (roll, pitch, yaw), strict=True)
                    }
                )
            residuals[f"joint:{name}:linear_m"] = max(
                (
                    abs(float(value))
                    for axis, value in zip(_AXES[:3], translation, strict=True)
                    if axis not in axes
                ),
                default=0.0,
            )
            if len(angular) != 3:
                q = relation.GetRot()
                locked = [
                    v
                    for axis, v in zip(_AXES[3:], (q.e1, q.e2, q.e3), strict=True)
                    if axis not in axes
                ]
                residuals[f"joint:{name}:angular_rad"] = 2 * math.asin(
                    min(math.hypot(*locked), 1.0)
                )
            for axis, (lower, upper) in joint["limits"].items():
                value = values[f"{name}.{axis}"]
                residuals[f"limit:{name}.{axis}"] = max(0.0, lower - value, value - upper)
        for key, target in commands.items():
            residuals[f"command:{key}"] = abs(values[key] - target)
        for mate in self.transmissions:
            residuals[f"transmission:{mate['name']}"] = abs(
                values[mate["output"]] - mate["ratio"] * values[mate["input"]] - mate["offset"]
            )
            if "pitch_distance" in mate:
                residuals[f"transmission:{mate['name']}:pitch_m"] = abs(self._pitch_error(mate))
        for name, line, cam, follower, tip, samples, closed in self.paths:
            point = _array(
                cam.TransformPointParentToLocal(follower.TransformPointLocalToParent(tip))
            )
            residuals[f"path:{name}:m"] = _path_error(line, samples, point, closed)
        return values, residuals

    def assemble(self, commands: dict[str, float], time: float) -> dict[str, Any]:
        self._configure(commands)
        self.system.SetChTime(time)
        diagnostic = None
        if self.transmissions or self.check_drives:
            diagnostic = self._coupled_assembly(commands)
            if diagnostic is None:
                self.system.Update()
        else:
            status = self.system.DoAssembly(ch.POSITION, 60, 1e-12, 1e-12, 1e-12)
            if status == ch.ExitFlag_NOT_CONVERGED:
                diagnostic = f"Chrono position assembly status {status}"
        values, residuals = self._measure(commands)
        failures = {
            name: value
            for name, value in residuals.items()
            if not math.isfinite(value) or value > _TOL
        }
        if failures or diagnostic:
            message = diagnostic or "Chrono position assembly failed"
            if failures:
                message += f". Residuals exceed tolerance for {', '.join(failures)}"
            return {
                "time": time,
                "diagnostic": message,
                "residuals": {k: v for k, v in residuals.items() if math.isfinite(v)},
            }
        self.winding = dict(values)
        poses = {}
        matrices = {}
        for name, body in self.bodies.items():
            if name is not None:
                q = body.GetRot()
                poses[name] = {
                    "xyz": _array(body.GetPos()).tolist(),
                    "quaternion": [q.e1, q.e2, q.e3, q.e0],
                }
                matrices[name] = _matrix(_pose(body))
        return {
            "time": time,
            "positions": values,
            "residuals": residuals,
            "poses": poses,
            "matrices": matrices,
        }

    def advance(
        self,
        time: float,
        commands: dict[str, float],
        previous: dict[str, float],
        *,
        on_substep: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        start = {key: previous.get(key, 0.0) for key in commands}
        changes = {key: abs(value - start[key]) for key, value in commands.items()}
        for a, b, gain, _ in self._couplings(commands):
            if a in changes and b not in commands:
                changes.setdefault(b, abs(gain) * changes[a])
        count = max(
            (math.ceil(value / (0.2 if ".rot" in key else 0.01)) for key, value in changes.items()),
            default=1,
        )
        count = max(1, count)
        if count > 10000:
            raise ValueError("Requested position change needs more than 10000 continuation steps")
        for index in range(1, count):
            targets = {
                key: start[key] + (value - start[key]) * index / count
                for key, value in commands.items()
            }
            result = self.assemble(targets, time)
            if result.get("diagnostic"):
                return result
            if on_substep is not None:
                on_substep()
        return self.assemble(commands, time)


def _solve(request: dict[str, Any]) -> list[dict[str, Any]]:
    engine = _Assembly(
        request["model"], request["seed"], check_drives=request.get("check_drives", False)
    )
    out = []
    previous = request["seed"]["positions"] if request["seed"] else {}
    for time, commands in request["steps"]:
        result = engine.advance(time, commands, previous)
        out.append(result)
        if result.get("diagnostic"):
            break
        previous = result["positions"]
    return out


if __name__ == "__main__":
    request_path, result_path = map(Path, sys.argv[1:])
    request = json.loads(request_path.read_text(encoding="utf-8"))
    result_path.write_text(json.dumps(_solve(request), allow_nan=False), encoding="utf-8")
