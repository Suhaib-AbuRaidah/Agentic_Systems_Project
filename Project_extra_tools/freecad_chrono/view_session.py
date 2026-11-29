"""Position commands and trajectory history for the live viewer."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

Point = tuple[float, float, float]


def _xyz(vector: Any) -> Point:
    return vector.x, vector.y, vector.z


def deviation(point: Point, points: list[Point], *, planar: bool) -> float:
    """Distance to the saved target polyline, projected onto its XY plane when planar."""
    dimensions = 2 if planar else 3
    path = np.asarray(points, dtype=float)[:, :dimensions]
    actual = np.asarray(point, dtype=float)[:dimensions]
    if len(path) == 1:
        return float(np.linalg.norm(actual - path[0]))
    edges = np.diff(path, axis=0)
    delta = actual - path[:-1]
    length2 = np.sum(edges * edges, axis=1)
    t = np.divide(
        np.sum(delta * edges, axis=1), length2, out=np.zeros_like(length2), where=length2 > 0
    )
    closest = delta - edges * np.clip(t, 0, 1)[:, None]
    return float(np.min(np.linalg.norm(closest, axis=1)))


@dataclass
class Target:
    name: str
    body: str
    point: Point
    base: str | None
    points: list[Point]
    planar: bool
    visible: bool = True


@dataclass
class Trace:
    name: str
    body: str
    point: Point
    target: Target | None
    points: deque[Point | None] = field(default_factory=lambda: deque(maxlen=4096))
    latest: float | None = None
    peak: float | None = None
    visible: bool = True


class ViewerSession:
    def __init__(
        self,
        engine: Any,
        steps: list[tuple[float, dict[str, float]]],
        targets: list[dict[str, Any]],
        speed: float,
    ) -> None:
        self.engine = engine
        self.steps = steps
        self.speed = speed
        self.playing = False
        self.loop = False
        self.cursor = 0
        self.pending_time = 0.0
        self.valid: dict[str, Any] = {}
        self.first: dict[str, Any] | None = None
        self.diagnostic = ""
        self.residuals: dict[str, float] = {}
        self.targets = [Target(**item) for item in targets]
        self.traces: list[Trace] = []
        if self._attempt(*steps[0]):
            self.first = self.valid
        else:
            failure, residuals = self.diagnostic, self.residuals
            engine.reset()
            if not self._attempt(0.0, {}):
                raise ValueError(f"{failure}\nResiduals: {residuals}")
            self.diagnostic, self.residuals = failure, residuals
            self.cursor = -1
        for target in self.targets:
            self.add_trace(target.body, tuple(target.point), target=target)

    def _attempt(
        self, instant: float, commands: dict[str, float], *, restart: dict[str, float] | None = None
    ) -> bool:
        old_links = self.engine.temporary.copy()
        previous = self.valid.get("positions", {}) if restart is None else restart
        if restart is not None:
            self.engine.winding = restart.copy()
        # A failed continuation must leave both the pose and the traces at the last accepted step.
        staged: list[tuple[Trace, Point, Point]] = []

        def capture() -> None:
            staged.extend((trace, *self._trace_point(trace)) for trace in self.traces)

        try:
            result = self.engine.advance(
                instant,
                commands,
                previous,
                on_substep=capture if self.traces and restart is None else None,
            )
        except (ValueError, RuntimeError) as exc:
            result = {"diagnostic": str(exc), "residuals": {}}
        self.diagnostic = result.get("diagnostic", "")
        self.residuals = result["residuals"]
        if self.diagnostic:
            self.playing = False
            if self.valid:
                for name, pose in self.valid["poses"].items():
                    self.engine._set_pose(self.engine.bodies[name], pose)
                for link, _ in self.engine.temporary:
                    self.engine.system.RemoveLink(link)
                self.engine.temporary[:] = old_links
                for link, _ in old_links:
                    self.engine.system.AddLink(link)
                self.engine.winding = self.valid["positions"].copy()
                self.engine.system.SetChTime(self.valid["time"])
                self.engine.system.Setup()
                self.engine.system.Update()
            return False
        self.valid = result
        for trace, world, actual in staged:
            self._append_trace(trace, world, actual)
        return True

    def editable(self, key: str) -> bool:
        name, axis = key.rsplit(".", 1)
        constraints = self.engine.data["joints"][name]["axes"]
        a, b, *_ = self.engine.joints[name]
        return not (a.IsFixed() and b.IsFixed()) and (
            not axis.startswith("rot") or sum(s.startswith("rot") for s in constraints) == 1
        )

    def set_position(self, key: str, position: float) -> bool:
        self.playing = False
        self.pending_time = 0.0
        name, axis = key.rsplit(".", 1)
        limits = self.engine.data["joints"][name]["limits"].get(axis)
        self.residuals = {}
        if not self.editable(key) or not math.isfinite(position):
            self.diagnostic = f"{key} requires a finite position on an editable DOF."
            return False
        if limits is not None and not limits[0] <= position <= limits[1]:
            self.diagnostic = f"{key} is outside its saved limits {limits}."
            self.residuals = {f"limit:{key}": max(limits[0] - position, position - limits[1])}
            return False
        if self._attempt(self.valid["time"], {key: position}):
            self._record()
            return True
        return False

    def reset(self) -> bool:
        self.playing = False
        self.pending_time = 0.0
        return self._restart()

    def _restart(self, *, looping: bool = False) -> bool:
        first = self.first
        closed = (
            looping
            and first is not None
            and all(
                np.allclose(pose, self.valid["matrices"][name], atol=1e-7, rtol=0)
                for name, pose in first["matrices"].items()
            )
        )
        if not closed:
            self.engine.reset()
        # A closed cycle can rebase angular winding to the stored limits without moving bodies.
        positions = first["positions"] if closed and first is not None else {}
        if not self._attempt(*self.steps[0], restart=positions):
            return False
        self.cursor = 0
        if not closed:
            self.first = self.valid
            for trace in self.traces:
                if trace.points:
                    trace.points.append(None)
        self._record()
        return True

    @property
    def next_index(self) -> int | None:
        if len(self.steps) <= 1:
            return None
        if self.cursor + 1 < len(self.steps):
            return self.cursor + 1
        return 0 if self.loop else None

    def set_loop(self, enabled: bool) -> None:
        self.loop = enabled
        if self.next_index is None:
            self.playing = False

    def _step(self, index: int) -> bool:
        if index == 0 and self.cursor >= 0:
            return self._restart(looping=True)
        if not self._attempt(*self.steps[index]):
            return False
        self.cursor = index
        if index == 0:
            self.first = self.valid
        self._record()
        if self.next_index is None:
            self.playing = False
        return True

    def step(self) -> None:
        self.playing = False
        self.pending_time = 0.0
        if (index := self.next_index) is not None:
            self._step(index)

    def play(self) -> None:
        if len(self.steps) > 1 and (self.next_index is not None or self.reset()):
            self.pending_time = 0.0
            self.playing = True

    def tick(self, dt: float) -> None:
        if not self.playing:
            return
        self.pending_time += dt * self.speed
        for _ in range(24):
            index = self.next_index
            if not self.playing or index is None:
                break
            delay = self.steps[index][0] - self.valid["time"] if index else 0.0
            if delay > self.pending_time:
                break
            self.pending_time -= delay
            if not self._step(index):
                break

    def add_trace(self, body: str, point: Point, *, target: Target | None = None) -> Trace:
        if body not in self.engine.bodies or not all(math.isfinite(value) for value in point):
            raise ValueError("Choose a body and enter a finite local XYZ point.")
        if target is None:
            target = next(
                (t for t in self.targets if t.body == body and math.dist(t.point, point) < 1e-9),
                None,
            )
        label = target.name if target else f"{body} ({', '.join(f'{value:g}' for value in point)})"
        trace = Trace(label, body, point, target)
        self.traces.append(trace)
        self._record_trace(trace)
        return trace

    def _record_trace(self, trace: Trace) -> None:
        self._append_trace(trace, *self._trace_point(trace))

    def _trace_point(self, trace: Trace) -> tuple[Point, Point]:
        from pychrono import ChVector3d  # pyright: ignore[reportMissingImports]

        vector = self.engine.bodies[trace.body].TransformPointLocalToParent(
            ChVector3d(*trace.point)
        )
        world = _xyz(vector)
        target = trace.target
        if target and target.base is not None:
            base = self.engine.bodies[target.base]
            return world, _xyz(base.TransformPointParentToLocal(vector))
        return world, world

    @staticmethod
    def _append_trace(trace: Trace, world: Point, actual: Point) -> None:
        if (
            not trace.points
            or trace.points[-1] is None
            or math.dist(trace.points[-1], world) > 1e-12
        ):
            trace.points.append(world)
        target = trace.target
        if target and target.points:
            trace.latest = deviation(actual, target.points, planar=target.planar)
            trace.peak = max(trace.peak or 0.0, trace.latest)

    def _record(self) -> None:
        for trace in self.traces:
            self._record_trace(trace)

    def clear(self, curve: Target | Trace) -> None:
        curve.points.clear()
        traces = (
            [curve] if isinstance(curve, Trace) else [t for t in self.traces if t.target is curve]
        )
        for trace in traces:
            trace.latest = trace.peak = None
