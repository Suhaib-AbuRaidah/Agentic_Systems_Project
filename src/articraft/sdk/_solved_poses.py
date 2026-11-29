from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from articraft.sdk.errors import ValidationError

if TYPE_CHECKING:
    from articraft.sdk.assembly import PhysicsState


@dataclass
class SolvedPoses:
    """Poses verified by a compiler's kinematic solver for one assembly."""

    reference: PhysicsState
    motion: tuple[PhysicsState, ...]
    solve: Callable[[Mapping[str, float]], PhysicsState]
    synthesis: tuple[str, tuple[int | None, ...]] | None = None
    _commands: dict[tuple[tuple[str, float], ...], PhysicsState] = field(default_factory=dict)

    def at(self, positions: Mapping[str, float]) -> PhysicsState:
        if not positions:
            return self.reference
        key = tuple(sorted(positions.items()))
        if key not in self._commands:
            self._commands[key] = self.solve(positions)
        return self._commands[key]

    def checked(self, state: PhysicsState) -> PhysicsState:
        if state is self.reference or any(
            state is solved for solved in (*self.motion, *self._commands.values())
        ):
            return state
        raise ValidationError(
            "Expected a PhysicsState verified by the mechanism's kinematic solver"
        )
