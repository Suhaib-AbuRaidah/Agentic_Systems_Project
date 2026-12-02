from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Record:
    run_id: str = ""
    status: str = "created"
    attempts: int = 0
    error: str = ""
    result: str = ""
    cost: float = 0.0
    token_usage: dict[str, int] = field(default_factory=dict)
    duration: float = 0.0
    repair_rounds: int = 0
    needs_review: bool = False
    review_reasons: list[str] = field(default_factory=list)
    model: str = ""
    # "full" or "baseline" (ARTICRAFT_MODE); empty for runs recorded before it was saved.
    mode: str = ""
    source_run_id: str = ""
    # A re-check copy points at the original agent run (path relative to this run).
    recheck_of: str = ""

    @property
    def verdict(self) -> str:
        """The user-facing result; see ``verdict()``."""
        return verdict(self.status, self.review_reasons if self.needs_review else ())

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for optional in ("mode", "source_run_id", "recheck_of"):
            if not data[optional]:
                del data[optional]
        return data

    @classmethod
    def load(cls, path: Path) -> Record:
        if not path.exists():
            return cls()
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"record must be a JSON object: {path}")
        fields = cls.__dataclass_fields__
        return cls(**{key: value for key, value in payload.items() if key in fields})

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")


# The en dash is part of the documented label users see.
REVIEW_LABEL = "PASS – needs review"  # noqa: RUF001


def verdict(status: str, review_reasons: Sequence[str] = ()) -> str:
    """The user-facing result of a run.

    PASS: the verifier passed and found nothing for a person to check.
    REVIEW_LABEL: it passed, but a check was skipped or the generated code
    declared an exception; the reasons say what to look at.
    FAIL: no verified artifact.
    """
    if status != "success":
        return "FAIL"
    if review_reasons:
        return f"{REVIEW_LABEL}: " + "; ".join(review_reasons)
    return "PASS"


def append_conversation(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(event, sort_keys=True) + "\n")


def read_conversation(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if isinstance(payload, dict):
            events.append(payload)
    return events
