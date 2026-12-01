from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict

CompileStatus = Literal["success", "error"]
ArtifactFormat = Literal["auto", "usdz", "fcstd"]


class _CompilePayloadBase(TypedDict):
    """Written by every compile, whatever the outcome.

    ``CompileResult.to_payload`` always sets these, so reading them needs no
    guard. Everything below is conditional and does.
    """

    status: CompileStatus
    manifest: str
    usdz: str
    test_report: Any
    stdout: str
    stderr: str
    error: str
    traceback: str


class CompilePayload(_CompilePayloadBase, total=False):
    """What one compile attempt looks like on the wire.

    The compiler produces the required fields above. The workspace attaches
    process details and the report after it collects the subprocess.
    """

    compile_stats: dict[str, Any]
    artifact: str
    fcstd: str
    # Why a passing build still needs a human look; empty means none.
    review_reasons: list[str]

    # Attached by the workspace once the subprocess is collected.
    returncode: int | None
    # A dict on the wire and in the record; the agent's compile tool replaces it
    # with the rendered text before the model sees it. Any, because this type
    # exists to check key names -- the nested reports are their own shapes.
    compile_report: Any


@dataclass
class CompileResult:
    """One compile attempt before transport-specific fields are attached."""

    status: CompileStatus = "error"
    manifest: str = ""
    usdz: str = ""
    test_report: object = None
    stdout: str = ""
    stderr: str = ""
    error: str = ""
    traceback: str = ""
    compile_stats: dict[str, Any] | None = None
    fcstd: str = ""
    review_reasons: list[str] | None = None

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> CompileResult:
        compile_stats = payload.get("compile_stats")
        review_reasons = payload.get("review_reasons")
        artifact = str(payload.get("artifact") or "")
        suffix = Path(artifact).suffix.lower()
        return cls(
            status="success" if payload.get("status") == "success" else "error",
            manifest=str(payload.get("manifest") or ""),
            usdz=str(payload.get("usdz") or (artifact if suffix == ".usdz" else "")),
            fcstd=str(payload.get("fcstd") or (artifact if suffix == ".fcstd" else "")),
            test_report=payload.get("test_report"),
            stdout=str(payload.get("stdout") or ""),
            stderr=str(payload.get("stderr") or ""),
            error=str(payload.get("error") or ""),
            traceback=str(payload.get("traceback") or ""),
            compile_stats=dict(compile_stats) if isinstance(compile_stats, dict) else None,
            review_reasons=(
                [str(reason) for reason in review_reasons]
                if isinstance(review_reasons, list)
                else None
            ),
        )

    def to_payload(
        self,
        *,
        include_returncode: bool = False,
        returncode: int | None = None,
    ) -> CompilePayload:
        payload: CompilePayload = {
            "status": self.status,
            "manifest": self.manifest,
            "usdz": self.usdz,
            "test_report": self.test_report,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "error": self.error,
            "traceback": self.traceback,
        }
        if self.compile_stats is not None:
            payload["compile_stats"] = self.compile_stats
        if self.fcstd:
            payload["fcstd"] = self.fcstd
        if self.review_reasons is not None:
            payload["review_reasons"] = list(self.review_reasons)
        if self.fcstd or self.usdz:
            payload["artifact"] = self.fcstd or self.usdz
        if include_returncode:
            payload["returncode"] = returncode
        return payload
