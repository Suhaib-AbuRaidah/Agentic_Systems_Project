from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import runpy
import sys
import time
import traceback
from collections.abc import Hashable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, TypeVar

from articraft.compiler.chrono_validation import (
    MotionValidation,
    MotionValidationError,
    validate_motion,
)
from articraft.compiler.feedback import with_compile_report
from articraft.compiler.result import ArtifactFormat, CompilePayload, CompileResult
from articraft.sdk import (
    FailureKind,
    PhysicsState,
    RigidBodyAssembly,
    TestContext,
    TestMetric,
    TestReport,
)
from articraft.sdk.chrono import ChronoKinematics
from articraft.sdk.errors import SDKError
from articraft.sdk.export import export_assembly
from articraft.sdk.freecad_export import export_freecad
from articraft.sdk.planar import (
    apply_planar_drives,
    load_planar_result,
    planar_motion_states,
    synthesis_stations,
    verify_planar_motion,
)
from articraft.sdk.testing import TestFailure

T = TypeVar("T", bound=Hashable)
_COMPILE_PROGRESS_FILE = ".compile-progress.json"


class _CompileTracker:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.started = time.perf_counter()
        self.current_phase = "starting the compile worker"
        self.phase_started = self.started
        self.phases: dict[str, float] = {}
        self.model: dict[str, int] = {}
        self._write()

    @contextlib.contextmanager
    def phase(self, name: str):
        self.current_phase = name
        self.phase_started = time.perf_counter()
        self._write()
        try:
            yield
        finally:
            self.phases[name] = round(time.perf_counter() - self.phase_started, 4)
            self._write()

    def set_model(self, obj: RigidBodyAssembly) -> None:
        self.model = {
            "parts": len(obj.rigid_bodies),
            "shapes": sum(1 for body in obj.rigid_bodies for _shape in body._iter_shapes()),
            "articulations": len(obj.joints),
        }
        self._write()

    def finish(self) -> dict[str, Any]:
        self.current_phase = "finishing the compile"
        self.phase_started = time.perf_counter()
        self._write()
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        now = time.perf_counter()
        return {
            "total_seconds": round(now - self.started, 4),
            "current_phase": self.current_phase,
            "current_phase_seconds": round(now - self.phase_started, 4),
            "phases": dict(self.phases),
            "model": dict(self.model),
        }

    def remove(self) -> None:
        self.path.unlink(missing_ok=True)

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.snapshot()), encoding="utf-8")


def compile_run(
    run_dir: Path,
    *,
    include_report: bool = True,
    physics_enabled: bool = False,
    artifact_format: ArtifactFormat = "auto",
    baseline: bool = False,
) -> CompilePayload:
    run_dir = run_dir.resolve()
    workspace = run_dir / "workspace"
    result_dir = run_dir / "result"
    tracker = _CompileTracker(result_dir / _COMPILE_PROGRESS_FILE)
    result = _compile_workspace(
        workspace,
        result_dir,
        tracker=tracker,
        physics_enabled=physics_enabled,
        artifact_format=artifact_format,
        baseline=baseline,
    )
    result.compile_stats = tracker.finish()
    tracker.remove()
    payload = result.to_payload()
    return with_compile_report(payload) if include_report else payload


@dataclass(frozen=True, slots=True)
class TextureRunResult:
    succeeded: bool
    requested_shapes: int = 0
    textured_shapes: int = 0
    errors: tuple[str, ...] = ()
    error: str | None = None
    usdz: Path | None = None

    @property
    def applied(self) -> bool:
        return self.textured_shapes > 0


def texture_run(run_dir: Path) -> TextureRunResult:
    """Re-export a compiled run's result with texture maps.

    It rebuilds the final model, then re-exports a single textured USDZ in place
    of the parametric attempt outputs. Any failure leaves the parametric result
    untouched and is returned as data so it is never fatal to a run.
    """
    from articraft.agent.record import Record

    # Resolve before chdir: relative paths would otherwise break once the cwd
    # moves into the workspace below.
    run_dir = Path(run_dir).resolve()
    workspace = run_dir / "workspace"
    result_dir = run_dir / "result"
    if not (workspace / "main.py").is_file():
        return TextureRunResult(succeeded=False, error="workspace/main.py is required")

    previous_cwd = Path.cwd()
    sys.path.insert(0, str(workspace))
    manifest = result_dir / "model.json"
    previous_manifest = manifest.read_bytes() if manifest.is_file() else None
    try:
        if Path(Record.load(run_dir / "record.json").result).suffix.lower() == ".fcstd":
            return TextureRunResult(succeeded=False, error="Texture export requires a USDZ result")
        os.chdir(workspace)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            globals_dict = runpy.run_path(str(workspace / "main.py"), run_name="__main__")
            object_model = globals_dict.get("object_model")
            if not isinstance(object_model, RigidBodyAssembly):
                return TextureRunResult(
                    succeeded=False,
                    error="main.py must define object_model as a RigidBodyAssembly",
                )
            export_result = export_assembly(object_model, result_dir, textured=True)

            report = export_result.textures
            if report.textured_shapes == 0:
                if previous_manifest is None:
                    manifest.unlink(missing_ok=True)
                else:
                    manifest_temp = manifest.with_name(f".{manifest.name}.texture-restore")
                    manifest_temp.write_bytes(previous_manifest)
                    manifest_temp.replace(manifest)
                export_result.usdz.unlink(missing_ok=True)
            else:
                for stale in (result_dir / "usdz").glob("*.usdz"):
                    if stale != export_result.usdz:
                        stale.unlink()
        return TextureRunResult(
            succeeded=True,
            requested_shapes=report.requested_shapes,
            textured_shapes=report.textured_shapes,
            errors=report.errors,
            usdz=export_result.usdz if report.textured_shapes > 0 else None,
        )
    except Exception as exc:
        return TextureRunResult(succeeded=False, error=f"{type(exc).__name__}: {exc}")
    finally:
        os.chdir(previous_cwd)
        with contextlib.suppress(ValueError):
            sys.path.remove(str(workspace))


def _compile_workspace(
    workspace: Path,
    export_dir: Path,
    *,
    tracker: _CompileTracker,
    physics_enabled: bool = False,
    artifact_format: ArtifactFormat = "auto",
    baseline: bool = False,
) -> CompileResult:
    export_dir.mkdir(parents=True, exist_ok=True)

    captured_stdout = io.StringIO()
    captured_stderr = io.StringIO()
    result = CompileResult()
    trajectory_preview = export_dir / ".trajectory-preview.json"
    trajectory_preview.unlink(missing_ok=True)

    previous_cwd = Path.cwd()
    object_model = None
    motion = None
    sys.path.insert(0, str(workspace))
    try:
        os.chdir(workspace)
        with (
            contextlib.redirect_stdout(captured_stdout),
            contextlib.redirect_stderr(captured_stderr),
        ):
            with tracker.phase("loading main.py and building the model"):
                globals_dict = runpy.run_path(str(workspace / "main.py"), run_name="__main__")
            object_model = globals_dict.get("object_model")
            if not isinstance(object_model, RigidBodyAssembly):
                raise TypeError("main.py must define object_model as a RigidBodyAssembly")
            tracker.set_model(object_model)
            request_path = workspace.parent / "trajectory_request.json"
            request = json.loads(request_path.read_text()) if request_path.is_file() else None
            kind = str(request.get("kind") or "") if request is not None else ""
            is_planar = kind in {"planar", "cam"}
            if artifact_format not in {"auto", "usdz", "fcstd"}:
                raise ValueError(f"Unknown artifact format {artifact_format!r}")
            if object_model.mates and artifact_format == "usdz":
                raise ValueError(
                    "Advanced assembly mates require FCStd. Use artifact_format='auto' or 'fcstd'."
                )
            use_freecad = artifact_format == "fcstd" or bool(object_model.mates)
            synthesis = None
            stations = ()
            times = None
            contact = None
            if use_freecad and request is not None and is_planar:
                from articraft.sdk.cam import apply_cam_motion

                task_path, output_path = _synthesis_paths(workspace, request)
                with tracker.phase(f"building native constraints for {kind} synthesis"):
                    synthesis = load_planar_result(
                        task_path, output_path / "result.json", cam=kind == "cam"
                    )
                    if synthesis["status"] != "success":
                        raise MotionValidationError(f"Use a successful {kind} synthesis result")
                    if kind == "cam":
                        duration, contact = apply_cam_motion(object_model, synthesis)
                    else:
                        duration = apply_planar_drives(object_model, synthesis)
                    stations = synthesis_stations(synthesis)
                    times = [phase * duration for phase, _ in stations]
            if use_freecad:
                with tracker.phase("exporting the FCStd file"):
                    fcstd_dir = export_dir / "fcstd"
                    index = (
                        max(
                            (int(p.stem) for p in fcstd_dir.glob("*.FCStd") if p.stem.isdecimal()),
                            default=-1,
                        )
                        + 1
                    )
                    with _native_runtime_hint():
                        result.fcstd = str(
                            export_freecad(object_model, fcstd_dir / f"{index:04d}.FCStd")
                        )
                with tracker.phase("reopening FCStd and solving kinematic motion"):
                    try:
                        with _native_runtime_hint():
                            chrono = ChronoKinematics(result.fcstd)
                            motion = validate_motion(
                                object_model.resolve(),
                                chrono,
                                globals_dict.get("motion_positions"),
                                times=times,
                            )
                    except MotionValidationError:
                        raise
                    except SDKError as exc:
                        raise MotionValidationError(
                            f"Could not reconstruct or solve the FCStd mechanism. {exc}"
                        ) from exc
                    object_model._solved_poses = motion.poses
                    if synthesis is not None:
                        motion.poses.synthesis = (
                            synthesis["task_digest"],
                            tuple(index for _, index in stations),
                        )
            with tracker.phase("running authored tests"):
                authored_report = _run_required_tests(globals_dict)
            # Without Chrono, planar and cam runs skip the independent joint sweep;
            # check the solver's coupled cycle for collisions instead.
            cycle_states = (
                _synthesis_cycle_states(object_model, workspace, request)
                if request is not None and is_planar and motion is None and not baseline
                else ()
            )
            baseline_report = _run_baseline_tests(
                object_model,
                authored_report,
                tracker=tracker,
                physics_enabled=physics_enabled,
                sweep_articulation=not is_planar,
                motion=motion,
                cycle_states=cycle_states,
            )
            if request is not None:
                if object_model.mates and not is_planar:
                    raise MotionValidationError(
                        "The registered synthesis verifier cannot check advanced mates. "
                        "Verify the functional target in run_tests() using Chrono-solved poses "
                        "in a run without a legacy synthesis request."
                    )
                phase = {
                    "cam": "verifying rebuilt cam mechanism",
                    "planar": "verifying rebuilt planar linkage",
                }.get(kind, "verifying rebuilt end-effector trajectory")
                with tracker.phase(phase):
                    task_path, output_path = _synthesis_paths(workspace, request)
                    trajectory_ctx = TestContext(object_model)
                    if is_planar:
                        verify_planar_motion(
                            trajectory_ctx,
                            task_path,
                            output_path / "result.json",
                            globals_dict.get(f"{kind}_targets", ()),
                            preview_path=None if use_freecad else trajectory_preview,
                            cam=kind == "cam",
                            contact=contact,
                        )
                    else:
                        from articraft.sdk.trajectory import verify_trajectory

                        if (
                            "trajectory_base" not in globals_dict
                            or "trajectory_tip" not in globals_dict
                        ):
                            raise ValueError(
                                "After synthesis, main.py must define trajectory_base (a rigid body) "
                                "and trajectory_tip (a BodyFrame) from the rebuilt geometry"
                            )
                        verify_trajectory(
                            trajectory_ctx,
                            task_path,
                            output_path,
                            base=globals_dict["trajectory_base"],
                            tip=globals_dict["trajectory_tip"],
                            preview_path=trajectory_preview,
                        )
                    baseline_report = _merge_test_reports(baseline_report, trajectory_ctx.report())
            test_report = _merge_test_reports(authored_report, baseline_report)
            result.review_reasons = (
                None
                if baseline
                else review_reasons(
                    authored_report,
                    baseline_report,
                    swept=not is_planar,
                    cycle_checked=motion is not None or bool(cycle_states),
                    motion_verified=use_freecad or request is not None,
                )
            )
            result.test_report = _serialize_test_report(
                test_report,
                compiler_failure_names={failure.name for failure in baseline_report.failures},
            )
            if not use_freecad:
                with tracker.phase("exporting and validating the USDZ file"):
                    audit_metrics = _export_usdz(
                        object_model, export_dir, trajectory_preview, result
                    )
                test_report = replace(test_report, metrics=(*test_report.metrics, *audit_metrics))
                result.test_report = _serialize_test_report(
                    test_report,
                    compiler_failure_names={failure.name for failure in baseline_report.failures},
                )
            _raise_for_failed_test_report(test_report)

        result.status = "success"
    except BaseException as exc:
        test_report = exc.test_report if isinstance(exc, TestReportError) else None
        serialized_test_report = result.test_report
        if serialized_test_report is None and isinstance(test_report, TestReport):
            serialized_test_report = _serialize_test_report(test_report)
        if isinstance(exc, MotionValidationError):
            name = "Chrono kinematic motion"
            failure = TestFailure(name, str(exc), FailureKind.KINEMATICS)
            serialized_test_report = _serialize_test_report(
                TestReport(False, 1, (name,), (failure,)), compiler_failure_names={name}
            )
        result.status = "error"
        result.error = f"{type(exc).__name__}: {exc}"
        result.traceback = traceback.format_exc()
        result.test_report = serialized_test_report
    finally:
        if motion is not None and isinstance(object_model, RigidBodyAssembly):
            object_model._solved_poses = None
        trajectory_preview.unlink(missing_ok=True)
        os.chdir(previous_cwd)
        if sys.path and sys.path[0] == str(workspace):
            sys.path.pop(0)

    result.stdout = captured_stdout.getvalue()
    result.stderr = captured_stderr.getvalue()
    return result


def _synthesis_paths(workspace: Path, request: dict[str, Any]) -> tuple[Path, Path]:
    task = (workspace / request["task"]).resolve()
    output = (workspace / request["output"]).resolve()
    task.relative_to(workspace)
    output.relative_to(workspace)
    return task, output


def _export_usdz(
    model: RigidBodyAssembly, export_dir: Path, preview: Path, result: CompileResult
) -> tuple[TestMetric, ...]:
    exported = export_assembly(model, export_dir)
    result.manifest = str(exported.manifest)
    result.usdz = str(exported.usdz)
    if preview.is_file():
        trajectory = json.loads(preview.read_text(encoding="utf-8"))
        trajectory["usdz_sha256"] = hashlib.sha256(exported.usdz.read_bytes()).hexdigest()
        destination = export_dir / "trajectories" / f"{exported.usdz.stem}.json"
        destination.parent.mkdir(exist_ok=True)
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(trajectory, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(destination)
        print(f"[trajectory] Saved viewer trajectory: {destination}", file=sys.stderr, flush=True)
    audit = exported.audit
    return (
        TestMetric("export body count", float(audit.rigid_body_count), unit="count"),
        TestMetric("export shape count", float(audit.shape_count), unit="count"),
        TestMetric("export articulation count", float(audit.joint_count), unit="count"),
        TestMetric("export triangle count", float(audit.triangle_count), unit="triangles"),
        TestMetric("export meshes with normals", float(audit.meshes_with_normals), unit="meshes"),
    )


@contextlib.contextmanager
def _native_runtime_hint() -> Iterator[None]:
    try:
        yield
    except SDKError as exc:
        if "Python interpreter not found at " in str(exc):
            raise MotionValidationError(
                f"{exc} Install the native runtimes with "
                "bash Project_extra_tools/freecad_chrono/install_native.sh."
            ) from exc
        raise


def _run_required_tests(globals_dict: dict[str, Any]) -> TestReport:
    run_tests = globals_dict.get("run_tests")
    if not callable(run_tests):
        raise ValueError(
            "Missing required `run_tests()` in main.py. "
            "Add a top-level `def run_tests() -> TestReport:` and return `ctx.report()`."
        )

    report = run_tests()
    if not isinstance(report, TestReport):
        raise ValueError(f"run_tests() must return TestReport (got {type(report).__name__})")
    return report


def _run_baseline_tests(
    obj: RigidBodyAssembly,
    authored_report: TestReport,
    *,
    tracker: _CompileTracker,
    physics_enabled: bool = False,
    sweep_articulation: bool = True,
    motion: MotionValidation | None = None,
    cycle_states: Sequence[tuple[str, PhysicsState]] = (),
) -> TestReport:
    ctx = TestContext(obj)
    for part_name in authored_report.allowed_isolated_parts:
        ctx.allow_isolated_part(
            part_name,
            reason="carried over from authored run_tests() allowance",
        )
    for overlap in authored_report.allowed_overlaps:
        ctx.allow_overlap(
            overlap.part_a,
            overlap.part_b,
            reason=overlap.reason,
            shape_a=overlap.shape_a,
            shape_b=overlap.shape_b,
        )
    for allowance in authored_report.allowed_mesh_issues:
        ctx.allow_mesh_issues(
            allowance.part,
            shape=allowance.shape,
            issues=allowance.issues,
            reason=allowance.reason,
        )

    with tracker.phase("checking the model structure"):
        ctx.check_model_valid()
    preliminary = ctx.report()
    if not preliminary.passed:
        return _without_allowance_notes(preliminary)

    with tracker.phase("checking mesh health"):
        ctx.fail_if_mesh_unhealthy()
    if physics_enabled:
        with tracker.phase("checking part mass properties"):
            ctx.fail_if_parts_have_no_mass()
    with tracker.phase("checking for isolated parts"):
        ctx.fail_if_isolated_parts()
    with tracker.phase("checking for disconnected geometry"):
        ctx.warn_if_part_contains_disconnected_geometry_islands()
    with tracker.phase("checking the model scale"):
        ctx.warn_if_absurd_dimensions()
    with tracker.phase("checking for part overlaps"):
        clear_reference = ctx.fail_if_parts_overlap_in_current_pose(
            name="Chrono overlap at the reference configuration" if motion is not None else None
        )
    if motion is not None and clear_reference:
        with tracker.phase("checking Chrono motion for part overlaps"):
            for label, state in zip(motion.labels, motion.poses.motion, strict=True):
                with ctx.state(state):
                    if not ctx.fail_if_parts_overlap_in_current_pose(
                        name=f"Chrono motion overlap at {label}"
                    ):
                        break
    if motion is None and cycle_states and clear_reference:
        # A diagnostic, not a block: it feeds needs_review on the run.
        with tracker.phase("checking the synthesized cycle for part overlaps"):
            for label, state in cycle_states:
                with ctx.state(state):
                    if not ctx.fail_if_parts_overlap_in_current_pose(
                        name=f"Cycle overlap at {label}"
                    ):
                        break
    # Planar synthesis verifies coupled poses below. An independent joint
    # sweep may leave the attainable branch or violate another joint's limits.
    if sweep_articulation:
        with tracker.phase("checking articulation motion"):
            ctx.fail_if_articulation_separates_child()
    report = _without_allowance_notes(ctx.report())
    # Most baseline checks report as diagnostics so a run still produces a model.
    # Missing mass is different: with the physics lane on, a part without mass has
    # nothing to export, so it blocks the compile.
    blocking_kinds = {
        FailureKind.MODEL_VALIDITY,
        FailureKind.MESH_HEALTH,
        FailureKind.MISSING_MASS,
    }
    if motion is not None:
        blocking_kinds.add(FailureKind.OVERLAP)
    blocking = tuple(failure for failure in report.failures if failure.kind in blocking_kinds)
    diagnostics = tuple(
        failure for failure in report.failures if failure.kind not in blocking_kinds
    )
    metrics = report.metrics
    if motion is not None:
        metrics = (
            *metrics,
            TestMetric("Chrono solved configurations", float(len(motion.labels) + 1), unit="count"),
        )
    return replace(
        report,
        passed=not blocking,
        failures=blocking,
        diagnostics=diagnostics,
        metrics=metrics,
    )


_REVIEW_DIAGNOSTICS = {FailureKind.OVERLAP, FailureKind.ARTICULATION_SEPARATION}
_MAX_CYCLE_STATES = 24


def _synthesis_cycle_states(
    model: RigidBodyAssembly, workspace: Path, request: dict[str, Any]
) -> tuple[tuple[str, PhysicsState], ...]:
    """Evenly spaced solved states of a planar or cam cycle, or none when unusable.

    A missing, stale or failed synthesis result returns nothing here; the
    synthesis verification later in the compile reports that problem.
    """
    try:
        task_path, output_path = _synthesis_paths(workspace, request)
        result = load_planar_result(
            task_path, output_path / "result.json", cam=request.get("kind") == "cam"
        )
        if result.get("status") != "success":
            return ()
        states = list(planar_motion_states(model, result))
    except (OSError, ValueError, KeyError, TypeError):
        return ()
    step = max(1, math.ceil(len(states) / _MAX_CYCLE_STATES))
    return tuple(
        (f"cycle state {index}", state) for index, state in enumerate(states) if index % step == 0
    )


def review_reasons(
    authored: TestReport,
    baseline: TestReport,
    *,
    swept: bool,
    cycle_checked: bool,
    motion_verified: bool,
) -> list[str]:
    """Why a passing build still needs a human look. Empty means it can be accepted.

    The generated code may declare allowances, so they are reported here
    rather than trusted silently.
    """
    reasons: list[str] = []
    findings = [item for item in baseline.diagnostics if item.kind in _REVIEW_DIAGNOSTICS]
    reasons += [f"verifier diagnostic: {item.name}" for item in findings[:5]]
    if len(findings) > 5:
        reasons.append(f"verifier diagnostic: {len(findings) - 5} more overlap/separation findings")
    reasons += [
        f"generated code allowed an overlap between {item.part_a} and {item.part_b}: {item.reason}"
        for item in authored.allowed_overlaps
    ]
    reasons += [
        f"generated code allowed an isolated part: {name}"
        for name in authored.allowed_isolated_parts
    ]
    if not swept and not cycle_checked:
        reasons.append("articulation sweep skipped and no solved motion was collision-checked")
    if not motion_verified:
        reasons.append(
            "USDZ output without a solver re-check or Chrono solve: "
            "motion was checked only by independent joint sweeps"
        )
    return list(dict.fromkeys(reasons))


def _without_allowance_notes(report: TestReport) -> TestReport:
    """Strip baseline-only allowance bookkeeping before reports are merged."""
    return replace(
        report,
        allowances=(),
        allowed_isolated_parts=(),
        allowed_overlaps=(),
        allowed_mesh_issues=(),
    )


def _merge_test_reports(authored_report: TestReport, baseline_report: TestReport) -> TestReport:
    checks = _ordered_unique([*authored_report.checks, *baseline_report.checks])
    baseline_failure_names = {failure.name for failure in baseline_report.failures}
    failures = _ordered_unique(
        [
            *(
                failure
                for failure in authored_report.failures
                if failure.name not in baseline_failure_names
            ),
            *baseline_report.failures,
        ]
    )
    warnings = _ordered_unique([*authored_report.warnings, *baseline_report.warnings])
    allowances = _ordered_unique(authored_report.allowances)

    return TestReport(
        passed=not failures,
        checks_run=len(checks),
        checks=checks,
        failures=failures,
        warnings=warnings,
        allowances=allowances,
        allowed_isolated_parts=authored_report.allowed_isolated_parts,
        allowed_overlaps=authored_report.allowed_overlaps,
        allowed_mesh_issues=authored_report.allowed_mesh_issues,
        metrics=(*authored_report.metrics, *baseline_report.metrics),
        artifacts=(*authored_report.artifacts, *baseline_report.artifacts),
        diagnostics=_ordered_unique([*authored_report.diagnostics, *baseline_report.diagnostics]),
        notes=_ordered_unique([*authored_report.notes, *baseline_report.notes]),
    )


def _ordered_unique(items: Iterable[T]) -> tuple[T, ...]:
    return tuple(dict.fromkeys(items))


class TestReportError(ValueError):
    """Raised when SDK checks fail; carries the failed report for the payload."""

    def __init__(self, report: TestReport) -> None:
        self.test_report = report
        lines = ["SDK tests failed:"]
        lines.extend(f"- {failure.name}: {failure.details}" for failure in report.failures[:10])
        if len(report.failures) > 10:
            lines.append(f"... ({len(report.failures) - 10} more)")
        super().__init__("\n".join(lines))


def _raise_for_failed_test_report(report: TestReport) -> None:
    if not report.passed:
        raise TestReportError(report)


def _serialize_test_report(
    report: TestReport | None,
    *,
    compiler_failure_names: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any] | None:
    if report is None:
        return None
    serialized = asdict(report)
    for failure, serialized_failure in zip(
        report.failures,
        serialized["failures"],
        strict=True,
    ):
        serialized_failure["source"] = (
            "compiler" if failure.name in compiler_failure_names else "tests"
        )
    return serialized


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    parser.add_argument("run_dir", nargs="?")
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--physics", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--artifact-format", choices=("auto", "usdz", "fcstd"), default="auto")
    try:
        options, remaining = parser.parse_known_args(args)
        if not options.run_dir or remaining:
            raise ValueError
    except (argparse.ArgumentError, ValueError):
        payload = CompileResult(
            error="Usage: python -m articraft.compiler.worker <run_dir> [--artifact-format auto|usdz|fcstd]"
        ).to_payload()
        if "--raw" not in args:
            payload = with_compile_report(payload)
        print(json.dumps(payload))
        return 2

    payload = compile_run(
        Path(options.run_dir),
        include_report=not options.raw,
        physics_enabled=options.physics,
        artifact_format=options.artifact_format,
        baseline=options.baseline,
    )
    print(json.dumps(payload))
    return 0 if payload["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
