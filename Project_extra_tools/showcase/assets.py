"""Prepare authentic geometry and timed body poses from a completed run."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

from articraft._usd import bodies_scope
from articraft.agent.record import Record
from articraft.sdk.chrono import ChronoKinematics
from articraft.viewer import _read_version, _rebuild_kinematics
from Project_extra_tools.freecad_chrono.view import _apply_textures, _run_native

CACHE_VERSION = 1


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf-8")


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def final_artifact(run: Path) -> Path:
    record = Record.load(run / "record.json")
    if record.status != "success" or not record.result:
        raise ValueError(f"{run.name}: expected a successful run with a recorded export")
    artifact = (run / record.result).resolve()
    if (
        not artifact.is_relative_to(run)
        or not artifact.is_file()
        or artifact.suffix.lower() not in {".fcstd", ".usdz"}
    ):
        raise ValueError(f"{run.name}: expected a final FCStd or USDZ inside the run")
    return artifact


def pack_motion(
    names: list[str],
    matrices: list[list[Any]],
    seconds: float,
    *,
    interpolate: bool = True,
) -> dict[str, Any]:
    poses = np.asarray(matrices, dtype=float)
    if len(poses) < 2 or not np.isfinite(poses).all():
        raise ValueError("Motion requires at least two finite poses")
    if np.allclose(poses, poses[0], atol=1e-7, rtol=0):
        raise ValueError("Saved motion contains no moving bodies")
    rotations = Rotation.from_matrix(poses[:, :, :3, :3].reshape(-1, 3, 3))
    quats = rotations.as_quat().reshape(len(poses), len(names), 4)
    frames = np.concatenate((poses[:, :, :3, 3], quats), axis=2)
    return {
        "names": names,
        "frames": frames.reshape(len(poses), -1).round(9).tolist(),
        "seconds": seconds,
        "cyclic": bool(np.allclose(poses[0], poses[-1], atol=1e-5, rtol=0)),
        "interpolate": interpolate,
    }


def prepare_fcstd(
    artifact: Path, directory: Path, sample_hz: int, *, textures: bool
) -> dict[str, Any]:
    solver = ChronoKinematics(artifact)
    drives = solver._model["drives"]
    if not drives:
        raise ValueError(f"{artifact}: no stored independent drives")
    seconds = max(drive["duration"] for drive in drives)
    samples = solver.simulate(samples=math.ceil(seconds * sample_hz) + 1)
    _run_native("freecad", "extract", artifact, directory)
    if textures:
        _apply_textures(directory)
    scene = read_json(directory / "scene.json")
    names = list(scene["meshes"])
    matrices = []
    for sample in samples:
        if sample.state is None:
            raise ValueError(f"{artifact}: Chrono failed at {sample.time:g}s: {sample.diagnostic}")
        matrices.append([sample.state.body_poses[name] for name in names])
    if not math.isclose(samples[-1].time, seconds):
        raise ValueError(f"{artifact}: incomplete Chrono drive cycle")

    images: dict[Path, str] = {}
    missing = set()
    for parts in scene["meshes"].values():
        for part in parts:
            if texture := part.get("texture"):
                source = Path(texture)
                if source not in images:
                    filename = f"texture-{len(images)}{source.suffix.lower()}"
                    shutil.copyfile(source, directory / filename)
                    images[source] = filename
                part["texture"] = images[source]
            elif textures and part["texture_asset"]:
                missing.add(part["texture_asset"])
    return {
        "format": "fcstd",
        "meshes": scene["meshes"],
        "missing_textures": sorted(missing),
        "source": "stored FCStd drives solved by Chrono",
        "motion": pack_motion(names, matrices, seconds),
    }


def sdk_joint_path(artifact: Path, data: dict[str, Any], names: list[str]) -> list[list[Any]]:
    stage = Usd.Stage.Open(str(artifact))
    (obj,) = [prim for prim in stage.GetDefaultPrim().GetChildren() if bodies_scope(prim)]
    joints_scope = obj.GetChild("joints")
    # The SDK viewer rebuilds body-to-body joints. Hide fixed world mounts in
    # the in-memory session and restore their authored base transform below.
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for prim in joints_scope.GetChildren():
            endpoints = [prim.GetAttribute(f"articraft:body{end}").Get() for end in (0, 1)]
            if "WORLD" in endpoints and not json.loads(prim.GetAttribute("articraft:dofs").Get()):
                prim.SetActive(False)
    graph = _rebuild_kinematics(obj, joints_scope)
    joints = []
    for name in data["joint_order"]:
        entry = graph.get_joint(name)
        if entry.exclude_from_articulation or len(entry.joint.dofs) != 1:
            raise ValueError(f"{artifact}: invalid independent trajectory joint {name!r}")
        joints.append(entry.joint.dof_id(entry.joint.dofs[0]))

    # The reconstructed graph is relative to its root. Restore the authored
    # base transform from USD before handing world-space poses to the browser.
    scope = bodies_scope(obj)
    base = data["base_body"]
    prim = next(
        prim
        for prim in scope.GetChildren()
        if (prim.GetAttribute("articraft:name").Get() or prim.GetName()) == base
    )
    xform = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    authored_base = np.asarray(xform).T.copy()
    authored_base[:3, 3] *= UsdGeom.GetStageMetersPerUnit(stage)
    root_offset = authored_base @ np.linalg.inv(graph.forward_kinematics().matrix(base))
    matrices = []
    for row in data["joint_path"]:
        state = graph.forward_kinematics(dict(zip(joints, row, strict=True)))
        matrices.append([root_offset @ state.matrix(name) for name in names])
    if saved := data.get("achieved_positions_m"):
        base_index, tip_index = names.index(base), names.index(data["tcp"]["body"])
        tcp = np.array([*data["tcp"]["xyz_m"], 1.0])
        actual = np.array(
            [np.linalg.solve(frame[base_index], frame[tip_index] @ tcp)[:3] for frame in matrices]
        )
        if not np.allclose(actual, saved, atol=1e-5, rtol=0):
            raise ValueError(f"{artifact}: rebuilt body poses do not match the saved TCP path")
    return matrices


def prepare_usdz(artifact: Path, trajectory: Path, artifact_hash: str) -> dict[str, Any]:
    data = read_json(trajectory)
    if data.get("schema_version") != 1 or data.get("usdz_sha256") != artifact_hash:
        raise ValueError(f"{trajectory}: trajectory does not match the final USDZ")
    if data.get("validation", {}).get("passes") is False:
        raise ValueError(f"{trajectory}: saved trajectory failed validation")
    parts = _read_version(artifact)["model"]["parts"]
    names = [part["name"] for part in parts]
    body_frames = data.get("body_frames")
    if body_frames:
        matrices = []
        for frame in body_frames:
            ordered = [frame["bodies"][name] for name in names]
            matrix = np.tile(np.eye(4), (len(names), 1, 1))
            matrix[:, :3, :3] = Rotation.from_quat(
                [pose["quat"][1:] + pose["quat"][:1] for pose in ordered]
            ).as_matrix()
            matrix[:, :3, 3] = [pose["pos"] for pose in ordered]
            matrices.append(matrix)
        source = "saved USDZ body frames"
    else:
        matrices = sdk_joint_path(artifact, data, names)
        source = "saved USDZ functional joint path solved with SDK FK"
    # The existing functional trajectory viewer plays one pass over eight seconds.
    return {
        "format": "usdz",
        "parts": parts,
        "source": source,
        "motion": pack_motion(names, matrices, 8, interpolate=not body_frames),
    }


def prepare_run(
    run: Path, cache: Path, sample_hz: int, *, textures: bool
) -> tuple[dict[str, Any], dict[str, Path]]:
    artifact = final_artifact(run)
    artifact_hash = digest(artifact)
    is_usdz = artifact.suffix.lower() == ".usdz"
    trajectory = run / "result" / "trajectories" / f"{artifact.stem}.json"
    if is_usdz and not trajectory.is_file():
        raise ValueError(f"{run.name}: no saved functional trajectory for {artifact.name}")
    fingerprint = (
        (artifact_hash, digest(trajectory)) if is_usdz else (artifact_hash, sample_hz, textures)
    )
    key = hashlib.sha256(repr((CACHE_VERSION, fingerprint)).encode()).hexdigest()
    directory = cache / key
    if not directory.is_dir():
        print(f"Preparing {run.name} · {artifact.name}", flush=True)
        with TemporaryDirectory(dir=cache) as temporary:
            stage = Path(temporary) / "assets"
            stage.mkdir()
            data = (
                prepare_usdz(artifact, trajectory, artifact_hash)
                if is_usdz
                else prepare_fcstd(artifact, stage, sample_hz, textures=textures)
            )
            write_json(stage / "motion.json", data)
            try:
                stage.rename(directory)
            except OSError:
                if not directory.is_dir():
                    raise
    else:
        print(f"Cached {run.name} · {artifact.name}", flush=True)

    data = read_json(directory / "motion.json")
    files = {
        path.name: path
        for path in directory.iterdir()
        if path.suffix in {".obj", ".jpg", ".jpeg", ".png", ".webp"}
    }
    if is_usdz:
        files["model.usdz"] = artifact
    return data, files
