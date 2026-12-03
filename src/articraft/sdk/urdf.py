"""Export an authored tree with portable URDF meshes and color textures."""

from __future__ import annotations

import shutil
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from articraft.sdk._mesh.core import geometry_to_trimesh
from articraft.sdk.assembly import (
    WORLD,
    Joint,
    JointEndpoint,
    ResolvedRigidBodyAssembly,
    RigidBodyAssembly,
    _frame_matrix,
)
from articraft.sdk.errors import SDKError
from articraft.sdk.export import _normal_crease_angle, _TextureResolver, _unwrap_mesh
from articraft.sdk.testing import DEFAULT_MESH_TOLERANCE
from articraft.sdk.trajectory import _urdf_fixed, _urdf_joint

_PREFIX = "__articraft_urdf_"
_WORLD = f"{_PREFIX}world"


def export_urdf(assembly: RigidBodyAssembly, output_dir: Path | str) -> Path:
    """Publish a numbered URDF bundle with mesh files and available base-color maps."""
    resolved = assembly.resolve()
    resolved._require_no_mates("URDF export")
    if resolved.has_closed_loops:
        raise SDKError("URDF requires a tree. Use FCStd for closed-loop assemblies.")
    joints = [entry.joint for entry in resolved.joints]
    if any(len(joint.dofs) > 1 for joint in joints):
        raise SDKError(
            "URDF export supports fixed and single-axis joints. Use FCStd for D6 joints."
        )
    if any(item.name.startswith(_PREFIX) for item in (*resolved.rigid_bodies, *joints)):
        raise SDKError(f"Names beginning with {_PREFIX} are reserved by URDF export.")

    versions = Path(output_dir) / "urdf"
    versions.mkdir(parents=True, exist_ok=True)
    index = 1 + max(
        (int(path.name) for path in versions.iterdir() if path.name.isdecimal()), default=-1
    )
    version = f"{index:04d}"
    destination = versions / version
    root = ET.Element("robot", name=resolved.name)
    ET.SubElement(root, "link", name=_WORLD)
    textures = _TextureResolver()
    images: dict[Path, str] = {}

    with TemporaryDirectory(prefix=".urdf-", dir=versions) as temporary:
        bundle = Path(temporary) / "bundle"
        (bundle / "meshes").mkdir(parents=True)
        (bundle / "textures").mkdir()
        for body_index, body in enumerate(resolved.rigid_bodies):
            link = ET.SubElement(root, "link", name=body.name)
            for shape_index, shape in enumerate(body._iter_shapes()):
                relative = f"meshes/{body_index}-{shape_index}.obj"
                mesh = geometry_to_trimesh(shape.geometry, DEFAULT_MESH_TOLERANCE)
                surface = shape.surface_material
                texture = textures.resolve(surface) if surface is not None else None
                if texture is None:
                    mesh.export(bundle / relative, include_normals=True, include_color=False)
                else:
                    _write_textured_obj(
                        bundle / relative, _unwrap_mesh(mesh, _normal_crease_angle(shape.geometry))
                    )

                visual = ET.SubElement(link, "visual", name=shape.name)
                ET.SubElement(ET.SubElement(visual, "geometry"), "mesh", filename=relative)
                collision = ET.SubElement(link, "collision", name=shape.name)
                ET.SubElement(ET.SubElement(collision, "geometry"), "mesh", filename=relative)
                display = shape.display_material
                if display is not None:
                    material = ET.SubElement(
                        visual, "material", name=f"material-{body_index}-{shape_index}"
                    )
                    ET.SubElement(material, "color", rgba=" ".join(map(str, display.base_color)))
                    if texture is not None:
                        image = texture.base_color
                        if image not in images:
                            images[image] = f"textures/{len(images)}{image.suffix.lower()}"
                            shutil.copyfile(image, bundle / images[image])
                        ET.SubElement(material, "texture", filename=images[image])
        _write_tree(root, joints, resolved)
        ET.indent(root)
        ET.ElementTree(root).write(
            bundle / f"{version}.urdf", encoding="utf-8", xml_declaration=True
        )
        bundle.rename(destination)
    for error in textures.errors.values():
        print(f"[texture] {error}", file=sys.stderr)
    return destination / f"{version}.urdf"


def _write_tree(root: ET.Element, joints: list[Joint], resolved: ResolvedRigidBodyAssembly) -> None:
    adjacent: dict[JointEndpoint, list[Joint]] = defaultdict(list)
    for joint in joints:
        adjacent[joint.body0].append(joint)
        adjacent[joint.body1].append(joint)

    def name(endpoint: JointEndpoint) -> str:
        return _WORLD if endpoint is WORLD else endpoint.name

    state = resolved.reference_state
    poses = {_WORLD: np.eye(4)} | resolved.world_transforms()
    preferred = [item.articulation.root for item in resolved.articulations]
    seeds = [
        WORLD,
        *(root for root in preferred if not isinstance(root, Joint)),
        *resolved.rigid_bodies,
    ]
    seen: set[JointEndpoint] = set()
    for seed in seeds:
        if seed in seen:
            continue
        seen.add(seed)
        if seed is not WORLD:
            _urdf_fixed(root, f"{_PREFIX}root_{name(seed)}", _WORLD, name(seed), poses[name(seed)])
        queue = [seed]
        for parent in queue:
            for joint in adjacent[parent]:
                forward = parent is joint.body0
                child = joint.body1 if forward else joint.body0
                if child in seen:
                    continue
                seen.add(child)
                queue.append(child)
                transform = np.linalg.solve(poses[name(parent)], poses[name(child)])
                if not joint.dofs:
                    _urdf_fixed(root, joint.name, name(parent), name(child), transform)
                    continue
                child_frame = joint.frame1 if forward else joint.frame0
                zero = state.dof_positions[joint.dof_id(joint.dofs[0])]
                _urdf_joint(
                    root,
                    joint,
                    name(parent),
                    name(child),
                    f"{_PREFIX}frame_{joint.name}",
                    forward=forward,
                    origin=transform @ _frame_matrix(child_frame),
                    zero=zero,
                    unbounded_limits=True,
                )


def _write_textured_obj(path: Path, atlas: tuple[np.ndarray, ...]) -> None:
    vertices, faces, uvs, normals = atlas
    with path.open("w", encoding="utf-8") as output:
        np.savetxt(output, vertices, fmt="v %.9g %.9g %.9g")
        np.savetxt(output, uvs, fmt="vt %.9g %.9g")
        np.savetxt(output, normals, fmt="vn %.9g %.9g %.9g")
        output.writelines(
            "f " + " ".join(f"{i}/{i}/{i}" for i in face) + "\n" for face in faces + 1
        )
