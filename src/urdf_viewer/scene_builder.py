from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import math
import re
import xml.etree.ElementTree as ET

import numpy as np
from stl import mesh as stl_mesh

from .robot_xml import load_robot_xml


VISUAL_COLOR = (0.72, 0.76, 0.81, 1.0)
COLLISION_COLOR = (1.0, 0.55, 0.12, 0.55)
COLLISION_HIT_COLOR = (1.0, 0.1, 0.1, 0.92)


@dataclass
class MeshInstance:
    mesh_path: Path | None
    name: str
    link_name: str
    vertices: np.ndarray
    faces: np.ndarray
    color: tuple[float, float, float, float]
    draw_edges: bool = False
    draw_faces: bool = True


@dataclass
class JointControl:
    name: str
    joint_type: str
    lower: float
    upper: float
    default: float
    parent: str
    child: str
    axis: np.ndarray
    origin_xyz: np.ndarray
    origin_rpy: np.ndarray

    @property
    def controllable(self) -> bool:
        return self.joint_type in {"revolute", "continuous", "prismatic"}


@dataclass
class SceneBuildResult:
    visual_meshes: list[MeshInstance]
    collision_meshes: list[MeshInstance]
    warnings: list[str]
    links_with_visual: int
    rendered_meshes: int
    rendered_collision_meshes: int
    collision_pairs: list[tuple[str, str]]

    @property
    def mesh_instances(self) -> list[MeshInstance]:
        return self.visual_meshes


@dataclass
class _GeometryDef:
    kind: str
    link_name: str
    name: str
    mesh_path: Path | None
    base_vertices: np.ndarray
    faces: np.ndarray
    origin_xyz: np.ndarray
    origin_rpy: np.ndarray
    scale: np.ndarray


@dataclass
class SceneModel:
    path: Path
    geometries: list[_GeometryDef]
    joints: list[JointControl]
    child_to_joint: dict[str, JointControl]
    warnings: list[str]
    links_with_visual: int


@dataclass
class _MjcfMeshAsset:
    mesh_path: Path
    scale: np.ndarray


def _strip_namespace(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", maxsplit=1)[1]
    return tag


def _iter_tag(root: ET.Element, target: str) -> Iterable[ET.Element]:
    for elem in root.iter():
        if _strip_namespace(elem.tag) == target:
            yield elem


def _iter_children_tag(elem: ET.Element, target: str) -> Iterable[ET.Element]:
    for child in list(elem):
        if _strip_namespace(child.tag) == target:
            yield child


def _child_by_tag(elem: ET.Element, target: str) -> ET.Element | None:
    for child in list(elem):
        if _strip_namespace(child.tag) == target:
            return child
    return None


def _parse_triplet(text: str | None, default: tuple[float, float, float]) -> np.ndarray:
    if not text:
        return np.array(default, dtype=float)
    parts = [p for p in text.replace(",", " ").split() if p]
    values = [float(x) for x in parts]
    if len(values) == 1:
        values = [values[0], values[0], values[0]]
    if len(values) < 3:
        values = values + list(default[len(values) :])
    return np.array(values[:3], dtype=float)


def _parse_float_list(text: str | None) -> list[float]:
    if not text:
        return []
    parts = [p for p in text.replace(",", " ").split() if p]
    return [float(x) for x in parts]


def _translation_matrix(xyz: np.ndarray) -> np.ndarray:
    m = np.eye(4, dtype=float)
    m[:3, 3] = xyz
    return m


def _rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = rpy
    cx, sx = math.cos(roll), math.sin(roll)
    cy, sy = math.cos(pitch), math.sin(pitch)
    cz, sz = math.cos(yaw), math.sin(yaw)

    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=float)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=float)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=float)

    rot = rz @ ry @ rx
    m = np.eye(4, dtype=float)
    m[:3, :3] = rot
    return m


def _quat_matrix(quat_wxyz: np.ndarray) -> np.ndarray:
    q = np.array(quat_wxyz, dtype=float).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.eye(4, dtype=float)
    w, x, y, z = (q / norm).tolist()
    rot = np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )
    m = np.eye(4, dtype=float)
    m[:3, :3] = rot
    return m


def _quat_to_rpy(quat_wxyz: np.ndarray) -> np.ndarray:
    q = np.array(quat_wxyz, dtype=float).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.zeros(3, dtype=float)
    w, x, y, z = (q / norm).tolist()
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return np.array([roll, pitch, yaw], dtype=float)


def _euler_xyz_matrix(euler_xyz: np.ndarray) -> np.ndarray:
    return _rpy_matrix(euler_xyz)


def _pose_matrix(xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    return _translation_matrix(xyz) @ _rpy_matrix(rpy)


def _scale_matrix(scale: np.ndarray) -> np.ndarray:
    m = np.eye(4, dtype=float)
    m[0, 0], m[1, 1], m[2, 2] = float(scale[0]), float(scale[1]), float(scale[2])
    return m


def _axis_rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return np.eye(4, dtype=float)
    x, y, z = (axis / norm).tolist()
    c = math.cos(angle)
    s = math.sin(angle)
    c1 = 1.0 - c
    rot = np.array(
        [
            [c + x * x * c1, x * y * c1 - z * s, x * z * c1 + y * s],
            [y * x * c1 + z * s, c + y * y * c1, y * z * c1 - x * s],
            [z * x * c1 - y * s, z * y * c1 + x * s, c + z * z * c1],
        ],
        dtype=float,
    )
    m = np.eye(4, dtype=float)
    m[:3, :3] = rot
    return m


def _joint_motion_matrix(joint: JointControl, value: float) -> np.ndarray:
    if joint.joint_type in {"revolute", "continuous"}:
        return _axis_rotation_matrix(joint.axis, value)
    if joint.joint_type == "prismatic":
        return _translation_matrix(joint.axis * value)
    return np.eye(4, dtype=float)


def _unit_box_mesh(size: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = (size / 2.0).tolist()
    vertices = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 6, 5],
            [4, 7, 6],
            [0, 4, 5],
            [0, 5, 1],
            [1, 5, 6],
            [1, 6, 2],
            [2, 6, 7],
            [2, 7, 3],
            [3, 7, 4],
            [3, 4, 0],
        ],
        dtype=np.int32,
    )
    return vertices, faces


def _cylinder_mesh(radius: float, length: float, segments: int = 20) -> tuple[np.ndarray, np.ndarray]:
    seg = max(segments, 6)
    angles = np.linspace(0.0, 2.0 * math.pi, num=seg, endpoint=False)
    z0, z1 = -length / 2.0, length / 2.0

    bottom = np.column_stack([radius * np.cos(angles), radius * np.sin(angles), np.full(seg, z0)])
    top = np.column_stack([radius * np.cos(angles), radius * np.sin(angles), np.full(seg, z1)])
    vertices = np.vstack([bottom, top, [[0.0, 0.0, z0]], [[0.0, 0.0, z1]]]).astype(float)

    center_bottom = 2 * seg
    center_top = 2 * seg + 1
    faces: list[list[int]] = []
    for i in range(seg):
        j = (i + 1) % seg
        faces.append([i, j, seg + j])
        faces.append([i, seg + j, seg + i])
        faces.append([center_bottom, j, i])
        faces.append([center_top, seg + i, seg + j])
    return vertices, np.array(faces, dtype=np.int32)


def _sphere_mesh(radius: float, lat_steps: int = 10, lon_steps: int = 18) -> tuple[np.ndarray, np.ndarray]:
    lat_steps = max(lat_steps, 4)
    lon_steps = max(lon_steps, 8)
    vertices: list[list[float]] = []
    faces: list[list[int]] = []

    for i in range(lat_steps + 1):
        theta = math.pi * i / lat_steps
        z = radius * math.cos(theta)
        ring = radius * math.sin(theta)
        for j in range(lon_steps):
            phi = 2.0 * math.pi * j / lon_steps
            vertices.append([ring * math.cos(phi), ring * math.sin(phi), z])

    def idx(i: int, j: int) -> int:
        return i * lon_steps + (j % lon_steps)

    for i in range(lat_steps):
        for j in range(lon_steps):
            a = idx(i, j)
            b = idx(i + 1, j)
            c = idx(i + 1, j + 1)
            d = idx(i, j + 1)
            if i != 0:
                faces.append([a, b, d])
            if i != lat_steps - 1:
                faces.append([d, b, c])

    return np.array(vertices, dtype=float), np.array(faces, dtype=np.int32)


def _resolve_mesh_path(mesh_uri: str, model_path: Path) -> Path | None:
    normalized = mesh_uri.strip().replace("\\", "/")
    if not normalized:
        return None

    find_match = re.search(r"\$\(\s*find\s+([^)]+)\)", normalized)
    if find_match:
        pkg_name = find_match.group(1).strip()
        from .robot_xml import _find_package_root

        pkg_root = _find_package_root(model_path, package_name=pkg_name)
        if pkg_root is not None:
            normalized = normalized.replace(find_match.group(0), str(pkg_root.as_posix()))

    if normalized.startswith("package://"):
        body = normalized[len("package://") :]
        package_name, rel_path = (body.split("/", 1) + [""])[:2] if "/" in body else (body, "")
        bases = [model_path.parent, *list(model_path.parents)[:6]]
        candidates: list[Path] = []
        for base in bases:
            if rel_path:
                candidates.append(base / rel_path)
                candidates.append(base / package_name / rel_path)
                candidates.append(base / "src" / package_name / rel_path)
            else:
                candidates.append(base / package_name)
        seen: set[Path] = set()
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            if resolved.exists():
                return resolved
        return None

    if normalized.startswith("file://"):
        normalized = normalized[len("file://") :]

    as_path = Path(normalized)
    if as_path.is_absolute() and as_path.exists():
        return as_path.resolve()

    candidates = [(model_path.parent / as_path), *[(base / as_path) for base in list(model_path.parents)[:4]]]
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.exists():
            return resolved
    return None


def _load_stl_mesh(mesh_path: Path, cache: dict[Path, tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    cached = cache.get(mesh_path)
    if cached is not None:
        return cached
    stl_obj = stl_mesh.Mesh.from_file(str(mesh_path))
    triangles = np.array(stl_obj.vectors, dtype=float)
    vertices = triangles.reshape(-1, 3)
    faces = np.arange(vertices.shape[0], dtype=np.int32).reshape(-1, 3)
    cache[mesh_path] = (vertices, faces)
    return vertices, faces


def _load_obj_mesh(mesh_path: Path, cache: dict[Path, tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    cached = cache.get(mesh_path)
    if cached is not None:
        return cached

    vertices: list[list[float]] = []
    faces: list[list[int]] = []

    with mesh_path.open("r", encoding="utf-8", errors="ignore") as fp:
        for raw in fp:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
                continue
            if line.startswith("f "):
                parts = line.split()[1:]
                idxs: list[int] = []
                for part in parts:
                    token = part.split("/")[0]
                    if not token:
                        continue
                    value = int(token)
                    if value < 0:
                        value = len(vertices) + value + 1
                    idxs.append(value - 1)
                if len(idxs) < 3:
                    continue
                for i in range(1, len(idxs) - 1):
                    faces.append([idxs[0], idxs[i], idxs[i + 1]])

    if not vertices or not faces:
        raise ValueError(f"OBJ contains no mesh geometry: {mesh_path}")

    vertex_np = np.array(vertices, dtype=float)
    face_np = np.array(faces, dtype=np.int32)
    cache[mesh_path] = (vertex_np, face_np)
    return vertex_np, face_np


def _load_mesh_any(mesh_path: Path, cache: dict[Path, tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    suffix = mesh_path.suffix.lower()
    if suffix == ".stl":
        return _load_stl_mesh(mesh_path, cache)
    if suffix == ".obj":
        return _load_obj_mesh(mesh_path, cache)
    raise ValueError(f"Unsupported mesh format: {mesh_path.suffix}")


def _geometry_from_node(
    geometry_elem: ET.Element,
    model_path: Path,
    mesh_cache: dict[Path, tuple[np.ndarray, np.ndarray]],
    warnings: list[str],
    link_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Path | None] | None:
    mesh_elem = _child_by_tag(geometry_elem, "mesh")
    if mesh_elem is not None:
        mesh_uri = mesh_elem.attrib.get("filename", "").strip()
        if not mesh_uri:
            return None
        mesh_path = _resolve_mesh_path(mesh_uri, model_path)
        if mesh_path is None:
            warnings.append(f"Missing mesh file: {mesh_uri} (link={link_name})")
            return None
        try:
            vertices, faces = _load_mesh_any(mesh_path, mesh_cache)
        except Exception as exc:
            warnings.append(f"Failed to parse mesh: {mesh_path} ({exc})")
            return None
        scale = _parse_triplet(mesh_elem.attrib.get("scale"), (1.0, 1.0, 1.0))
        return vertices, faces, scale, mesh_path

    box_elem = _child_by_tag(geometry_elem, "box")
    if box_elem is not None:
        size = _parse_triplet(box_elem.attrib.get("size"), (1.0, 1.0, 1.0))
        vertices, faces = _unit_box_mesh(size)
        return vertices, faces, np.ones(3, dtype=float), None

    cylinder_elem = _child_by_tag(geometry_elem, "cylinder")
    if cylinder_elem is not None:
        radius = float(cylinder_elem.attrib.get("radius", "0.0"))
        length = float(cylinder_elem.attrib.get("length", "0.0"))
        if radius > 0.0 and length > 0.0:
            vertices, faces = _cylinder_mesh(radius, length)
            return vertices, faces, np.ones(3, dtype=float), None

    sphere_elem = _child_by_tag(geometry_elem, "sphere")
    if sphere_elem is not None:
        radius = float(sphere_elem.attrib.get("radius", "0.0"))
        if radius > 0.0:
            vertices, faces = _sphere_mesh(radius)
            return vertices, faces, np.ones(3, dtype=float), None

    return None


def _parse_geometries(
    root: ET.Element,
    model_path: Path,
    warnings: list[str],
) -> tuple[list[_GeometryDef], int]:
    geometries: list[_GeometryDef] = []
    mesh_cache: dict[Path, tuple[np.ndarray, np.ndarray]] = {}
    links_with_visual: set[str] = set()

    for link_elem in _iter_tag(root, "link"):
        link_name = link_elem.attrib.get("name", "").strip()
        if not link_name:
            continue

        for kind in ("visual", "collision"):
            items = [c for c in list(link_elem) if _strip_namespace(c.tag) == kind]
            for index, item_elem in enumerate(items, start=1):
                origin_elem = _child_by_tag(item_elem, "origin")
                origin_xyz = _parse_triplet(
                    origin_elem.attrib.get("xyz") if origin_elem is not None else None,
                    (0.0, 0.0, 0.0),
                )
                origin_rpy = _parse_triplet(
                    origin_elem.attrib.get("rpy") if origin_elem is not None else None,
                    (0.0, 0.0, 0.0),
                )
                geometry_elem = _child_by_tag(item_elem, "geometry")
                if geometry_elem is None:
                    continue

                parsed = _geometry_from_node(geometry_elem, model_path, mesh_cache, warnings, link_name)
                if parsed is None:
                    continue
                base_vertices, faces, scale, mesh_path = parsed

                if kind == "visual":
                    links_with_visual.add(link_name)

                geometries.append(
                    _GeometryDef(
                        kind=kind,
                        link_name=link_name,
                        name=f"{link_name}:{kind}:{index}",
                        mesh_path=mesh_path,
                        base_vertices=base_vertices,
                        faces=faces,
                        origin_xyz=origin_xyz,
                        origin_rpy=origin_rpy,
                        scale=scale,
                    )
                )

    return geometries, len(links_with_visual)


def _parse_joints(root: ET.Element) -> list[JointControl]:
    joints: list[JointControl] = []
    for joint_elem in _iter_tag(root, "joint"):
        parent_elem = _child_by_tag(joint_elem, "parent")
        child_elem = _child_by_tag(joint_elem, "child")
        if parent_elem is None or child_elem is None:
            continue
        parent_link = parent_elem.attrib.get("link", "").strip()
        child_link = child_elem.attrib.get("link", "").strip()
        if not parent_link or not child_link:
            continue

        name = joint_elem.attrib.get("name", "").strip() or f"{parent_link}->{child_link}"
        joint_type = joint_elem.attrib.get("type", "fixed").strip().lower()
        origin_elem = _child_by_tag(joint_elem, "origin")
        origin_xyz = _parse_triplet(origin_elem.attrib.get("xyz") if origin_elem is not None else None, (0.0, 0.0, 0.0))
        origin_rpy = _parse_triplet(origin_elem.attrib.get("rpy") if origin_elem is not None else None, (0.0, 0.0, 0.0))

        axis_elem = _child_by_tag(joint_elem, "axis")
        axis = _parse_triplet(axis_elem.attrib.get("xyz") if axis_elem is not None else None, (1.0, 0.0, 0.0))

        lower = -math.pi
        upper = math.pi
        if joint_type == "continuous":
            lower, upper = -math.pi, math.pi
        elif joint_type == "prismatic":
            lower, upper = -0.2, 0.2
        elif joint_type not in {"revolute", "continuous", "prismatic"}:
            lower, upper = 0.0, 0.0

        limit_elem = _child_by_tag(joint_elem, "limit")
        if limit_elem is not None:
            if "lower" in limit_elem.attrib:
                lower = float(limit_elem.attrib["lower"])
            if "upper" in limit_elem.attrib:
                upper = float(limit_elem.attrib["upper"])

        if upper < lower:
            lower, upper = upper, lower

        default = 0.0
        if default < lower:
            default = lower
        if default > upper:
            default = upper

        joints.append(
            JointControl(
                name=name,
                joint_type=joint_type,
                lower=lower,
                upper=upper,
                default=default,
                parent=parent_link,
                child=child_link,
                axis=axis,
                origin_xyz=origin_xyz,
                origin_rpy=origin_rpy,
            )
        )
    return joints


def _resolve_mjcf_mesh_path(file_attr: str, model_path: Path, meshdir: str | None) -> Path:
    raw = file_attr.replace("\\", "/").strip()
    file_path = Path(raw)
    if file_path.is_absolute():
        return file_path.resolve()

    base = model_path.parent
    candidates: list[Path] = []
    if meshdir:
        candidates.append((base / meshdir / file_path).resolve())
    candidates.append((base / file_path).resolve())
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _parse_mjcf_mesh_assets(root: ET.Element, model_path: Path, warnings: list[str]) -> dict[str, _MjcfMeshAsset]:
    assets: dict[str, _MjcfMeshAsset] = {}
    compiler_elem = _child_by_tag(root, "compiler")
    meshdir = compiler_elem.attrib.get("meshdir", "").strip() if compiler_elem is not None else ""

    asset_elem = _child_by_tag(root, "asset")
    if asset_elem is None:
        return assets

    for mesh_elem in _iter_tag(asset_elem, "mesh"):
        file_attr = mesh_elem.attrib.get("file", "").strip()
        if not file_attr:
            continue
        name = mesh_elem.attrib.get("name", "").strip()
        if not name:
            name = Path(file_attr).stem

        mesh_path = _resolve_mjcf_mesh_path(file_attr, model_path, meshdir)
        scale_values = _parse_float_list(mesh_elem.attrib.get("scale"))
        if len(scale_values) == 1:
            scale_values = scale_values * 3
        if len(scale_values) < 3:
            scale_values = scale_values + [1.0] * (3 - len(scale_values))
        scale = np.array(scale_values[:3], dtype=float) if scale_values else np.ones(3, dtype=float)

        assets[name] = _MjcfMeshAsset(mesh_path=mesh_path, scale=scale)
        if not mesh_path.exists():
            warnings.append(f"Missing MJCF mesh asset file: {mesh_path}")

    return assets


def _parse_mjcf_default_classes(root: ET.Element) -> dict[str, dict[str, dict[str, str]]]:
    class_defs: dict[str, dict[str, dict[str, str]]] = {}

    def walk(default_elem: ET.Element, parent_joint: dict[str, str], parent_geom: dict[str, str]) -> None:
        joint_attrs = dict(parent_joint)
        geom_attrs = dict(parent_geom)

        for child in list(default_elem):
            tag = _strip_namespace(child.tag)
            if tag == "joint":
                joint_attrs.update(child.attrib)
            elif tag == "geom":
                geom_attrs.update(child.attrib)

        class_name = default_elem.attrib.get("class", "").strip()
        if class_name:
            class_defs[class_name] = {"joint": dict(joint_attrs), "geom": dict(geom_attrs)}

        for child in list(default_elem):
            if _strip_namespace(child.tag) == "default":
                walk(child, joint_attrs, geom_attrs)

    for default_elem in _iter_children_tag(root, "default"):
        walk(default_elem, {}, {})

    return class_defs


def _resolve_mjcf_attrs(
    element: ET.Element,
    kind: str,
    inherited_class: str | None,
    class_defs: dict[str, dict[str, dict[str, str]]],
) -> dict[str, str]:
    attrs: dict[str, str] = {}
    if inherited_class and inherited_class in class_defs:
        attrs.update(class_defs[inherited_class].get(kind, {}))

    own_class = element.attrib.get("class", "").strip()
    if own_class and own_class in class_defs:
        attrs.update(class_defs[own_class].get(kind, {}))

    attrs.update(element.attrib)
    return attrs


def _parse_mjcf_rpy(attrs: dict[str, str], degrees: bool) -> np.ndarray:
    if "quat" in attrs:
        q_list = _parse_float_list(attrs.get("quat"))
        if len(q_list) >= 4:
            return _quat_to_rpy(np.array(q_list[:4], dtype=float))
    if "euler" in attrs:
        euler = _parse_triplet(attrs.get("euler"), (0.0, 0.0, 0.0))
        if degrees:
            euler = np.radians(euler)
        return euler
    return np.zeros(3, dtype=float)


def _mjcf_joint_type_to_internal(mj_type: str) -> str:
    lower = mj_type.strip().lower()
    if lower == "hinge":
        return "revolute"
    if lower == "slide":
        return "prismatic"
    if lower == "continuous":
        return "continuous"
    return "fixed"


def _build_mjcf_joint(
    body_name: str,
    parent_name: str,
    body_pos: np.ndarray,
    body_rpy: np.ndarray,
    joint_elem: ET.Element | None,
    inherited_class: str | None,
    class_defs: dict[str, dict[str, dict[str, str]]],
) -> JointControl:
    if joint_elem is None:
        return JointControl(
            name=f"{parent_name}->{body_name}",
            joint_type="fixed",
            lower=0.0,
            upper=0.0,
            default=0.0,
            parent=parent_name,
            child=body_name,
            axis=np.array([0.0, 0.0, 1.0], dtype=float),
            origin_xyz=body_pos,
            origin_rpy=body_rpy,
        )

    attrs = _resolve_mjcf_attrs(joint_elem, "joint", inherited_class, class_defs)
    name = attrs.get("name", "").strip() or f"{body_name}_joint"
    joint_type = _mjcf_joint_type_to_internal(attrs.get("type", "hinge"))
    axis = _parse_triplet(attrs.get("axis"), (0.0, 0.0, 1.0))
    range_values = _parse_float_list(attrs.get("range"))

    if joint_type == "continuous":
        lower, upper = -math.pi, math.pi
    elif joint_type == "prismatic":
        lower, upper = -0.2, 0.2
    elif joint_type == "revolute":
        lower, upper = -math.pi, math.pi
    else:
        lower, upper = 0.0, 0.0

    if len(range_values) >= 2:
        lower, upper = float(range_values[0]), float(range_values[1])
    if upper < lower:
        lower, upper = upper, lower

    default = 0.0
    if default < lower:
        default = lower
    if default > upper:
        default = upper

    return JointControl(
        name=name,
        joint_type=joint_type,
        lower=lower,
        upper=upper,
        default=default,
        parent=parent_name,
        child=body_name,
        axis=axis,
        origin_xyz=body_pos,
        origin_rpy=body_rpy,
    )


def _mjcf_geom_kind(attrs: dict[str, str]) -> str:
    class_name = attrs.get("class", "").strip().lower()
    group = attrs.get("group", "").strip()
    if "collision" in class_name:
        return "collision"
    if group in {"3", "4", "5"}:
        return "collision"
    return "visual"


def _parse_mjcf_geometries(
    body_elem: ET.Element,
    body_name: str,
    inherited_class: str | None,
    class_defs: dict[str, dict[str, dict[str, str]]],
    mesh_assets: dict[str, _MjcfMeshAsset],
    mesh_cache: dict[Path, tuple[np.ndarray, np.ndarray]],
    warnings: list[str],
) -> list[_GeometryDef]:
    geoms: list[_GeometryDef] = []

    for index, geom_elem in enumerate(_iter_children_tag(body_elem, "geom"), start=1):
        attrs = _resolve_mjcf_attrs(geom_elem, "geom", inherited_class, class_defs)
        kind = _mjcf_geom_kind(attrs)
        geom_name = attrs.get("name", "").strip() or f"{body_name}:{kind}:{index}"

        geom_type = attrs.get("type", "").strip().lower()
        mesh_name = attrs.get("mesh", "").strip()
        if mesh_name:
            geom_type = "mesh"

        origin_xyz = _parse_triplet(attrs.get("pos"), (0.0, 0.0, 0.0))
        origin_rpy = _parse_mjcf_rpy(attrs, degrees=False)

        vertices: np.ndarray | None = None
        faces: np.ndarray | None = None
        scale = np.ones(3, dtype=float)
        mesh_path: Path | None = None

        if geom_type == "mesh":
            if not mesh_name:
                warnings.append(f"MJCF mesh geom missing 'mesh' name: {geom_name}")
                continue
            asset = mesh_assets.get(mesh_name)
            if asset is None:
                warnings.append(f"MJCF mesh asset not found: {mesh_name} (geom={geom_name})")
                continue
            mesh_path = asset.mesh_path
            scale = asset.scale
            if not mesh_path.exists():
                warnings.append(f"MJCF mesh file not found: {mesh_path} (geom={geom_name})")
                continue
            try:
                vertices, faces = _load_mesh_any(mesh_path, mesh_cache)
            except Exception as exc:
                warnings.append(f"Failed to parse MJCF mesh: {mesh_path} ({exc})")
                continue
        elif geom_type == "box":
            size = _parse_triplet(attrs.get("size"), (0.05, 0.05, 0.05))
            vertices, faces = _unit_box_mesh(size * 2.0)
        elif geom_type == "sphere":
            size_values = _parse_float_list(attrs.get("size"))
            radius = size_values[0] if size_values else 0.05
            vertices, faces = _sphere_mesh(radius)
        elif geom_type in {"cylinder", "capsule"}:
            size_values = _parse_float_list(attrs.get("size"))
            radius = size_values[0] if len(size_values) >= 1 else 0.03
            half = size_values[1] if len(size_values) >= 2 else 0.06
            vertices, faces = _cylinder_mesh(radius, 2.0 * half)
        else:
            continue

        geoms.append(
            _GeometryDef(
                kind=kind,
                link_name=body_name,
                name=geom_name,
                mesh_path=mesh_path,
                base_vertices=vertices,
                faces=faces,
                origin_xyz=origin_xyz,
                origin_rpy=origin_rpy,
                scale=scale,
            )
        )

    return geoms


def _parse_mjcf_worldbody(
    worldbody_elem: ET.Element,
    class_defs: dict[str, dict[str, dict[str, str]]],
    mesh_assets: dict[str, _MjcfMeshAsset],
    warnings: list[str],
) -> tuple[list[_GeometryDef], list[JointControl], int]:
    geometries: list[_GeometryDef] = []
    joints: list[JointControl] = []
    mesh_cache: dict[Path, tuple[np.ndarray, np.ndarray]] = {}
    links_with_visual: set[str] = set()

    def walk_body(body_elem: ET.Element, parent_name: str, inherited_class: str | None) -> None:
        body_name = body_elem.attrib.get("name", "").strip() or f"body_{len(joints)}"
        body_pos = _parse_triplet(body_elem.attrib.get("pos"), (0.0, 0.0, 0.0))
        body_rpy = _parse_mjcf_rpy(body_elem.attrib, degrees=False)

        joint_elems = list(_iter_children_tag(body_elem, "joint"))
        if len(joint_elems) > 1:
            warnings.append(f"MJCF body '{body_name}' has {len(joint_elems)} joints. Using the first joint for kinematics.")
        chosen_joint = joint_elems[0] if joint_elems else None
        joints.append(
            _build_mjcf_joint(
                body_name=body_name,
                parent_name=parent_name,
                body_pos=body_pos,
                body_rpy=body_rpy,
                joint_elem=chosen_joint,
                inherited_class=inherited_class,
                class_defs=class_defs,
            )
        )

        body_geoms = _parse_mjcf_geometries(
            body_elem=body_elem,
            body_name=body_name,
            inherited_class=inherited_class,
            class_defs=class_defs,
            mesh_assets=mesh_assets,
            mesh_cache=mesh_cache,
            warnings=warnings,
        )
        geometries.extend(body_geoms)
        for geom in body_geoms:
            if geom.kind == "visual":
                links_with_visual.add(body_name)

        child_class = body_elem.attrib.get("childclass", "").strip() or inherited_class
        for child_body in _iter_children_tag(body_elem, "body"):
            walk_body(child_body, body_name, child_class)

    for root_body in _iter_children_tag(worldbody_elem, "body"):
        walk_body(root_body, "__world__", None)

    return geometries, joints, len(links_with_visual)


def _load_mjcf_scene_model(path: Path, root: ET.Element, base_warnings: list[str]) -> SceneModel:
    warnings = list(base_warnings)
    class_defs = _parse_mjcf_default_classes(root)
    mesh_assets = _parse_mjcf_mesh_assets(root, path, warnings)
    worldbody = _child_by_tag(root, "worldbody")
    if worldbody is None:
        warnings.append("MJCF has no <worldbody>; nothing to render.")
        return SceneModel(
            path=path,
            geometries=[],
            joints=[],
            child_to_joint={},
            warnings=warnings,
            links_with_visual=0,
        )

    geometries, joints, links_with_visual = _parse_mjcf_worldbody(worldbody, class_defs, mesh_assets, warnings)
    child_to_joint = {joint.child: joint for joint in joints}

    return SceneModel(
        path=path,
        geometries=geometries,
        joints=joints,
        child_to_joint=child_to_joint,
        warnings=warnings,
        links_with_visual=links_with_visual,
    )


def load_scene_model(model_path: str | Path) -> SceneModel:
    path = Path(model_path).expanduser().resolve()
    loaded = load_robot_xml(path)
    root = loaded.root
    root_tag = _strip_namespace(root.tag).lower()

    if root_tag == "mujoco":
        return _load_mjcf_scene_model(path, root, loaded.warnings)

    warnings = list(loaded.warnings)
    geometries, links_with_visual = _parse_geometries(root, path, warnings)
    joints = _parse_joints(root)
    child_to_joint = {joint.child: joint for joint in joints}

    return SceneModel(
        path=path,
        geometries=geometries,
        joints=joints,
        child_to_joint=child_to_joint,
        warnings=warnings,
        links_with_visual=links_with_visual,
    )


def _build_link_transformer(scene_model: SceneModel, joint_positions: dict[str, float], warnings: list[str]):
    cache: dict[str, np.ndarray] = {}

    def resolve(link_name: str, lineage: set[str] | None = None) -> np.ndarray:
        if link_name in cache:
            return cache[link_name]

        lineage = lineage or set()
        if link_name in lineage:
            warnings.append(f"Cycle detected in joint graph at link '{link_name}'.")
            return np.eye(4, dtype=float)

        joint = scene_model.child_to_joint.get(link_name)
        if joint is None:
            cache[link_name] = np.eye(4, dtype=float)
            return cache[link_name]

        value = float(joint_positions.get(joint.name, joint.default))
        if joint.joint_type != "continuous":
            value = max(joint.lower, min(joint.upper, value))

        parent_t = resolve(joint.parent, lineage | {link_name})
        cache[link_name] = parent_t @ _pose_matrix(joint.origin_xyz, joint.origin_rpy) @ _joint_motion_matrix(joint, value)
        return cache[link_name]

    return resolve


def _aabb_overlap(min_a: np.ndarray, max_a: np.ndarray, min_b: np.ndarray, max_b: np.ndarray) -> bool:
    return bool(np.all(max_a >= min_b) and np.all(max_b >= min_a))


def render_scene(
    scene_model: SceneModel,
    joint_positions: dict[str, float] | None = None,
    robot_offset: tuple[float, float, float] | np.ndarray | None = None,
    show_collision: bool = False,
    detect_collision: bool = True,
) -> SceneBuildResult:
    warnings = list(scene_model.warnings)
    joint_positions = joint_positions or {}
    offset = np.array(robot_offset if robot_offset is not None else (0.0, 0.0, 0.0), dtype=float)
    root_transform = _translation_matrix(offset)
    link_transform = _build_link_transformer(scene_model, joint_positions, warnings)

    visual_meshes: list[MeshInstance] = []
    collision_meshes: list[MeshInstance] = []

    for geom in scene_model.geometries:
        world_t = (
            root_transform
            @ link_transform(geom.link_name)
            @ _pose_matrix(geom.origin_xyz, geom.origin_rpy)
            @ _scale_matrix(geom.scale)
        )
        homogeneous = np.column_stack([geom.base_vertices, np.ones(geom.base_vertices.shape[0], dtype=float)])
        transformed = (world_t @ homogeneous.T).T[:, :3]

        if geom.kind == "visual":
            visual_meshes.append(
                MeshInstance(
                    mesh_path=geom.mesh_path,
                    name=geom.name,
                    link_name=geom.link_name,
                    vertices=transformed,
                    faces=geom.faces.copy(),
                    color=VISUAL_COLOR,
                    draw_edges=False,
                    draw_faces=True,
                )
            )
        else:
            collision_meshes.append(
                MeshInstance(
                    mesh_path=geom.mesh_path,
                    name=geom.name,
                    link_name=geom.link_name,
                    vertices=transformed,
                    faces=geom.faces.copy(),
                    color=COLLISION_COLOR,
                    draw_edges=True,
                    draw_faces=show_collision,
                )
            )

    collision_pairs: list[tuple[str, str]] = []
    if detect_collision and collision_meshes:
        bounds: list[tuple[np.ndarray, np.ndarray]] = []
        for mesh in collision_meshes:
            bounds.append((mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)))

        hit_names: set[str] = set()
        for i in range(len(collision_meshes)):
            for j in range(i + 1, len(collision_meshes)):
                left = collision_meshes[i]
                right = collision_meshes[j]
                if left.link_name == right.link_name:
                    continue
                if _aabb_overlap(bounds[i][0], bounds[i][1], bounds[j][0], bounds[j][1]):
                    collision_pairs.append((left.name, right.name))
                    hit_names.add(left.name)
                    hit_names.add(right.name)

        for mesh in collision_meshes:
            if mesh.name in hit_names:
                mesh.color = COLLISION_HIT_COLOR

    return SceneBuildResult(
        visual_meshes=visual_meshes,
        collision_meshes=collision_meshes,
        warnings=warnings,
        links_with_visual=scene_model.links_with_visual,
        rendered_meshes=len(visual_meshes),
        rendered_collision_meshes=len(collision_meshes),
        collision_pairs=collision_pairs,
    )


def build_scene(model_path: str | Path) -> SceneBuildResult:
    scene_model = load_scene_model(model_path)
    return render_scene(scene_model, joint_positions={}, show_collision=False, detect_collision=True)
