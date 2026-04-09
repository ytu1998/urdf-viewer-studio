from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

from .robot_xml import SUPPORTED_EXTENSIONS, load_robot_xml


@dataclass
class ParsedModel:
    path: Path
    root_tag: str
    robot_name: str
    link_names: list[str]
    joint_names: list[str]
    is_xacro: bool


def _strip_namespace(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", maxsplit=1)[1]
    return tag


def _iter_without_namespace(root: ET.Element, name: str):
    for elem in root.iter():
        if _strip_namespace(elem.tag) == name:
            yield elem


def _has_child_with_tag(elem: ET.Element, name: str) -> bool:
    for child in list(elem):
        if _strip_namespace(child.tag) == name:
            return True
    return False


def _parse_mjcf_model(root: ET.Element) -> tuple[str, list[str], list[str]]:
    robot_name = root.attrib.get("model", "").strip()
    link_names: list[str] = []
    joint_names: list[str] = []

    body_index = 0
    for body in _iter_without_namespace(root, "body"):
        body_name = body.attrib.get("name", "").strip()
        if not body_name:
            body_name = f"body_{body_index}"
            body_index += 1
        link_names.append(body_name)

    joint_index = 0
    for joint in _iter_without_namespace(root, "joint"):
        # equality/joint 등의 제약 블록은 name이 없으므로 제외
        joint_name = joint.attrib.get("name", "").strip()
        if not joint_name:
            continue
        joint_names.append(joint_name)
        joint_index += 1

    return robot_name, link_names, joint_names


def parse_model(file_path: str | Path) -> ParsedModel:
    path = Path(file_path).expanduser().resolve()
    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported extension: {extension}")

    loaded = load_robot_xml(path)
    root = loaded.root
    root_tag = _strip_namespace(root.tag)
    root_tag_lower = root_tag.lower()

    if root_tag_lower == "mujoco":
        robot_name, link_names, joint_names = _parse_mjcf_model(root)
        is_xacro = extension == ".xacro"
    else:
        link_names = []
        joint_names = []
        robot_name = root.attrib.get("name", "")

        for link in _iter_without_namespace(root, "link"):
            name = link.attrib.get("name")
            if name:
                link_names.append(name)

        for joint in _iter_without_namespace(root, "joint"):
            # ros2_control 등 비-kinematic joint 블록은 제외
            if not (_has_child_with_tag(joint, "parent") and _has_child_with_tag(joint, "child")):
                continue
            name = joint.attrib.get("name")
            if name:
                joint_names.append(name)

        # Detect xacro by extension or xacro macro tags.
        is_xacro = extension == ".xacro" or any(
            _strip_namespace(elem.tag) == "macro" for elem in root.iter()
        )

    return ParsedModel(
        path=path,
        root_tag=root_tag,
        robot_name=robot_name,
        link_names=link_names,
        joint_names=joint_names,
        is_xacro=is_xacro,
    )

