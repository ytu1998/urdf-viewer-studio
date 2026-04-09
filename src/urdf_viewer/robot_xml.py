from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET


SUPPORTED_EXTENSIONS = {".urdf", ".xacro", ".xml"}


@dataclass
class LoadedRobotXml:
    root: ET.Element
    warnings: list[str]


def _read_package_name(package_xml_path: Path) -> str | None:
    try:
        root = ET.parse(package_xml_path).getroot()
    except Exception:
        return None

    for child in list(root):
        if child.tag == "name" and child.text:
            return child.text.strip()
    return None


def _find_package_root(start_path: Path, package_name: str | None = None) -> Path | None:
    for candidate in [start_path.parent, *start_path.parents]:
        package_xml = candidate / "package.xml"
        if not package_xml.exists():
            continue
        if package_name is None:
            return candidate
        if _read_package_name(package_xml) == package_name:
            return candidate
    return None


def _find_package_root_nearby(start_path: Path, package_name: str) -> Path | None:
    for base in [start_path.parent, *start_path.parents[:5]]:
        package_xml = base / "package.xml"
        if package_xml.exists() and _read_package_name(package_xml) == package_name:
            return base

        try:
            children = list(base.iterdir())
        except Exception:
            continue

        for child in children:
            if not child.is_dir():
                continue
            pkg_xml = child / "package.xml"
            if pkg_xml.exists() and _read_package_name(pkg_xml) == package_name:
                return child
    return None


def _candidate_fallback_urdf_paths(xacro_path: Path) -> list[Path]:
    stem = xacro_path.stem
    if stem.endswith(".urdf"):
        urdf_name = stem
    else:
        urdf_name = f"{stem}.urdf"

    candidates = [
        xacro_path.with_suffix(".urdf"),
        xacro_path.parent / urdf_name,
        xacro_path.parent.parent / "urdf" / urdf_name,
        xacro_path.parent.parent.parent / "urdf" / urdf_name,
    ]

    seen: set[Path] = set()
    ordered: list[Path] = []
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        ordered.append(resolved)
    return ordered


def _fallback_precompiled_urdf(xacro_path: Path) -> Path | None:
    for candidate in _candidate_fallback_urdf_paths(xacro_path):
        if candidate.exists():
            return candidate
    return None


@contextmanager
def _temporary_env(env_key: str, value: str):
    prev = os.environ.get(env_key)
    os.environ[env_key] = value
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop(env_key, None)
        else:
            os.environ[env_key] = prev


def _build_ros_package_path(model_path: Path) -> str:
    entries: list[str] = []
    package_root = _find_package_root(model_path)
    if package_root is not None:
        entries.append(str(package_root.parent.resolve()))
        entries.append(str(package_root.resolve()))

    for parent in [model_path.parent, *model_path.parents[:4]]:
        parent_str = str(parent.resolve())
        if parent_str not in entries:
            entries.append(parent_str)

    return os.pathsep.join(entries)


def _expand_find_tokens(raw_xml: str, model_path: Path) -> str:
    # $(find <pkg>)를 로컬 package.xml 기반 경로로 치환한다.
    pattern = re.compile(r"\$\(\s*find\s+([^)]+)\)")

    def repl(match: re.Match[str]) -> str:
        pkg = match.group(1).strip()
        pkg_root = _find_package_root(model_path, package_name=pkg)
        if pkg_root is not None:
            return str(pkg_root.as_posix())
        return match.group(0)

    return pattern.sub(repl, raw_xml)


def _load_xacro_root(path: Path) -> LoadedRobotXml:
    warnings: list[str] = []

    try:
        import xacro
    except Exception as exc:
        fallback = _fallback_precompiled_urdf(path)
        if fallback is not None:
            warnings.append(
                f"xacro backend unavailable ({exc}). Loaded precompiled URDF fallback: {fallback}"
            )
            return LoadedRobotXml(root=ET.parse(fallback).getroot(), warnings=warnings)
        raise ValueError("xacro support is unavailable. Install dependency: pip install xacro") from exc

    mappings = {
        "sim_env": "none",
        "ctrl_mode": "position",
        "yaml_path": "",
        "use_tower": "false",
        "prefix": "",
    }

    ros_package_path = _build_ros_package_path(path)
    import xacro.substitution_args as sub_args

    original_eval_find = getattr(sub_args, "_eval_find", None)

    def local_eval_find(pkg: str) -> str:
        pkg_root = _find_package_root(path, package_name=pkg) or _find_package_root_nearby(path, package_name=pkg)
        if pkg_root is None:
            raise sub_args.SubstitutionException(f"package '{pkg}' not found near {path}")
        return str(pkg_root.resolve())

    try:
        sub_args._eval_find = local_eval_find
        with _temporary_env("ROS_PACKAGE_PATH", ros_package_path):
            doc = xacro.process_file(str(path), mappings=mappings)
        xml_text = doc.toxml()
        xml_text = _expand_find_tokens(xml_text, path)
        root = ET.fromstring(xml_text)
        return LoadedRobotXml(root=root, warnings=warnings)
    except Exception as exc:
        fallback = _fallback_precompiled_urdf(path)
        if fallback is not None:
            warnings.append(f"xacro expansion failed ({exc}). Loaded precompiled URDF fallback: {fallback}")
            return LoadedRobotXml(root=ET.parse(fallback).getroot(), warnings=warnings)
        raise ValueError(f"Failed to process xacro: {exc}") from exc
    finally:
        if original_eval_find is not None:
            sub_args._eval_find = original_eval_find


def load_robot_xml(file_path: str | Path) -> LoadedRobotXml:
    path = Path(file_path).expanduser().resolve()
    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported extension: {extension}")

    if extension == ".xacro":
        return _load_xacro_root(path)

    root = ET.parse(path).getroot()
    return LoadedRobotXml(root=root, warnings=[])
