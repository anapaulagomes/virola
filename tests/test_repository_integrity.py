"""Static checks that catch code pointing at things that no longer exist.

Marimo notebooks and CLI commands are not executed by the test suite, so a
deleted notebook, a moved module, or a file removed from version control only
breaks at runtime. These tests read the source instead of running it:

- every import in the repository resolves, and only to the standard library,
  an installed distribution, or a package that lives in this repository;
- every path literal rooted in a versioned directory (``PROJ_ROOT``,
  ``REFERENCES_DIR``, the CLI notebook folders, ...) points at a file or
  directory that exists. Paths under the data directory are skipped because
  that directory is not under version control.
"""

import ast
import importlib
import importlib.util
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.metadata import packages_distributions
from pathlib import Path

import pytest

import vir.cli as cli_module
import vir.config as config_module

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRECTORIES = ("vir", "notebooks", "bin", "tests")
LOCAL_PACKAGES = frozenset({"vir", "tests"})
UNVERSIONED_DIRECTORIES = (PROJECT_ROOT / "data", config_module.DATA_DIR)


@dataclass(frozen=True)
class ImportReference:
    module: str
    name: str | None
    line: int


@dataclass(frozen=True)
class PathReference:
    path: Path
    expression: str
    line: int


def _python_files() -> list[Path]:
    return sorted(
        path
        for directory in SOURCE_DIRECTORIES
        for path in (PROJECT_ROOT / directory).rglob("*.py")
        if "__marimo__" not in path.parts
    )


def _file_id(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT))


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _package_of(path: Path) -> str:
    return ".".join(path.relative_to(PROJECT_ROOT).parent.parts)


def _resolve_relative(module: str | None, level: int, package: str) -> str:
    package_parts = package.split(".")
    base_parts = package_parts[: len(package_parts) - (level - 1)]
    if module is None:
        return ".".join(base_parts)
    return ".".join([*base_parts, module])


def _import_references(path: Path) -> Iterator[ImportReference]:
    for node in ast.walk(_parse(path)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield ImportReference(module=alias.name, name=None, line=node.lineno)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                module = _resolve_relative(node.module, node.level, _package_of(path))
            else:
                module = node.module
            for alias in node.names:
                yield ImportReference(module=module, name=alias.name, line=node.lineno)


def _allowed_top_level_modules() -> frozenset[str]:
    return frozenset(sys.stdlib_module_names) | packages_distributions().keys() | LOCAL_PACKAGES


def _module_exists(module: str) -> bool:
    parts = module.split(".")
    for depth in range(1, len(parts) + 1):
        if importlib.util.find_spec(".".join(parts[:depth])) is None:
            return False
    return True


def _local_import_resolves(reference: ImportReference) -> bool:
    if not _module_exists(reference.module):
        return False
    if reference.name is None or reference.name == "*":
        return True
    module = importlib.import_module(reference.module)
    if hasattr(module, reference.name):
        return True
    is_package = hasattr(module, "__path__")
    return is_package and _module_exists(f"{reference.module}.{reference.name}")


def _known_directories() -> dict[str, Path]:
    return {
        name: value
        for module in (config_module, cli_module)
        for name, value in vars(module).items()
        if isinstance(value, Path)
    }


def _flatten_path_expression(
    node: ast.BinOp, known_directories: dict[str, Path]
) -> tuple[Path, list[str]] | None:
    """Turn ``ROOT / "a" / "b.py"`` into ``(ROOT, ["a", "b.py"])``.

    Returns None when the expression is anything else, e.g. it starts from a
    local variable or joins a non-literal segment.
    """
    segments: list[str] = []
    current: ast.expr = node
    while isinstance(current, ast.BinOp) and isinstance(current.op, ast.Div):
        if not isinstance(current.right, ast.Constant) or not isinstance(current.right.value, str):
            return None
        segments.insert(0, current.right.value)
        current = current.left
    if not isinstance(current, ast.Name) or current.id not in known_directories:
        return None
    return known_directories[current.id], segments


def _is_versioned(path: Path) -> bool:
    if not path.is_relative_to(PROJECT_ROOT):
        return False
    return not any(path.is_relative_to(directory) for directory in UNVERSIONED_DIRECTORIES)


def _versioned_path_references(path: Path) -> Iterator[PathReference]:
    known_directories = _known_directories()
    tree = _parse(path)
    divisions = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
    ]
    inner_divisions = {id(node.left) for node in divisions}
    for node in divisions:
        if id(node) in inner_divisions:
            continue
        flattened = _flatten_path_expression(node, known_directories)
        if flattened is None:
            continue
        root, segments = flattened
        referenced = root.joinpath(*segments)
        if _is_versioned(referenced):
            yield PathReference(path=referenced, expression=ast.unparse(node), line=node.lineno)


PYTHON_FILES = _python_files()


@pytest.mark.parametrize("path", PYTHON_FILES, ids=_file_id)
def test_imports_come_from_stdlib_installed_or_local_packages(path):
    allowed = _allowed_top_level_modules()
    unknown = [
        f"line {reference.line}: {reference.module}"
        for reference in _import_references(path)
        if reference.module.split(".")[0] not in allowed
    ]
    assert unknown == []


@pytest.mark.parametrize("path", PYTHON_FILES, ids=_file_id)
def test_local_imports_resolve(path):
    unresolved = [
        f"line {reference.line}: from {reference.module} import {reference.name}"
        for reference in _import_references(path)
        if reference.module.split(".")[0] in LOCAL_PACKAGES
        and not _local_import_resolves(reference)
    ]
    assert unresolved == []


@pytest.mark.parametrize("path", PYTHON_FILES, ids=_file_id)
def test_versioned_path_literals_exist(path):
    missing = [
        f"line {reference.line}: {reference.expression} -> {reference.path}"
        for reference in _versioned_path_references(path)
        if not reference.path.exists()
    ]
    assert missing == []
