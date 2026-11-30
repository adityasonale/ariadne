"""Packages are black boxes: code outside src/<pkg>/ may import only `src.<pkg>` (its interface),
never `src.<pkg>.<internal module>`. Shared modules (src.config, src.db, src.models, src.users) are open to all."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
PACKAGES = {p.name for p in SRC.iterdir() if p.is_dir() and (p / "__init__.py").exists()}


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.append(node.module)
            names += [f"{node.module}.{a.name}" for a in node.names]   # `from src.x import internal_module`
    return names


class BoundaryTest(unittest.TestCase):
    def test_packages_only_import_each_others_interfaces(self) -> None:
        violations = []
        for path in SRC.rglob("*.py"):
            rel = path.relative_to(SRC)
            own = rel.parts[0] if len(rel.parts) > 1 else None
            for name in _imports(path):
                parts = name.split(".")
                if len(parts) >= 3 and parts[0] == "src" and parts[1] in PACKAGES and parts[1] != own:
                    if (SRC / parts[1] / f"{parts[2]}.py").exists() or (SRC / parts[1] / parts[2]).is_dir():
                        violations.append(f"{rel}: {name}")
        self.assertEqual(violations, [], "import the package (its interface), not its internals")

    def test_every_package_has_an_interface(self) -> None:
        for pkg in PACKAGES:
            self.assertTrue((SRC / pkg / "interface.py").exists(), pkg)
