"""A plain install imports the package: every module needs only what it declares.

An import at module level runs as soon as the module is imported, so it must be
of the standard library, of the package, or of a runtime dependency. Anything
else belongs in a function or behind `try`/`except ImportError`.
"""

import ast
import re
import sys
import tomllib
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
SOURCE = ROOT / "python" / "src"
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]

#: Module -> the extra it serves. Nothing else in the package imports it.
OF_AN_EXTRA = {
    "kumbukumbu_rag/rag/checkpointing.py": {"langgraph", "psycopg", "psycopg_pool"},
}


def _needed_at_import(source: str) -> set[str]:
    needed: set[str] = set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import):
            needed |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            needed.add(node.module.split(".")[0])
    return needed


def test_a_module_needs_only_the_runtime_dependencies():
    declared = {re.split(r"[^\w.-]", requirement)[0] for requirement in PROJECT["dependencies"]}
    available = declared | sys.stdlib_module_names | {"kumbukumbu_rag"}
    files = sorted(SOURCE.rglob("*.py"))
    assert files
    undeclared = {}
    for path in files:
        name = path.relative_to(SOURCE).as_posix()
        extra = _needed_at_import(path.read_text(encoding="utf-8")) - available - OF_AN_EXTRA.get(name, set())
        if extra:
            undeclared[name] = extra
    assert undeclared == {}


def test_an_undeclared_import_is_seen():
    optional = "try:\n    import redis\nexcept ImportError:\n    pass\n"
    source = "import os\nimport requests.adapters\nfrom yaml import load\n" + optional
    assert _needed_at_import(source) == {"os", "requests", "yaml"}
