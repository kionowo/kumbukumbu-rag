"""kumbukumbu-rag imports nothing of our products — only bases, each declared.

The RAG engine sits below the products in the chain (Lisaba's
docs/DISTRIBUTIONS.md and the split plan): it may use bases — the engines'
SDKs, and Lisaba's base libraries `lisaba-llm`, `lisaba-saas-client`,
`lisaba-digression` — and only those it declares. It never uses a product:
not `lisaba` itself, not the memory engine `kumbukumbu_asmis`, not a gateway
(`kumbukumbu_saas`), not an application.

Found, not listed: every Python file of the repository is parsed, so an
import inside a function, a `try:` or an `if TYPE_CHECKING:` counts, and so
does a string handed to `importlib.import_module`, `__import__` or
`pytest.importorskip`. The dependencies come from pyproject.toml, which must
state them statically: metadata a backend computes (`project.dynamic`) cannot
be read here, and could declare anything. A base the shipped code imports
unconditionally — at module level, outside a `try` that catches the
ImportError — must be a runtime dependency: a plain install has nothing else.
One it imports optionally — inside a function, or behind that `try` — may come
from the extra of its feature, never only from a development extra.
Planted cases show every check reports what it is for.
"""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

import pytest


def _root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError("no pyproject.toml above this test")


ROOT = _root()

#: Import names of ours: any module starting with one of these.
OURS = (
    "lisaba",
    "kumbukumbu",
    "sawabona",
    "jagora",
    "nazelo",
    "pimatika",
    "litatoli",
    "talasala",
    "muundo",
    "kionowo",
    "sidekick",
)

#: This repository's own import names -> its distribution.
OWN = {"kumbukumbu_rag": "kumbukumbu-rag"}

#: Bases it may import, each only if pyproject.toml declares its distribution.
BASES = {
    "kumbukumbu_asmis_sdk": "kumbukumbu-asmis-sdk-py",
    "kumbukumbu_rag_sdk": "kumbukumbu-rag-sdk-py",
    "lisaba_llm": "lisaba-llm",
    "lisaba_saas_client": "lisaba-saas-client",
    "lisaba_digression": "lisaba-digression",
}

#: Extras for working on the repository, not for running what it ships.
DEVELOPMENT_EXTRAS = {"dev", "develop", "development", "test", "tests", "testing", "docs", "doc", "lint", "typing"}

_SKIP = {
    ".git",
    ".venv",
    ".venv_posix",
    "venv",
    "node_modules",
    "target",
    "build",
    "dist",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}

_IMPORTERS = {"import_module", "__import__", "importorskip"}


def imported(source: str) -> list[tuple[int, str]]:
    """(line, top-level module) for every absolute import and import string."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name.split(".")[0]) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.lineno, node.module.split(".")[0]))
        elif (
            isinstance(node, ast.Call)
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name in _IMPORTERS:
                found.append((node.lineno, node.args[0].value.split(".")[0]))
    return found


def forbidden_imports(source: str) -> list[tuple[int, str]]:
    return [
        (line, name)
        for line, name in imported(source)
        if name.startswith(OURS) and name not in OWN and name not in BASES
    ]


def _python_files(*roots: Path):
    for root in roots or (ROOT,):
        for path in sorted(root.rglob("*.py")):
            if not _SKIP & set(path.relative_to(ROOT).parts):
                yield path


def _distribution(requirement: str) -> str:
    return re.split(r"[\s<>=!~;\[@(]", requirement.strip(), maxsplit=1)[0].lower().replace("_", "-")


def static_problems(pyproject_text: str) -> list[str]:
    """What keeps the declared dependencies from being read here."""
    data = tomllib.loads(pyproject_text)
    if "project" not in data:
        return ["no [project] table: the dependencies would come from the build backend, unread"]
    dynamic = set(data["project"].get("dynamic", []))
    return [
        f"{field} is dynamic: computed by the build backend, unread here"
        for field in ("dependencies", "optional-dependencies")
        if field in dynamic
    ]


def declarations(pyproject_text: str) -> dict[str, set[str]]:
    """Distribution names by section: "" for the runtime dependencies, then
    each extra by name."""
    project = tomllib.loads(pyproject_text).get("project", {})
    found = {"": {_distribution(r) for r in project.get("dependencies", [])}}
    for extra, requirements in project.get("optional-dependencies", {}).items():
        found[extra] = {_distribution(r) for r in requirements}
    return found


def declared(pyproject_text: str) -> set[str]:
    return set().union(*declarations(pyproject_text).values())


def declared_for_shipping(pyproject_text: str) -> set[str]:
    """What a user's install can have: runtime dependencies and feature
    extras, not the development ones."""
    return set().union(
        *(names for section, names in declarations(pyproject_text).items() if section.lower() not in DEVELOPMENT_EXTRAS)
    )


def forbidden_declarations(names: set[str]) -> list[str]:
    ours = {n for n in names if n.replace("-", "_").startswith(OURS)}
    allowed = set(OWN.values()) | set(BASES.values())
    return sorted(ours - allowed)


def shipped_roots(pyproject_text: str) -> list[Path]:
    """Where the shipped code lives, as the build configuration says."""
    tool = tomllib.loads(pyproject_text).get("tool", {})
    roots = []
    if "python-source" in tool.get("maturin", {}):
        roots.append(tool["maturin"]["python-source"])
    roots += tool.get("setuptools", {}).get("packages", {}).get("find", {}).get("where", [])
    return [ROOT / r for r in roots] or [ROOT / "src"]


_IMPORT_ERRORS = {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"}


def _catches_import_errors(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    kinds = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    return any(getattr(kind, "id", getattr(kind, "attr", None)) in _IMPORT_ERRORS for kind in kinds)


def _is_type_checking(test: ast.expr) -> bool:
    return getattr(test, "id", getattr(test, "attr", None)) == "TYPE_CHECKING"


class _Imports(ast.NodeVisitor):
    """Imports, each marked unconditional when it runs as the module loads
    and fails the load if the module is missing."""

    def __init__(self) -> None:
        self.found: list[tuple[int, str, bool]] = []
        self._optional = 0

    def _later(self, node: ast.AST) -> None:
        self._optional += 1
        self.generic_visit(node)
        self._optional -= 1

    visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = _later

    def visit_Try(self, node: ast.Try) -> None:
        if any(_catches_import_errors(h) for h in node.handlers):
            self._later(node)
        else:
            self.generic_visit(node)

    visit_TryStar = visit_Try

    def visit_If(self, node: ast.If) -> None:
        if _is_type_checking(node.test):
            self._optional += 1
            for child in node.body:
                self.visit(child)
            self._optional -= 1
            for child in node.orelse:
                self.visit(child)
        else:
            self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.found.append((node.lineno, alias.name.split(".")[0], not self._optional))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0 and node.module:
            self.found.append((node.lineno, node.module.split(".")[0], not self._optional))

    def visit_Call(self, node: ast.Call) -> None:
        if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name in _IMPORTERS:
                self.found.append((node.lineno, node.args[0].value.split(".")[0], not self._optional))
        self.generic_visit(node)


def imports_with_context(source: str) -> list[tuple[int, str, bool]]:
    """(line, top-level module, unconditional) for every import."""
    visitor = _Imports()
    visitor.visit(ast.parse(source))
    return visitor.found


def unshippable_bases(sources: list[str], pyproject_text: str, bases: dict | None = None) -> list[str]:
    """Bases the shipped code imports that a user's install would not have:
    unconditional imports need a runtime dependency, optional ones a runtime
    dependency or a feature extra."""
    bases = BASES if bases is None else bases
    runtime = declarations(pyproject_text)[""]
    shipped = declared_for_shipping(pyproject_text)
    found = set()
    for source in sources:
        for _line, name, unconditional in imports_with_context(source):
            if name not in bases:
                continue
            if bases[name] not in (runtime if unconditional else shipped):
                found.add(f"{name}:{'unconditional' if unconditional else 'optional'}")
    return sorted(found)


PYPROJECT = (ROOT / "pyproject.toml").read_text(encoding="utf-8")


def test_the_dependencies_are_stated_statically():
    assert static_problems(PYPROJECT) == []


def test_no_product_is_imported():
    found = [
        f"{path.relative_to(ROOT)}:{line}: {name}"
        for path in _python_files()
        for line, name in forbidden_imports(path.read_text(encoding="utf-8"))
    ]
    assert found == []


def test_no_product_is_declared():
    assert forbidden_declarations(declared(PYPROJECT)) == []


def test_every_base_imported_is_declared():
    names = declared(PYPROJECT)
    undeclared = sorted(
        {
            f"{name} ({BASES[name]}) in {path.relative_to(ROOT)}"
            for path in _python_files()
            for _, name in imported(path.read_text(encoding="utf-8"))
            if name in BASES and BASES[name] not in names
        }
    )
    assert undeclared == []


def test_every_base_the_shipped_code_imports_reaches_a_user():
    roots = [r for r in shipped_roots(PYPROJECT) if r.is_dir()]
    assert roots, "no shipped code found where the build configuration points"
    sources = [path.read_text(encoding="utf-8") for path in _python_files(*roots)]
    assert unshippable_bases(sources, PYPROJECT) == []


# -- planted ------------------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        "import lisaba",
        "from lisaba.core import x",
        "def f():\n    from kumbukumbu_asmis.rest_client import RestClient",
        "try:\n    import kumbukumbu_saas\nexcept ImportError:\n    pass",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import jagora",
        "importlib.import_module('nazelo.core')",
        "pytest.importorskip('lisaba')",
    ],
)
def test_a_planted_import_is_reported(source):
    assert forbidden_imports(source), source


@pytest.mark.parametrize(
    "source",
    [
        "import os",
        "from . import sibling",
    ]
    + [f"import {name}" for name in OWN]
    + [f"import {name}" for name in BASES],
)
def test_what_it_may_import_is_not_reported(source):
    assert forbidden_imports(source) == []


def test_a_planted_declaration_is_reported():
    names = declared("""
[project]
name = "x"
dependencies = ["httpx>=0.27", "lisaba>=0.1", "Kumbukumbu_SaaS"]
[project.optional-dependencies]
engine = ["kumbukumbu-asmis>=0.1 ; python_version >= '3.12'"]
""")
    assert forbidden_declarations(names) == ["kumbukumbu-asmis", "kumbukumbu-saas", "lisaba"]


def test_dynamic_dependencies_are_refused(tmp_path):
    """A real setuptools layout whose extra comes from a file: read as
    static, it declares nothing; built, it requires lisaba."""
    (tmp_path / "engine.txt").write_text("lisaba>=0.1\n", encoding="utf-8")
    pyproject = """
[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"

[project]
name = "x"
version = "0.1.0"
dynamic = ["optional-dependencies"]

[tool.setuptools.dynamic]
optional-dependencies.engine = { file = ["engine.txt"] }
"""
    (tmp_path / "pyproject.toml").write_text(pyproject, encoding="utf-8")

    assert forbidden_declarations(declared(pyproject)) == []
    assert static_problems(pyproject) == [
        "optional-dependencies is dynamic: computed by the build backend, unread here"
    ]


def test_a_pyproject_without_project_is_refused():
    assert static_problems("[tool.poetry]\nname = 'x'\n") == [
        "no [project] table: the dependencies would come from the build backend, unread"
    ]


_FIXTURE_BASES = {"lisaba_llm": "lisaba-llm", "kumbukumbu_rag_sdk": "kumbukumbu-rag-sdk-py"}

_FIXTURE_PYPROJECT = """
[project]
name = "x"
dependencies = ["httpx"]
[project.optional-dependencies]
dev = ["lisaba-llm"]
feature = ["lisaba-llm", "kumbukumbu-rag-sdk-py"]
"""


@pytest.mark.parametrize(
    "source, unshippable",
    [
        # Loaded with the module: a plain install, without the extra, fails.
        ("import lisaba_llm\n", ["lisaba_llm:unconditional"]),
        ("from kumbukumbu_rag_sdk import RAGClient\n", ["kumbukumbu_rag_sdk:unconditional"]),
        ("class C:\n    import lisaba_llm\n", ["lisaba_llm:unconditional"]),
        ("try:\n    import lisaba_llm\nexcept KeyError:\n    pass\n", ["lisaba_llm:unconditional"]),
        # Optional: only the feature that needs it reaches for it.
        ("def f():\n    import lisaba_llm\n", []),
        ("try:\n    import lisaba_llm\nexcept ImportError:\n    lisaba_llm = None\n", []),
        ("from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import lisaba_llm\n", []),
        ("def f():\n    return importlib.import_module('kumbukumbu_rag_sdk')\n", []),
    ],
)
def test_an_unconditional_import_needs_a_runtime_dependency(source, unshippable):
    assert unshippable_bases([source], _FIXTURE_PYPROJECT, _FIXTURE_BASES) == unshippable


def test_an_optional_import_still_needs_more_than_a_development_extra():
    pyproject = _FIXTURE_PYPROJECT.replace('feature = ["lisaba-llm", ', "feature = [")
    assert unshippable_bases(["def f():\n    import lisaba_llm\n"], pyproject, _FIXTURE_BASES) == [
        "lisaba_llm:optional"
    ]


def test_a_runtime_dependency_satisfies_an_unconditional_import():
    pyproject = _FIXTURE_PYPROJECT.replace('dependencies = ["httpx"]', 'dependencies = ["httpx", "lisaba-llm>=0.1"]')
    assert unshippable_bases(["import lisaba_llm\n"], pyproject, _FIXTURE_BASES) == []


def test_end_to_end_on_a_written_package(tmp_path):
    """A package on disk, read the way the real check reads this repository."""
    (tmp_path / "src" / "pkg").mkdir(parents=True)
    (tmp_path / "src" / "pkg" / "__init__.py").write_text("import lisaba_llm\n", encoding="utf-8")
    (tmp_path / "src" / "pkg" / "lazy.py").write_text(
        "def rag():\n    from kumbukumbu_rag_sdk import RAGClient\n    return RAGClient\n", encoding="utf-8"
    )
    sources = [p.read_text(encoding="utf-8") for p in sorted((tmp_path / "src").rglob("*.py"))]

    assert unshippable_bases(sources, _FIXTURE_PYPROJECT, _FIXTURE_BASES) == ["lisaba_llm:unconditional"]


def test_what_the_dynamic_fixture_really_declares(tmp_path, monkeypatch):
    """The same layout, built by setuptools: the extra does require lisaba,
    which is why a dynamic declaration is refused rather than read as empty."""
    build_meta = pytest.importorskip("setuptools.build_meta")
    (tmp_path / "engine.txt").write_text("lisaba>=0.1\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        """
[project]
name = "x"
version = "0.1.0"
dynamic = ["optional-dependencies"]

[tool.setuptools]
py-modules = []

[tool.setuptools.dynamic]
optional-dependencies.engine = { file = ["engine.txt"] }
""",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "meta"
    out.mkdir()
    info = build_meta.prepare_metadata_for_build_wheel(str(out))
    metadata = (out / info / "METADATA").read_text(encoding="utf-8")
    assert 'Requires-Dist: lisaba>=0.1; extra == "engine"' in metadata
