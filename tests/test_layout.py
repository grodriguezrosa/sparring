"""Project layout rules that no linter checks for us."""

import ast
from pathlib import Path

APP = Path(__file__).parent.parent / "app"


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
        elif isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
    return modules


def test_application_code_never_imports_test_code() -> None:
    # Test doubles (tests/fakes/) must not ship with the app or be usable from it.
    offenders = [
        f"{path.relative_to(APP.parent)} imports {module}"
        for path in APP.rglob("*.py")
        for module in imported_modules(path)
        if module == "tests" or module.startswith("tests.")
    ]

    assert offenders == []
