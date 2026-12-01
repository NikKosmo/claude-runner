"""Check that every test function makes an assertion of its own."""

from __future__ import annotations

import ast
import sys
from pathlib import Path


class OwnAssertionVisitor(ast.NodeVisitor):
    """Find assertions while excluding nested execution scopes."""

    def __init__(self) -> None:
        self.found = False

    def visit_Assert(self, node: ast.Assert) -> None:
        self.found = True

    def visit_With(self, node: ast.With) -> None:
        if any(_is_pytest_assertion_context(item.context_expr) for item in node.items):
            self.found = True
        self.generic_visit(node)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        if any(_is_pytest_assertion_context(item.context_expr) for item in node.items):
            self.found = True
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Attribute) and node.func.attr.startswith("assert_"):
            self.found = True
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        return

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        return

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return

    def visit_Lambda(self, node: ast.Lambda) -> None:
        return


def _is_pytest_assertion_context(expression: ast.expr) -> bool:
    return (
        isinstance(expression, ast.Call)
        and isinstance(expression.func, ast.Attribute)
        and expression.func.attr in {"raises", "warns", "deprecated_call"}
    )


def _has_own_assertion(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    visitor = OwnAssertionVisitor()
    for statement in function.body:
        visitor.visit(statement)
    return visitor.found


def main() -> int:
    """Run the test assertion check from the repository root."""
    root = Path.cwd()
    failures = False
    checked = 0

    for path in sorted((root / "tests").rglob("*.py")):
        relative_path = path.relative_to(root).as_posix()
        try:
            tree = ast.parse(path.read_bytes().decode("utf-8-sig"), filename=relative_path)
        except (OSError, UnicodeDecodeError, SyntaxError) as exc:
            failures = True
            print(f"{relative_path}: {exc}")
            continue

        for node in ast.walk(tree):
            if not isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef)
            ) or not node.name.startswith("test"):
                continue
            checked += 1
            if not _has_own_assertion(node):
                failures = True
                print(f"{relative_path}:{node.lineno} {node.name}")

    print(f"Checked {checked} test functions")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
