"""Defense-in-depth checks for submitted Python code; the Docker sandbox is the real protection."""

import ast

FORBIDDEN_IMPORTS = {
    "os",
    "sys",
    "subprocess",
    "socket",
    "shutil",
    "ctypes",
    "multiprocessing",
    "requests",
    "urllib",
    "http",
    "importlib",
}
FORBIDDEN_CALLS = {"eval", "exec", "compile", "open", "__import__"}


def check_code(code: str) -> list[str]:
    """Return AST violations found in submitted code."""
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return [f"Syntax error on line {error.lineno}: {error.msg}"]

    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_name = alias.name.split(".", maxsplit=1)[0]
                if root_name in FORBIDDEN_IMPORTS:
                    violations.append(
                        f"Import of {alias.name!r} is not allowed on line {node.lineno}"
                    )
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_name = node.module.split(".", maxsplit=1)[0]
            if root_name in FORBIDDEN_IMPORTS:
                violations.append(
                    f"Import from {node.module!r} is not allowed on line {node.lineno}"
                )
        elif isinstance(node, ast.Call):
            function_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else node.func.attr
                if isinstance(node.func, ast.Attribute)
                else None
            )
            if function_name in FORBIDDEN_CALLS:
                violations.append(
                    f"Call to {function_name!r} is not allowed on line {node.lineno}"
                )
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                violations.append(
                    f"Dunder attribute access {node.attr!r} is not allowed on line {node.lineno}"
                )

    return violations
