import importlib


def test_dependencies_import():
    for name in ("pandas", "duckdb", "fastapi"):
        assert importlib.import_module(name)
