import subprocess
import uuid

import pytest

from core.ingest import save_working_copy
from core.sandbox.ast_check import check_code
from core.sandbox.runner import run_code
from core.verify.runner import run_sql


@pytest.fixture
def sandbox_container_name(monkeypatch):
    identifier = uuid.uuid4()
    monkeypatch.setattr("core.sandbox.runner.uuid.uuid4", lambda: identifier)
    return f"auditlens-sandbox-{identifier.hex}"


@pytest.fixture(autouse=True)
def skip_if_docker_unavailable(request):
    if request.node.get_closest_marker("docker") is None:
        return

    try:
        result = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            check=False,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pytest.skip("Docker is not available")
    if result.returncode != 0:
        pytest.skip("Docker daemon is not available")


def test_ast_check_rejects_forbidden_imports_calls_and_dunder_access():
    code = """
import os
from urllib.request import urlopen
open("file")
__builtins__.open("file")
value = object.__class__
"""

    violations = check_code(code)

    assert len(violations) == 5
    assert any("os" in violation for violation in violations)
    assert any("urllib.request" in violation for violation in violations)
    assert any("open" in violation for violation in violations)
    assert any("__class__" in violation for violation in violations)


def test_ast_check_allows_regular_data_analysis_code():
    code = (
        "import pandas as pd\n"
        "import numpy as np\n"
        "import json\n"
        "import math\n"
        "from datetime import date\n"
        "print(pd.DataFrame({'x': [1]}))"
    )
    assert check_code(code) == []


def test_ast_check_rejects_imports_outside_the_allow_list():
    assert check_code("import matplotlib.pyplot as plt")
    assert check_code("from . import helper")


@pytest.mark.docker
def test_runs_pandas_code_and_prints_json(tmp_path):
    result = run_code(
        "import json\nimport pandas as pd\n"
        "print(json.dumps(pd.DataFrame({'value': [1, 2]}).sum().to_dict(), "
        "separators=(',', ':')))",
        tmp_path,
    )

    assert result.ok
    assert result.stdout.strip() == '{"value":3}'


@pytest.mark.docker
def test_pinned_pandas_parses_already_datetime_series_with_explicit_format(tmp_path):
    result = run_code(
        "import pandas as pd\n"
        "assert pd.__version__ == '2.3.3'\n"
        "df = pd.DataFrame({'date': pd.to_datetime(['2024-01-02'])})\n"
        "parsed = pd.to_datetime(df['date'], format='%m/%d/%Y')\n"
        "assert parsed.equals(df['date'])",
        tmp_path,
    )

    assert result.ok, result.stderr


@pytest.mark.docker
def test_network_access_fails(tmp_path):
    result = run_code(
        "from urllib.request import urlopen\n"
        "urlopen('https://example.com', timeout=2)",
        tmp_path,
        timeout_s=10,
    )

    assert not result.ok
    assert result.exit_code != 0


@pytest.mark.docker
def test_fixed_verifier_runner_uses_parquet_and_inherits_network_isolation(tmp_path):
    import pandas as pd

    parquet_path = save_working_copy(
        pd.DataFrame({"amount": [3, 4]}),
        "verifier",
        tmp_path,
    )
    outcome = run_sql(
        "SELECT SUM(amount) AS total FROM data",
        parquet_path,
        [],
    )
    network_result = run_code(
        "from urllib.request import urlopen\n"
        "urlopen('https://example.com', timeout=2)",
        parquet_path.parent,
        timeout_s=5,
    )

    assert outcome.columns == ["total"]
    assert outcome.rows == [[7]]
    assert not network_result.ok
    assert network_result.exit_code != 0


@pytest.mark.docker
def test_reading_outside_mount_fails(tmp_path):
    result = run_code("open('/etc/shadow').read()", tmp_path)

    assert not result.ok
    assert result.exit_code != 0


@pytest.mark.docker
def test_writing_to_data_mount_fails(tmp_path):
    result = run_code("open('/data/blocked', 'w').write('no')", tmp_path)

    assert not result.ok
    assert result.exit_code != 0


@pytest.mark.docker
def test_writing_to_root_filesystem_fails(tmp_path):
    result = run_code("open('/home/sandbox/blocked', 'w').write('no')", tmp_path)

    assert not result.ok
    assert result.exit_code != 0


@pytest.mark.docker
def test_infinite_loop_times_out_and_container_is_removed(tmp_path, sandbox_container_name):
    result = run_code("while True: pass", tmp_path, timeout_s=2)
    containers = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"name={sandbox_container_name}"],
        capture_output=True,
        check=True,
        text=True,
    )

    assert result.timed_out
    assert not result.ok
    assert containers.stdout.strip() == ""


@pytest.mark.docker
def test_large_allocation_is_limited(tmp_path):
    result = run_code("allocation = bytearray(2 * 1024**3)", tmp_path, timeout_s=10)

    assert not result.ok
    assert result.exit_code != 0


@pytest.mark.docker
def test_fork_bomb_is_contained_by_pids_limit_and_container_removal(
    tmp_path, sandbox_container_name
):
    result = run_code(
        "import os\nwhile True: os.fork()",
        tmp_path,
        timeout_s=3,
    )
    containers = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"name={sandbox_container_name}"],
        capture_output=True,
        check=True,
        text=True,
    )

    assert not result.ok
    assert result.exit_code != 0
    assert containers.stdout.strip() == ""


@pytest.mark.docker
def test_large_output_is_truncated(tmp_path):
    result = run_code("print('x' * 200_000)", tmp_path)

    assert result.ok
    assert result.truncated
    assert len(result.stdout.encode("utf-8")) <= 100 * 1024


@pytest.mark.docker
def test_host_environment_variables_are_not_passed(tmp_path, monkeypatch):
    monkeypatch.setenv("AUDITLENS_FAKE_SECRET", "not-for-container")
    result = run_code(
        "import os\nprint(os.environ.get('AUDITLENS_FAKE_SECRET', 'missing'))",
        tmp_path,
    )

    assert result.ok
    assert result.stdout.strip() == "missing"
