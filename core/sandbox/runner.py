"""Execute analyst code in the resource-limited Docker sandbox."""

import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import BinaryIO

from pydantic import BaseModel

IMAGE_NAME = "auditlens-sandbox"
OUTPUT_LIMIT = 100 * 1024
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


class SandboxResult(BaseModel):
    ok: bool
    stdout: str
    stderr: str
    exit_code: int | None
    timed_out: bool
    duration_s: float
    truncated: bool


def ensure_image() -> None:
    """Build the sandbox image if it is not already present."""
    inspect_result = subprocess.run(
        ["docker", "image", "inspect", IMAGE_NAME],
        capture_output=True,
        check=False,
    )
    if inspect_result.returncode == 0:
        return

    build_result = subprocess.run(
        [
            "docker",
            "build",
            "--file",
            str(REPOSITORY_ROOT / "docker" / "sandbox.Dockerfile"),
            "--tag",
            IMAGE_NAME,
            str(REPOSITORY_ROOT),
        ],
        capture_output=True,
        check=False,
    )
    if build_result.returncode != 0:
        error = build_result.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"Failed to build Docker image {IMAGE_NAME!r}: {error}")


def _read_limited(
    stream: BinaryIO, buffer: bytearray, was_truncated: list[bool]
) -> None:
    while chunk := stream.read(8192):
        remaining = OUTPUT_LIMIT - len(buffer)
        if remaining > 0:
            buffer.extend(chunk[:remaining])
        if len(chunk) > remaining:
            was_truncated[0] = True


def _decode_output(buffer: bytearray) -> str:
    return buffer.decode("utf-8", errors="replace")


def run_code(code: str, data_dir: Path, timeout_s: int = 20) -> SandboxResult:
    """Run code with read-only mounts and strict container resource limits."""
    resolved_data_dir = data_dir.resolve(strict=True)
    if not resolved_data_dir.is_dir():
        raise NotADirectoryError(f"Sandbox data path is not a directory: {resolved_data_dir}")
    if timeout_s <= 0:
        raise ValueError("timeout_s must be greater than zero")

    ensure_image()
    container_name = f"auditlens-sandbox-{uuid.uuid4().hex}"
    with tempfile.TemporaryDirectory(prefix="auditlens-sandbox-") as work_dir:
        script_path = Path(work_dir) / "code.py"
        script_path.write_text(code, encoding="utf-8")
        command = [
            "docker",
            "run",
            "--rm",
            "--name",
            container_name,
            "--network",
            "none",
            "--read-only",
            "--memory",
            "512m",
            "--memory-swap",
            "512m",
            "--cpus",
            "1",
            "--pids-limit",
            "128",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            "10001:10001",
            "--mount",
            f"type=bind,source={work_dir},target=/work,readonly",
            "--mount",
            f"type=bind,source={resolved_data_dir},target=/data,readonly",
            "--tmpfs",
            "/tmp:rw,size=64m",
            IMAGE_NAME,
            "python",
            "/work/code.py",
        ]

        stdout_buffer = bytearray()
        stderr_buffer = bytearray()
        output_truncated = [False]
        error_truncated = [False]
        started_at = time.monotonic()
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if process.stdout is None or process.stderr is None:
            raise RuntimeError("Docker process output streams could not be opened")

        stdout_reader = threading.Thread(
            target=_read_limited,
            args=(process.stdout, stdout_buffer, output_truncated),
        )
        stderr_reader = threading.Thread(
            target=_read_limited,
            args=(process.stderr, stderr_buffer, error_truncated),
        )
        stdout_reader.start()
        stderr_reader.start()
        timed_out = False
        try:
            exit_code = process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            subprocess.run(
                ["docker", "rm", "-f", container_name],
                capture_output=True,
                check=False,
                timeout=10,
            )
            try:
                exit_code = process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                exit_code = process.wait()

        stdout_reader.join()
        stderr_reader.join()
        duration_s = time.monotonic() - started_at
        truncated = output_truncated[0] or error_truncated[0]
        return SandboxResult(
            ok=exit_code == 0 and not timed_out,
            stdout=_decode_output(stdout_buffer),
            stderr=_decode_output(stderr_buffer),
            exit_code=exit_code,
            timed_out=timed_out,
            duration_s=duration_s,
            truncated=truncated,
        )
