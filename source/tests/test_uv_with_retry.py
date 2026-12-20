# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for the CI uv retry wrapper script."""

from __future__ import (
    annotations,
)

import os
import subprocess
import sys
from pathlib import (
    Path,
)

import pytest

ROOT = Path(__file__).parents[2]
UV_WITH_RETRY = ROOT / "source/install/uv_with_retry.sh"


def _write_mock_uv(bin_dir: Path, script_body: str) -> None:
    uv_bin = bin_dir / "uv"
    uv_bin.write_text(f"#!{sys.executable}\n{script_body}")
    uv_bin.chmod(0o755)


def _run_wrapper(
    tmp_path: Path,
    bin_dir: Path,
    args: list[str],
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
        "UV_RETRY_DELAY": "0",
    }
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        ["bash", str(UV_WITH_RETRY), *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.skipif(sys.platform != "linux", reason="Requires POSIX bash tools")
def test_retries_modern_uv_download_timeout_and_sets_http_defaults(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_mock_uv(
        bin_dir,
        """
import os, sys
from pathlib import Path

count_file = Path("attempts.txt")
attempt = int(count_file.read_text()) + 1 if count_file.exists() else 1
count_file.write_text(str(attempt))
Path("env.txt").write_text(f"{os.environ['UV_HTTP_TIMEOUT']},{os.environ['UV_HTTP_RETRIES']}")
if attempt == 1:
    sys.stderr.write(
        "error: Failed to download `nvidia-cusolver-cu12==11.7.1.2`\\n"
        "  cause: Request failed after 3 retries in 128.9s\\n"
        "  cause: Failed to fetch: https://pypi.nvidia.com/example.whl\\n"
        "  cause: operation timed out\\n"
    )
    sys.exit(2)
print("installed ok")
""",
    )
    res = _run_wrapper(tmp_path, bin_dir, ["pip", "install", "torch"])
    assert res.returncode == 0, res.stderr
    assert (tmp_path / "attempts.txt").read_text() == "2"
    assert (tmp_path / "env.txt").read_text() == "120,5"
    assert "installed ok" in res.stdout
    assert "Retrying uv (1/3)" in res.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="Requires POSIX bash tools")
def test_preserves_caller_http_env_overrides(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_mock_uv(
        bin_dir,
        """
import os
from pathlib import Path

Path("env.txt").write_text(f"{os.environ['UV_HTTP_TIMEOUT']},{os.environ['UV_HTTP_RETRIES']}")
""",
    )
    res = _run_wrapper(
        tmp_path,
        bin_dir,
        ["pip", "install", "torch"],
        extra_env={"UV_HTTP_TIMEOUT": "45", "UV_HTTP_RETRIES": "7"},
    )
    assert res.returncode == 0, res.stderr
    assert (tmp_path / "env.txt").read_text() == "45,7"


@pytest.mark.skipif(sys.platform != "linux", reason="Requires POSIX bash tools")
def test_non_retryable_error_after_retryable_error_stops_immediately(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_mock_uv(
        bin_dir,
        """
import sys
from pathlib import Path

count_file = Path("attempts.txt")
attempt = int(count_file.read_text()) + 1 if count_file.exists() else 1
count_file.write_text(str(attempt))
if attempt == 1:
    sys.stderr.write("error: Failed to download `foo==1.0`\\n  cause: operation timed out\\n")
    sys.exit(2)
sys.stderr.write("error: No solution found when resolving dependencies\\n")
sys.exit(17)
""",
    )
    res = _run_wrapper(tmp_path, bin_dir, ["pip", "install", "foo"])
    assert res.returncode == 17
    assert (tmp_path / "attempts.txt").read_text() == "2"


@pytest.mark.skipif(sys.platform != "linux", reason="Requires POSIX bash tools")
def test_exhausts_max_retries_and_preserves_exit_code(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_mock_uv(
        bin_dir,
        """
import sys
from pathlib import Path

count_file = Path("attempts.txt")
attempt = int(count_file.read_text()) + 1 if count_file.exists() else 1
count_file.write_text(str(attempt))
sys.stderr.write("error: Failed to fetch: https://example.invalid/a.whl\\n")
sys.exit(2)
""",
    )
    res = _run_wrapper(
        tmp_path,
        bin_dir,
        ["pip", "install", "foo"],
        extra_env={"UV_RETRY_MAX": "2"},
    )
    assert res.returncode == 2
    # 1 initial attempt + 2 retries = 3 total invocations.
    assert (tmp_path / "attempts.txt").read_text() == "3"
    assert "Max retry (2) reached" in res.stderr
