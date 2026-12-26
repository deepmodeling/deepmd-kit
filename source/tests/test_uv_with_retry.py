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
    # Strip inherited wrapper settings so ambient shell exports do not leak
    # into default-behavior assertions.
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in {
            "UV_HTTP_TIMEOUT",
            "UV_HTTP_RETRIES",
            "UV_RETRY_MAX",
            "UV_RETRY_DELAY",
        }
    }
    env.update(
        {
            "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
            "UV_RETRY_DELAY": "0",
        }
    )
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
@pytest.mark.parametrize(
    "stderr_output",
    [
        pytest.param(
            "error: Failed to download `missing-pkg==1.0.0`\n"
            "  cause: Failed to fetch: `https://download.pytorch.org/whl/cu128/missing_pkg-1.0.0.whl`\n"
            "  cause: HTTP status client error (404 Not Found) for url "
            "(https://download.pytorch.org/whl/cu128/missing_pkg-1.0.0.whl)\n",
            id="404-cause-chain",
        ),
        pytest.param(
            "  \u00d7 Failed to download `missing-pkg @ https://example.invalid/missing_pkg-1.0.0.whl`\n"
            "  ├─▶ Failed to fetch: `https://example.invalid/missing_pkg-1.0.0.whl`\n"
            "  ╰─▶ HTTP status client error (404 Not Found) for url "
            "(https://example.invalid/missing_pkg-1.0.0.whl)\n",
            id="404-tree-format",
        ),
        pytest.param(
            "  \u00d7 Failed to download `private-pkg==1.0.0`\n"
            "  ├─▶ Failed to fetch: `https://example.invalid/private_pkg-1.0.0.whl`\n"
            "  ╰─▶ HTTP status client error (403 Forbidden) for url "
            "(https://example.invalid/private_pkg-1.0.0.whl)\n",
            id="403-tree-format",
        ),
    ],
)
def test_permanent_download_errors_do_not_retry(tmp_path: Path, stderr_output: str):
    """Permanent HTTP 404/403 errors nested under Failed to download/fetch must not retry."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_mock_uv(
        bin_dir,
        f"""
import sys
from pathlib import Path

count_file = Path("attempts.txt")
attempt = int(count_file.read_text()) + 1 if count_file.exists() else 1
count_file.write_text(str(attempt))
sys.stderr.write({stderr_output!r})
sys.exit(2)
""",
    )
    res = _run_wrapper(tmp_path, bin_dir, ["pip", "install", "missing-pkg==1.0.0"])
    assert res.returncode == 2
    assert (tmp_path / "attempts.txt").read_text() == "1"
    assert "Retrying uv" not in res.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="Requires POSIX bash tools")
@pytest.mark.parametrize(
    "cause_line",
    [
        pytest.param("  ╰─▶ operation timed out\n", id="operation-timed-out"),
        pytest.param(
            "  ╰─▶ Connection reset by peer (os error 104)\n",
            id="connection-reset",
        ),
        pytest.param(
            "  ╰─▶ HTTP status server error (503 Service Unavailable) for url (https://example.invalid/a.whl)\n",
            id="http-503",
        ),
        pytest.param(
            "  ╰─▶ HTTP status client error (429 Too Many Requests) for url (https://example.invalid/a.whl)\n",
            id="http-429",
        ),
    ],
)
def test_retries_transient_download_causes_without_retry_banner(
    tmp_path: Path, cause_line: str
):
    """Transient transport and HTTP 5xx/429 causes still retry even without uv's retry banner."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stderr_output = (
        "  \u00d7 Failed to download `foo==1.0.0`\n"
        "  ├─▶ Failed to fetch: `https://example.invalid/a.whl`\n" + cause_line
    )
    _write_mock_uv(
        bin_dir,
        f"""
import sys
from pathlib import Path

count_file = Path("attempts.txt")
attempt = int(count_file.read_text()) + 1 if count_file.exists() else 1
count_file.write_text(str(attempt))
if attempt == 1:
    sys.stderr.write({stderr_output!r})
    sys.exit(2)
print("recovered ok")
""",
    )
    res = _run_wrapper(tmp_path, bin_dir, ["pip", "install", "foo==1.0.0"])
    assert res.returncode == 0, res.stderr
    assert (tmp_path / "attempts.txt").read_text() == "2"
    assert "recovered ok" in res.stdout
    assert "Retrying uv (1/3)" in res.stderr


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
sys.stderr.write(
    "error: Failed to download `foo==1.0`\\n"
    "  cause: Failed to fetch: https://example.invalid/a.whl\\n"
    "  cause: operation timed out\\n"
)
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


@pytest.mark.skipif(sys.platform != "linux", reason="Requires POSIX bash tools")
@pytest.mark.parametrize(
    "invalid_value",
    ["abc", "-1", "9223372036854775808", "0009223372036854775808"],
)
def test_rejects_invalid_retry_max(tmp_path: Path, invalid_value: str):
    """Non-numeric or overflowing UV_RETRY_MAX fails fast before invoking uv."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_mock_uv(
        bin_dir,
        """
from pathlib import Path

Path("attempts.txt").write_text("1")
""",
    )
    res = _run_wrapper(
        tmp_path,
        bin_dir,
        ["pip", "install", "foo"],
        extra_env={"UV_RETRY_MAX": invalid_value},
    )
    assert res.returncode == 2
    assert f"Invalid UV_RETRY_MAX: {invalid_value}" in res.stderr
    assert not (tmp_path / "attempts.txt").exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Requires POSIX bash tools")
@pytest.mark.parametrize(
    ("print_existing_dir", "mktemp_exit"),
    [
        pytest.param(True, 1, id="nonzero-with-stdout-path"),
        pytest.param(False, 1, id="nonzero-empty-stdout"),
        pytest.param(False, 0, id="zero-empty-stdout"),
    ],
)
def test_exits_immediately_when_mktemp_fails(
    tmp_path: Path, print_existing_dir: bool, mktemp_exit: int
):
    """Wrapper exits before trap/FIFO/uv setup if mktemp -d fails or prints nothing."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    sentinel_dir = tmp_path / "existing_dir"
    sentinel_dir.mkdir()
    sentinel = sentinel_dir / "keep.txt"
    sentinel.write_text("keep")

    stdout_line = f"{sentinel_dir}\n" if print_existing_dir else ""
    mktemp_bin = bin_dir / "mktemp"
    mktemp_bin.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        f"sys.stdout.write({stdout_line!r})\n"
        f"sys.exit({mktemp_exit})\n"
    )
    mktemp_bin.chmod(0o755)
    _write_mock_uv(
        bin_dir,
        """
from pathlib import Path

Path("attempts.txt").write_text("1")
""",
    )

    res = _run_wrapper(tmp_path, bin_dir, ["pip", "install", "foo"])
    assert res.returncode == 1
    assert "Failed to create temporary directory" in res.stderr
    assert not (tmp_path / "attempts.txt").exists()
    # Sentinel and directory contents must be untouched (no trap cleanup or FIFO).
    assert sentinel.read_text() == "keep"
    assert [path.name for path in sentinel_dir.iterdir()] == ["keep.txt"]
