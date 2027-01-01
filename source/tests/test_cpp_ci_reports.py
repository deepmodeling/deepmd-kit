# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise the pytest report and SIGTERM retry scripts together."""

import os
import shutil
import signal
import subprocess
import sys
from pathlib import (
    Path,
)

import pytest

INSTALL = Path(__file__).parents[1] / "install"


@pytest.mark.skipif(sys.platform != "linux", reason="Requires GNU/Linux shell tools")
@pytest.mark.parametrize(
    ("retry", "statuses", "returncode"),
    [
        (False, "0", 0),
        (False, "17", 17),
        (False, "SIGTERM", -signal.SIGTERM),
        (True, "17", 17),
        (True, "143,0", 0),
        (True, "SIGTERM,0", 0),
        (True, "SIGTERM,SIGTERM,SIGTERM", 143),
        (True, "143,143,143", 143),
    ],
)
def test_pytest_reports_preserve_exit_status(
    tmp_path: Path, retry: bool, statuses: str, returncode: int
) -> None:
    install = tmp_path / "source/install"
    install.mkdir(parents=True)
    helper = shutil.copy2(INSTALL / "pytest_with_junit.sh", install)
    command = tmp_path / "pytest.py"
    command.write_text(
        "import os, signal, sys\n"
        "from pathlib import Path\n"
        "assert sys.argv[1:3] == ['-k', 'one or two']\n"
        "report = Path(sys.argv[3].removeprefix('--junitxml='))\n"
        "calls = Path('calls')\n"
        "with calls.open('a') as stream: stream.write('pytest\\n')\n"
        "index = len(calls.read_text().splitlines()) - 1\n"
        "status = os.environ['STATUSES'].split(',')[index]\n"
        "if status == 'SIGTERM': os.kill(os.getpid(), signal.SIGTERM)\n"
        "report.touch(exist_ok=False)\n"
        "sys.exit(int(status))\n"
    )
    args = [helper, "lammps", sys.executable, command, "-k", "one or two"]
    if retry:
        # Skip the retry delay while exercising the real signal handling.
        (tmp_path / "sleep").symlink_to(shutil.which("true"))
        args = [INSTALL / "retry_on_sigterm.sh", "3", *args]
    result = subprocess.run(
        args,
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "STATUSES": statuses,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == returncode, result.stderr
    attempts = len(statuses.split(","))
    assert (tmp_path / "calls").read_text().splitlines() == ["pytest"] * attempts
    reports = tmp_path / "source/build_tests/pytest-reports"
    assert len(list(reports.glob("run.*"))) == attempts
    # Only processes that finish can write their reports.
    assert len(list(reports.glob("run.*/lammps.xml"))) == sum(
        status != "SIGTERM" for status in statuses.split(",")
    )
