# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check host reports and SIGTERM retries through the CI entry point."""

import os
import shutil
import subprocess
import sys
from pathlib import (
    Path,
)

import pytest

from ...cases.paths import (
    REPO_ROOT,
)

INSTALL = REPO_ROOT / "tools/ci"


@pytest.mark.skipif(sys.platform != "linux", reason="Requires GNU/Linux shell tools")
@pytest.mark.parametrize(
    ("suite", "statuses", "returncode"),
    [
        ("ipi", "SIGTERM", 143),
        ("lammps", "17", 17),
        ("lammps", "SIGTERM,0", 0),
        ("lammps", "SIGTERM,SIGTERM,SIGTERM", 143),
        ("kokkos", "skipped", 1),
    ],
)
def test_pytest_reports_preserve_exit_status(
    tmp_path: Path, suite: str, statuses: str, returncode: int
) -> None:
    install = tmp_path / "tools/ci"
    install.mkdir(parents=True)
    helper = shutil.copy2(INSTALL / "pytest_with_junit.sh", install)
    shutil.copy2(INSTALL / "check_reports.py", install)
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
        "report.write_text('<testsuite>')\n"
        "if status == 'SIGTERM': os.kill(os.getpid(), signal.SIGTERM)\n"
        "extra = '<testcase><skipped/></testcase>' if status == 'skipped' else ''\n"
        "report.write_text(f'<testsuite><testcase/>{extra}</testsuite>')\n"
        "if status == 'skipped': sys.exit(0)\n"
        "sys.exit(int(status))\n"
    )
    args = [helper, suite, sys.executable, command, "-k", "one or two"]
    # Skip the retry delay while exercising the real signal handling.
    (tmp_path / "sleep").symlink_to(shutil.which("true"))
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
    reports = tmp_path / "build/reports"
    (run,) = reports.glob("run.*")
    assert (run / f"{suite}.xml").exists() == (returncode == 0)
    assert len(list(run.glob(f"{suite}.attempt-*.xml"))) == attempts - (returncode == 0)
    if statuses == "skipped":
        assert "required case skipped" in result.stderr
