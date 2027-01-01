# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check host reports and signal propagation through the CI entry point."""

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
    ("suite", "status", "returncode"),
    [
        ("ipi", "SIGTERM", 143),
        ("lammps", "17", 17),
        ("lammps", "0", 0),
        ("lammps", "SIGTERM", 143),
        ("kokkos", "skipped", 1),
    ],
)
def test_pytest_reports_preserve_exit_status(
    tmp_path: Path, suite: str, status: str, returncode: int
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
        "status = os.environ['STATUS'] if calls.read_text() == 'pytest\\n' else '0'\n"
        "report.write_text('<testsuite>')\n"
        "if status == 'SIGTERM': os.kill(os.getpid(), signal.SIGTERM)\n"
        "extra = '<testcase><skipped/></testcase>' if status == 'skipped' else ''\n"
        "report.write_text(f'<testsuite><testcase/>{extra}</testsuite>')\n"
        "if status == 'skipped': sys.exit(0)\n"
        "sys.exit(int(status))\n"
    )
    args = [helper, suite, sys.executable, command, "-k", "one or two"]
    result = subprocess.run(
        args,
        cwd=tmp_path,
        env={**os.environ, "STATUS": status},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == returncode, result.stderr
    assert (tmp_path / "calls").read_text().splitlines() == ["pytest"]
    reports = tmp_path / "build/reports"
    (run,) = reports.glob("run.*")
    assert (run / f"{suite}.xml").exists() == (returncode == 0)
    assert (run / f"{suite}.partial.xml").exists() == (returncode != 0)
    if status == "skipped":
        assert "required case skipped" in result.stderr
