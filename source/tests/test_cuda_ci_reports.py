# SPDX-License-Identifier: LGPL-3.0-or-later
"""Run the CUDA workflow's Python test command without a GPU."""

import os
import subprocess
import sys
from pathlib import (
    Path,
)

import pytest
import yaml


@pytest.mark.skipif(sys.platform != "linux", reason="Requires the workflow shell")
@pytest.mark.parametrize("status", [0, 17])
def test_python_report_command_preserves_exit_status(
    tmp_path: Path, status: int
) -> None:
    workflow = Path(__file__).resolve().parents[2] / ".github/workflows/test_cuda.yml"
    job = yaml.safe_load(workflow.read_text())["jobs"]["test_python"]
    (step,) = (s for s in job["steps"] if "-m pytest" in s.get("run", ""))
    python = tmp_path / "python"
    python.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "from pathlib import Path\n"
        "assert sys.argv[1:3] == ['-m', 'pytest']\n"
        "arg, = (a for a in sys.argv if a.startswith('--junitxml='))\n"
        "report = Path(arg.split('=', 1)[1])\n"
        "report.parent.mkdir(parents=True, exist_ok=True)\n"
        "report.touch(exist_ok=False)\n"
        f"sys.exit({status})\n"
    )
    python.chmod(0o755)

    rows = job["strategy"]["matrix"]["include"]
    for row in rows:
        command = step["run"]
        for key, value in row.items():
            command = command.replace("${{ matrix." + key + " }}", str(value))
        result = subprocess.run(
            ["bash", "-eo", "pipefail", "-c", command],
            cwd=tmp_path,
            env={**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == status, result.stderr
    assert len(list((tmp_path / "test-reports").glob("*.xml"))) == len(rows) > 0
