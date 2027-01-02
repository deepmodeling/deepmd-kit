# SPDX-License-Identifier: LGPL-3.0-or-later
"""Confirm host jobs propagate the first failed or interrupted test run."""

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import (
    Path,
)

import pytest

from tests.cases.data.paths import (
    REPO_ROOT,
)


@pytest.mark.skipif(sys.platform != "linux", reason="Requires GNU/Linux shell tools")
@pytest.mark.parametrize(
    ("suite", "status", "ctest_status"),
    [
        ("ipi", 143, 0),
        ("lammps", 17, 0),
        ("lammps", 143, 0),
        ("lammps", 0, 0),
        ("lammps", 0, 8),
    ],
)
def test_host_exit_status(
    tmp_path: Path, suite: str, status: int, ctest_status: int
) -> None:
    """A repeat would pass even though the selected workload never completed."""
    (tmp_path / "cmake").symlink_to(shutil.which("true"))
    ctest = tmp_path / "ctest"
    ctest.write_text(f'#!/bin/bash\necho "$@" >> native\nexit {ctest_status}\n')
    ctest.chmod(0o755)
    models = tmp_path / "models"
    models.mkdir()
    (models / "program").touch()
    (models / "client.sha256").write_text(
        f"{hashlib.sha256(b'').hexdigest()}  program\n"
    )
    (tmp_path / "tools/build").mkdir(parents=True)
    (tmp_path / "tools/build/build_parallel.sh").touch()
    python = tmp_path / "python"
    python.write_text(
        "#!/bin/bash\n"
        "if [[ $2 != tools.ci.testing.shards ]]; then exit 0; fi\n"
        'echo "$@" >> calls\n'
        "if [[ $(wc -l < calls) != 1 ]]; then exit 0; fi\n"
        "if [[ $STATUS == 143 ]]; then kill -TERM $$; fi\n"
        'exit "$STATUS"\n'
    )
    python.chmod(0o755)
    result = subprocess.run(
        [REPO_ROOT / "tools/ci/clients/hosts.sh", suite],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "DEVICE": "cpu",
            "VIRTUAL_ENV": str(tmp_path),
            "MPI_HOME": str(tmp_path),
            "TORCH_ROOT": str(tmp_path),
            "TARGET": "portable",
            "WHEEL": "candidate.whl",
            "STATUS": str(status),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == (ctest_status or status), result.stderr
    (native,) = (tmp_path / "native").read_text().splitlines()
    assert "--no-tests=error" in native
    if suite == "lammps":
        assert "/submission" in native
    if ctest_status:
        assert not (tmp_path / "calls").exists()
        return
    (command,) = (tmp_path / "calls").read_text().splitlines()
    assert f"--suite {suite}" in command
