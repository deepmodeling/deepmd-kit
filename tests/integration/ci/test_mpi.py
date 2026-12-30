# SPDX-License-Identifier: LGPL-3.0-or-later
"""MPI cases must be selected by a four-rank job."""

import pytest

from ...cases.paths import (
    REPO_ROOT,
)

pytest_plugins = ("pytester",)


def test_mpi_marker_validation(pytester: pytest.Pytester) -> None:
    """Reject misplaced or unassigned cases before marker deselection."""
    pytester.makeconftest((REPO_ROOT / "tests/conftest.py").read_text())
    mpi_dir = pytester.path / "integration/mpi"
    mpi_dir.mkdir(parents=True)
    suite = mpi_dir / "test_exchange.py"
    suite.write_text(
        "from pytest import mark as m\n"
        "@m.mpi\n@m.mpi_cpu\ndef test_cpu(): pass\n"
        "@m.mpi\n@m.mpi_cuda\ndef test_cuda(): pass\n"
    )
    result = pytester.runpytest_inprocess("-q", "-m", "mpi_cpu")
    result.assert_outcomes(passed=1, deselected=1)
    misplaced = suite.rename(pytester.path / suite.name)
    result = pytester.runpytest_inprocess("--collect-only", "-q", "-m", "not mpi")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    misplaced.unlink()
    suite.write_text("from pytest import mark as m\n@m.mpi\ndef test_bare(): pass\n")
    result = pytester.runpytest_inprocess("--collect-only", "-q", "-m", "mpi_cuda")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
