# SPDX-License-Identifier: LGPL-3.0-or-later
"""MPI cases must be selected by a four-rank job."""

from pathlib import (
    Path,
)

import pytest

from tests.cases.data.paths import (
    REPO_ROOT,
)

pytest_plugins = ("pytester",)


@pytest.fixture
def suite(pytester: pytest.Pytester) -> Path:
    pytester.makeini(
        "[pytest]\nmarkers =\n    mpi\n    mpi_cpu\n    mpi_cuda\n    kokkos\n"
    )
    tests = pytester.path / "tests"
    tests.mkdir()
    (tests / "conftest.py").write_bytes((REPO_ROOT / "tests/conftest.py").read_bytes())
    return tests / "integration"


def test_mpi_selection(pytester: pytest.Pytester, suite: Path) -> None:
    """Select one transport and leave self-launched host ranks to LAMMPS."""
    mpi = suite / "mpi"
    mpi.mkdir(parents=True)
    (mpi / "test_exchange.py").write_text(
        "from pytest import mark as m\n"
        "@m.mpi\n@m.mpi_cpu\ndef test_cpu(): pass\n"
        "@m.mpi\n@m.mpi_cuda\ndef test_cuda(): pass\n"
    )
    host = suite / "lammps/mpi"
    host.mkdir(parents=True)
    (host / "test_host.py").write_text(
        "from pytest import mark as m\n@m.mpi\ndef test_host(): pass\n"
    )
    result = pytester.runpytest_inprocess("-q", "-m", "mpi_cpu")
    result.assert_outcomes(passed=1, deselected=2)


@pytest.mark.parametrize(
    ("directory", "marks"),
    [
        ("distributed", "mpi mpi_cpu"),
        ("lammps/mpi", "mpi mpi_cuda"),
        ("mpi", ""),
        ("mpi", "mpi"),
        ("mpi", "mpi_cpu"),
        ("mpi", "mpi mpi_cpu mpi_cuda"),
        ("mpi", "mpi mpi_cuda kokkos"),
    ],
)
def test_mpi_marker_validation(
    pytester: pytest.Pytester, suite: Path, directory: str, marks: str
) -> None:
    """Reject misplaced and ambiguous MPI cases before marker deselection."""
    location = suite / directory
    location.mkdir(parents=True)
    decorators = "".join(f"@m.{mark}\n" for mark in marks.split())
    (location / "test_invalid.py").write_text(
        f"from pytest import mark as m\n{decorators}def test_invalid(): pass\n"
    )
    selection = "not mpi" if "mpi" in marks.split() else "mpi"
    result = pytester.runpytest_inprocess("--collect-only", "-q", "-m", selection)
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(["*test_invalid.py::test_invalid*MPI*"])
