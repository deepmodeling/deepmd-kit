# SPDX-License-Identifier: LGPL-3.0-or-later
"""Content checks on individual systems and ordered collections."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from dpa_adapt.data import (
    DPADataError,
    check_data,
    load_data,
)
from dpa_adapt.data.systems import (
    system_inputs,
)
from tests.integration.dpa_adapt.fixtures.systems import (
    write_system,
)

pytestmark = pytest.mark.cpu_ci


def test_structure_only_no_issues(tmp_path: Path) -> None:
    (system,) = load_data(write_system(tmp_path / "sys"))
    assert check_data(system) == []


@pytest.mark.parametrize(
    ("key", "name", "width", "value"),
    [
        ("forces", "force", 6, np.inf),
        ("cells", "box", 9, np.nan),
        ("spins", "spin", 6, np.nan),
        ("force_mags", "force_mag", 6, np.inf),
    ],
)
def test_non_finite_values(
    tmp_path: Path, key: str, name: str, width: int, value: float
) -> None:
    from shutil import (
        copytree,
    )

    path = write_system(tmp_path / "sys")
    second = copytree(path / "set.000", path / "set.001")
    np.save(
        path / "set.000" / f"{name}.npy", np.tile(np.eye(3).ravel()[:width], (3, 1))
    )
    np.save(second / f"{name}.npy", np.full((3, width), value))
    (issue,) = check_data(load_data(path))
    assert issue.set_dir == "set.001"
    assert issue.severity == "error"
    assert issue.file == key
    assert "non-finite" in issue.description


def test_zero_volume(tmp_path: Path) -> None:
    root = write_system(tmp_path / "sys", nframes=1, box=np.zeros((1, 9)))
    (system,) = load_data(root)
    (issue,) = check_data(system)
    assert issue.severity == "error"
    assert issue.file == "cells"
    assert "|det|" in issue.description and "degenerate" in issue.description
    with pytest.raises(DPADataError, match="periodic cells"):
        system_inputs(system)
    system.data["nopbc"] = True
    assert system_inputs(system)[1] is None
    assert not check_data(system)


def test_mixed_energy_counts(tmp_path: Path) -> None:
    (system,) = load_data(write_system(tmp_path / "sys", energy=np.full(3, 1500.0)))
    system.data["real_atom_types"] = np.array([[0, 1], [1, -1], [-1, -1]])
    empty, warning = check_data(system)
    assert empty.severity == "error" and "no real atoms" in empty.description
    assert warning.severity == "warning" and "frame 1" in warning.description
    assert "1500.0 eV/atom" in warning.description
    for types in ([[0, -2]], [[2, 0]], [[0.5, 1]], [[1]]):
        system.data["real_atom_types"] = np.tile(types, (3, 1))
        (invalid,) = check_data(system)
        assert invalid.severity == "error" and "real_atom_types" in invalid.description


def test_box_det_tolerance(tmp_path: Path) -> None:
    # The volume of 1e-9 lies between the default tolerance of 1e-10 and 1e-8.
    box = np.diag([10.0, 1e-11, 10.0]).reshape(1, 9)
    (system,) = load_data(write_system(tmp_path / "sys", nframes=1, box=box))
    assert check_data(system) == []
    (issue,) = check_data(system, box_det_tol=1e-8)
    assert issue.file == "cells"
    assert "degenerate" in issue.description


def test_force_magnitude_warning(tmp_path: Path) -> None:
    (system,) = load_data(write_system(tmp_path / "sys"))
    forces = np.zeros((3, 2, 3))
    forces[2, 0, 0] = 5000.0
    system.data["forces"] = forces
    (issue,) = check_data(system)
    assert issue.severity == "warning"
    assert issue.file == "forces"
    assert "frame 2" in issue.description
    assert "suspicious magnitude" in issue.description


def test_frame_count_mismatch(tmp_path: Path) -> None:
    (system,) = load_data(write_system(tmp_path / "sys"))
    system.data["energies"] = np.zeros(5)
    (issue,) = check_data(system)
    assert issue.severity == "error"
    assert issue.file == "energies"
    assert "frame counts must align" in issue.description


def test_strict_mode_stops_at_first_issue(tmp_path: Path) -> None:
    first = write_system(tmp_path / "a", energy=np.array([0.0, 1e5, 0.0]))
    second = write_system(tmp_path / "b", energy=np.array([np.nan, 0.0, 0.0]))
    systems = load_data([first, second])
    warning, error = check_data(systems)
    assert (warning.system, warning.file, warning.severity) == (
        str(first),
        "energies",
        "warning",
    )
    assert "frame 1" in warning.description
    assert "suspicious magnitude" in warning.description
    assert (error.system, error.file, error.severity) == (
        str(second),
        "energies",
        "error",
    )
    assert "non-finite" in error.description

    with pytest.raises(DPADataError, match="check_data") as exc:
        check_data(systems, strict=True)
    assert warning.description in str(exc.value)
    assert error.description not in str(exc.value)
