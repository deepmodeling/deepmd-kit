# SPDX-License-Identifier: LGPL-3.0-or-later
"""DeePMD and dpdata inputs, frame order and per-set label alignment."""

from pathlib import (
    Path,
)
from shutil import (
    copytree,
)

import dpdata
import numpy as np
import pytest

from dpa_adapt.data.errors import (
    DPADataError,
)
from dpa_adapt.data.loader import (
    load_data,
    load_dataset,
    load_labels,
    regression_targets,
    system_inputs,
)

from .systems import (
    write_system,
)

pytestmark = pytest.mark.cpu_ci


def test_frame_and_label_order(tmp_path: Path) -> None:
    root = tmp_path / "sys"
    root.mkdir()
    (root / "type.raw").write_text("0\n")
    (root / "type_map.raw").write_text("H\n")
    for index in [10, 1, 100, 0]:
        folder = root / f"set.{index:03d}"
        folder.mkdir()
        np.save(folder / "coord.npy", np.full((1, 3), float(index)))
        np.save(folder / "box.npy", np.eye(3).reshape(1, 9))
        np.save(folder / "energy.npy", np.array([float(index)]))
    systems = load_dataset(root, label_key="energy")
    coords, _, _ = system_inputs(systems[0])
    np.testing.assert_array_equal(coords[:, 0], [0, 1, 10, 100])
    np.testing.assert_array_equal(load_labels(systems, "energy"), coords[:, 0])


def test_label_filter(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    first, second = load_data(
        [
            write_system(tmp_path / "a", energy=np.arange(3)),
            write_system(tmp_path / "b", energy=np.arange(3), bandgap=np.arange(3)),
        ]
    )
    assert load_dataset([first, second], label_key="bandgap") == [second]
    assert "bandgap" in caplog.text
    assert str(tmp_path / "a") in caplog.text
    with pytest.raises(DPADataError, match="no valid systems"):
        load_dataset(first, label_key="bandgap")


def test_paths_and_objects(tmp_path: Path) -> None:
    (first,) = load_data(str(write_system(tmp_path / "a")))
    assert isinstance(first, dpdata.System)
    result = load_data([first, str(write_system(tmp_path / "b", nframes=2))])
    assert result[0] is first
    assert [len(system) for system in result] == [3, 2]


def test_nonexistent_path_raises(tmp_path: Path) -> None:
    with pytest.raises(DPADataError, match="does not exist"):
        load_data(str(tmp_path / "ghost"))


def test_mixed_files_and_dirs_fail_fast(tmp_path: Path) -> None:
    write_system(tmp_path / "sys")
    (tmp_path / "file.xyz").write_text("dummy")
    with pytest.raises(DPADataError, match="non-directory paths"):
        load_data(str(tmp_path / "*"))


def test_explicit_glob_format(tmp_path: Path) -> None:
    (tmp_path / "file.xyz").write_text("2\n\nH 0 0 0\nO 1 2 3\n")
    pattern = str(tmp_path / "*.xyz")
    with pytest.raises(DPADataError, match="non-directory paths"):
        load_data(pattern)
    (system,) = load_data(pattern, fmt="xyz")
    assert system.data["atom_names"] == ["H", "O"]
    np.testing.assert_array_equal(system.data["coords"], [[[0, 0, 0], [1, 2, 3]]])


def test_custom_label(tmp_path: Path) -> None:
    root = write_system(tmp_path / "sys", property=np.array([10.0, 20.0, 30.0]))
    (system,) = load_data(root)
    assert "property" not in system.data
    np.testing.assert_array_equal(load_labels([system], "property"), [10, 20, 30])

    with pytest.raises(DPADataError, match="nonexistent") as error:
        load_labels([system], "nonexistent")
    message = str(error.value)
    assert str(root) in message
    assert "Available fields" in message and "coords" in message


@pytest.mark.parametrize("fmt", [None, "DEEPMD/COMP"])
def test_standard_energy_matches_each_set(tmp_path: Path, fmt: str | None) -> None:
    root = write_system(tmp_path / "sys", energy=np.arange(3, dtype=float))
    first = root / "set.000"
    second = copytree(first, root / "set.001")
    systems = load_data(root, fmt=fmt)
    for key in ("energy", "energies"):
        np.testing.assert_array_equal(load_labels(systems, key), [0, 1, 2, 0, 1, 2])

    # Each column still contains six rows in total.
    for name, width in (
        ("energy", 1),
        ("force", 6),
        ("real_atom_types", 2),
        ("box", 9),
    ):
        np.save(first / f"{name}.npy", np.ones((2, width)))
        np.save(second / f"{name}.npy", np.ones((4, width)))
        with pytest.raises(DPADataError, match=rf"set\.000/{name}\.npy"):
            load_data(root, fmt=fmt)
        for folder in (first, second):
            np.save(folder / f"{name}.npy", np.ones((3, width)))


@pytest.mark.parametrize("key", ["energy", "bandgap"])
def test_missing_label_in_later_set(tmp_path: Path, key: str) -> None:
    root = write_system(tmp_path / "sys")
    copytree(root / "set.000", root / "set.001")
    np.save(root / "set.000" / f"{key}.npy", np.arange(3))
    with pytest.raises(DPADataError, match=rf"set\.001.*{key}\.npy"):
        load_labels(load_data(root), key)


def test_custom_label_matches_each_set(tmp_path: Path) -> None:
    root = write_system(tmp_path / "sys")
    first = root / "set.000"
    second = copytree(first, root / "set.001")
    np.save(first / "bandgap.npy", np.arange(2))
    np.save(second / "bandgap.npy", np.arange(4))
    with pytest.raises(DPADataError, match=r"bandgap\.npy"):
        load_labels(load_data(root), "bandgap")


def test_scalar_label_shapes_compatible_across_sets_and_systems(
    tmp_path: Path,
) -> None:
    """Scalar labels stored as (N,) and (N, 1) concatenate across sets and systems."""
    a = write_system(
        tmp_path / "a",
        energy=np.arange(3, dtype=float) + 10,
        gap=np.arange(3, dtype=float),
        vec=np.arange(6, dtype=float).reshape(3, 2),
    )
    b = write_system(
        tmp_path / "b",
        energy=np.arange(3, 6, dtype=float) + 10,
        gap=np.arange(3, 6, dtype=float).reshape(3, 1),
        vec=np.arange(6, 12, dtype=float).reshape(3, 2),
    )

    for paths, expected in (
        ([a, b], np.arange(6, dtype=float)),
        ([b, a], np.array([3, 4, 5, 0, 1, 2], dtype=float)),
    ):
        systems = load_dataset(paths, label_key="gap")
        values, width = regression_targets(systems, "gap", None)
        assert width == 1
        np.testing.assert_array_equal(values, expected)
        np.testing.assert_array_equal(load_labels(systems, "gap"), expected)
        stacked = load_labels(systems, ["gap", "energy"])
        np.testing.assert_array_equal(
            stacked, np.column_stack((expected, expected + 10))
        )

    # Multi-column labels keep their 2-D shape across systems.
    systems = load_dataset([a, b], label_key="vec")
    vec, width = regression_targets(systems, "vec", None)
    assert width == 2
    assert vec.shape == (6, 2)
    for keys in ([], ["gap", "gap"], ["vec", "energy"]):
        with pytest.raises(DPADataError, match=r"nonempty|scalar"):
            regression_targets(systems, keys, None)
    for shape in ((5,), (6, 2, 1)):
        with pytest.raises(DPADataError, match="6 frames"):
            regression_targets(systems, None, np.zeros(shape))
    for system, count in zip(systems, (2, 4), strict=True):
        system.data["custom"] = np.zeros(count)
    with pytest.raises(DPADataError, match="3 frames"):
        regression_targets(systems, "custom", None)

    # Mix (N,) and (N, 1) across sets within the same system.
    copytree(b / "set.000", a / "set.001")
    mixed = load_dataset(a, label_key="gap")
    np.testing.assert_array_equal(load_labels(mixed, "gap"), np.arange(6, dtype=float))

    # Genuine width mismatches between scalar and multi-column labels still fail.
    np.save(a / "set.001" / "gap.npy", np.zeros((3, 2)))
    with pytest.raises(DPADataError, match=r"widths.*gap"):
        load_labels(mixed, "gap")
