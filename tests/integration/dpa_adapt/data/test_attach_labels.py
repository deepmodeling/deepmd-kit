# SPDX-License-Identifier: LGPL-3.0-or-later
"""Attach selected labels in original set order."""

from pathlib import (
    Path,
)
from shutil import (
    copytree,
)

import numpy as np
import pytest

from dpa_adapt.data import (
    attach_labels,
    load_data,
)
from dpa_adapt.data.systems import (
    load_labels,
)
from tests.integration.dpa_adapt.fixtures.systems import (
    write_system,
)

pytestmark = pytest.mark.cpu_ci


@pytest.mark.parametrize(
    ("head", "key", "width"),
    [
        ({"type": "property", "property_name": "gap", "task_dim": 1}, "gap", 1),
        ({"property_name": "homo"}, "homo", 1),
        ({"type": "dos", "numb_dos": 250}, "dos", 250),
        ({"type": "polar"}, "polarizability", 9),
    ],
)
def test_attach_labels(tmp_path: Path, head: str | dict, key: str, width: int) -> None:
    root = write_system(tmp_path / "sys")
    values = np.arange(3 * width, dtype=float).reshape(3, width)
    attach_labels(root, head=head, values=values)
    np.testing.assert_array_equal(np.load(root / "set.000" / f"{key}.npy"), values)


@pytest.mark.parametrize(
    ("head", "error", "match"),
    [
        (
            {"type": "forces"},
            ValueError,
            r"Unknown dict head type 'forces'.*dos.*dipole",
        ),
        ({"type": "property", "task_dim": 1}, ValueError, "property_name"),
        ({"task_dim": 1}, ValueError, r"property_name.*type"),
        (42, TypeError, "str or dict"),
    ],
)
def test_invalid_head(
    tmp_path: Path, head: object, error: type[Exception], match: str
) -> None:
    root = write_system(tmp_path / "sys")
    with pytest.raises(error, match=match):
        attach_labels(root, head=head, values=np.arange(3))


def test_replacing_one_label_preserves_others(tmp_path: Path) -> None:
    root = write_system(tmp_path / "sys")
    coord = root / "set.000/coord.npy"
    before = coord.read_bytes()
    (coord.parent / "alias.npy").hardlink_to(coord)
    for head in ("coord", "alias", {"property_name": "../coord"}, "stru_id"):
        with pytest.raises(ValueError, match=r"label name|conflicts"):
            attach_labels(root, head, np.ones(3))
    assert coord.read_bytes() == before
    attach_labels(root, "energy", np.array([1.0, 2.0, 3.0]))
    attach_labels(root, "bandgap", np.array([4.0, 5.0, 6.0]))
    with pytest.raises(FileExistsError, match="overwrite"):
        attach_labels(root, "energy", np.array([9.0, 8.0, 7.0]))
    attach_labels(root, "energy", np.array([9.0, 8.0, 7.0]), overwrite=True)
    np.testing.assert_array_equal(np.load(root / "set.000/energy.npy"), [9, 8, 7])
    outside = tmp_path / "other.npy"
    np.save(outside, np.arange(5))
    (coord.parent / "energies.npy").hardlink_to(outside)
    attach_labels(root, "energies", np.arange(3), overwrite=True)
    np.testing.assert_array_equal(np.load(outside), np.arange(5))
    np.testing.assert_array_equal(
        load_labels(load_data(root), "energies"), np.arange(3)
    )
    np.testing.assert_array_equal(np.load(root / "set.000/bandgap.npy"), [4, 5, 6])


def test_condition_columns_protected_from_label_writes(tmp_path: Path) -> None:
    """Label attachment and molecular conversion must not overwrite condition columns."""
    from dpa_adapt.data import (
        smiles_to_npy,
    )

    root = write_system(tmp_path / "sys")
    fparam = root / "set.000/fparam.npy"
    np.save(fparam, np.array([[10.0], [20.0], [30.0]]))
    original = fparam.read_bytes()

    for head in (
        "fparam",
        "FPARAM",
        "numb_copy",
        "frame_mask",
        "atype",
        "atom_types",
        "aparam",
        "charge_spin",
        "spin",
        {"type": "property", "property_name": "fparam", "task_dim": 1},
    ):
        with pytest.raises(ValueError, match="label name"):
            attach_labels(root, head, np.ones(3))
    assert fparam.read_bytes() == original

    # A literal type label remains valid and distinct from atom types.
    attach_labels(root, "type", np.array([1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(np.load(root / "set.000/type.npy"), [1, 2, 3])
    assert fparam.read_bytes() == original

    xyz = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    data = {
        "atoms": [["O", "H"], ["H", "H"]],
        "coordinates": [xyz, xyz],
        "target": [1.0, 2.0],
    }
    for reserved in ("fparam", "aparam", "charge_spin", "spin"):
        with pytest.raises(ValueError, match="label name"):
            smiles_to_npy(data, output_dir=tmp_path / reserved, property_name=reserved)


def test_invalid_system_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"No set.*directories or system"):
        attach_labels(tmp_path, "energy", np.ones(1))
    file = tmp_path / "file"
    file.touch()
    with pytest.raises(ValueError, match="not a directory"):
        attach_labels(file, "energy", np.ones(1))


def test_invalid_coordinate_set(tmp_path: Path) -> None:
    root = write_system(tmp_path / "sys")
    with pytest.raises(ValueError, match="frames"):
        attach_labels(root, "energy", np.ones(2))
    (root / "set.000/coord.npy").unlink()
    with pytest.raises(ValueError, match=r"coord\.npy not found"):
        attach_labels(root, "energy", np.ones(3))


def test_labels_follow_set_boundaries(tmp_path: Path) -> None:
    root = write_system(tmp_path / "sys")
    copytree(root / "set.000", root / "set.001")
    gap = {"property_name": "gap", "task_dim": 1, "unit": "eV"}
    values = np.arange(6.0)
    attach_labels(root, gap, values)
    for index in range(2):
        np.testing.assert_array_equal(
            np.load(root / f"set.{index:03d}/gap.npy"),
            values[3 * index : 3 * index + 3],
        )
    with pytest.raises(ValueError, match="frames"):
        attach_labels(root, gap, (values[:2], values[2:]), overwrite=True)
    with pytest.raises(ValueError, match="width"):
        attach_labels(root, gap, np.ones((6, 2)), overwrite=True)
    with pytest.raises(ValueError, match="eV"):
        attach_labels(root, {**gap, "unit": "meV"}, values, overwrite=True)
    with pytest.raises(ValueError, match="finite"):
        attach_labels(
            root,
            [gap, "other"],
            {"gap": values + 1, "other": np.array([1, 2, 3, 4, 5, np.nan])},
            overwrite=True,
        )
    np.testing.assert_array_equal(load_labels(load_data(root), "gap"), values)


@pytest.mark.parametrize(
    ("nframes", "key", "shape"),
    [(1, "bandgap", (3,)), (2, "bandgap", (3, 2)), (1, "dos", (3, 1, 4))],
)
def test_multi_system_labels(
    tmp_path: Path, nframes: int, key: str, shape: tuple[int, ...]
) -> None:
    for name in ("c", "a", "b"):
        write_system(tmp_path / name, nframes=nframes)
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs/set.000.zip").touch()
    values = np.arange(np.prod(shape), dtype=float).reshape(shape)
    attach_labels(tmp_path, key, values)
    for index, name in enumerate(("a", "b", "c")):
        written = np.load(tmp_path / name / "set.000" / f"{key}.npy")
        np.testing.assert_array_equal(written, np.atleast_1d(values[index]))


def test_multi_system_shape_errors(tmp_path: Path) -> None:
    first = write_system(tmp_path / "a", nframes=1, bandgap=np.array([1.5]))
    write_system(tmp_path / "b", nframes=2)
    path = first / "set.000/bandgap.npy"
    original = path.read_bytes()
    with pytest.raises(ValueError, match="frames"):
        attach_labels(tmp_path, "bandgap", np.ones(2))
    assert path.read_bytes() == original
    with pytest.raises(ValueError, match="entries along the first axis"):
        attach_labels(tmp_path, "bandgap", np.ones(3))
    # The second axis of a two-dimensional array counts frames.
    with pytest.raises(ValueError, match="frames"):
        attach_labels(tmp_path, "dos", np.ones((2, 3)))


def test_attach_labels_with_nested_log(tmp_path: Path) -> None:
    from dpa_adapt.cli.main import (
        main,
    )

    data = tmp_path / "parent"
    child = write_system(data / "child")
    labels = tmp_path / "values.npy"
    np.save(labels, [[3, 4, 5]])
    args = [
        "data",
        "attach-labels",
        "--data",
        str(data),
        "--values",
        str(labels),
        "--head",
        "gap",
        "--overwrite",
        "--log-path",
    ]
    target = child / "set.000/gap.npy"
    with pytest.raises(ValueError, match="conflicts"):
        main([*args, str(target)])
    assert not target.exists()
    for log in (data / "logs/trace.log", tmp_path / "trace.log"):
        with pytest.raises(SystemExit) as done:
            main([*args, str(log)])
        assert done.value.code == 0
        np.testing.assert_array_equal(np.load(target), [3, 4, 5])
