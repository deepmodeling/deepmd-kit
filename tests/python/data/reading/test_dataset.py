# SPDX-License-Identifier: LGPL-3.0-or-later
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.atomistic.frames import (
    FrameRequirements,
)
from deepmd.atomistic.quantities import (
    ENERGY,
    FORCE,
    MAGNETIC_FORCE,
    QuantitySpec,
)
from deepmd.data import (
    open_dataset,
)
from deepmd.data.reading.batch import (
    FrameSelection,
)
from deepmd.data.reading.windows import (
    windows,
)
from tests.cases.sources.lmdb import (
    training_array,
    write_lmdb,
)
from tests.cases.sources.npy import (
    write_system,
)


@pytest.mark.cpu_ci
def test_repeated_mixed_frames(tmp_path: Path) -> None:
    coordinates = np.arange(36, dtype=np.float64).reshape(4, 3, 3)
    hessian = np.arange(324, dtype=np.float64).reshape(4, 9, 9)
    types = np.array([[0, -1, 1], [0, 0, 1], [1, 0, 0], [-1, 1, 0]])
    sets = []
    for rows in (slice(0, 2), slice(2, 4)):
        sets.append(
            {
                "coord": coordinates[rows].reshape(2, -1),
                "box": np.tile(np.eye(3, dtype=np.float64), (2, 1, 1)),
                "energy": np.array([1, 2]) + rows.start,
                "real_atom_types": types[rows],
                "hessian": hessian[rows],
            }
        )
    sets[1]["force"] = np.zeros((2, 3, 3), dtype=np.float32)
    sets[1]["find_force"] = np.zeros(2, dtype=bool)
    sets[1]["fparam"] = np.zeros((2, 1), dtype=np.float32)
    sets[0]["numb_copy"] = np.array([0, 2])
    write_system(
        tmp_path / "mixed", np.array([0, 0, 0]), sets, type_map=["O", "H", "Si"]
    )

    selection = FrameSelection(0, [3, 0, 3])
    with open_dataset("mixed", base=tmp_path) as dataset:
        read = dataset.reader(
            type_map=("H", "O"),
            frames=FrameRequirements(
                conditions={"fparam": QuantitySpec((1,))},
                precision={"fparam": "float32", "cell": "float32"},
            ),
            columns={
                "energy": ENERGY,
                "force": FORCE,
                "force_mag": MAGNETIC_FORCE,
                "hessian": QuantitySpec(("atom", "xyz", "atom", "xyz"), "eV/Å²"),
            },
        )
        batch = read(selection)
        repeated = read(selection.take(np.array([0, 2])))
        np.testing.assert_array_equal(dataset.index[0].copy_counts, [0, 2, 1, 1])

    np.testing.assert_array_equal(repeated.selection.request_positions, [0, 2])
    np.testing.assert_array_equal(batch.frames.positions, coordinates[[3, 0, 3]])
    assert batch.frames.cell.dtype == np.float64
    assert batch.frames.conditions["fparam"].values.dtype == np.float32
    np.testing.assert_array_equal(
        batch.frames.atom_types, [[-1, 0, 1], [1, -1, 0], [-1, 0, 1]]
    )
    np.testing.assert_array_equal(batch.columns["energy"].values, [4, 1, 4])
    assert batch.columns["force_mag"] is None
    for observed in (batch.frames.conditions["fparam"], batch.columns["force"]):
        np.testing.assert_array_equal(observed.frame_present, [True, False, True])
        np.testing.assert_array_equal(observed.values, 0)
    for matrix, source, axes in zip(
        batch.columns["hessian"].values,
        (3, 0, 3),
        ([3, 4, 5, 6, 7, 8], [0, 1, 2, 6, 7, 8], [3, 4, 5, 6, 7, 8]),
        strict=True,
    ):
        np.testing.assert_array_equal(matrix, hessian[source][np.ix_(axes, axes)])


@pytest.mark.cpu_ci
def test_cross_source_layouts_and_compact_labels(tmp_path: Path) -> None:
    for name, types in (("a", [0, 1]), ("b", [1, 0, 0])):
        write_system(
            tmp_path / name,
            np.array(types),
            [{"coord": np.repeat(types, 3), "atomic_dipole": np.array([2, 3, 4])}],
            type_map=["H", "O"],
        )
        (tmp_path / name / "nopbc").touch()
    selection = FrameSelection([1, 0, 2], [0, 0, 0])
    columns = {"atom_dipole": QuantitySpec(("atom", "xyz"))}
    with open_dataset(["a", "b", "a"], base=tmp_path) as dataset:
        np.testing.assert_array_equal(dataset.slot_counts(selection), [3, 2, 2])
        with pytest.raises(ValueError, match="atom_dipole"):
            dataset.reader(columns=columns)(selection)
        for layout in ("padded", "packed"):
            batch = dataset.reader(
                frames=FrameRequirements(
                    conditions={"grid": QuantitySpec(("point", "xyz"))}, layout=layout
                ),
                columns=columns,
                selected_types={"atom_dipole": [1]},
            )(selection)
            observed = batch.columns["atom_dipole"]
            assert batch.frames.conditions["grid"] is None
            np.testing.assert_array_equal(
                observed.row_present, batch.frames.atom_types == 1
            )
            np.testing.assert_array_equal(
                observed.values[observed.row_present], [[2, 3, 4]] * 3
            )
            if layout == "packed":
                np.testing.assert_array_equal(batch.frames.slot_offsets, [0, 3, 5, 7])
                np.testing.assert_array_equal(batch.frames.point_offsets, [0, 0, 0, 0])
                np.testing.assert_array_equal(
                    batch.frames.atom_types, [1, 0, 0, 0, 1, 0, 1]
                )
            else:
                np.testing.assert_array_equal(batch.source_slot_counts, [3, 2, 2])
                np.testing.assert_array_equal(
                    batch.frames.atom_types, [[1, 0, 0], [0, 1, -1], [0, 1, -1]]
                )


@pytest.mark.cpu_ci
@pytest.mark.parametrize("storage", ["fixed", "mixed", "lmdb"])
def test_unnamed_element_order_belongs_to_reader(tmp_path: Path, storage: str) -> None:
    """Two data tasks read the same source into one target order."""
    types = np.array([0, -1, 1])
    coord = np.arange(9).reshape(3, 3)
    label = np.array([4, 5, 6])
    if storage == "lmdb":
        path = write_lmdb(
            tmp_path / "labels.lmdb",
            {"nframes": 1, "frame_idx_fmt": "03d", "system_info": {"natoms": [1, 1]}},
            [
                {
                    "atom_types": training_array(types),
                    "coords": training_array(coord),
                    "atomic_dipole": training_array(label),
                }
            ],
        )
    else:
        arrays = {"coord": coord[None], "atomic_dipole": label[None]}
        if storage == "mixed":
            arrays["real_atom_types"] = types[None]
            types = np.zeros_like(types)
        path = write_system(tmp_path, types, [arrays])
        (tmp_path / "nopbc").touch()

    selection = FrameSelection(0, [0, 0])
    columns = {"atom_dipole": QuantitySpec(("atom", "xyz"))}
    with open_dataset(path) as dataset:
        for order, expected in ((["O", "H", "Si"], [1, -1, 0]), (None, [0, -1, 1])):
            batch = dataset.reader(
                type_map=["H", "O"],
                source_type_map=order,
                frames=FrameRequirements(),
                columns=columns,
                selected_types={"atom_dipole": [1]},
            )(selection)
            np.testing.assert_array_equal(batch.frames.atom_types, [expected] * 2)
            observed = batch.columns["atom_dipole"]
            np.testing.assert_array_equal(
                observed.row_present, batch.frames.atom_types == 1
            )
            np.testing.assert_array_equal(
                observed.values[observed.row_present], [label] * 2
            )
        with pytest.raises(ValueError, match=r"frame 0.*\[-1, 1\)"):
            dataset.reader(
                type_map=["H", "O"], source_type_map=["O"], frames=FrameRequirements()
            )(selection)


@pytest.mark.cpu_ci
def test_atomic_alias_priority_per_set(tmp_path: Path) -> None:
    """A literal frame name reserves its file even for an atomic-only read."""
    data = {"coord": np.zeros((1, 6)), "atomic_v": np.array([[9, 9]])}
    write_system(
        tmp_path,
        np.array([0, 1]),
        [
            {**data, "atom_v": np.array([[0, 2]])},
            data,
            {**data, "atom_v": np.array([[1, 2, 3]])},
        ],
    )
    with open_dataset(tmp_path) as dataset:
        columns = {"atomic_v": QuantitySpec(("atom",))}
        read = dataset.reader(columns=columns)
        selection = FrameSelection(0, [1, 0])
        observed = read(selection).columns["atomic_v"]
        np.testing.assert_array_equal(observed.values, [[9, 9], [0, 2]])
        with pytest.raises(ValueError, match=r"atomic_v.*frame 2"):
            read(FrameSelection(0, [2]))
        literal = dataset.reader(columns={**columns, "atom_v": QuantitySpec((2,))})
        result = literal(selection, columns=["atomic_v"])
        np.testing.assert_array_equal(result.columns["atomic_v"].values, [[9, 9]] * 2)


@pytest.mark.cpu_ci
def test_lmdb_aliases_share_a_single_value_and_flag(tmp_path: Path) -> None:
    label = training_array(np.array([0, 2]))
    frame = {"atom_types": training_array(np.array([0, 1])), "atom_v": label}
    path = write_lmdb(
        tmp_path / "labels.lmdb",
        {"nframes": 3, "frame_idx_fmt": "03d", "type_map": ["O", "H"]},
        [
            {**frame, "atomic_v": label},
            {**frame, "find_atom_v": 1, "find_atomic_v": 1},
            {**frame, "find_atomic_v": 0},
        ],
    )
    with open_dataset(path) as dataset:
        read = dataset.reader(columns={"atomic_v": QuantitySpec(("atom",))})
        with pytest.raises(ValueError, match=r"Duplicate 'atomic_v'.*frame 0"):
            read(FrameSelection(0, [0]))
        with pytest.raises(ValueError, match=r"Duplicate 'find_atomic_v'.*frame 1"):
            read(FrameSelection(0, [1]))
        assert read(FrameSelection(0, [2])).columns["atomic_v"] is None


@pytest.mark.cpu_ci
def test_tensor_channels_preserve_row_order(tmp_path: Path) -> None:
    """Restore Cartesian components without merging the source slot axis."""
    tensors = np.arange(54).reshape(2, 3, 9)
    types = np.array([0, 1, 0])
    write_system(
        tmp_path,
        types,
        [
            {"coord": np.zeros((2, 9)), "atomic_polarizability": values}
            for values in (tensors, tensors[:, [0, 2]], tensors.transpose(0, 2, 1))
        ],
    )
    name = "atomic_polarizability"
    with open_dataset(tmp_path) as dataset:
        read = dataset.reader(
            columns={name: QuantitySpec(("atom", "xyz", "xyz"))},
            selected_types={name: [0]},
        )
        result = read(FrameSelection(0, [3, 0])).columns[name]
        with pytest.raises(ValueError, match=r"atomic_polarizability.*frame 4"):
            read(FrameSelection(0, [4]))
    np.testing.assert_array_equal(result.row_present, [[1, 0, 1], [1, 1, 1]])
    expected = np.concatenate((tensors[1, [0, 2]], tensors[0]))
    np.testing.assert_array_equal(
        result.values[result.row_present], expected.reshape(5, 3, 3)
    )


@pytest.mark.cpu_ci
def test_sparse_point_labels_and_literal_frame_names(tmp_path: Path) -> None:
    sets = [
        {
            "coord": np.array([1, 2, 3, 4, 5, 6]),
            "grid": np.arange(3 * points, dtype=np.float64),
            "vectors": np.arange(3 * points).reshape(3, points),
            "atomic_volume": np.array([4, 6]),
        }
        for points in (2, 1, 2)
    ]
    sets[0]["density"] = np.array([1.0, 2.0])
    sets[2]["density"] = np.array([1.0])
    write_system(tmp_path, np.array([1, 0]), sets)
    (tmp_path / "nopbc").touch()
    selection = FrameSelection(0, [1, 0])
    with open_dataset(tmp_path) as dataset:
        read = dataset.reader(
            frames=FrameRequirements(
                conditions={"grid": QuantitySpec(("point", "xyz"))}, layout="packed"
            ),
            columns={
                "density": QuantitySpec(("point",)),
                "vectors": QuantitySpec(("xyz", "point")),
                "atomic_volume": QuantitySpec((2,)),
                "atom_volume": QuantitySpec(("atom",)),
            },
        )
        batch = read(selection)
        np.testing.assert_array_equal(batch.frames.point_offsets, [0, 1, 3])
        np.testing.assert_array_equal(batch.columns["density"].values, [0, 1, 2])
        np.testing.assert_array_equal(
            batch.columns["vectors"].values, [[0, 0, 1], [1, 2, 3], [2, 4, 5]]
        )
        with pytest.raises(ValueError, match=r"frame 2.*density"):
            read(FrameSelection(0, [1, 2, 1]))
        np.testing.assert_array_equal(
            batch.columns["density"].frame_present, [False, True]
        )
        np.testing.assert_array_equal(
            batch.columns["atomic_volume"].values, [[4, 6], [4, 6]]
        )
        assert read(selection, columns=("atom_volume",)).columns == {
            "atom_volume": None
        }
        labels = dataset.reader(
            frames=FrameRequirements(layout="packed"),
            columns={"density": QuantitySpec(("point",))},
        )(selection)
        np.testing.assert_array_equal(labels.frames.point_offsets, [0, 0, 2])
        np.testing.assert_array_equal(labels.columns["density"].values, [1.0, 2.0])
        with pytest.raises(ValueError, match="real_atom"):
            dataset.reader(columns={"density": QuantitySpec(("real_atom",))})


@pytest.mark.cpu_ci
def test_invalid_type_width_and_fractional_indices(tmp_path: Path) -> None:
    write_system(
        tmp_path,
        np.array([0, 0]),
        [
            {
                "coord": np.array([0, 0, 0]),
                "real_atom_types": np.array([1]),
                "charge_spin": np.array([1.5, 2]),
            }
        ],
        type_map=["H", "O"],
    )
    (tmp_path / "nopbc").touch()
    selection = FrameSelection(0, [0])
    with open_dataset(tmp_path) as dataset:
        with pytest.raises(ValueError, match="coord"):
            dataset.reader(frames=FrameRequirements(precision={"coord": "float32"}))
        with pytest.raises(ValueError, match="positions"):
            FrameRequirements(precision={"positions": "complex64"})
        with pytest.raises(ValueError, match="real_atom_types"):
            dataset.reader(frames=FrameRequirements())(selection)
        with pytest.raises(ValueError, match="charge_spin"):
            dataset.reader(
                columns={"charge_spin": QuantitySpec((2,), value_kind="index")}
            )(selection)


@pytest.mark.cpu_ci
def test_read_indexed_and_unindexed_occurrences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A repeated record and a different-width NPY frame share one row order."""
    arrays = tmp_path / "arrays"
    records = tmp_path / "records.lmdb"
    coords = np.arange(36, dtype=np.float64).reshape(4, 3, 3)
    matrix = np.arange(36, dtype=np.float64).reshape(6, 6)
    write_lmdb(
        records,
        {"type_map": ["H", "O"], "nframes": 4, "frame_idx_fmt": "03d"},
        [
            {
                "atom_types": training_array(np.array([0, -1, 1])),
                "coords": training_array(row[None]),
                "energies": i,
                "forces": training_array((-row).reshape(1, -1)),
                "find_forces": i != 0,
                "frame_mask": i != 1,
                "find_frame_mask": 0,
                "hessian": training_array(matrix + i),
            }
            for i, row in enumerate(coords)
        ],
    )
    write_system(
        arrays,
        np.array([0, 1]),
        [{"coord": np.array([1, 2, 3, 4, 5, 6]), "energy": np.array([5.0])}],
        type_map=["O", "H"],
    )
    (arrays / "nopbc").touch()
    with open_dataset([records, arrays, records]) as dataset:
        assert dataset.index[0] is dataset.index[2]
        selection = FrameSelection(0, [3, 0, 3])
        np.testing.assert_array_equal(dataset.slot_counts(selection), [3, 3, 3])
        read = dataset.reader(
            type_map=("O", "H"),
            source_type_map=("Si",),
            frames=FrameRequirements(layout="packed"),
            columns={
                "energy": ENERGY,
                "force": FORCE,
                "hessian": QuantitySpec(("atom", "xyz", "atom", "xyz")),
            },
        )
        repeated = read(selection)
        mixed = read(FrameSelection([1, 0, 2], [0, 1, 0]))

        # Widths include vacant slots even for a scalar-only window.
        monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", "5")
        energy = dataset.reader(columns={"energy": ENERGY})
        batches = list(
            windows(dataset.index, energy, selection=FrameSelection(2, range(3, 0, -2)))
        )
        assert len(batches) == 2
        for position, batch in enumerate(batches):
            assert batch.frames is None and set(batch.columns) == {"energy"}
            assert batch.selection.source_index == 2
            np.testing.assert_array_equal(batch.selection.request_positions, [position])
            np.testing.assert_array_equal(
                batch.columns["energy"].values, [3 - 2 * position]
            )
    np.testing.assert_array_equal(
        repeated.frames.positions, coords[[3, 0, 3]].reshape(-1, 3)
    )
    np.testing.assert_array_equal(
        repeated.columns["force"].frame_present, [True, False, True]
    )
    np.testing.assert_array_equal(repeated.columns["force"].values[-3:], -coords[3])
    np.testing.assert_array_equal(repeated.columns["energy"].values, [3, 0, 3])
    np.testing.assert_array_equal(mixed.eligible_frames, [True, False, True])
    np.testing.assert_array_equal(mixed.frames.slot_offsets, [0, 2, 5, 8])
    np.testing.assert_array_equal(mixed.frames.atom_types, [0, 1, 1, -1, 0, 1, -1, 0])
    np.testing.assert_array_equal(mixed.columns["energy"].values, [5, 1, 0])
    assert mixed.columns["hessian"].values[0] is None
    np.testing.assert_array_equal(mixed.columns["hessian"].values[1], matrix + 1)


@pytest.mark.cpu_ci
def test_invalid_geometry_reports_original_frame(tmp_path: Path) -> None:
    cells = np.tile(np.eye(3, dtype=np.float64), (4, 1, 1))
    cells[2] = 0
    write_system(
        tmp_path / "singular",
        np.array([0]),
        [{"coord": np.ones((4, 3), dtype=np.float64), "box": cells}],
    )
    with open_dataset(tmp_path) as dataset:
        with pytest.raises(ValueError, match=r"singular.*frame 2.*invertible"):
            dataset.reader(frames=FrameRequirements())(FrameSelection(0, [1, 2]))


@pytest.mark.cpu_ci
@pytest.mark.parametrize("storage", ["npy", "lmdb"])
def test_window_budget_follows_supplied_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, storage: str
) -> None:
    """Charge only observed matrices, keep point axes and reuse the first overflow."""
    from unittest import (
        mock,
    )

    from deepmd.data.lmdb.source import (
        LmdbIndex,
    )

    types = np.array([0, 0])
    coord = np.zeros((2, 3))
    grids = [np.ones((points, 3)) for points in (3, 2, 4, 1, 1)]
    if storage == "npy":
        sets = [{"coord": coord[None], "grid": grid[None]} for grid in grids]
        sets[2]["hessian"] = np.eye(6)[None]
        path = write_system(tmp_path, types, sets, type_map=["H"])
        (tmp_path / "nopbc").touch()
    else:
        records = [
            {
                "coords": training_array(coord),
                "atom_types": training_array(types),
                "grid": training_array(grid),
            }
            for grid in grids
        ]
        records[2]["hessian"] = training_array(np.eye(6))
        path = write_lmdb(
            tmp_path / "windows.lmdb",
            {"type_map": ["H"], "nframes": 5, "frame_idx_fmt": "03d"},
            records,
        )
    monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", "6")
    with open_dataset(path) as dataset:
        read = dataset.reader(
            frames=FrameRequirements(
                conditions={"grid": QuantitySpec(("point", "xyz"))}, layout="packed"
            ),
            columns={"hessian": QuantitySpec(("atom", "xyz", "atom", "xyz"))},
        )
        with mock.patch.object(
            LmdbIndex, "read_frame", autospec=True, side_effect=LmdbIndex.read_frame
        ) as reads:
            stream = windows(dataset.index, read, hessian_column="hessian")
            first = next(stream)
            assert reads.call_count == (3 if storage == "lmdb" else 0)
            assert list(first.selection.frame_indices) == [0, 1]
            center, tail = stream
            assert list(center.selection.frame_indices) == [2]
            assert list(tail.selection.frame_indices) == [3, 4]
            assert reads.call_count == (5 if storage == "lmdb" else 0)
        fixed = windows(dataset.index, read.subset([]), fixed_frames=2)
        assert [list(b.selection.frame_indices) for b in fixed] == [[0, 1], [2, 3], [4]]
        requested = windows(dataset.index, read.subset([]), hessian=True)
        assert [len(b.selection) for b in requested] == [1] * 5

        # With two slots, point counts 1, 3, 1 cost 2 + 3 + 2.
        draws = FrameSelection(0, [3, 0, 3])
        with mock.patch.object(
            LmdbIndex, "read_frame", autospec=True, side_effect=LmdbIndex.read_frame
        ) as reads:
            head, tail = windows(
                dataset.index, read, selection=draws, hessian_column="hessian"
            )
            if storage == "lmdb":
                assert [call.args[-1] for call in reads.call_args_list] == [3, 0, 3]
        np.testing.assert_array_equal(head.selection.frame_indices, [3, 0])
        np.testing.assert_array_equal(tail.selection.frame_indices, [3])
        np.testing.assert_array_equal(head.selection.request_positions, [0, 1])
        np.testing.assert_array_equal(tail.selection.request_positions, [2])
        np.testing.assert_array_equal(head.frames.point_offsets, [0, 1, 4])
