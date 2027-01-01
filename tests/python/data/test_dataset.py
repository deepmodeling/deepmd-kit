# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame identity, physical axes and availability through the public reader."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.data import (
    open_dataset,
)
from deepmd.data.batch import (
    FrameSelection,
)
from deepmd.quantities import (
    ENERGY,
    FORCE,
    MAGNETIC_FORCE,
    ModelOutputs,
    ObservedValues,
    QuantitySpec,
)
from deepmd.structures import (
    AtomicFrames,
    FrameRequirements,
    InvalidFrameError,
)
from deepmd.virial import (
    stress_from_virial,
    symmetric_part,
)

from ...cases.data.columns import (
    write_system,
)
from ...cases.data.lmdb import (
    training_array,
    write_lmdb,
)

pytestmark = pytest.mark.cpu_ci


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


def test_shared_axes_and_packed_conditions() -> None:
    cell = np.eye(3, dtype=np.float64)
    pbc = [True, True, False]
    shared = np.array([[1], [2], [3]])
    dense = AtomicFrames(
        np.zeros((3, 3, 3), dtype=np.float64),
        ["O", "H", "O"],
        ("H", "O"),
        pbc,
        cell,
        {"aparam": shared},
    ).take(slice(1, 2))
    np.testing.assert_array_equal(dense.pbc, pbc)
    np.testing.assert_array_equal(dense.atom_types, [1, 0, 1])
    assert dense.cell is cell and dense.conditions["aparam"].values is shared
    with pytest.raises(ValueError, match="mutually exclusive"):
        ObservedValues(shared, frame_present=[True], row_present=[[True] * 3])

    packed = AtomicFrames(
        cell,
        [1, 0, 1],
        pbc=np.array(False),
        slot_offsets=[0, 1, 1, 3],
        point_offsets=[0, 0, 2, 3],
        conditions={
            "grid": cell,
            "spin": ObservedValues(cell, row_present=[False, True, True]),
        },
    ).take(np.array([2, 1, 0]))
    part = packed.take(slice(1, 3))
    assert part.pbc is False
    assert np.shares_memory(part.positions, packed.positions)
    assert np.shares_memory(
        part.conditions["grid"].values, packed.conditions["grid"].values
    )
    np.testing.assert_array_equal(part.slot_offsets, [0, 0, 1])
    np.testing.assert_array_equal(part.point_offsets, [0, 2, 2])
    np.testing.assert_array_equal(packed.slot_offsets, [0, 2, 2, 3])
    np.testing.assert_array_equal(packed.point_offsets, [0, 1, 3, 3])
    np.testing.assert_array_equal(packed.conditions["grid"].values, cell[[2, 0, 1]])
    np.testing.assert_array_equal(
        packed.conditions["spin"].row_present, [True, True, False]
    )

    with pytest.raises(InvalidFrameError) as error:
        AtomicFrames(cell, [0, 2, 0], ("H", "O"), slot_offsets=[0, 1, 1, 3])
    assert error.value.frame == 2


def test_declared_point_axis_and_presence() -> None:
    positions = np.zeros((2, 1, 3))
    with pytest.raises(ValueError, match="grid"):
        AtomicFrames(positions, [0], conditions={"grid": np.zeros((3, 2, 3))})
    vectors = np.arange(12).reshape(3, 4)
    declarations = {"vectors": QuantitySpec(("xyz", "point"))}

    def frames(values: np.ndarray, present: list[bool]) -> AtomicFrames:
        return AtomicFrames(
            positions,
            [0],
            point_offsets=[0, 1, 3],
            conditions={"vectors": ObservedValues(values, row_present=present)},
        )

    mask = [True, True, False]
    packed = frames(vectors[:, :3], mask)
    result = packed.take(np.array([1, 0, 1]), conditions=declarations)
    selected = result.conditions["vectors"]
    order = [1, 2, 0, 1, 2]
    np.testing.assert_array_equal(selected.values, vectors[:, order])
    np.testing.assert_array_equal(selected.row_present, np.array(mask)[order])
    longer = [*mask, True]
    with pytest.raises(ValueError, match="point_offsets"):
        frames(vectors, longer).take(slice(None), conditions=declarations)
    with pytest.raises(ValueError, match="row_present"):
        frames(vectors[:, :3], longer).take(slice(None), conditions=declarations)


def test_packed_domains_and_contributions() -> None:
    slots = np.array([0, 1, 3])
    points = np.array([0, 2, 3])
    contributors = np.array([True, False, True])
    result = ModelOutputs(
        {
            "energy": np.array([1.0, 2.0]),
            "force": np.eye(3, dtype=np.float64),
            "density": np.array([1.0, 0.0, 1.0]),
        },
        {"energy": ENERGY, "force": FORCE, "density": QuantitySpec(("point",))},
        slot_offsets=slots,
        point_offsets=points,
        contributions={"energy": contributors},
    )
    with pytest.raises(ValueError, match="contribution"):
        ModelOutputs(
            {"energy": result["energy"]},
            {"energy": ENERGY},
            slot_offsets=slots,
            contributions={"energy": contributors[:2]},
        )
    assert result.row_offsets("energy") is None
    assert result.row_offsets("force") is slots
    assert result.row_offsets("density") is points
    assert result.contributions("energy") is contributors
    assert result.contributions("force") is None
    np.testing.assert_array_equal(result.valid("force"), [True, True, True])
    with pytest.raises(KeyError):
        result.contributions("virial")


def test_named_domains_and_stress() -> None:
    force = np.zeros((2, 3, 3), dtype=np.float64)
    mask = np.array([[False, True, True], [True, False, True]])
    result = ModelOutputs({"force": force}, {"force": FORCE}, {"force": mask})
    assert result["force"] is force and result.valid("force") is mask
    with pytest.raises(ValueError, match="validity"):
        ModelOutputs({"force": force}, {"force": FORCE}, {"force": mask[0]})
    virial = np.tile(np.array([[2, 6, 0], [2, 0, 0], [0, 0, 2]]), (3, 1, 1))
    stress = stress_from_virial(symmetric_part(virial), np.array([1, 2, 4]))
    np.testing.assert_array_equal(stress[:, 1, 0], [-4, -2, -1])
    np.testing.assert_array_equal(stress[:, 0, 1], [-4, -2, -1])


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


def test_read_indexed_and_unindexed_occurrences(tmp_path: Path) -> None:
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
            frames=FrameRequirements(layout="packed"),
            columns={
                "energy": ENERGY,
                "force": FORCE,
                "hessian": QuantitySpec(("atom", "xyz", "atom", "xyz")),
            },
        )
        repeated = read(selection)
        mixed = read(FrameSelection([1, 0, 2], [0, 1, 0]))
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
    from deepmd.infer.batching import (
        windows,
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


@pytest.mark.parametrize("domain", ["atom", "point", "real_atom"])
def test_packed_row_count(domain: str) -> None:
    offsets = {
        "atom": "slot_offsets",
        "point": "point_offsets",
        "real_atom": "real_atom_offsets",
    }
    with pytest.raises(ValueError, match=offsets[domain]):
        ModelOutputs(
            {"rows": np.zeros(3)},
            {"rows": QuantitySpec((domain,))},
            **{offsets[domain]: np.array([0, 1, 4])},
        )


def test_shared_channels_on_selection() -> None:
    frames = AtomicFrames(
        np.zeros((2, 3, 3)),
        [0, 0, 0],
        conditions={"aparam": np.array([2, 3]), "fparam": np.array(4)},
    )
    selected = frames.take(
        np.array([1, 0, 1]),
        conditions={"aparam": QuantitySpec(("atom", 2)), "fparam": QuantitySpec((1,))},
    )
    np.testing.assert_array_equal(selected.conditions["aparam"].values, [2, 3])
    np.testing.assert_array_equal(selected.conditions["fparam"].values, 4)
