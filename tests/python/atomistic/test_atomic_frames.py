# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest

from deepmd.atomistic.frames import (
    AtomicFrames,
    InvalidFrameError,
)
from deepmd.atomistic.quantities import (
    ModelOutputs,
    ObservedValues,
    QuantitySpec,
)


@pytest.mark.cpu_ci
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


@pytest.mark.cpu_ci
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


@pytest.mark.cpu_ci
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


@pytest.mark.cpu_ci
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
