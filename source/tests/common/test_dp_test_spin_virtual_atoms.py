# SPDX-License-Identifier: LGPL-3.0-or-later
"""Padding must not enter real or magnetic dp test spin-force metrics."""

from pathlib import (
    Path,
)
from tempfile import (
    TemporaryDirectory,
)
from types import (
    SimpleNamespace,
)

import numpy as np
import pytest

from deepmd.evaluation.metrics import (
    SPIN_FULL_VALIDATION_PROFILE,
)
from deepmd.evaluation.reduction import (
    merge_weighted_errors,
    weighted_average,
)
from deepmd.infer.model_test import (
    ChunkContext,
    EnerTester,
)

pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")

_Errors = dict[str, tuple[float, float]]


def _evaluate_spin(
    atom_types: list[list[int]],
    padding: float,
    padding_side: str = "prediction",
    *,
    fixed_types: bool = False,
    find_force: float | np.ndarray = 1.0,
    find_magnetic: float | np.ndarray = 1.0,
) -> tuple[_Errors, list[_Errors], _Errors]:
    """Evaluate controlled arrays with the real spin tester, including chunks."""
    types = np.asarray(atom_types)
    nframes, natoms = types.shape
    valid = types >= 0
    force = np.arange(nframes * natoms * 3, dtype=float).reshape(nframes, natoms, 3)
    force = force / 10 + 1
    magnetic = force * 2
    reference = np.zeros_like(force)
    magnetic_reference = np.zeros_like(magnetic)
    force[~valid] = padding if padding_side in ("prediction", "both") else 0.0
    magnetic[~valid] = padding if padding_side in ("prediction", "both") else 0.0
    reference[~valid] = padding if padding_side in ("reference", "both") else 0.0
    magnetic_reference[~valid] = (
        padding if padding_side in ("reference", "both") else 0.0
    )
    # Deliberately include padding in the supplied mask: the tester must
    # intersect it with valid atom types, and preserve the raw detail rows.
    mask = types != 1

    def evaluate(frame_slice: slice, detail: str | None = None) -> _Errors:
        """Evaluate each frame layout through both production consumers."""
        atype = types[frame_slice]
        batch = {
            "type": atype,
            "coord": np.zeros_like(force[frame_slice]),
            "spin": np.zeros_like(force[frame_slice]),
            "energy": np.zeros((len(atype), 1)),
            "virial": np.zeros((len(atype), 9)),
            "force": reference[frame_slice],
            "force_mag": magnetic_reference[frame_slice],
            "find_force": find_force[frame_slice]
            if np.ndim(find_force)
            else find_force,
            "find_force_mag": (
                find_magnetic[frame_slice] if np.ndim(find_magnetic) else find_magnetic
            ),
        }
        outputs = {
            "force": force[frame_slice],
            "force_mag": magnetic[frame_slice],
            "mask_mag": mask[frame_slice],
        }
        model = SimpleNamespace(
            has_spin=True,
            has_hessian=False,
            get_dim_fparam=lambda: 0,
            get_dim_aparam=lambda: 0,
            has_chg_spin_ebd=lambda: False,
            eval=lambda *args, **kwargs: (
                batch["energy"],
                outputs["force"],
                batch["virial"],
                outputs["force_mag"],
                outputs["mask_mag"],
            ),
        )
        errors = EnerTester(model, atomic=False).evaluate_chunk(
            SimpleNamespace(pbc=False, mixed_type=not fixed_types),
            batch,
            ChunkContext("spin", detail, False, 0),
        )
        if fixed_types:
            batch["type"] = types[0]
        validation = SPIN_FULL_VALIDATION_PROFILE.compute_system_metrics(
            outputs, batch, natoms, has_pbc=False
        )
        assert validation == errors
        return errors

    before = [a.copy() for a in (force, reference, magnetic, magnetic_reference, mask)]
    with TemporaryDirectory() as directory:
        prefix = Path(directory) / "detail"
        errors = evaluate(slice(None), str(prefix))
        real_rows = np.loadtxt(prefix.with_suffix(".fr.out"), ndmin=2)
        np.testing.assert_equal(real_rows[:, :3], reference.reshape(-1, 3))
        np.testing.assert_equal(real_rows[:, 3:], force.reshape(-1, 3))
        magnetic_file = prefix.with_suffix(".fm.out")
        if np.any(find_magnetic) and mask.any():
            mag_rows = np.loadtxt(magnetic_file, ndmin=2)
            np.testing.assert_equal(mag_rows[:, :3], magnetic_reference[mask])
            np.testing.assert_equal(mag_rows[:, 3:], magnetic[mask])
        elif np.any(find_magnetic):
            assert not magnetic_file.read_text().splitlines()[1:]
        else:
            assert not magnetic_file.exists()
    chunks = [evaluate(slice(i, i + 1)) for i in range(nframes)]
    expected = {}
    for suffix, selection, prediction, labels, found in (
        ("fr", valid, force, reference, find_force),
        ("fm", valid & mask, magnetic, magnetic_reference, find_magnetic),
    ):
        selection = selection & np.asarray(found, dtype=bool).reshape(-1, 1)
        if np.any(selection):
            delta = prediction[selection] - labels[selection]
            expected["mae_" + suffix] = (np.mean(abs(delta)), delta.size)
            expected["rmse_" + suffix] = (np.sqrt(np.mean(delta**2)), delta.size)

    for original, actual in zip(
        before, (force, reference, magnetic, magnetic_reference, mask), strict=True
    ):
        np.testing.assert_equal(actual, original)
    return errors, chunks, expected


def _assert_metrics(errors: _Errors, chunks: list[_Errors], expected: _Errors) -> None:
    """Check both in-chunk values and chunk/system aggregation weights."""
    for actual in (errors, merge_weighted_errors(chunks)):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            np.testing.assert_allclose(actual[key], value)
    actual = weighted_average(chunks)
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        np.testing.assert_allclose(value, expected[key][0])


@pytest.mark.parametrize(
    "types",
    [
        [[0, 1, 2], [2, 0, 1]],
        [[0, -1, 2], [-1, 0, 2]],
        [[0, 1, 2], [0, -1, 2]],
        [[-1, -1, -1], [0, 1, 2]],
        [[-1, -1, -1], [-1, -1, -1]],
    ],
)
@pytest.mark.parametrize("padding", [0.0, 10.0, np.nan])
@pytest.mark.parametrize("padding_side", ["prediction", "reference", "both"])
def test_spin_virtual_atom_metrics(
    types: list[list[int]], padding: float, padding_side: str
) -> None:
    """Zero, nonzero and NaN padding cannot change either metric or weight."""
    _assert_metrics(*_evaluate_spin(types, padding, padding_side))


def test_spin_fixed_types_broadcast_across_frames() -> None:
    """A single type row selects valid force rows in every frame."""
    types = [[0, -1, 2], [0, -1, 2]]
    result = _evaluate_spin(types, np.nan, fixed_types=True)
    _assert_metrics(*result)


@pytest.mark.parametrize("find_force,find_magnetic", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_spin_missing_force_labels(find_force: int, find_magnetic: int) -> None:
    """Each available label controls only its corresponding force metric."""
    _assert_metrics(
        *_evaluate_spin(
            [[0, -1, 2]],
            np.nan,
            find_force=find_force,
            find_magnetic=find_magnetic,
        )
    )


def test_spin_mixed_force_labels() -> None:
    """Availability of one force field does not select the other field."""
    _assert_metrics(
        *_evaluate_spin(
            [[0, -1, 1], [1, 0, 2], [0, 1, -1]],
            np.nan,
            find_force=np.array([1, 0, 1]),
            find_magnetic=np.array([0, 1, 1]),
        )
    )


def test_spin_without_magnetic_atoms_omits_magnetic_metrics() -> None:
    """Empty magnetic selections do not produce NaNs or zero-weight metrics."""
    result = _evaluate_spin([[1, -1, -1], [1, 1, -1]], np.nan)
    _assert_metrics(*result)
    assert result[0].keys() == {"mae_fr", "rmse_fr"}


def test_spin_missing_magnetic_arrays_still_raises() -> None:
    """A requested magnetic metric needs both arrays and the model mask."""
    with pytest.raises(RuntimeError, match="magnetic force arrays and mask"):
        SPIN_FULL_VALIDATION_PROFILE.compute_system_metrics(
            {"force": np.zeros((1, 6))},
            {"type": np.array([[0, -1]]), "find_force_mag": 1.0},
            natoms=2,
            has_pbc=False,
        )
