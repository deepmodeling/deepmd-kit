# SPDX-License-Identifier: LGPL-3.0-or-later
"""Padding must not enter real or magnetic dp test spin-force metrics."""

import numpy as np
import pytest

from deepmd.evaluation.metrics import (
    compute_full_validation_spin_metrics,
)
from deepmd.evaluation.reduction import (
    merge_weighted_errors,
    weighted_average,
)
from deepmd.infer.model_test.ener import (
    SpinEnerTester,
    _ForceDetails,
    _OptionalEnerOutputs,
)

pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")

_Errors = dict[str, tuple[float, float]]


def _evaluate_spin(
    atom_types: list[list[int]],
    padding: float,
    padding_side: str = "prediction",
    *,
    fixed_types: bool = False,
    find_force: float = 1.0,
    find_magnetic: float = 1.0,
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
    tester = SpinEnerTester(dp=None, atomic=False)

    def evaluate(frame_slice: slice) -> tuple[_Errors, _ForceDetails]:
        """Exercise the production force-metric entry point without inference."""
        errors: _Errors = {}
        atype = types[0] if fixed_types else types[frame_slice]
        details = tester.force_errors(
            errors,
            data=None,
            test_data={
                "force": reference[frame_slice].reshape(-1, natoms * 3),
                "force_mag": magnetic_reference[frame_slice].reshape(-1, natoms * 3),
                "find_force_mag": find_magnetic,
            },
            atype=atype,
            natoms=natoms,
            prediction_force=force[frame_slice].reshape(-1, natoms * 3),
            optional_outputs=_OptionalEnerOutputs(
                None,
                None,
                magnetic[frame_slice].reshape(-1, natoms * 3),
                mask[frame_slice],
                None,
            ),
            find_force=find_force,
            find_atom_pref=0.0,
        )
        validation = compute_full_validation_spin_metrics(
            {
                "force": force[frame_slice],
                "force_mag": magnetic[frame_slice],
                "mask_mag": mask[frame_slice],
            },
            {
                "type": atype,
                "coord": np.zeros_like(force[frame_slice]),
                "force": reference[frame_slice],
                "force_mag": magnetic_reference[frame_slice],
                "find_force": find_force,
                "find_force_mag": find_magnetic,
            },
            natoms,
            has_pbc=False,
        )
        assert validation == errors
        return errors, details

    before = [a.copy() for a in (force, reference, magnetic, magnetic_reference, mask)]
    errors, details = evaluate(slice(None))
    chunks = [evaluate(slice(i, i + 1))[0] for i in range(nframes)]
    expected = {}
    for suffix, selection, prediction, labels, found in (
        ("fr", valid, force, reference, find_force),
        ("fm", valid & mask, magnetic, magnetic_reference, find_magnetic),
    ):
        if found and np.any(selection):
            delta = prediction[selection] - labels[selection]
            expected["mae_" + suffix] = (np.mean(abs(delta)), delta.size)
            expected["rmse_" + suffix] = (np.sqrt(np.mean(delta**2)), delta.size)

    # Detail output intentionally retains the existing padding layout.
    np.testing.assert_equal(details.prediction_real, force.reshape(-1, 3))
    np.testing.assert_equal(details.reference_real, reference.reshape(-1, 3))
    if find_magnetic:
        np.testing.assert_equal(details.prediction_magnetic, magnetic[mask])
        np.testing.assert_equal(details.reference_magnetic, magnetic_reference[mask])
    else:
        assert details.prediction_magnetic is None
        assert details.reference_magnetic is None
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


def test_spin_without_magnetic_atoms_omits_magnetic_metrics() -> None:
    """Empty magnetic selections do not produce NaNs or zero-weight metrics."""
    result = _evaluate_spin([[1, -1, -1], [1, 1, -1]], np.nan)
    _assert_metrics(*result)
    assert result[0].keys() == {"mae_fr", "rmse_fr"}


def test_spin_missing_magnetic_arrays_still_raises() -> None:
    """A requested magnetic metric needs both arrays and the model mask."""
    tester = SpinEnerTester(dp=None, atomic=False)
    with pytest.raises(RuntimeError, match="magnetic force arrays and mask"):
        tester.force_errors(
            {},
            data=None,
            test_data={"force": np.zeros((1, 6)), "find_force_mag": 1.0},
            atype=np.array([[0, -1]]),
            natoms=2,
            prediction_force=np.zeros((1, 6)),
            optional_outputs=_OptionalEnerOutputs(None, None, None, None, None),
            find_force=1.0,
            find_atom_pref=0.0,
        )
