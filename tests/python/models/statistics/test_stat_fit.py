# SPDX-License-Identifier: LGPL-3.0-or-later
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import numpy as np
import pytest

from deepmd.dpmodel.definition.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.dpmodel.stats.bias import (
    compute_output_stats,
)
from deepmd.dpmodel.stats.output import (
    compute_stats_do_not_distinguish_types,
    compute_stats_from_atomic,
    compute_stats_from_redu,
    sampled_fit_rmse,
    sampled_frame_equations,
)
from deepmd.train.prepare.stat_cache import (
    DirectoryCache,
    StatFileSpec,
    open_stat_file,
)


def test_per_type_regression() -> None:
    """Opposite residuals on the same composition leave both type means intact."""
    counts = np.array([[2, 0], [2, 0], [1, 2], [0, 2]])
    means = np.array([[10.0, 20.0], [-3.0, 1.0]])
    noise = np.array([[1.0, -0.25], [-1.0, 0.25], [0.0, 0.0], [0.0, 0.0]])
    labels = counts @ means + noise
    for intensive in (False, True):
        scale = counts.sum(axis=1, keepdims=True) if intensive else 1
        bias, std = compute_stats_from_redu(labels / scale, counts, intensive=intensive)
        np.testing.assert_allclose(bias, means, rtol=1e-12)
        np.testing.assert_allclose(std, (noise / scale).std(axis=0), rtol=1e-12)

    # A fixed first row shifts the second by 2/8 of its error, the ratio
    # of the two columns' inner product to the second column's squared norm.
    fixed = np.array([[9.0, 22.0], [np.nan, np.nan]])
    bias, std = compute_stats_from_redu(labels, counts, assigned_bias=fixed)
    np.testing.assert_array_equal(bias[0], fixed[0])
    np.testing.assert_allclose(bias[1], [-2.75, 0.5], rtol=1e-12)
    np.testing.assert_allclose(std, (labels - counts @ bias).std(axis=0), rtol=1e-12)


def test_frame_sum_roundoff() -> None:
    """A consistent frame fit has unit training scale in any sample order."""
    counts = np.array([[1, 3], [3, 4], [5, 5], [5, 5]])
    values = counts @ np.array([[-6.0, -6.0], [0.0, 0.0]])
    # Opposite perturbations to identical compositions leave the exact
    # least-squares coefficients invariant.
    values[2:, 1] += np.array([1e-11, -1e-11])
    for order in (slice(None), slice(None, None, -1)):
        _, std = compute_stats_from_redu(values[order], counts[order])
        assert std[0] == 0
        np.testing.assert_allclose(std[1], 1e-11 / np.sqrt(2), rtol=1e-3)


def test_element_independent_statistics() -> None:
    counts = np.array([[1, 0], [1, 1], [0, 4]])
    labels = np.array([[1.0, 2.0], [4.0, 8.0], [8.0, 8.0]])
    for intensive in (False, True):
        values = labels if intensive else labels / counts.sum(axis=1, keepdims=True)
        bias, std = compute_stats_do_not_distinguish_types(
            labels[..., None], counts, intensive
        )
        np.testing.assert_allclose(bias, np.stack([values.mean(axis=0)] * 2)[..., None])
        np.testing.assert_allclose(std, np.stack([values.std(axis=0)] * 2)[..., None])


def test_atomic_statistics_exclude_padding_and_preserve_missing_types() -> None:
    types = np.array([[0, 2], [0, -1]])
    values = np.array([[[1.0, 2.0], [4.0, 5.0]], [[5.0, 6.0], [99.0, 99.0]]])
    bias, std = compute_stats_from_atomic(values, types)
    np.testing.assert_equal(bias, [[3, 4], [np.nan, np.nan], [4, 5]])
    np.testing.assert_equal(std, [[2, 2], [np.nan, np.nan], [0, 0]])


def test_sampled_fit_excludes_empty_rows() -> None:
    data = [
        {
            "natoms": np.array([[2, 2, 1, 1], [2, 2, 2, 0], [2, 2, 0, 2]]),
            "energy": np.array([[3.0], [4.0], [99.0]]),
        }
    ]
    design, labels, sizes = sampled_frame_equations(
        data, "energy", [0], np.array([True, False]), None
    )
    np.testing.assert_array_equal(design, [[1, 0], [2, 0]])
    np.testing.assert_array_equal(labels, [[3.0], [4.0]])
    np.testing.assert_array_equal(sizes, [1, 2])
    fitted = np.array([4.0, 0.0])
    assert sampled_fit_rmse(design, labels, sizes, fitted, True) == np.sqrt(0.5)
    assert sampled_fit_rmse(design, labels, sizes, fitted, False) == np.sqrt(2.5)


def _sample(mixed_type: bool, labels: str = "global") -> dict:
    """Two four-atom frames with total energies 6 and 8."""
    data = {
        "atype": np.array([[0, 0, 1, 1], [0, 1, 1, 0]], dtype=np.int64),
        "natoms": np.array([[4, 4, 2, 2], [4, 4, 2, 2]], dtype=np.int64),
    }
    if labels != "atomic":
        data["energy"] = np.array([[6.0], [8.0]])
        data["find_energy"] = np.float32(1.0)
    if labels != "global":
        data["atom_energy"] = np.array(
            [[1.0, 1.0, 2.0, 2.0], [2.0, 1.0, 2.0, 3.0]]
        ).reshape(2, 4, 1)
        data["find_atom_energy"] = np.float32(1.0)
    if mixed_type:
        data["atype"][1, -1] = 1
        data["real_natoms_vec"] = np.array([[4, 4, 2, 2], [4, 4, 1, 3]], dtype=np.int64)
    return data


@pytest.mark.parametrize(
    "mixed_type,exclude_types,labels",
    [
        (False, [], "global"),
        (True, [], "global"),
        (True, [1], "global"),
        (False, [], "atomic"),
        (True, [1], "both"),
    ],
)
def test_output_statistics(
    mixed_type: bool, exclude_types: list[int], labels: str
) -> None:
    """Atomic labels take priority and global fits respect the retained counts."""
    sample = _sample(mixed_type, labels)
    if exclude_types:
        sample["atom_exclude_types"] = exclude_types
    counts_key = "real_natoms_vec" if mixed_type else "natoms"
    counts = sample[counts_key].copy()

    if labels == "global":
        design = counts[:, 2:].copy()
        design[:, exclude_types] = 0
        # The pseudoinverse also covers the two identical fixed-composition rows.
        expected = np.linalg.pinv(design) @ sample["energy"]
        residual = sample["energy"] - design @ expected
        expected_std = np.full_like(expected, residual.std())
    else:
        rows = [sample["atom_energy"][sample["atype"] == i] for i in range(2)]
        expected = np.array(
            [row.mean(axis=0) for row in rows], dtype=GLOBAL_NP_FLOAT_PRECISION
        )
        expected_std = np.array(
            [row.std(axis=0) for row in rows], dtype=GLOBAL_NP_FLOAT_PRECISION
        )

    expected[exclude_types] = 0
    if labels != "global":
        expected_std[exclude_types] = 0
    bias, std = compute_output_stats([sample], 2, ["energy"])
    np.testing.assert_array_equal(sample[counts_key], counts)
    np.testing.assert_allclose(bias["energy"], expected, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(std["energy"], expected_std, rtol=1e-10, atol=1e-10)


def test_atomic_residuals_across_system_sizes() -> None:
    """Join local spectra by site and preserve neutral rows for absent types."""
    samples = []
    for types, residual in (([0, 2], [1, 2]), ([0, 0, 2], [3, 5, 6])):
        coord = np.arange(3.0 * len(types)).reshape(1, -1, 3)
        samples.append(
            {
                "atype": np.array([types]),
                "coord": coord,
                "atom_dos": coord[..., :2] + np.array(residual)[:, None] * [1, -1],
                "find_atom_dos": True,
            }
        )

    def forward(coord: np.ndarray, *args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
        return {"dos": coord[..., :2]}

    bias, std = compute_output_stats(
        samples, 4, "dos", model_forward=forward, intensive=True, atom_exclude_types=[2]
    )
    np.testing.assert_allclose(bias["dos"], [[3, -3], [0, 0], [0, 0], [0, 0]])
    np.testing.assert_allclose(
        std["dos"], np.repeat([[np.std([1, 3, 5])], [1], [0], [1]], 2, axis=1)
    )


def test_output_stats_cache_depends_on_model_predictions(tmp_path: Path) -> None:
    """Only absolute statistics with equivalent bias constraints are reusable."""
    sample = _sample(True)
    sample["coord"] = np.zeros((2, 4, 3))
    sample["box"] = None
    filename = str(tmp_path / "stat.h5")

    def no_sampling() -> list[dict]:
        pytest.fail("Absolute output statistics must remain reusable")

    counts = sample["real_natoms_vec"][:, 2:]
    labels = sample["energy"].ravel()

    def expected_bias(preset: dict | None, prediction: float = 0.0) -> np.ndarray:
        # Each frame loses four identical atomic predictions. For a fixed
        # type, project the remaining label onto the other count column.
        target = labels - counts.sum(axis=1) * prediction
        if preset is None or preset["energy"] == [None, None]:
            return np.linalg.solve(counts, target)
        fixed = 0 if preset["energy"][0] is not None else 1
        bias = np.empty(2)
        bias[fixed] = np.asarray(preset["energy"][fixed]).item()
        free = counts[:, 1 - fixed]
        remainder = target - counts[:, fixed] * bias[fixed]
        bias[1 - fixed] = (free @ remainder) / (free @ free)
        return bias

    def load(preset: dict | None) -> tuple[dict, dict]:
        return compute_output_stats(
            no_sampling,
            2,
            ["energy"],
            stat_file_path=path,
            preset_bias=preset,
            atom_exclude_types=[],
        )

    def check_absolute(preset: dict | None) -> np.ndarray:
        computed = compute_output_stats(
            [sample], 2, ["energy"], stat_file_path=path, preset_bias=preset
        )
        expected = expected_bias(preset)
        residual = labels - counts @ expected
        bias = computed[0]["energy"]
        np.testing.assert_allclose(bias, expected[:, None])
        np.testing.assert_allclose(
            computed[1]["energy"], np.full((2, 1), residual.std()), atol=1e-14
        )
        for actual, cached in zip(computed, load(preset), strict=True):
            np.testing.assert_array_equal(cached["energy"], actual["energy"])
        return bias

    with open_stat_file(StatFileSpec(filename)) as path:
        preset = {"energy": [None, [0.25]]}
        original = check_absolute(preset)
        fresh_dir = tmp_path / "delta"
        fresh_dir.mkdir()
        fresh_path = DirectoryCache(str(fresh_dir), "a")
        for value in (0.25, 1.5):

            def predict(
                coord: Any, atype: Any, box: Any, **kwargs: Any
            ) -> dict[str, Any]:
                return {"energy": atype[..., None] * 0 + value, "mask": atype * 0 + 1}

            expected = expected_bias(preset, value)
            for target in (path, fresh_path):
                bias, _ = compute_output_stats(
                    [sample],
                    2,
                    ["energy"],
                    stat_file_path=target,
                    model_forward=predict,
                    preset_bias=preset,
                )
                np.testing.assert_allclose(bias["energy"], expected[:, None])
            assert not list(fresh_dir.iterdir())

        # A residual fit must leave the absolute cache intact.
        np.testing.assert_array_equal(load(preset)[0]["energy"], original)

        # Removing, adding or changing a constraint changes the fitted free rows.
        for constraint in (
            None,
            {"energy": [None, [1.5]]},
            {"energy": [[-0.5], None]},
            {"energy": [None, 2.0]},
        ):
            check_absolute(constraint)
        unconstrained = check_absolute({"energy": [None, None]})
        np.testing.assert_array_equal(load(None)[0]["energy"], unconstrained)


@pytest.mark.parametrize("intensive", [True, False])
@pytest.mark.parametrize("per_type", [True, False])
def test_no_retained_frames(intensive: bool, per_type: bool) -> None:
    sample = _sample(True)
    with pytest.raises(RuntimeError, match="no retained frames"):
        compute_output_stats(
            [sample],
            2,
            ["energy"],
            intensive=intensive,
            stats_distinguish_types=per_type,
            atom_exclude_types=[0, 1],
        )


@pytest.mark.parametrize(("intensive", "expected"), [(True, 2.0), (False, -0.5)])
def test_masked_residual(intensive: bool, expected: float) -> None:
    batch = {
        "find_p": 1.0,
        "natoms": np.array([[3, 3, 2, 1]]),
        "atype": np.array([[0, 0, 1]]),
        "coord": np.zeros((1, 9)),
        "box": np.eye(3).reshape(1, 9),
        "p": np.array([[5.0]]),
    }

    def forward(*args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
        return {"p": np.array([[[2.0], [4.0], [0.0]]]), "mask": np.array([[1, 1, 0]])}

    bias, _ = compute_output_stats(
        [batch],
        2,
        ["p"],
        intensive=intensive,
        atom_exclude_types=[1],
        model_forward=forward,
    )
    np.testing.assert_allclose(bias["p"].flatten(), [expected, 0])


@pytest.mark.parametrize(
    "first,second,expected",
    [(False, False, 3.0), (True, False, 3.0), (False, True, 3.0), (True, True, 34.0)],
)
def test_atomic_coverage_of_frame_equations(
    first: bool, second: bool, expected: float
) -> None:
    rows = []
    for i, observed in enumerate((first, second)):
        row = {
            "atype": np.array([[0, 1]]),
            "natoms": np.array([[2, 2, 1, 1]]),
            "energy": np.array([[2.0 + i * 2]]),
            "find_energy": True,
        }
        if observed:
            row["atom_energy"] = np.array([[[10.0], [20.0]]]) + i * 4
            row["find_atom_energy"] = True
        rows.append(row)
    bias, _ = compute_output_stats(rows, 2, "energy")
    assert bias["energy"].sum() == pytest.approx(expected)
