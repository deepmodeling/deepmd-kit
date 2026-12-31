# SPDX-License-Identifier: LGPL-3.0-or-later

import numpy as np

from deepmd.dpmodel.stats.output import (
    compute_stats_do_not_distinguish_types,
    compute_stats_from_atomic,
    compute_stats_from_redu,
    sampled_fit_rmse,
    sampled_redu_stats,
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
    counts, labels = sampled_redu_stats(
        data,
        ["energy"],
        {"energy": [0]},
        np.array([1, 0]),
        None,
    )
    np.testing.assert_array_equal(counts["energy"], [[1, 0], [2, 0]])
    np.testing.assert_array_equal(labels["energy"], [[3.0], [4.0]])
    atoms = np.array([[2, 0], [0, 0]])
    fitted = np.array([4.0, 0.0])
    assert sampled_fit_rmse(atoms, np.array([4.0, 99.0]), fitted, True) == 0.0
    assert sampled_fit_rmse(atoms, np.array([8.0, 99.0]), fitted, False) == 0.0
