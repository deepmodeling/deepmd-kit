# SPDX-License-Identifier: LGPL-3.0-or-later
"""Cross-backend consistency tests for output statistics and their cache."""

from collections.abc import (
    Callable,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import h5py
import numpy as np
import pytest

from deepmd.dpmodel.stats.bias import (
    compute_output_stats,
)
from deepmd.utils.path import (
    DPPath,
)

from ..common import (
    INSTALLED_PD,
    INSTALLED_PT,
)

if INSTALLED_PT:
    from deepmd.pt.utils.stat import compute_output_stats as compute_output_stats_pt
    from deepmd.pt.utils.utils import to_numpy_array as to_numpy_array_pt
    from deepmd.pt_expt.runtime.tensor import (
        to_torch_tensor,
    )
if INSTALLED_PD:
    from deepmd.pd.utils.stat import compute_output_stats as compute_output_stats_pd
    from deepmd.pd.utils.utils import to_numpy_array as to_numpy_array_pd
    from deepmd.pd.utils.utils import (
        to_paddle_tensor,
    )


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


def _backend(backend: str, sample: dict) -> tuple[Callable, Callable, dict]:
    if backend == "dp":
        return compute_output_stats, np.asarray, sample
    if backend == "pt":
        data = {key: to_torch_tensor(value) for key, value in sample.items()}
        return compute_output_stats_pt, to_numpy_array_pt, data
    data = {key: to_paddle_tensor(value) for key, value in sample.items()}
    return compute_output_stats_pd, to_numpy_array_pd, data


@pytest.mark.parametrize("mixed_type", [False, True])
@pytest.mark.parametrize("exclude_types", [[], [1]])
@pytest.mark.parametrize("labels", ["global", "atomic", "both"])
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
        expected = np.array([row.mean(axis=0) for row in rows])
        expected_std = np.array([row.std(axis=0) for row in rows])

    bias, std = compute_output_stats([sample], 2, ["energy"])
    np.testing.assert_array_equal(sample[counts_key], counts)
    np.testing.assert_allclose(bias["energy"], expected, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(std["energy"], expected_std, rtol=1e-10, atol=1e-10)

    for name, installed in (("pt", INSTALLED_PT), ("pd", INSTALLED_PD)):
        if installed:
            compute, as_numpy, data = _backend(name, sample)
            result = compute([data], 2, ["energy"])
            np.testing.assert_array_equal(as_numpy(data[counts_key]), counts)
            for actual, reference in zip(result, (bias, std), strict=True):
                np.testing.assert_allclose(
                    as_numpy(actual["energy"]),
                    reference["energy"],
                    rtol=1e-10,
                    atol=1e-10,
                    err_msg=name,
                )


@pytest.mark.parametrize("backend", ["dp", "pt", "pd"])
def test_output_stats_cache_depends_on_model_predictions(
    tmp_path: Path, backend: str
) -> None:
    """Only absolute statistics with equivalent bias constraints are reusable."""
    if backend == "pt" and not INSTALLED_PT:
        pytest.skip("PyTorch is not installed")
    if backend == "pd" and not INSTALLED_PD:
        pytest.skip("PaddlePaddle is not installed")
    sample = _sample(True)
    sample["coord"] = np.zeros((2, 4, 3))
    sample["box"] = None
    compute, as_numpy, data = _backend(backend, sample)
    filename = str(tmp_path / "stat.h5")
    with h5py.File(filename, "w"):
        pass
    path = DPPath(filename, "a")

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
        return compute(
            no_sampling,
            2,
            ["energy"],
            stat_file_path=path,
            preset_bias=preset,
            atom_exclude_types=[],
        )

    def check_absolute(preset: dict | None) -> np.ndarray:
        computed = compute(
            [data], 2, ["energy"], stat_file_path=path, preset_bias=preset
        )
        expected = expected_bias(preset)
        residual = labels - counts @ expected
        bias = as_numpy(computed[0]["energy"])
        np.testing.assert_allclose(bias, expected[:, None])
        np.testing.assert_allclose(
            as_numpy(computed[1]["energy"]), np.full((2, 1), residual.std()), atol=1e-14
        )
        for actual, cached in zip(computed, load(preset), strict=True):
            np.testing.assert_array_equal(
                as_numpy(cached["energy"]), as_numpy(actual["energy"])
            )
        return bias

    preset = {"energy": [None, [0.25]]}
    original = check_absolute(preset)
    fresh_dir = tmp_path / "delta"
    fresh_dir.mkdir()
    fresh_path = DPPath(str(fresh_dir), "a")
    for value in (0.25, 1.5):

        def predict(coord: Any, atype: Any, box: Any, **kwargs: Any) -> dict[str, Any]:
            return {"energy": atype[..., None] * 0 + value, "mask": atype * 0 + 1}

        expected = expected_bias(preset, value)
        for target in (path, fresh_path):
            bias, _ = compute(
                [data],
                2,
                ["energy"],
                stat_file_path=target,
                model_forward=predict,
                preset_bias=preset,
            )
            np.testing.assert_allclose(as_numpy(bias["energy"]), expected[:, None])
        assert not list(fresh_dir.iterdir())

    # A residual fit must leave the absolute cache intact.
    np.testing.assert_array_equal(as_numpy(load(preset)[0]["energy"]), original)

    # Removing, adding or changing a constraint changes the fitted free rows.
    for constraint in (
        None,
        {"energy": [None, [1.5]]},
        {"energy": [[-0.5], None]},
        {"energy": [None, 2.0]},
        {"energy": [None, [2.0]]},
        {"energy": [None, None]},
        None,
    ):
        check_absolute(constraint)


@pytest.mark.parametrize("intensive", [True, False])
def test_no_retained_frames(intensive: bool) -> None:
    sample = _sample(True)
    with pytest.raises(RuntimeError, match="no retained frames"):
        compute_output_stats(
            [sample],
            2,
            ["energy"],
            intensive=intensive,
            stats_distinguish_types=False,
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
