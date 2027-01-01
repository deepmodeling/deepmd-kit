# SPDX-License-Identifier: LGPL-3.0-or-later
"""Effective frame and atom selections for real and magnetic forces."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd import (
    infer,
)
from deepmd.metrics.reduction import (
    merge_weighted_errors,
)
from deepmd.metrics.validation import (
    SPIN_FULL_VALIDATION_PROFILE,
)
from deepmd.structures import (
    AtomicFrames,
)

from ...cases.data.columns import (
    write_system,
)
from ...cases.models.native_spin import (
    build_response_model,
)


def test_spin_force_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Independent missing labels, padding and spin masks survive uneven chunks."""
    types = np.array([[0, -1, 1], [1, 0, 0], [0, 1, -1]])
    coords = np.tile([[0.0, 0, 0], [1.2, 0, 0], [0, 1.4, 0]], (len(types), 1, 1))
    moments = np.ones_like(coords)
    valid = types >= 0
    magnetic = types == 0
    frames = AtomicFrames(coords, types, conditions={"spin": moments})
    with infer.open_session(build_response_model(seed=8)) as session:
        outputs = session.predict(frames, outputs=("force", "force_mag"))
        delta = (
            np.arange(types.size * 3, dtype=np.float64).reshape(*types.shape, 3) / 10
            + 1
        )
        available = {"force": [True, False, True], "force_mag": [False, True, True]}
        sets = []
        for i in range(len(types)):
            data = {
                "coord": coords[i : i + 1],
                "real_atom_types": types[i : i + 1],
                "spin": moments[i : i + 1],
            }
            for key in available:
                if available[key][i]:
                    data[key] = outputs[key][i : i + 1] + delta[i : i + 1]
            sets.append(data)
        write_system(tmp_path, types[0], sets)
        (tmp_path / "nopbc").touch()
        for budget in ("3", "1000"):
            monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", budget)
            metrics = infer.evaluate_dataset(
                session, tmp_path, detail_file=tmp_path / "spin"
            ).metrics
            for suffix, key, mask in (
                ("fr", "force", valid),
                ("fm", "force_mag", magnetic),
            ):
                selected = mask & np.asarray(available[key])[:, None]
                expected = delta[selected]
                assert metrics[f"mae_{suffix}"].weight == expected.size
                assert metrics[f"mae_{suffix}"].value == pytest.approx(expected.mean())
                assert metrics[f"rmse_{suffix}"].value == pytest.approx(
                    np.sqrt((expected**2).mean())
                )
                rows = np.loadtxt(tmp_path / f"spin.{suffix}.out")
                np.testing.assert_equal(rows[:, 4], mask.ravel())
                np.testing.assert_equal(rows[:, 5], selected.ravel())
                np.testing.assert_allclose(
                    rows[:, -3:], outputs[key].reshape(-1, 3), atol=1e-10
                )


def test_spin_fixed_types_without_magnetic_sites() -> None:
    """Identical type rows omit magnetic errors on excluded sites."""
    result = SPIN_FULL_VALIDATION_PROFILE.compute_system_metrics(
        {
            "force": np.ones((2, 2, 3)),
            "force_mag": np.ones((2, 2, 3)),
            "mask_mag": np.array([[False, True], [False, True]]),
        },
        {
            "type": np.array([[1, -1], [1, -1]]),
            "force": np.zeros((2, 2, 3)),
            "force_mag": np.zeros((2, 2, 3)),
            "find_force": True,
            "find_force_mag": True,
        },
        has_pbc=False,
    )
    assert merge_weighted_errors([result]) == {"mae_fr": (1, 6), "rmse_fr": (1, 6)}


def test_spin_missing_magnetic_arrays_still_raises() -> None:
    """A requested magnetic metric needs both arrays and the model mask."""
    with pytest.raises(RuntimeError, match="magnetic force arrays and mask"):
        SPIN_FULL_VALIDATION_PROFILE.compute_system_metrics(
            {"force": np.zeros((1, 6))},
            {"type": np.array([[0, -1]]), "find_force_mag": 1.0},
            has_pbc=False,
        )
