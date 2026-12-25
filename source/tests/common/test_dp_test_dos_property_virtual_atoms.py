# SPDX-License-Identifier: LGPL-3.0-or-later
"""Virtual padding atoms must not enter dp test DOS and property metrics."""

from types import (
    SimpleNamespace,
)

import numpy as np
import pytest

from deepmd.infer.model_test.base import (
    ChunkContext,
)
from deepmd.infer.model_test.dos import (
    DosTester,
)
from deepmd.infer.model_test.property import (
    PropertyTester,
)

# Two real atoms and two virtual atoms in frame 0, three real atoms in frame 1.
TYPES = np.array([[0, 1, -1, -1], [1, 0, 1, -1]])
NDIM = 2


class _Evaluator:
    """Controlled atomic outputs that are zero on virtual atoms."""

    numb_dos = NDIM
    task_dim = NDIM

    def get_dim_fparam(self):
        return 0

    def get_dim_aparam(self):
        return 0

    def get_var_name(self):
        return "foo"

    def eval(self, coord, box, atype, atomic=False, **kwargs):
        atom = np.where(atype >= 0, 1.0, 0.0)[..., None] * np.ones(NDIM)
        nframes = len(coord)
        return atom.sum(axis=1), atom.reshape(nframes, -1)


def _labels(global_key, atom_key):
    nframes, natoms = TYPES.shape
    real = (TYPES >= 0)[..., None]
    # Every real atom is off by one in every component; padding rows match.
    atom_label = np.where(real, 2.0, 0.0) * np.ones(NDIM)
    return {
        "type": TYPES,
        "box": np.tile(np.eye(3).reshape(1, 9), (nframes, 1)),
        "coord": np.zeros((nframes, natoms * 3)),
        global_key: atom_label.sum(axis=1),
        atom_key: atom_label.reshape(nframes, -1),
    }


def _evaluate(tester_cls, global_key, atom_key):
    tester = tester_cls(_Evaluator(), atomic=True)
    return tester.evaluate_chunk(
        SimpleNamespace(mixed_type=True, pbc=False),
        _labels(global_key, atom_key),
        ChunkContext("padding", None, False, 0),
    )


def test_dos_per_atom_metrics_count_only_real_atoms() -> None:
    errors = _evaluate(DosTester, "dos", "atom_dos")
    # The global DOS is off by the number of real atoms of each frame, so the
    # per-atom error is exactly one in every frame.
    assert errors["mae_dosa"][0] == pytest.approx(1.0)
    assert errors["rmse_dosa"][0] == pytest.approx(1.0)
    assert errors["mae_ados"][0] == pytest.approx(1.0)
    assert errors["rmse_ados"][0] == pytest.approx(1.0)
    assert errors["mae_ados"][1] == 5 * NDIM


def test_property_atomic_metrics_count_only_real_atoms() -> None:
    errors = _evaluate(PropertyTester, "foo", "atom_foo")
    assert errors["mae_aproperty"][0] == pytest.approx(1.0)
    assert errors["rmse_aproperty"][0] == pytest.approx(1.0)
    assert errors["mae_aproperty"][1] == 5 * NDIM
