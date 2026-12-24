# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tensor ``dp test`` must evaluate mixed-type frames with their own types."""

from types import (
    SimpleNamespace,
)

import numpy as np
import pytest

from deepmd.infer.model_test.base import (
    ChunkContext,
)
from deepmd.infer.model_test.tensor import (
    DipoleTester,
)


class _Evaluator:
    """Atomic dipoles that depend on the atom type, zero for unselected types."""

    def __init__(self, sel_type):
        self.sel_type = sel_type

    def get_sel_type(self):
        return self.sel_type

    def eval(self, coord, box, atype, mixed_type=False):
        if np.ndim(atype) == 2 and not mixed_type:
            raise AssertionError("per-frame atom types require mixed_type=True")
        nframes = len(coord)
        atype = np.broadcast_to(atype, (nframes, coord.shape[1] // 3))
        atom_dipole = np.where(np.isin(atype, self.sel_type), atype + 1.0, 0.0)[
            ..., None
        ] * np.array([1.0, 2.0, 3.0])
        return atom_dipole.reshape(nframes, -1)


def _labels(types, evaluator, atomic):
    types = np.asarray(types)
    nframes, natoms = types.shape
    atom_dipole = evaluator.eval(
        np.zeros((nframes, natoms * 3)), None, types, mixed_type=True
    )
    labels = {
        "type": types,
        "box": np.tile(np.eye(3).reshape(1, 9), (nframes, 1)),
        "coord": np.zeros((nframes, natoms * 3)),
    }
    if atomic:
        labels["atom_dipole"] = atom_dipole
    else:
        labels["dipole"] = atom_dipole.reshape(nframes, natoms, 3).sum(axis=1)
    return labels


def _evaluate(types, sel_type, atomic=False):
    evaluator = _Evaluator(sel_type)
    tester = DipoleTester(evaluator, atomic=atomic)
    data = SimpleNamespace(mixed_type=True, pbc=False)
    return tester.evaluate_chunk(
        data, _labels(types, evaluator, atomic), ChunkContext("mixed", None, False, 0)
    )


def test_global_dipole_uses_the_types_of_every_frame() -> None:
    errors = _evaluate([[0, 0, 1], [1, 1, 0]], sel_type=[0, 1])
    assert errors["rmse"][0] == pytest.approx(0.0)
    assert errors["rmse_n"][0] == pytest.approx(0.0)


def test_global_dipole_normalizes_each_frame_by_its_selected_atoms() -> None:
    types = np.array([[0, 0, 1], [0, 1, 1]])
    evaluator = _Evaluator([0])
    tester = DipoleTester(evaluator, atomic=False)
    labels = _labels(types, evaluator, atomic=False)
    labels["dipole"] = labels["dipole"] + np.array([[2.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    errors = tester.evaluate_chunk(
        SimpleNamespace(mixed_type=True, pbc=False),
        labels,
        ChunkContext("mixed", None, False, 0),
    )
    # Frame 0 has two selected atoms, frame 1 has one.
    expected_n = np.sqrt(((2.0 / 2) ** 2 + (2.0 / 1) ** 2) / 6)
    expected_sqrtn = np.sqrt((2.0**2 / 2 + 2.0**2 / 1) / 6)
    assert errors["rmse"][0] == pytest.approx(np.sqrt(8.0 / 6))
    assert errors["rmse_n"][0] == pytest.approx(expected_n)
    assert errors["rmse_sqrtn"][0] == pytest.approx(expected_sqrtn)


def test_atomic_dipole_uses_the_types_of_every_frame() -> None:
    errors = _evaluate([[0, 1, 1], [1, 0, 1]], sel_type=[0], atomic=True)
    assert errors["rmse"][0] == pytest.approx(0.0)


def test_atomic_dipole_rejects_varying_selected_atom_counts() -> None:
    with pytest.raises(ValueError, match="same number of selected atoms"):
        _evaluate([[0, 0, 1], [0, 1, 1]], sel_type=[0], atomic=True)


class _GuardedEvaluator(_Evaluator):
    """Rejects moved selected atoms at inference, as the TF backend does."""

    def eval(self, coord, box, atype, mixed_type=False):
        sel_mask = np.isin(atype, self.sel_type)
        if np.any(sel_mask != sel_mask[:1]):
            raise NotImplementedError("selected atoms sit at different positions")
        return super().eval(coord, box, atype, mixed_type=mixed_type)


def test_atomic_dipole_checks_selected_counts_before_inference() -> None:
    types = np.array([[0, 0, 1], [0, 1, 1]])
    evaluator = _GuardedEvaluator([0])
    tester = DipoleTester(evaluator, atomic=True)
    labels = _labels(types, _Evaluator([0]), atomic=True)
    with pytest.raises(ValueError, match="same number of selected atoms"):
        tester.evaluate_chunk(
            SimpleNamespace(mixed_type=True, pbc=False),
            labels,
            ChunkContext("mixed", None, False, 0),
        )


class _ChunkedData:
    """A mixed-type system that yields one frame per test chunk."""

    mixed_type = True
    pbc = False

    def __init__(self, labels):
        self.labels = labels

    def add(self, *args, **kwargs):
        pass

    def iter_test(self, chunk_atoms, numb_test):
        for ii in range(len(self.labels["type"])):
            yield {key: value[ii : ii + 1] for key, value in self.labels.items()}


def _run_chunked(types, sel_type):
    evaluator = _Evaluator(sel_type)
    tester = DipoleTester(evaluator, atomic=True)
    data = _ChunkedData(_labels(np.asarray(types), evaluator, atomic=True))
    return tester, data


def test_atomic_dipole_rejects_varying_counts_across_chunks() -> None:
    tester, data = _run_chunked([[0, 0, 1], [0, 1, 1]], sel_type=[0])
    with pytest.raises(ValueError, match="same number of selected atoms"):
        tester.run(data, "mixed", np.inf, None)


def test_atomic_dipole_resets_the_count_for_the_next_system() -> None:
    tester, data = _run_chunked([[0, 1, 1], [1, 0, 1]], sel_type=[0])
    assert tester.run(data, "first", np.inf, None)["rmse"][0] == pytest.approx(0.0)
    _, other = _run_chunked([[0, 0, 1], [1, 0, 0]], sel_type=[0])
    assert tester.run(other, "second", np.inf, None)["rmse"][0] == pytest.approx(0.0)


def _write_mixed_system(root) -> None:
    """Write a mixed-type system as described in ``doc/data/system.md``."""
    # type.raw holds placeholder types; real_atom_types.npy holds the real ones.
    np.savetxt(root / "type.raw", np.zeros(2, dtype=np.int32), fmt="%d")
    (root / "type_map.raw").write_text("O\nH\n")
    set_dir = root / "set.000"
    set_dir.mkdir()
    np.save(set_dir / "coord.npy", np.zeros((2, 6)))
    np.save(set_dir / "box.npy", np.tile(np.eye(3).reshape(1, 9), (2, 1)))
    np.save(set_dir / "real_atom_types.npy", np.array([[0, 1], [1, 0]]))
    # Full-width atomic labels, zero for the unselected atom of each frame.
    np.save(
        set_dir / "atom_dipole.npy",
        np.array([[0.0, 0.0, 0.0, 2.0, 4.0, 6.0], [2.0, 4.0, 6.0, 0.0, 0.0, 0.0]]),
    )


@pytest.mark.parametrize("chunk_atoms", ["2", "4"])
def test_atomic_dipole_through_the_data_loader(
    tmp_path, monkeypatch, chunk_atoms
) -> None:
    """Real loader: one frame per chunk, then both frames in one chunk."""
    from deepmd.utils.data import (
        DeepmdData,
    )

    _write_mixed_system(tmp_path)
    monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", chunk_atoms)
    data = DeepmdData(str(tmp_path), set_prefix="set", shuffle_test=False)
    assert data.mixed_type
    tester = DipoleTester(_Evaluator([1]), atomic=True)
    errors = tester.run(data, "mixed", np.inf, None)
    assert errors["rmse"] == (pytest.approx(0.0), 6)
