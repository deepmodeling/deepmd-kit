# SPDX-License-Identifier: LGPL-3.0-or-later
"""Verify pooled features and the independent scikit-learn predictor bundle."""

from pathlib import (
    Path,
)
from shutil import (
    copytree,
)

import numpy as np
import pytest

from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.infer import (
    DeepEval,
)
from dpa_adapt import (
    DPAFineTuner,
    DPAPredictor,
    extract_descriptors,
)
from dpa_adapt.data import (
    load_data,
    read_checkpoint_type_map,
)
from dpa_adapt.data.desc_cache import (
    get_per_system_descriptor,
)
from dpa_adapt.finetuner import (
    ensure_per_system_cache,
)


def test_descriptor_pooling_and_predictor(
    pretrained: str,
    systems_npy: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the alias, remapped species and sample standard deviation against NumPy."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert read_checkpoint_type_map(pretrained) == ["O", "H"]
    assert read_checkpoint_type_map(pretrained, "source") == ["H", "O"]
    with DeepEval(pretrained, head="selected") as model:
        reference = BaseModel.deserialize(model.serialize())
    coords = np.zeros((3, 2, 3))
    coords[:, 1, 0] = [1.5, 1.7, 1.8]
    types = np.tile([0, 1], (3, 1))
    # There is exactly one neighbor per atom within the cutoff.
    nlist = np.full((3, 2, 10), -1, dtype=np.int64)
    nlist[:, :, 0] = [1, 0]
    atoms = reference.atomic_model.descriptor(
        coords.reshape(3, 6), types, nlist, mapping=np.tile([0, 1], (3, 1))
    )[0]
    assert atoms.shape == (3, 2, 16)
    assert np.isfinite(atoms).all()
    expected = np.concatenate(
        [
            atoms.mean(axis=1),
            atoms.std(axis=1, ddof=1),
            atoms.max(axis=1),
            atoms.min(axis=1),
        ],
        axis=-1,
    )
    pooling = "mean+std+max+min"
    features = extract_descriptors(
        systems_npy, pretrained, model_branch="source", pooling=pooling
    )
    np.testing.assert_allclose(features, expected, rtol=1e-10, atol=1e-12)

    tuner = DPAFineTuner(
        pretrained, model_branch="source", predictor="ridge", pooling=pooling
    )
    tuner.fit(systems_npy, target_key="gap")
    with pytest.raises(ValueError, match="predictor bundle"):
        DPAPredictor(pretrained)
    with pytest.raises(ValueError, match="predictor bundle"):
        tuner.freeze(str(tmp_path / "predictor.pt"))
    bundle = tuner.freeze(str(tmp_path / "predictor.pth"))
    predicted = DPAPredictor(bundle).predict(systems_npy)
    np.testing.assert_allclose(
        predicted.predictions, tuner.predictor.predict(expected).reshape(-1, 1)
    )


def test_conditioned_descriptor_cache(
    pretrained: str,
    systems_npy: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing set uses the default, and supplied charge states identify the cache."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    root = Path(systems_npy[0])
    first = root / "set.000"
    last = copytree(Path(systems_npy[1]) / "set.000", root / "set.001")
    fp = np.array([[0.0], [2.0], [1.0]])
    ap = np.arange(6, dtype=float).reshape(3, 2)
    for folder, rows in ((first, slice(0, 2)), (last, slice(2, 3))):
        np.save(folder / "fparam.npy", fp[rows])
        np.save(folder / "aparam.npy", ap[rows])
    states = np.array([[1.0, 2.0], [-1.0, 2.0], [0.0, 1.0]])
    np.save(first / "charge_spin.npy", states[:2])
    system = load_data(root)[0]
    inputs = system.data["coords"], system.data["cells"], [1, 0]
    with DeepEval(pretrained, head="first") as model:
        expected = model.eval_descriptor(*inputs, fp, ap, charge_spin=states).mean(
            axis=1
        )
        states[0] = [0.0, 1.0]
        changed = model.eval_descriptor(*inputs, fp, ap, charge_spin=states).mean(
            axis=1
        )
    assert not np.allclose(expected[0], changed[0])

    np.testing.assert_allclose(extract_descriptors(root, pretrained, "first"), expected)
    ensure_per_system_cache([system], pretrained, "first")
    np.testing.assert_allclose(
        get_per_system_descriptor(system, pretrained, "first"), expected
    )
    np.save(first / "charge_spin.npy", states[:2])
    np.testing.assert_allclose(extract_descriptors(root, pretrained, "first"), changed)
    with pytest.raises(FileNotFoundError):
        get_per_system_descriptor(system, pretrained, "first")

    system.data["charge_spin"] = states
    tuner = DPAFineTuner(
        pretrained, model_branch="first", predictor="ridge", fparam_dim=1
    )
    tuner.fit(system, target_key="energy")
    assert tuner.predictor.n_features_in_ == changed.shape[1] + 1
    states[0] = [1.0, 2.0]
    np.testing.assert_allclose(
        extract_descriptors(system, pretrained, "first"), expected
    )
