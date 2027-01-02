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
import torch

from deepmd import (
    checkpoint,
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.atomistic.quantities import (
    ModelOutputs,
    QuantitySpec,
)
from dpa_adapt import (
    DPARegressor,
    FittedRegressor,
    extract_descriptors,
)
from dpa_adapt.data import (
    DPADataError,
    load_data,
    read_checkpoint_type_map,
)
from dpa_adapt.descriptors.extraction import (
    pool_descriptors,
)
from tests.integration.dpa_adapt.fixtures.pretrained import pretrained as pretrained
from tests.integration.dpa_adapt.fixtures.pretrained import systems_npy as systems_npy


def test_descriptor_pooling_and_predictor(
    pretrained: str,
    systems_npy: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the alias, remapped species and sample standard deviation against NumPy."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    with pytest.raises(ValueError, match="Select a task"):
        read_checkpoint_type_map(pretrained)
    assert read_checkpoint_type_map(pretrained, "source") == ["H", "O"]
    # There is exactly one neighbor per atom within the cutoff.
    with torch.no_grad():
        descriptor = checkpoint.read(pretrained).restore("selected").get_descriptor()
        coords = torch.zeros((3, 2, 3), dtype=torch.float64)
        coords[:, 1, 0] = coords.new_tensor([1.5, 1.7, 1.8])
        types = torch.tensor([[0, 1]]).repeat(3, 1)
        owners = torch.arange(2).repeat(3, 1)
        nlist = owners.new_full((3, 2, 10), -1)
        nlist[:, :, 0] = owners.flip(1)
        atoms = descriptor(coords.reshape(3, 6), types, nlist, mapping=owners)[
            0
        ].numpy()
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

    padded = load_data(systems_npy[0])[0]
    padded.data["coords"] = np.pad(padded.data["coords"], ((0, 0), (0, 1), (0, 0)))
    padded.data["atom_types"] = np.zeros(3, dtype=np.int64)
    padded.data["real_atom_types"] = np.tile([1, 0, -1], (2, 1))
    np.testing.assert_allclose(
        extract_descriptors(padded, pretrained, model_branch="source", pooling=pooling),
        expected[:2],
        rtol=1e-10,
        atol=1e-12,
    )

    tuner = DPARegressor(
        pretrained, model_branch="source", predictor="ridge", pooling=pooling
    ).fit(systems_npy, target_key="gap")
    with pytest.raises(ValueError, match="predictor bundle"):
        FittedRegressor.load(pretrained)
    for suffix in (".pt", ".pt2", ".json"):
        with pytest.raises(ValueError, match="predictor bundle"):
            tuner.save(str(tmp_path / f"predictor{suffix}"))
    bundle = tuner.save(str(tmp_path / "predictor.pth"))
    predicted = FittedRegressor.load(bundle).predict(systems_npy)
    np.testing.assert_allclose(
        predicted.predictions, tuner.members[0].predict(expected).reshape(-1, 1)
    )


def test_training_source_resolution(pretrained: str, tmp_path: Path) -> None:
    """Only source checkpoints supply descriptors and adaptation weights."""
    prefix = Path(pretrained).with_suffix("")
    deployment = prefix.with_suffix(".pt2")
    deployment.touch()
    assert read_checkpoint_type_map(prefix, "source") == ["H", "O"]
    with pytest.raises(ValueError, match="Unknown task"):
        read_checkpoint_type_map(pretrained, "missing")
    with pytest.raises(ValueError, match=r"\.pt"):
        read_checkpoint_type_map(deployment)
    with pytest.raises(ValueError, match=r"\.pt"):
        extract_descriptors(tmp_path, deployment, cache=False)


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
    with infer.open_session(pretrained, task="first") as model:
        frames = AtomicFrames(
            system.data["coords"],
            np.array([1, 0]),
            cell=system.data["cells"],
            pbc=True,
            conditions={"charge_spin": states},
        )
        expected = model.predict(frames, features=("descriptor",))["descriptor"].mean(
            axis=1
        )
        states[0] = [0.0, 1.0]
        changed = model.predict(frames, features=("descriptor",))["descriptor"].mean(
            axis=1
        )
    assert not np.allclose(expected[0], changed[0])

    monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", "2")
    np.testing.assert_allclose(extract_descriptors(root, pretrained, "first"), expected)
    np.save(first / "charge_spin.npy", states[:2])
    for folder in (first, last):
        (folder / "aparam.npy").unlink()
    np.testing.assert_allclose(extract_descriptors(root, pretrained, "first"), changed)

    system.data["charge_spin"] = states
    tuner = DPARegressor(
        pretrained, model_branch="first", predictor="ridge", fparam_dim=1
    ).fit(system, target_key="energy")
    assert tuner.members[0].n_features_in_ == changed.shape[1] + 1
    unconditioned_head = DPARegressor(
        pretrained, model_branch="first", predictor="ridge", fparam_dim=0
    )
    for condition in ("charge_spin", "fparam", "aparam"):
        with pytest.raises(ValueError, match="condition label"):
            unconditioned_head.fit(system, target_key=condition)
    states[0] = [1.0, 2.0]
    np.testing.assert_allclose(
        extract_descriptors(system, pretrained, "first"), expected
    )


def test_molecular_types(
    pretrained: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare two equal-size molecules with different species to individual calls."""
    from dpa_adapt import (
        check_data,
        convert,
        smiles_to_npy,
    )
    from dpa_adapt.data.systems import (
        load_labels,
    )

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    xyz = np.array([[0, 0, 0], [1.5, 0, 0]], dtype=float)
    atoms = [["H", "O"], ["O", "O"], ["H", "H"]]
    gaps = np.array([123456.123, 123456.124, 0.0])
    result = smiles_to_npy(
        {"atoms": atoms, "coordinates": [xyz] * 3, "target": gaps},
        output_dir=tmp_path / "data",
        property_name="gap",
    )
    output = tmp_path / "reordered"
    convert(
        result.train_systems[0],
        str(output),
        fmt="deepmd/npy",
        type_map=["O", "H"],
        strict=True,
    )
    system = load_data(output)[0]
    rows = np.load(output / "set.000/stru_id.npy").ravel()
    assert system.data["atom_names"] == ["O", "H"]
    assert rows.size == 2
    np.testing.assert_array_equal(load_labels([system], "gap").ravel(), gaps[rows])
    with infer.open_session(pretrained, task="selected") as model:
        expected = [
            model.predict(
                AtomicFrames(
                    xyz[None], np.array([model.type_map.index(a) for a in atoms[i]])
                ),
                features=("descriptor",),
            )["descriptor"].mean(axis=1)
            for i in rows
        ]
    features = extract_descriptors(system, pretrained, "selected")
    np.testing.assert_allclose(features, np.concatenate(expected), atol=1e-12)
    system.data["real_atom_types"] = system.data["real_atom_types"][::-1]
    np.testing.assert_allclose(
        extract_descriptors(system, pretrained, "selected"), features[::-1], atol=1e-12
    )
    assert not check_data(system)
    assert "energies" not in system.data
    assert "forces" not in system.data


def test_mixed_lmdb_order(pretrained: str, tmp_path: Path) -> None:
    from tests.cases.sources.lmdb import (
        water_frame,
        write_lmdb,
    )

    frames = [
        {**water_frame(n, i), "gap": float(i), "frame_mask": i != 1}
        for i, n in enumerate((2, 3, 2))
    ]
    metadata = {"nframes": len(frames), "frame_idx_fmt": "012d", "type_map": ["O", "H"]}
    path = write_lmdb(tmp_path / "mixed.lmdb", metadata, frames)
    model = DPARegressor(pretrained, "source", predictor="ridge").fit(
        path, target_key=["gap", "energy"]
    )
    result = model.evaluate(path)
    np.testing.assert_array_equal(result.labels[:, 0], np.arange(3))
    assert result.n_valid == {"gap": 2, "energy": 2}
    expected = [
        model.predict(
            write_lmdb(tmp_path / f"row-{i}.lmdb", {**metadata, "nframes": 1}, [frame])
        ).predictions
        for i, frame in enumerate(frames)
    ]
    np.testing.assert_allclose(result.predictions, np.concatenate(expected))


@pytest.mark.cpu_ci
def test_pool_only_valid_atoms() -> None:
    values = np.array([[2.0], [100], [4], [-2], [0]])
    mask = np.array([True, False, True, True, False])
    result = ModelOutputs(
        {"descriptor": values},
        {"descriptor": QuantitySpec(("atom", 1))},
        {"descriptor": mask},
        slot_offsets=np.array([0, 3, 5]),
    )
    expected = [[3, np.sqrt(2), 4, 2], [-2, 0, -2, -2]]
    np.testing.assert_allclose(pool_descriptors(result, "mean+std+max+min"), expected)
    np.testing.assert_allclose(pool_descriptors(result, "sum"), [[6], [-2]])
    mask[3] = False
    with pytest.raises(DPADataError, match="valid descriptor"):
        pool_descriptors(result, "mean")
