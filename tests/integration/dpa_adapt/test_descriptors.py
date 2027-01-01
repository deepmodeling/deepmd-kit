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
    descriptor_key,
    descriptor_path,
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

    tuner = DPAFineTuner(
        pretrained, model_branch="source", predictor="ridge", pooling=pooling
    )
    tuner.fit(systems_npy, target_key="gap")
    with pytest.raises(ValueError, match="predictor bundle"):
        DPAPredictor(pretrained)
    for suffix in (".pt", ".pte", ".pt2", ".dp", ".yaml", ".yml"):
        with pytest.raises(ValueError, match="predictor bundle"):
            tuner.freeze(str(tmp_path / f"predictor{suffix}"))
    bundle = tuner.freeze(str(tmp_path / "predictor.pth"))
    predicted = DPAPredictor(bundle).predict(systems_npy)
    np.testing.assert_allclose(
        predicted.predictions, tuner.predictor.predict(expected).reshape(-1, 1)
    )


def test_training_source_resolution(
    pretrained: str,
    systems_npy: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the selected task contributes to deployment and training records."""
    import json

    from deepmd.dpmodel.serialization import (
        save_dp_model,
    )
    from deepmd.execution.programs.archive import (
        read_archive,
        write_pt2_entries,
    )
    from deepmd.export.checkpoint import (
        export_checkpoint,
    )
    from dpa_adapt.training import (
        load_pretrained,
        resolve_pretrained,
    )

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    pooling = "mean+std+max+min"
    expected = extract_descriptors(
        systems_npy, pretrained, model_branch="source", pooling=pooling
    )
    pte_path = tmp_path / "exported.pte"
    export_checkpoint(pretrained, output=str(pte_path), head="selected")
    np.testing.assert_allclose(
        extract_descriptors(systems_npy, str(pte_path), pooling=pooling),
        expected,
        rtol=1e-10,
        atol=1e-12,
    )
    # Training source inspection reads metadata without an executable program.
    records = read_archive(str(pte_path))
    pt2_path = tmp_path / "record.pt2"
    write_pt2_entries(
        str(pt2_path),
        {
            "metadata.json": json.dumps(records.metadata),
            "model_def_script.json": json.dumps(records.model_def_script or {}),
            "model.json": records.model_json.decode(),
        },
        {},
    )
    dp_path = tmp_path / "portable.dp"
    save_dp_model(str(dp_path), records.model_record())
    coexisting_dp = Path(pretrained).with_suffix(".dp")
    coexisting_dp.write_bytes(dp_path.read_bytes())

    assert read_checkpoint_type_map(Path(pretrained).with_suffix("")) == ["O", "H"]
    assert read_checkpoint_type_map(Path(pretrained).with_suffix(""), "source") == [
        "H",
        "O",
    ]
    for archive_path in (pte_path, pt2_path):
        assert read_checkpoint_type_map(archive_path) == ["H", "O"]
        assert read_checkpoint_type_map(archive_path.with_suffix("")) == ["H", "O"]
        assert read_checkpoint_type_map(str(archive_path), "Default") == ["H", "O"]
        with pytest.raises(ValueError, match="Unknown task"):
            read_checkpoint_type_map(str(archive_path), "source")
    with pytest.raises(ValueError, match="Unknown task"):
        read_checkpoint_type_map(pretrained, "missing")
    for unsupported in (dp_path, tmp_path / "portable.yaml"):
        with pytest.raises(ValueError, match=r"Unsupported model file.*\.pt"):
            read_checkpoint_type_map(unsupported)
    with pytest.raises(FileNotFoundError, match=r"No model found"):
        read_checkpoint_type_map(dp_path.with_suffix(""))
    ambiguous = Path(pretrained).with_suffix(".pte")
    ambiguous.write_bytes(pte_path.read_bytes())
    with pytest.raises(ValueError, match="Ambiguous model prefix"):
        read_checkpoint_type_map(Path(pretrained).with_suffix(""))
    ambiguous.unlink()

    with pytest.raises(NotImplementedError, match="feature extraction"):
        extract_descriptors(systems_npy, str(dp_path), cache=False)
    for source_path, branch in (
        (Path(pretrained).with_suffix(""), "source"),
        (pte_path, None),
        (pt2_path, None),
    ):
        _, params, _ = load_pretrained(resolve_pretrained(str(source_path)), branch)
        assert params["type_map"] == ["H", "O"]
    with pytest.raises(ValueError, match=r"\.pt, \.pt2 or \.pte"):
        load_pretrained(resolve_pretrained(str(dp_path)), None)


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

    monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", "2")
    np.testing.assert_allclose(extract_descriptors(root, pretrained, "first"), expected)
    key = descriptor_key(pretrained, "first")
    np.testing.assert_allclose(np.load(descriptor_path(system, key)), expected)
    np.save(first / "charge_spin.npy", states[:2])
    assert not descriptor_path(system, key).exists()
    np.testing.assert_allclose(extract_descriptors(root, pretrained, "first"), changed)

    system.data["charge_spin"] = states
    tuner = DPAFineTuner(
        pretrained, model_branch="first", predictor="ridge", fparam_dim=1
    )
    tuner.fit(system, target_key="energy")
    assert tuner.predictor.n_features_in_ == changed.shape[1] + 1
    unconditioned_head = DPAFineTuner(
        pretrained, model_branch="first", predictor="ridge", fparam_dim=0
    )
    for condition in ("charge_spin", "fparam", "aparam"):
        with pytest.raises(ValueError, match="selected model condition"):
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
    from dpa_adapt.data.loader import (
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
    with DeepEval(pretrained, head="selected") as model:
        expected = [
            model.eval_descriptor(
                xyz[None], None, [model.get_type_map().index(a) for a in atoms[i]]
            ).mean(axis=1)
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
