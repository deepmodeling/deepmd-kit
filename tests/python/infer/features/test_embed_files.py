# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
from pathlib import (
    Path,
)
from unittest import (
    mock,
)

import h5py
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
from deepmd.cli.main import (
    main,
)
from deepmd.dpmodel import (
    build,
)
from tests.cases.sources.lmdb import (
    training_array,
    water_frame,
    write_lmdb,
)
from tests.cases.sources.npy import (
    write_system,
)
from tests.cases.training.config import (
    normalize_model,
)
from tests.python.infer.features.conditions import (
    _APARAM,
    _ATYPES,
    _CELLS,
    _CHARGE_SPIN,
    _COORDS,
    _DPA4_CONFIG,
    _FEATURES,
    _FPARAM,
    _SE_A_DESCRIPTOR,
    _assert_embeddings_close,
)
from tests.python.infer.features.conditions import dpa4_checkpoint as dpa4_checkpoint
from tests.support.checkpoint.writing import (
    _save_pt_checkpoint,
)


@pytest.mark.usefixtures("isolated_logging")
def test_feature_files_preserve_inputs(dpa4_checkpoint: Path, tmp_path: Path) -> None:
    """Feature files cannot replace the input manifest or any source column."""
    path = tmp_path / "sample"
    write_system(
        path,
        _ATYPES[0],
        [{"coord": _COORDS[:1].reshape(1, -1), "box": _CELLS[:1]}],
    )
    manifest = tmp_path / "systems.txt"
    manifest.write_text(f"{path}\n")
    with pytest.raises(ValueError, match=r"\.pt"):
        main(["embed", "-m", "model.pt2", "-f", str(manifest)])
    options = ["-m", str(dpa4_checkpoint), "-f", str(manifest)]
    for source in (manifest, path / "set.000" / "coord.npy"):
        original = source.read_bytes()
        target = tmp_path / f"{source.name}.hdf5"
        target.hardlink_to(source)
        with pytest.raises(ValueError, match="conflicts with input"):
            main(["embed", *options, "-o", str(target)])
        assert target.samefile(source)
        assert source.read_bytes() == original


@pytest.mark.usefixtures("isolated_logging")
def test_dpa4_command_reads_the_conditions_of_the_system(
    dpa4_checkpoint: Path, tmp_path: Path
) -> None:
    """Embedding extraction uses each system's own conditions.

    Two mixed-type systems pad their second frame with a virtual atom. One
    stores the frame and atomic parameters and the charge state of every
    frame; the other stores the atomic parameters alone and so takes the
    default frame parameter and charge state of the model. For each, the
    command writes the embeddings that the Python interface returns for the
    same inputs, and the types of the virtual atoms.
    """
    nframes, natoms = _ATYPES.shape
    stored = {
        "conditioned": {"fparam": _FPARAM, "charge_spin": _CHARGE_SPIN},
        "defaults": {},
    }
    systems = tmp_path / "systems"
    for name, conditions in stored.items():
        system = systems / name / "sample"
        set_dir = system / "set.000"
        set_dir.mkdir(parents=True)
        np.savetxt(system / "type.raw", np.zeros(natoms, dtype=int), fmt="%d")
        (system / "type_map.raw").write_text("\n".join(_DPA4_CONFIG["type_map"]) + "\n")
        arrays = {
            "coord": _COORDS.reshape(nframes, -1),
            "box": _CELLS,
            "real_atom_types": _ATYPES,
            "aparam": _APARAM.reshape(nframes, -1),
            **conditions,
        }
        for key, value in arrays.items():
            np.save(set_dir / f"{key}.npy", value)
    output = tmp_path / "embedding.hdf5"
    path = str(dpa4_checkpoint)
    options = ["-m", path, "--dtype", "fp64"]
    with mock.patch.object(torch, "load", wraps=torch.load) as load:
        main(["embed", *options, "-s", str(systems), "-o", str(output)])
    load.assert_called_once()
    written = {}
    with infer.open_session(path) as session, h5py.File(output, "r") as stream:
        assert set(stream) == {"sample", "sample_1"}
        assert stream.attrs["dtype"] == "fp64"
        assert tuple(stream.attrs["type_map"]) == ("O", "H")
        for group in stream.values():
            name = Path(group.attrs["system"]).parent.name
            np.testing.assert_array_equal(group["atom_types"][:], _ATYPES)
            written[name] = tuple(group[key][:] for key in _FEATURES)
            assert group.attrs["layout"] == "dense"
            assert group.attrs["nframes"] == nframes
            np.testing.assert_array_equal(group["frame"][:], [0, 1])
            np.testing.assert_array_equal(
                group["structural_feature_contributors"][:], _ATYPES == 0
            )
            frames = AtomicFrames(
                _COORDS,
                _ATYPES,
                pbc=True,
                cell=_CELLS.reshape(-1, 3, 3),
                conditions={"aparam": _APARAM, **stored[name]},
            )
            expected = session.predict(frames, features=_FEATURES)
            _assert_embeddings_close(
                written[name],
                tuple(expected[key] for key in _FEATURES),
                rtol=1e-12,
                atol=1e-12,
            )
    # The conditions the first system stores move its embeddings away from
    # those of the defaults.
    conditioned, defaults = written["conditioned"][1], written["defaults"][1]
    assert np.abs(conditioned - defaults).max() > 1e-2 * np.abs(defaults).max()


@pytest.mark.usefixtures("isolated_logging")
def test_lmdb_feature_groups(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve original frame keys, vacancies and exclusions across windows."""
    params = normalize_model(
        {
            "type_map": ["O", "H"],
            "descriptor": _SE_A_DESCRIPTOR,
            "atom_exclude_types": [1],
            "fitting_net": {"neuron": [8], "precision": "float64", "seed": 1},
        }
    )
    model = build(copy.deepcopy(params)).eval()
    checkpoint = tmp_path / "model.pt"
    params["model_branch_alias"] = ["H2O"]
    _save_pt_checkpoint({"water": model}, {"model_dict": {"water": params}}, checkpoint)

    # The database numbers H before O. Its second system interrupts the first.
    types = [np.array([1, 1, 1]), np.array([0, 1]), np.array([1, -1, 0, 1])]
    records = []
    for i, row in enumerate(types):
        record = water_frame(len(row), seed=i)
        records.append(
            {
                "atom_types": training_array(row),
                "coords": record["coords"],
                "cells": record["cells"],
                "frame_mask": int(i != 1),
            }
        )
    meta = {"nframes": 3, "frame_idx_fmt": "012d", "type_map": ["H", "O"]}
    systems = {"frame_system_ids": [7, 3, 7]}
    indexed = write_lmdb(
        tmp_path / "indexed.lmdb",
        {**meta, **systems, "frame_nlocs": [3, 2, 4]},
        records,
    )
    unindexed = write_lmdb(tmp_path / "unindexed.lmdb", {**meta, **systems}, records)
    unknown = write_lmdb(tmp_path / "unknown.lmdb", meta, records)
    manifest = tmp_path / "sources.txt"
    sources = (indexed, unindexed, unknown, indexed)
    manifest.write_text("\n".join(sources))
    output = tmp_path / "features.h5"
    monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", "12")
    main(
        [
            "embed",
            "-m",
            str(checkpoint),
            "--task",
            "h2o",
            "-f",
            str(manifest),
            "-o",
            str(output),
            "--dtype",
            "native",
        ]
    )
    with h5py.File(output) as stream:
        assert stream.attrs["task"] == "water"
        assert tuple(stream.attrs["sources"]) == sources
        assert stream.attrs["dtype"] == "native"
        groups = {
            (g.attrs["source_index"], g.attrs["system_id"]): g for g in stream.values()
        }
        assert len(groups) == len(stream) == 7
        np.testing.assert_array_equal(groups[2, -1]["frame"][:], [0, 1, 2])
        np.testing.assert_array_equal(groups[2, -1]["slot_offsets"][:], [0, 3, 5, 9])
        for source in (0, 1, 3):
            group = groups[source, 7]
            assert group.attrs["layout"] == "packed"
            np.testing.assert_array_equal(group["frame"][:], [0, 2])
            np.testing.assert_array_equal(group["slot_offsets"][:], [0, 3, 7])
            np.testing.assert_array_equal(groups[source, 3]["frame"][:], [1])
            np.testing.assert_array_equal(groups[source, 3]["slot_offsets"][:], [0, 2])
            mapped = np.array([0, 0, 0, 0, -1, 1, 0])
            np.testing.assert_array_equal(group["atom_types"][:], mapped)
            np.testing.assert_array_equal(group["atomic_feature_valid"][:], mapped >= 0)
            np.testing.assert_array_equal(
                group["structural_feature_contributors"][:], mapped == 0
            )
            atomic = group["atomic_feature"][:]
            assert atomic.dtype == np.float64
            assert np.any(atomic[5] != 0)
            np.testing.assert_allclose(
                group["structural_feature"][:],
                [atomic[:3].sum(axis=0), atomic[3] + atomic[6]],
                rtol=1e-12,
                atol=1e-12,
            )
            for key in _FEATURES:
                rows = [0, 2] if key == "structural_feature" else [0, 1, 2, 5, 6, 7, 8]
                np.testing.assert_allclose(
                    group[key][:], groups[2, -1][key][rows], rtol=1e-12, atol=1e-12
                )


@pytest.mark.parametrize("source", ["path", "stream", "module"])
def test_embeddings_protect_open_checkpoint(
    dpa4_checkpoint: Path, tmp_path: Path, source: str
) -> None:
    """Rotation preserves the entry name, opened object and current target."""
    original = tmp_path / "a.pt"
    original.write_bytes(dpa4_checkpoint.read_bytes())
    alias = tmp_path / "alias.pt"
    alias.hardlink_to(original)
    current = tmp_path / "b.pt"
    current.write_bytes(b"replacement")
    entry = tmp_path / "latest.pt"
    entry.symlink_to(original)
    system = tmp_path / "sample"
    write_system(
        system,
        _ATYPES[0],
        [{"coord": _COORDS[:1].reshape(1, -1), "box": _CELLS[:1]}],
    )
    np.save(system / "set.000" / "aparam.npy", _APARAM[:1])
    with entry.open("rb") as stream:
        if source == "path":
            model = entry
        elif source == "module":
            model = checkpoint.read(entry).restore().eval()
        else:
            entry.unlink()
            entry.symlink_to(current)
            model = checkpoint.read(stream)
        with infer.open_session(model, device="cpu") as session:
            if source != "stream":
                entry.unlink()
                entry.symlink_to(current)
            original.unlink()
            original.write_bytes(b"successor")
            for target in (alias, original, current, entry):
                with pytest.raises(ValueError, match="conflicts with input"):
                    infer.write_embeddings(session, system, target)
            output = tmp_path / "features.h5"
            infer.write_embeddings(session, system, output)
            with h5py.File(output) as result:
                assert list(result) == ["sample"]
        assert not stream.closed
    assert alias.read_bytes() == dpa4_checkpoint.read_bytes()
    assert original.read_bytes() == b"successor"
    assert entry.is_symlink()
    assert current.read_bytes() == b"replacement"
