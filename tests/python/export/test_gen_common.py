# SPDX-License-Identifier: LGPL-3.0-or-later
"""Safety checks for the explicit same-run C++ model fixture reuse."""

import copy
import json
import zipfile
from pathlib import (
    Path,
)

import numpy as np
import pytest

from ...cases.deployment.generators import (
    gen_common,
)
from ...cases.deployment.generators.gen_common import (
    derive_pair_exclude_pt2,
    reuse_pt2,
)


def test_standalone_operator_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the operator named by the SDK build may be loaded."""
    torch = pytest.importorskip("torch")
    library = tmp_path / "libdeepmd_op_pt.so"
    library.touch()
    loaded = []
    monkeypatch.setattr(torch.ops, "load_library", loaded.append)
    monkeypatch.setattr(torch.ops, "deepmd", object())
    monkeypatch.delenv("DEEPMD_TEST_OP_LIBRARY", raising=False)
    gen_common.prepare_runtime()
    assert loaded == []
    monkeypatch.setenv("DEEPMD_TEST_OP_LIBRARY", str(library))
    gen_common.prepare_runtime()
    assert loaded == [str(library)]
    library.unlink()
    with pytest.raises(FileNotFoundError):
        gen_common.prepare_runtime()


def _fixture_archive(
    path: Path, *, kind: str = "graph", bounded: bool = True, atomic: bool = True
) -> dict:
    """A minimal compiled fixture with a real portable weight and graph declaration."""
    from deepmd.dpmodel.serialization import (
        model_to_array_records,
    )
    from deepmd.execution.programs.archive import (
        write_pt2_entries,
    )

    data = {
        "model": {
            "type": "ener",
            "descriptor": {"sel": 8},
            "@variables": {"weights": np.array([0.25, 1.0], dtype=np.float64)},
        },
    }
    metadata = {
        "lower_input_kind": kind,
        "bounded_neighbors": bounded,
        "graph_selection_limit": 8,
        "graph_reads_displacements": False,
        "graph_reads_sources": False,
        "do_atomic_virial": atomic,
    }
    write_pt2_entries(
        str(path),
        {
            "metadata.json": json.dumps(metadata),
            "model.json": json.dumps(model_to_array_records(data)),
        },
        {},
    )
    return data


@pytest.mark.parametrize("change", ["weights", "dtype", "architecture", "keys"])
def test_reuse_rejects_changed_model(tmp_path: Path, change: str) -> None:
    src, dst = tmp_path / "source.pt2", tmp_path / "target.pt2"
    expected = _fixture_archive(src)
    model = expected["model"]
    if change == "weights":
        model["@variables"]["weights"][0] += 0.1
    elif change == "dtype":
        model["@variables"]["weights"] = model["@variables"]["weights"].astype(
            np.float32
        )
    elif change == "architecture":
        model["descriptor"]["sel"] = 16
    else:
        model["pair_exclude_types"] = [[0, 1]]
    with pytest.raises(ValueError, match="architecture or weights"):
        reuse_pt2(str(src), str(dst), expected, bounded_neighbors=True)
    assert not dst.exists()


@pytest.mark.parametrize(
    ("kind", "bounded", "atomic"),
    [("dpa_canonical", False, True), ("graph", True, True), ("graph", False, False)],
)
def test_reuse_rejects_changed_abi(
    tmp_path: Path, kind: str, bounded: bool, atomic: bool
) -> None:
    src, dst = tmp_path / "source.pt2", tmp_path / "target.pt2"
    expected = _fixture_archive(src, kind=kind, bounded=bounded, atomic=atomic)
    with pytest.raises(ValueError, match="lower/atomic-virial contract"):
        reuse_pt2(str(src), str(dst), expected, bounded_neighbors=False)
    assert not dst.exists()


@pytest.mark.parametrize("in_place", [False, True])
def test_pair_exclusion_changes_only_metadata(tmp_path, in_place):
    source = tmp_path / "source.pt2"
    target = source if in_place else tmp_path / "derived.pt2"
    contents = {
        "model/extra/metadata.json": {"pair_exclude_types": []},
        "model/extra/model.json": {"model": {"pair_exclude_types": []}},
        "model/extra/model_def_script.json": {"type_map": ["O", "H"]},
    }
    with zipfile.ZipFile(source, "w") as archive:
        for name, value in contents.items():
            archive.writestr(name, json.dumps(value))
        archive.writestr("model/kernel.so", b"compiled bytes must not change")
    derive_pair_exclude_pt2(str(source), str(target), [[0, 1]])
    with zipfile.ZipFile(target) as archive:
        assert archive.read("model/kernel.so") == b"compiled bytes must not change"
        for name in contents:
            value = json.loads(archive.read(name))
            if name.endswith("/model.json"):
                value = value["model"]
            assert value["pair_exclude_types"] == [[0, 1]]


@pytest.mark.parametrize("exclude_types", [[], [[0, 1]]])
def test_dpa1_serialization_keeps_pair_exclusion_metadata(exclude_types):
    pytest.importorskip("torch")
    from deepmd.config.factory import (
        get_model,
    )
    from deepmd.execution.bindings.records import (
        deserialize_export_model,
    )
    from deepmd.export.metadata import (
        archive_metadata,
    )

    # The CI fixtures reuse compiled lowers. Independently retain the real
    # dpmodel -> PyTorch -> C++ metadata export contract without another AOT
    # compile, including both neighborhoods with and without exclusion.
    config = {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "se_atten",
            "sel": 30,
            "rcut_smth": 2.0,
            "rcut": 6.0,
            "neuron": [2, 4, 8],
            "axis_neuron": 4,
            "attn": 5,
            "attn_layer": 0,
            "seed": 1,
        },
        "fitting_net": {"neuron": [5, 5, 5], "resnet_dt": True, "seed": 1},
        "pair_exclude_types": exclude_types,
    }
    serialized = get_model(copy.deepcopy(config)).serialize()
    assert serialized["pair_exclude_types"] == exclude_types
    for bounded in (False, True):
        restored = deserialize_export_model(
            {"model": copy.deepcopy(serialized), "bounded_neighbors": bounded}
        )
        assert restored.serialize()["pair_exclude_types"] == exclude_types
        metadata = json.loads(json.dumps(archive_metadata(restored)))
        assert metadata["pair_exclude_types"] == exclude_types
        assert metadata["lower_input_kind"] == "graph"
        assert metadata["bounded_neighbors"] is bounded
