# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check fixture selection without compiling CUDA-only inference operators."""

from pathlib import (
    Path,
)

import pytest


@pytest.fixture
def generator(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    monkeypatch.setenv("DEEPMD_TEST_MODEL_DIR", str(tmp_path))
    from deepmd.execution.programs import (
        capabilities,
    )
    from deepmd.export import (
        serialization,
    )

    from ...cases.deployment.generators import gen_dpa4c_long_range as module

    calls = {"graph": [], "compressed": [], "mesh": [], "metadata": [], "reference": []}
    monkeypatch.setattr(module, "prepare_runtime", lambda: None)
    monkeypatch.setattr(module, "_model_dict", lambda cfg: {"config": cfg})
    monkeypatch.setattr(capabilities, "mesh_freeze_supported", lambda: True)
    monkeypatch.setattr(
        serialization,
        "deserialize_to_file",
        lambda path, data, **kwargs: calls["graph"].append((path, data, kwargs)),
    )
    for name, key in (
        ("_export_compressed", "compressed"),
        ("_write_mesh_ref", "mesh"),
        ("_check_metadata", "metadata"),
        ("_write_ref", "reference"),
    ):
        monkeypatch.setattr(
            module,
            name,
            lambda *args, key=key, **kwargs: calls[key].append(args),
        )
    return module, calls


@pytest.mark.parametrize("compressed_only", [False, True])
def test_kokkos_selection_keeps_all_compressed_models(
    generator, monkeypatch, compressed_only
):
    module, calls = generator
    monkeypatch.setenv("DP_VARIANT", "cuda")
    module.main(compressed_only=compressed_only)
    assert [Path(path).name for path, _ in calls["compressed"]] == [
        "deeppot_dpa4c_long_range_compressed.pt2",
        "deeppot_dpa4c_long_range_periodic_compressed.pt2",
        "deeppot_dpa4c_long_range_periodic_bridged_compressed.pt2",
    ]
    assert calls["compressed"][0][1] == module.COMPRESSED_CONFIG
    assert calls["compressed"][1][1] == module._periodic(module.COMPRESSED_CONFIG)
    assert calls["compressed"][2][1] == {
        **module._periodic(module.COMPRESSED_CONFIG),
        "bridging_method": "ZBL",
    }
    assert len(calls["graph"]) == (0 if compressed_only else 5)
    assert len(calls["mesh"]) == (0 if compressed_only else 1)
    assert len(calls["metadata"]) == (3 if compressed_only else 8)
    assert len(calls["reference"]) == (3 if compressed_only else 8)


@pytest.mark.parametrize("variant", ["cpu", "cuda"])
def test_graph_and_mesh_fixtures(generator, monkeypatch, variant):
    module, calls = generator
    monkeypatch.setenv("DP_VARIANT", variant)
    module.main(uncompressed_only=variant == "cuda")
    dpa4 = [
        (Path(path).name, data["model_def_script"])
        for path, data, _ in calls["graph"]
        if data["model_def_script"].get("type") == "dpa4"
    ]
    assert [
        (name, config["long_range"].get("periodic", False)) for name, config in dpa4
    ] == [
        ("deeppot_dpa4_long_range.pt2", False),
        ("deeppot_dpa4_long_range_periodic.pt2", True),
    ]
    assert len(calls["graph"]) == 5
    assert all(config["descriptor"]["n_blocks"] == 2 for _, config in dpa4)
    assert len(calls["mesh"]) == 1
    assert not calls["compressed"]
    assert all(
        call[2] == {"do_atomic_virial": True, "lower_kind": "graph"}
        for call in calls["graph"]
    )


def test_compressed_only_rejects_non_cuda_generation(generator, monkeypatch):
    module, calls = generator
    monkeypatch.delenv("DP_VARIANT", raising=False)
    with pytest.raises(ValueError, match="requires DP_VARIANT=cuda"):
        module.main(compressed_only=True)
    assert not any(calls.values())


def test_old_torch_keeps_mesh_reference_and_compressed_periodic_model(
    generator, monkeypatch
):
    module, calls = generator
    from deepmd.execution.programs import (
        capabilities,
    )

    monkeypatch.setenv("DP_VARIANT", "cuda")
    monkeypatch.setattr(capabilities, "mesh_freeze_supported", lambda: False)
    module.main()
    assert [Path(path).name for path, _, _ in calls["graph"]] == [
        "deeppot_dpa4c_long_range.pt2",
        "deeppot_dpa4_long_range.pt2",
    ]
    assert len(calls["mesh"]) == 1
    assert len(calls["compressed"]) == 3
    assert len(calls["reference"]) == 5
