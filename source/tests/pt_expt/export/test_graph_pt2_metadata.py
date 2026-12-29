# SPDX-License-Identifier: LGPL-3.0-or-later
"""Lower selection, deployment metadata and conversion of graph and dense archives."""

import copy
import json
import zipfile
from pathlib import (
    Path,
)
from unittest import (
    mock,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    ModelOutputDef,
)
from deepmd.dpmodel.serialization import (
    load_dp_model,
    save_dp_model,
)
from deepmd.entrypoints.convert_backend import (
    convert_backend,
)
from deepmd.pt_expt.execution.capabilities import (
    check_graph_trace_torch_version,
)
from deepmd.pt_expt.export.metadata import (
    Communication,
    archive_metadata,
    communication,
)
from deepmd.pt_expt.export.serialization import (
    deserialize_to_file,
    serialize_from_file,
)
from deepmd.pt_expt.export.snapshot import (
    prepare_model,
    resolve_export,
)
from deepmd.pt_expt.export.tracing import (
    trace_lower,
)
from deepmd.pt_expt.infer.deep_eval import (
    DeepEval,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.model.graph_lower import (
    graph_edge_dtype,
)

from ...dpa4_fixtures import (
    dpa4_model_config,
    four_atom_spin_inputs,
)
from ..infer.test_graph_deepeval import (
    DPA1_CONFIG,
)
from ..model.test_graph_export_with_comm import (
    DPA2_CONFIG,
)


def _build_dpa1_data(config: dict | None = None) -> dict:
    """Build a serialized dpmodel data dict for a dpa1(attn_layer=0) energy model.

    Parameters
    ----------
    config : dict, optional
        Model config to build from.  Defaults to ``DPA1_CONFIG``.
    """
    from deepmd.dpmodel.model.model import (
        get_model,
    )

    if config is None:
        config = DPA1_CONFIG
    model = get_model(copy.deepcopy(config))
    return {
        "model": model.serialize(),
        "model_def_script": copy.deepcopy(config),
        "backend": "dpmodel",
        "software": "deepmd-kit",
        "version": "3.0.0",
    }


def _read_metadata(pt2_path: str) -> dict:
    """Read ``model/extra/metadata.json`` from a ``.pt2`` ZIP archive."""
    with zipfile.ZipFile(pt2_path, "r") as zf:
        raw = zf.read("model/extra/metadata.json").decode("utf-8")
    return json.loads(raw)


@pytest.mark.parametrize(
    "lower_input_kind",
    ["nlist", "graph", "dpa_canonical"],
)
def test_pt2_serialization_preserves_lower_input_kind(
    tmp_path: Path, lower_input_kind: str
) -> None:
    """The interchange dictionary exposes the artifact's lower semantics."""
    model_file = tmp_path / "model.pt2"
    with zipfile.ZipFile(model_file, "w") as zf:
        zf.writestr(
            "model/extra/model.json",
            json.dumps({"model": {}, "lower_input_kind": "nlist"}),
        )
        zf.writestr(
            "model/extra/metadata.json",
            json.dumps(
                {
                    "lower_input_kind": lower_input_kind,
                    "do_atomic_virial": True,
                    "full_neighbor_list": False,
                }
            ),
        )

    data = serialize_from_file(str(model_file))

    assert data["lower_input_kind"] == lower_input_kind
    assert data["do_atomic_virial"] is True


@pytest.mark.parametrize(
    ("artifact_kind", "source_kind", "expected"),
    [
        ("nlist", "graph", "nlist"),
        ("graph", "nlist", "graph"),
        ("dpa_canonical", "graph", "dpa_canonical"),
        (None, "graph", "graph"),
        (None, None, "nlist"),
    ],
)
def test_pte_serialization_preserves_lower_input_kind(
    tmp_path: Path, artifact_kind: str | None, source_kind: str | None, expected: str
) -> None:
    """PTE conversion prefers deployment metadata, then the portable record."""
    model_data: dict[str, object] = {"model": {}}
    if source_kind is not None:
        model_data["lower_input_kind"] = source_kind
    extra = {"model.json": json.dumps(model_data)}
    if artifact_kind is not None:
        extra["metadata.json"] = json.dumps({"lower_input_kind": artifact_kind})

    path = tmp_path / "identity.pte"
    program = torch.export.export(torch.nn.Identity(), (torch.ones(1),), strict=False)
    torch.export.save(program, path, extra_files=extra)

    with mock.patch("torch.export.load", wraps=torch.export.load) as load:
        assert serialize_from_file(str(path))["lower_input_kind"] == expected
    load.assert_not_called()


@pytest.mark.parametrize(
    ("metadata", "error"),
    [
        (None, r"missing 'model/extra/metadata\.json'"),
        ({"do_atomic_virial": True}, "lower_input_kind"),
        ({"lower_input_kind": "invalid", "do_atomic_virial": True}, "lower_input_kind"),
        ({"lower_input_kind": "graph"}, "do_atomic_virial"),
        (
            {"lower_input_kind": "nlist", "do_atomic_virial": True},
            "complete neighborhood requires a graph program",
        ),
    ],
)
def test_pt2_requires_artifact_metadata(
    tmp_path: Path, metadata: dict | None, error: str
) -> None:
    """A portable model's source schema cannot identify the compiled lower."""
    model_file = tmp_path / "model.pt2"
    with zipfile.ZipFile(model_file, "w") as zf:
        zf.writestr(
            "model/extra/model.json",
            json.dumps({"model": {}, "lower_input_kind": "graph"}),
        )
        if metadata is not None:
            zf.writestr("model/extra/metadata.json", json.dumps(metadata))
    with pytest.raises(ValueError, match=error):
        serialize_from_file(str(model_file))
    with pytest.raises(ValueError, match=error):
        DeepEval(str(model_file), ModelOutputDef(FittingOutputDef([])))


def test_mesh_graph_signature_preserves_static_inputs() -> None:
    """The conditional mesh graph keeps the source CSR and optional parameter slots."""
    from ..model.test_long_range import (
        _periodic_model,
    )

    model = _periodic_model("les")
    snapshot = resolve_export("mesh.pte", {"model": model.serialize()}, "graph")
    with snapshot.kernel_policy():
        prepared = prepare_model(snapshot, do_atomic_virial=True, with_comm=False)
        lower = trace_lower(prepared)

    assert any(
        node.target is torch.ops.higher_order.cond for node in lower.program.graph.nodes
    )
    signature = dict(
        zip(lower.input_names, lower.program.graph_signature.user_inputs, strict=True)
    )
    assert [name for name, arg in signature.items() if arg is None] == [
        "fparam",
        "aparam",
        "charge_spin",
    ]
    assert lower.metadata["topologies"] == ["all_pairs", "pme_mesh"]
    assert lower.metadata["graph_source_csr"] is True


def test_convert_checkpoint_over_existing_pt(tmp_path: Path) -> None:
    """Replacing a PT-expt checkpoint still writes a regular PyTorch checkpoint."""
    from deepmd.infer import (
        DeepPot,
    )
    from deepmd.pt_expt.model.state import (
        ModelState,
    )

    from ..infer.test_deep_eval_pt_checkpoint import (
        _build_model_and_params,
    )

    model, params = _build_model_and_params()
    model.min_nbor_dist = 0.625
    model.atomic_model.out_bias.fill_(1.75)
    source = tmp_path / "source.pt"
    target = tmp_path / "target.pt"
    wrapper = ModelState(model, model_params=params)
    torch.save({"model": wrapper.state_dict()}, source)
    target.write_bytes(source.read_bytes())

    with mock.patch("torch.load", wraps=torch.load) as read:
        convert_backend(INPUT=str(source), OUTPUT=str(target))
    read.assert_called_once_with(str(source), map_location="cpu", weights_only=True)
    checkpoint = torch.load(target, map_location="cpu", weights_only=True)
    assert checkpoint["model"]["_extra_state"]["model_params"] == params
    assert checkpoint["model"]["model.Default.min_nbor_dist"].item() == 0.625

    coords = np.array([[0.0, 0.0, 0.0], [0.8, 0.1, 0.3]])
    expected = DeepPot(str(source)).eval(coords, None, [0, 1])
    actual = DeepPot(str(target)).eval(coords, None, [0, 1])
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(result, reference, rtol=1e-10, atol=1e-10)


def test_convert_regular_pt_dpa1_preserves_dense_semantics(tmp_path) -> None:
    """A nonzero-davg PT artifact remains numerically dense after conversion."""
    from deepmd.infer import (
        DeepPot,
    )
    from deepmd.pt.utils.serialization import deserialize_to_file as deserialize_to_pt
    from deepmd.pt.utils.serialization import serialize_from_file as serialize_from_pt

    data = _build_dpa1_data()
    descriptor_variables = data["model"]["descriptor"]["@variables"]
    descriptor_variables["davg"] = np.full_like(descriptor_variables["davg"], 0.01)
    source_model = tmp_path / "model.pth"
    converted_model = tmp_path / "model.pt2"
    deserialize_to_pt(str(source_model), copy.deepcopy(data))

    source_data = serialize_from_pt(str(source_model))
    assert source_data["lower_input_kind"] == "nlist"

    convert_backend(INPUT=str(source_model), OUTPUT=str(converted_model))
    meta = _read_metadata(str(converted_model))
    assert meta["lower_input_kind"] == "nlist"
    assert meta["graph_edge_dtype"] == "float64"
    assert "edge_capacity" not in meta
    with pytest.raises(ValueError, match="use nlist_backend"):
        DeepPot(str(converted_model), neighbor_graph_method="vesin")

    coord = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.1, 0.2, 0.1],
            [0.3, 1.4, 0.2],
            [1.2, 1.1, 0.8],
        ],
        dtype=np.float64,
    )[None, ...]
    atype = np.array([[0, 1, 0, 1]], dtype=np.int32)
    source_result = DeepPot(str(source_model), auto_batch_size=False).eval(
        coord, None, atype
    )
    converted_result = DeepPot(str(converted_model), auto_batch_size=False).eval(
        coord, None, atype
    )
    np.testing.assert_allclose(
        converted_result[0], source_result[0], rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        converted_result[1], source_result[1], rtol=1e-10, atol=1e-10
    )


def test_convert_pt_dpa4_through_dp_preserves_graph(tmp_path: Path) -> None:
    """An ordinary FP32 PT DPA4 checkpoint keeps graph semantics through DPModel."""
    from deepmd.infer import (
        DeepPot,
    )
    from deepmd.pt.utils.serialization import serialize_from_file as serialize_from_pt

    from ..test_calculator import (
        _write_checkpoint,
    )

    config = dpa4_model_config()
    config["descriptor"].update(precision="float32", sel=1)
    config["fitting_net"]["precision"] = "float32"
    source_model = _write_checkpoint(tmp_path / "model.pt", "pt-dpa4", config=config)
    intermediate_model = tmp_path / "model.dp"
    converted_model = tmp_path / "model.pte"

    source_data = serialize_from_pt(str(source_model))
    assert source_data["lower_input_kind"] == "graph"

    convert_backend(INPUT=str(source_model), OUTPUT=str(intermediate_model))
    assert load_dp_model(str(intermediate_model))["lower_input_kind"] == "graph"

    # Portable records from the PT edge-vector evaluator carry the same graph.
    legacy_model = tmp_path / "legacy.dp"
    save_dp_model(str(legacy_model), {**source_data, "lower_input_kind": "edge_vec"})
    assert load_dp_model(str(legacy_model))["lower_input_kind"] == "graph"

    convert_backend(INPUT=str(intermediate_model), OUTPUT=str(converted_model))
    converted_data = serialize_from_file(str(converted_model))
    assert converted_data["lower_input_kind"] == "graph"
    assert converted_data["do_atomic_virial"] is True

    # Each atom has three neighbors. The same weights with non-binding sel
    # distinguish full-graph inference from a truncation in either backend.
    wide = torch.load(source_model, map_location="cpu", weights_only=True)
    wide["model"]["_extra_state"]["model_params"]["descriptor"]["sel"] = 8
    wide_path = tmp_path / "wide.pt"
    torch.save(wide, wide_path)
    coord, atype, _, _ = four_atom_spin_inputs()
    expected = DeepPot(str(wide_path)).eval(coord, None, atype[0])
    source = DeepPot(str(source_model)).eval(coord, None, atype[0])
    assert np.max(np.abs(expected[1])) > 1e-6
    converted = DeepPot(str(converted_model)).eval(coord, None, atype[0])
    for actual in (source, converted):
        for value, reference in zip(actual, expected, strict=True):
            np.testing.assert_allclose(value, reference, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("descriptor", ["dpa1", "dpa4"])
def test_property_auto_export(tmp_path: Path, descriptor: str) -> None:
    """A property model may fall back to dense export only if sel can cap neighbors."""
    config = dpa4_model_config() if descriptor == "dpa4" else copy.deepcopy(DPA1_CONFIG)
    config.pop("type", None)
    config["fitting_net"] = {
        "type": "property",
        "task_dim": 2,
        "neuron": [16],
        "precision": "float64",
        "seed": 1,
    }
    model = get_model(config)
    source_model = tmp_path / "property.dp"
    converted_model = tmp_path / "property.pte"
    save_dp_model(str(source_model), {"model": model.serialize()})

    if descriptor == "dpa4":
        with pytest.raises(
            ValueError, match="requires all neighbors within the cutoff"
        ):
            convert_backend(INPUT=str(source_model), OUTPUT=str(converted_model))
        assert not converted_model.exists()
        return

    convert_backend(INPUT=str(source_model), OUTPUT=str(converted_model))

    assert serialize_from_file(str(converted_model))["lower_input_kind"] == "nlist"


def test_virtual_spin_metadata() -> None:
    """The virtual-site displacement scale belongs to the physical spin model."""
    from ..model.test_dpa4_export import (
        _VIRTUAL_SPIN_CONFIG,
    )

    config = copy.deepcopy(_VIRTUAL_SPIN_CONFIG)
    config["spin"]["virtual_scale"] = [0.25, 0.125]
    meta = archive_metadata(get_model(config), lower_kind="nlist")
    assert meta["spin_scheme"] == "deepspin"
    assert meta["use_spin"] == [True, False]
    assert meta["virtual_scale"] == [0.25, 0.0]


def test_native_spin_auto_pte_preserves_full_graph(tmp_path: Path) -> None:
    """A native-spin DPModel without lower metadata retains all in-cutoff pairs."""
    from deepmd.infer import (
        DeepPot,
    )

    from ..model.test_dpa4_native_spin import (
        _build_native_spin_model_cpu,
    )

    model = _build_native_spin_model_cpu()
    data = {"model": model.serialize()}
    # Each atom has three neighbors. Only the exported copy has a smaller sel.
    data["model"]["descriptor"]["config"]["sel"] = [1]
    snapshot = resolve_export("native_spin.pt2", data, "auto")
    assert snapshot.lower_kind == "graph"
    assert snapshot.model.get_sel() == [1]
    source_model = tmp_path / "native_spin.dp"
    converted_model = tmp_path / "native_spin.pte"
    save_dp_model(str(source_model), data)
    convert_backend(INPUT=str(source_model), OUTPUT=str(converted_model))
    converted_data = serialize_from_file(str(converted_model))
    assert converted_data["lower_input_kind"] == "graph"
    assert converted_data["do_atomic_virial"] is True

    coord, atype, spin, _ = four_atom_spin_inputs()
    reference = model(
        torch.from_numpy(coord), torch.from_numpy(atype), torch.from_numpy(spin)
    )
    potential = DeepPot(str(converted_model), auto_batch_size=False)
    result = potential.eval(coord, None, atype[0], spin=spin)
    for index, key in enumerate(("energy", "force", "virial", "force_mag")):
        expected = reference[key].detach().numpy()
        assert np.abs(expected).max() > 1e-6
        np.testing.assert_allclose(
            result[index].reshape(expected.shape), expected, rtol=1e-10, atol=1e-10
        )


def test_deserialize_rejects_unknown_lower_kind(tmp_path: Path) -> None:
    """The target serializer owns validation of its supported lower ABIs."""
    with pytest.raises(ValueError, match="Unsupported lower_kind 'unknown'"):
        deserialize_to_file(
            str(tmp_path / "model.pt2"),
            _build_dpa1_data(),
            lower_kind="unknown",
        )


def test_graph_trace_with_small_sel() -> None:
    """Trace storage follows the real edge count even when it exceeds sel."""
    from ..export_helpers import (
        trace_model,
    )

    cfg = copy.deepcopy(DPA1_CONFIG)
    cfg["descriptor"]["sel"] = 2
    data = _build_dpa1_data(cfg)
    assert resolve_export("model.pt2", data, None).lower_kind == "nlist"
    # The same weights can evaluate all neighbors or only the nearest two.
    bounded = {**data, "lower_input_kind": "nlist"}
    full = {**data, "lower_input_kind": "graph"}
    selected = resolve_export("model.pt2", bounded, "auto")
    assert selected.lower_kind == "nlist"
    assert resolve_export("model.pte", bounded, "graph").lower_kind == "graph"
    disabled = {"model": selected.model.serialize(), "lower_input_kind": "nlist"}
    with pytest.raises(ValueError, match="graph-eligible"):
        resolve_export("model.pte", disabled, "graph")
    assert resolve_export("model.pte", full, None).lower_kind == "graph"
    lower = trace_model(data, lower_kind="graph", aoti=True, do_atomic_virial=True)
    assert lower.metadata["lower_input_kind"] == "graph"
    assert lower.metadata["graph_edge_dtype"] == "float64"
    assert lower.metadata["graph_source_csr"] is True
    assert lower.metadata["full_neighbor_list"] is False
    assert lower.metadata["bounded_neighbors"] is False
    assert "edge_capacity" not in lower.metadata


@pytest.mark.parametrize("descriptor", ["se_atten", "se_atten_v2"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_compressed_graph_uses_compute_precision_edge_geometry(
    monkeypatch: pytest.MonkeyPatch, descriptor: str, precision: str
) -> None:
    """Only a compressed float32 descriptor on CUDA can trace the graph operator."""
    from deepmd.pt_expt.descriptor import (
        dpa1,
    )
    from deepmd.pt_expt.kernels.utils import (
        kernel_target,
    )

    config = copy.deepcopy(DPA1_CONFIG)
    config["descriptor"].update(type=descriptor, precision=precision)
    if descriptor == "se_atten":
        config["descriptor"]["tebd_input_mode"] = "strip"
    model = get_model(config).eval()
    model.atomic_model.descriptor.enable_compression(0.5)
    monkeypatch.setattr(dpa1, "cuda_compress_available", lambda: True)

    assert graph_edge_dtype(model, "graph") == precision
    assert graph_edge_dtype(model, "nlist") == "float64"
    data = {"model": model.serialize()}
    with kernel_target(torch.device("cuda")):
        assert model.atomic_model.supports_graph_export() is (precision == "float32")
        with pytest.raises(NotImplementedError, match="fused graph operator"):
            resolve_export("model.pt2", data, "graph", device=torch.device("cpu"))


@pytest.mark.parametrize(
    ("version", "n_attn", "composed", "should_raise"),
    [
        ("2.5.1", 2, False, True),
        ("2.5.1+cu124", 2, False, True),
        ("2.5.1", 0, False, False),
        ("2.6.0", 2, False, False),
        ("2.10.0+cu126", 2, False, False),
        ("2.5.1", 2, True, True),
        ("2.5.1", 0, True, False),
    ],
)
def test_graph_trace_version_guard_dpa1(
    monkeypatch: pytest.MonkeyPatch,
    version: str,
    n_attn: int,
    composed: bool,
    should_raise: bool,
) -> None:
    """A single attention block in any child requires compact-pair support."""
    config = copy.deepcopy(DPA1_CONFIG)
    config["descriptor"]["attn_layer"] = n_attn
    if composed:
        model = get_model(
            {
                "type": "linear_ener",
                "type_map": config["type_map"],
                "models": [copy.deepcopy(DPA1_CONFIG), config],
                "weights": "mean",
            }
        )
    else:
        model = get_model(config)
    monkeypatch.setattr(torch, "__version__", version)
    if should_raise:
        with pytest.raises(RuntimeError, match=r"torch >= 2\.6"):
            check_graph_trace_torch_version(model)
    else:
        check_graph_trace_torch_version(model)


@pytest.mark.parametrize(
    ("repformer_overrides", "should_raise"),
    [
        # The final layer has update_chnnl_2=False and cannot consume pairs.
        ({"nlayers": 2}, True),  # default update_g2_has_attn=True
        ({"nlayers": 2, "update_g2_has_attn": False, "update_h2": True}, True),
        (
            {"nlayers": 2, "update_g2_has_attn": False, "update_h2": False},
            False,
        ),  # no pair consumers on any layer
        ({"nlayers": 1}, False),
    ],
    ids=["g2_attn_2layers", "update_h2_2layers", "no_pair_consumers", "single_layer"],
)
def test_graph_trace_version_guard_dpa2_compact_pairs(
    monkeypatch: pytest.MonkeyPatch, repformer_overrides: dict, should_raise: bool
) -> None:
    """Only effective g2 and h2 updates of non-final layers need compact pairs."""
    cfg = copy.deepcopy(DPA2_CONFIG)
    cfg["descriptor"]["repformer"].update(repformer_overrides)
    model = get_model(cfg)
    assert model.atomic_model.descriptor.uses_graph_lower() is True

    monkeypatch.setattr(torch, "__version__", "2.5.1")
    if should_raise:
        with pytest.raises(RuntimeError, match=r"torch >= 2\.6"):
            check_graph_trace_torch_version(model)
    else:
        check_graph_trace_torch_version(model)


@pytest.mark.parametrize(
    ("model_kind", "lower_kind", "expected"),
    [
        ("dpa4", "graph", Communication.SEPARATE),
        ("dpa4", "dpa_canonical", Communication.MAIN),
        ("dpa1", "nlist", Communication.LOCAL),
        ("dpa2", "nlist", Communication.SEPARATE),
        ("dpa2", "graph", Communication.SEPARATE),
        ("linear-two-dpa2", "graph", Communication.SEPARATE),
        ("linear-two-dpa2", "nlist", Communication.SEPARATE),
    ],
)
def test_communication_by_lower(
    model_kind: str, lower_kind: str, expected: Communication
) -> None:
    """The model and lower determine where cross-rank exchange takes place."""
    if model_kind == "linear-two-dpa2":
        model = get_model(
            {
                "type": "linear_ener",
                "type_map": DPA2_CONFIG["type_map"],
                "models": [copy.deepcopy(DPA2_CONFIG) for _ in range(2)],
                "weights": "mean",
            }
        )
    elif model_kind == "dpa4":
        model = get_model(dpa4_model_config())
    elif model_kind == "dpa1":
        model = get_model(copy.deepcopy(DPA1_CONFIG))
    else:
        model = get_model(copy.deepcopy(DPA2_CONFIG))
    assert communication(model, lower_kind) is expected
