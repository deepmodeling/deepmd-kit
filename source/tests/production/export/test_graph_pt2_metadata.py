# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph layouts, neighborhood semantics and conversion of deployed models."""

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

from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    ModelOutputDef,
)
from deepmd.dpmodel.serialization import (
    load_dp_model,
    save_dp_model,
)
from deepmd.execution.capabilities import (
    check_graph_trace_torch_version,
)
from deepmd.export.archive import (
    read_archive,
    restore_neighborhood,
)
from deepmd.export.metadata import (
    Communication,
    archive_metadata,
    communication,
)
from deepmd.export.serialization import (
    deserialize_to_file,
    serialize_from_file,
)
from deepmd.export.snapshot import (
    prepare_model,
    resolve_export,
)
from deepmd.export.tracing import (
    trace_lower,
)
from deepmd.infer.session import (
    InferenceSession,
)
from deepmd.model.factory import (
    get_model,
)
from deepmd.model.graph_lower import (
    graph_edge_dtype,
)

from ...dpa4_fixtures import (
    dpa4_model_config,
    four_atom_spin_inputs,
)
from ..export_helpers import (
    trace_model,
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
    }


def _write_archive(path: Path, model: dict, metadata: dict | None) -> None:
    """Write the same portable record into either deployment format."""
    extra = {"model.json": json.dumps(model)}
    if metadata is not None:
        extra["metadata.json"] = json.dumps(metadata)
    if path.suffix == ".pte":
        program = torch.export.export(
            torch.nn.Identity(), (torch.ones(1),), strict=False
        )
        torch.export.save(program, path, extra_files=extra)
    else:
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in extra.items():
                archive.writestr(f"model/extra/{name}", data)


@pytest.mark.parametrize(
    ("suffix", "lower_input_kind", "bounded"),
    [
        ("pte", "graph", True),
        ("pte", "graph", False),
        ("pt2", "graph", True),
        ("pt2", "graph", False),
        ("pt2", "dpa_canonical", False),
    ],
)
def test_serialization_preserves_lower_input_kind(
    tmp_path: Path, suffix: str, lower_input_kind: str, bounded: bool
) -> None:
    """Read the deployed layout and selection without deserializing the program."""
    metadata = {
        "lower_input_kind": lower_input_kind,
        "bounded_neighbors": bounded,
        "do_atomic_virial": True,
    }
    if bounded:
        metadata.update(
            graph_selection_limit=2,
            graph_reads_displacements=False,
            graph_reads_sources=False,
        )
    path = tmp_path / f"model.{suffix}"
    source = {
        "model": {},
        "lower_input_kind": "graph",
        "bounded_neighbors": not bounded,
    }
    _write_archive(path, source, metadata)
    with mock.patch("torch.export.load", wraps=torch.export.load) as load:
        data = serialize_from_file(str(path))
    load.assert_not_called()
    assert data["lower_input_kind"] == lower_input_kind
    assert data["bounded_neighbors"] is bounded
    assert data["do_atomic_virial"] is True


@pytest.mark.parametrize("suffix", ["pte", "pt2"])
@pytest.mark.parametrize(
    ("metadata", "error"),
    [
        (None, r"missing .*metadata\.json"),
        ({"do_atomic_virial": True}, "lower_input_kind"),
        ({"lower_input_kind": "nlist", "do_atomic_virial": True}, "lower_input_kind"),
        ({"lower_input_kind": "graph"}, "do_atomic_virial"),
        ({"lower_input_kind": "graph", "do_atomic_virial": True}, "bounded_neighbors"),
        (
            {
                "lower_input_kind": "graph",
                "do_atomic_virial": True,
                "bounded_neighbors": True,
            },
            "graph_selection_limit",
        ),
    ],
)
def test_requires_artifact_metadata(
    tmp_path: Path, suffix: str, metadata: dict | None, error: str
) -> None:
    """The portable model cannot supply missing deployment metadata."""
    model_file = tmp_path / f"model.{suffix}"
    _write_archive(model_file, {"model": {}, "lower_input_kind": "graph"}, metadata)
    with pytest.raises(ValueError, match=error):
        serialize_from_file(str(model_file))
    with pytest.raises(ValueError, match=error):
        InferenceSession(str(model_file), ModelOutputDef(FittingOutputDef([])))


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


def test_checkpoint_export_through_portable_record(tmp_path: Path) -> None:
    """Preserve the model definition, neighbor statistic and physical outputs."""
    from deepmd.infer import (
        DeepPot,
    )
    from deepmd.model.state import (
        ModelState,
    )

    from ..infer.test_deep_eval_pt_checkpoint import (
        _build_model_and_params,
    )

    model, params = _build_model_and_params()
    model.min_nbor_dist = 0.625
    model.atomic_model.out_bias.fill_(1.75)
    source = tmp_path / "source.pt"
    portable = tmp_path / "model.dp"
    target = tmp_path / "target.pte"
    wrapper = ModelState(model, model_params=params)
    torch.save({"model": wrapper.state_dict()}, source)

    with mock.patch("torch.load", wraps=torch.load) as read:
        save_dp_model(str(portable), serialize_from_file(str(source)))
    read.assert_called_once_with(str(source), map_location="cpu", weights_only=True)
    deserialize_to_file(str(target), load_dp_model(str(portable)))
    record = serialize_from_file(str(target))
    assert record["model_def_script"] == params
    assert record["min_nbor_dist"] == 0.625
    metadata = read_archive(str(target)).metadata
    layout = metadata["program_layout"]
    inputs = {field["name"]: field["tensor"] for field in layout["inputs"]}
    outputs = dict(zip(metadata["output_keys"], layout["outputs"], strict=True))
    edges = inputs["edge_index"]["shape"][1]
    assert isinstance(edges, str)
    assert inputs["edge_index"]["stride"] == [edges, 1]
    assert inputs["edge_vec"]["shape"] == [edges, 3]
    assert outputs["force"]["shape"] == [*inputs["atype"]["shape"], 3]
    assert outputs["force"]["dtype"] == "float64"

    eager = DeepPot(str(source))
    deployed = DeepPot(str(target))
    coords = np.array([[0.0, 0.0, 0.0], [0.8, 0.1, 0.3]])
    for frame in (coords, np.asfortranarray(coords)):
        expected = eager.eval(frame, None, [0, 1])
        actual = deployed.eval(frame, None, [0, 1])
        for result, reference in zip(actual, expected, strict=True):
            np.testing.assert_allclose(result, reference, rtol=1e-10, atol=1e-10)


def test_dpa1_preserves_vacant_slots(tmp_path: Path) -> None:
    """A nonzero descriptor mean makes vacant neighbor slots observable."""
    from deepmd.infer import (
        DeepPot,
    )

    data = _build_dpa1_data()
    descriptor_variables = data["model"]["descriptor"]["@variables"]
    descriptor_variables["davg"] = np.full_like(descriptor_variables["davg"], 0.01)
    data["lower_input_kind"] = "nlist"
    source_model = tmp_path / "model.dp"
    converted_model = tmp_path / "model.pt2"
    save_dp_model(str(source_model), data)
    deserialize_to_file(str(converted_model), load_dp_model(str(source_model)))
    meta = read_archive(str(converted_model)).metadata
    assert meta["lower_input_kind"] == "graph"
    assert meta["bounded_neighbors"] is True
    assert meta["graph_selection_limit"] == DPA1_CONFIG["descriptor"]["sel"]
    assert meta["graph_edge_dtype"] == "float64"
    assert "edge_capacity" not in meta
    with pytest.raises(ValueError, match="nlist_backend"):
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
    # Independent float64 predictions of the dense evaluator at ff78ea256
    # with these weights, including all vacant slots in the 30-entry list.
    expected_force = np.array(
        [
            [3.434456206422431e-4, 2.200376698474902e-4, 9.663950427386581e-5],
            [-3.035772596977370e-4, 3.408999377999817e-4, 1.683629802328932e-4],
            [2.871934934074673e-4, -3.210429674064164e-4, 1.069537988413378e-4],
            [-3.270618543519733e-4, -2.398946402410556e-4, -3.719562833480968e-4],
        ]
    )
    energy, force, _ = DeepPot(str(converted_model), auto_batch_size=False).eval(
        coord, None, atype
    )
    np.testing.assert_allclose(energy, [[0.7202994662849]], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(force, expected_force[None], rtol=1e-10, atol=1e-10)


def test_dpa4_through_dp_preserves_graph(tmp_path: Path) -> None:
    """An FP32 DPA4 checkpoint retains all neighbors through a portable record."""
    from deepmd.infer import (
        DeepPot,
    )

    from ..test_calculator import (
        _write_checkpoint,
    )

    config = dpa4_model_config()
    config["descriptor"].update(precision="float32", sel=1)
    config["fitting_net"]["precision"] = "float32"
    source_model = _write_checkpoint(tmp_path / "model.pt", "dpa4", config=config)
    intermediate_model = tmp_path / "model.dp"
    converted_model = tmp_path / "model.pte"

    source_data = serialize_from_file(str(source_model))
    assert source_data["lower_input_kind"] == "graph"

    save_dp_model(str(intermediate_model), source_data)
    assert load_dp_model(str(intermediate_model))["lower_input_kind"] == "graph"

    deserialize_to_file(str(converted_model), load_dp_model(str(intermediate_model)))
    converted_data = serialize_from_file(str(converted_model))
    assert converted_data["lower_input_kind"] == "graph"
    assert converted_data["bounded_neighbors"] is False
    assert converted_data["do_atomic_virial"] is True

    # Each atom has three neighbors. The same weights with non-binding sel
    # distinguish full-graph inference from a truncation at the saved limit.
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


@pytest.mark.parametrize(
    ("head", "expected"), [("dpa4_ener", "dpa_canonical"), ("property", "graph")]
)
def test_dpa4_cuda_export_layout(head: str, expected: str) -> None:
    """The same FP32 descriptor can serve heads with different graph interfaces."""
    config = dpa4_model_config()
    config["descriptor"]["precision"] = "float32"
    config["fitting_net"].update(type=head, precision="float32")
    data = {"model": get_model(config).serialize()}
    target = torch.device("cuda")
    snapshot = resolve_export("model.pt2", data, "auto", device=target)
    assert snapshot.lower_kind == expected
    if head == "property":
        with pytest.raises(NotImplementedError, match="no compact canonical export"):
            resolve_export("model.pt2", data, "dpa_canonical", device=target)


@pytest.mark.parametrize("descriptor", ["dpa1", "dpa4"])
def test_property_auto_export(tmp_path: Path, descriptor: str) -> None:
    """Property programs preserve the selected or full neighborhood of the source."""
    from deepmd.infer.deep_property import (
        DeepProperty,
    )

    config = dpa4_model_config() if descriptor == "dpa4" else copy.deepcopy(DPA1_CONFIG)
    config.pop("type", None)
    config["fitting_net"] = {
        "type": "property",
        "task_dim": 2,
        "neuron": [16],
        "precision": "float64",
        "seed": 1,
    }
    config["descriptor"]["sel"] = 1
    model = get_model(config).eval()
    bounded = descriptor == "dpa1"
    restore_neighborhood(model, bounded)
    source_model = tmp_path / "property.dp"
    converted_model = tmp_path / "property.pte"
    save_dp_model(str(source_model), {"model": model.serialize()})

    deserialize_to_file(str(converted_model), load_dp_model(str(source_model)))
    record = serialize_from_file(str(converted_model))
    assert record["lower_input_kind"] == "graph"
    assert record["bounded_neighbors"] is bounded

    coord, atype, _, _ = four_atom_spin_inputs()
    expected = model.cpu()(torch.from_numpy(coord), torch.from_numpy(atype))
    actual = DeepProperty(str(converted_model)).eval(coord, None, atype[0], atomic=True)
    for result, key in zip(actual, ("property", "atom_property"), strict=True):
        np.testing.assert_allclose(
            result, expected[key].detach().numpy(), rtol=1e-10, atol=1e-10
        )


def test_virtual_spin_metadata() -> None:
    """The virtual-site displacement scale belongs to the physical spin model."""
    from ..model.test_spin_ener_model import (
        SPIN_DATA,
    )

    config = copy.deepcopy(SPIN_DATA)
    config["spin"]["virtual_scale"] = [0.25, 0.125, 0.375]
    model = get_model(config)
    meta = archive_metadata(model, lower_kind="graph")
    assert meta["bounded_neighbors"] is True
    assert meta["graph_selection_limit"] == 2 * sum(config["descriptor"]["sel"])
    assert meta["graph_reads_displacements"] is True
    assert meta["spin_scheme"] == "deepspin"
    assert meta["use_spin"] == [True, False, False]
    assert meta["virtual_scale"] == [0.25, 0.0, 0.0]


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
    deserialize_to_file(str(converted_model), load_dp_model(str(source_model)))
    converted_data = serialize_from_file(str(converted_model))
    assert converted_data["lower_input_kind"] == "graph"
    assert converted_data["bounded_neighbors"] is False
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
    cfg = copy.deepcopy(DPA1_CONFIG)
    cfg["descriptor"]["sel"] = 2
    data = _build_dpa1_data(cfg)
    # Both portable records describe the same weights. Only the source
    # neighborhood determines whether the nearest two neighbors suffice.
    bounded = {**data, "lower_input_kind": "nlist"}
    selected = resolve_export("model.pt2", bounded, "auto")
    assert selected.lower_kind == "graph"
    assert model_uses_bounded_neighbors(selected.model)
    restored = resolve_export(
        "model.pte", {"model": selected.model.serialize()}, "graph"
    )
    assert model_uses_bounded_neighbors(restored.model)

    full = {**data, "lower_input_kind": "graph"}
    lower = trace_model(full, lower_kind="graph", aoti=True, do_atomic_virial=True)
    assert lower.metadata["bounded_neighbors"] is False
    assert "graph_selection_limit" not in lower.metadata
    args, _ = lower.program.example_inputs
    inputs = dict(zip(lower.input_names, args, strict=True))
    counts = torch.bincount(inputs["edge_index"][1, inputs["edge_mask"]])
    assert counts.max() > cfg["descriptor"]["sel"]
    assert lower.metadata["lower_input_kind"] == "graph"
    assert lower.metadata["graph_edge_dtype"] == "float64"
    assert lower.metadata["graph_source_csr"] is True
    assert lower.metadata["full_neighbor_list"] is False
    assert "edge_capacity" not in lower.metadata


@pytest.mark.parametrize("descriptor", ["se_atten", "se_atten_v2"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_compressed_graph_uses_compute_precision_edge_geometry(
    monkeypatch: pytest.MonkeyPatch, descriptor: str, precision: str
) -> None:
    """The full graph retains the descriptor precision on both CPU and CUDA."""
    from deepmd.kernels.utils import (
        kernel_target,
    )
    from deepmd.model.descriptor import (
        dpa1,
    )

    config = copy.deepcopy(DPA1_CONFIG)
    config["descriptor"].update(type=descriptor, precision=precision)
    if descriptor == "se_atten":
        config["descriptor"]["tebd_input_mode"] = "strip"
    model = get_model(config).eval()
    model.atomic_model.descriptor.enable_compression(0.5)
    monkeypatch.setattr(dpa1, "cuda_compress_available", lambda: True)

    assert graph_edge_dtype(model, "graph") == precision
    with kernel_target(torch.device("cuda")):
        assert model.atomic_model.descriptor.supports_fused_compression() is (
            precision == "float32"
        )
        target = resolve_export(
            "model.pte",
            {"model": model.serialize()},
            "graph",
            device=torch.device("cpu"),
        )
    with target.kernel_policy():
        assert not target.model.atomic_model.descriptor.supports_fused_compression()
        assert graph_edge_dtype(target.model, target.lower_kind) == precision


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
    assert not model_uses_bounded_neighbors(model)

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
        ("dpa1", "graph", Communication.LOCAL),
        ("dpa2", "graph", Communication.SEPARATE),
        ("linear-two-dpa2", "graph", Communication.SEPARATE),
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
