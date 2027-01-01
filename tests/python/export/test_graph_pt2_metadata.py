# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph layouts, neighborhood semantics and archive metadata."""

import copy
import json
import zipfile
from pathlib import (
    Path,
)
from unittest import (
    mock,
)

import pytest
import torch

from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.records import (
    serialize_model,
)
from deepmd.execution.contract import (
    graph_edge_dtype,
)
from deepmd.execution.programs.archive import (
    read_archive,
)
from deepmd.execution.programs.metadata import (
    program_metadata,
)
from deepmd.export.serialization import (
    export_model_record,
    serialize_from_file,
)
from deepmd.export.snapshot import (
    resolve_export,
)
from deepmd.infer.session.torch import (
    InferenceSession,
)

from ...cases.deployment.generators.gen_common import (
    model_record,
)
from ...cases.models.dpa1 import (
    DPA1_CONFIG,
)
from ...cases.models.dpa4 import (
    dpa4_model_config,
)
from ...cases.models.spin import (
    SPIN_CONFIG,
)
from ...cases.models.virtual_spin import (
    SPIN_DATA,
)
from .export_helpers import (
    trace_model,
)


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


@pytest.mark.parametrize(
    ("suffix", "metadata", "error"),
    [
        ("pte", None, r"missing .*metadata\.json"),
        ("pt2", None, r"missing .*metadata\.json"),
        ("pt2", {"do_atomic_virial": True}, "lower_input_kind"),
        (
            "pte",
            {"lower_input_kind": "nlist", "do_atomic_virial": True},
            "lower_input_kind",
        ),
        ("pt2", {"lower_input_kind": "graph"}, "do_atomic_virial"),
        (
            "pt2",
            {"lower_input_kind": "graph", "do_atomic_virial": True},
            "bounded_neighbors",
        ),
        (
            "pt2",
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
        InferenceSession(str(model_file))


def test_mesh_graph_signature_preserves_static_inputs(tmp_path: Path) -> None:
    """The conditional mesh graph keeps the source CSR and optional parameter slots."""
    from ..support.long_range import (
        _periodic_model,
    )

    model = _periodic_model("les")
    lower = trace_model(
        {"model": model.serialize()}, lower_kind="graph", do_atomic_virial=True
    )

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
    from deepmd.inspection import (
        inspect_model,
    )

    path = tmp_path / "mesh.pt2"
    _write_archive(path, {}, lower.metadata)
    report = inspect_model(str(path), ["deployment"])
    deployment = report["tasks"]["Default"]["deployment"]
    assert deployment["device"] == lower.metadata["program_layout"]["device"]
    assert deployment["topologies"] == ["all_pairs", "pme_mesh"]
    path = tmp_path / "reordered.pt2"
    _write_archive(
        path, {}, {**lower.metadata, "topologies": ["pme_mesh", "all_pairs"]}
    )
    with pytest.raises(ValueError, match="topology order"):
        read_archive(str(path), mode="inference")


@pytest.mark.parametrize(
    ("head", "expected"), [("dpa4_ener", "dpa_canonical"), ("property", "graph")]
)
def test_dpa4_cuda_export_layout(
    nvidia_target: torch.device,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    head: str,
    expected: str,
) -> None:
    """The same FP32 descriptor can serve heads with different graph interfaces."""
    from deepmd.execution import (
        contract,
    )

    monkeypatch.setattr(
        contract, "supports_exchange", lambda device, *, compact: compact
    )
    config = dpa4_model_config()
    config["descriptor"]["precision"] = "float32"
    config["fitting_net"].update(type=head, precision="float32")
    data = {"model": get_model(config).serialize()}
    snapshot = resolve_export("model.pt2", data, "auto", device=nvidia_target)
    assert snapshot.lower_kind == expected
    if head == "property":
        with pytest.raises(NotImplementedError, match="no compact canonical export"):
            resolve_export("model.pt2", data, "dpa_canonical", device=nvidia_target)
    else:
        metadata = program_metadata(
            snapshot.model,
            canonical_route=snapshot.route,
            device=snapshot.target_device,
        )
        metadata["do_atomic_virial"] = True
        path = tmp_path / "compact.pt2"
        for field, invalid in (
            ("graph_edge_dtype", "float64"),
            ("canonical_requires_source_csr", 1),
            ("canonical_has_long_range", True),
        ):
            _write_archive(path, {"model": {}}, {**metadata, field: invalid})
            with pytest.raises(ValueError, match=field):
                read_archive(str(path), mode="inference")
        monkeypatch.setattr(
            contract, "supports_exchange", lambda device, *, compact: False
        )
        fallback = resolve_export("model.pt2", data, "auto", device=nvidia_target)
        assert fallback.lower_kind == "graph"


@pytest.mark.parametrize(
    ("source", "scale", "expected", "limit"),
    [
        (SPIN_CONFIG, 0.25, [0.25, 0.0], SPIN_CONFIG["descriptor"]["sel"]),
        (
            SPIN_DATA,
            [0.25, 0.125, 0.375],
            [0.25, 0.0, 0.0],
            2 * sum(SPIN_DATA["descriptor"]["sel"]),
        ),
    ],
    ids=["mixed", "per_species"],
)
def test_virtual_spin_metadata(
    tmp_path: Path,
    source: dict,
    scale: float | list[float],
    expected: list[float],
    limit: int,
) -> None:
    """Selection includes virtual sites. Their scales vanish on nonmagnetic species."""
    config = copy.deepcopy(source)
    config["spin"]["virtual_scale"] = scale
    model = get_model(config)
    meta = program_metadata(model)
    assert meta["bounded_neighbors"] is True
    assert meta["graph_selection_limit"] == model.backbone_model.get_nsel()
    assert meta["graph_selection_limit"] == limit
    assert meta["graph_reads_displacements"] is True
    assert meta["spin_scheme"] == "deepspin"
    assert meta["type_map"] == source["type_map"]
    assert meta["use_spin"] == [x != 0 for x in expected]
    assert meta["virtual_scale"] == expected
    path = tmp_path / "spin.pt2"
    meta["do_atomic_virial"] = True
    for invalid in (
        scale,
        expected[:-1],
        [False] * len(expected),
        [float("nan"), *expected[1:]],
    ):
        _write_archive(path, {}, {**meta, "virtual_scale": invalid})
        with pytest.raises(ValueError, match="virtual_scale"):
            read_archive(str(path))


def test_deserialize_rejects_unknown_lower_kind(tmp_path: Path) -> None:
    """The target serializer owns validation of its supported lower ABIs."""
    with pytest.raises(ValueError, match="Unsupported lower_kind 'unknown'"):
        export_model_record(
            str(tmp_path / "model.pt2"),
            model_record(DPA1_CONFIG),
            lower_kind="unknown",
        )


def test_graph_trace_with_small_sel(tmp_path: Path) -> None:
    """Trace storage follows the real edge count even when it exceeds sel."""
    cfg = copy.deepcopy(DPA1_CONFIG)
    cfg["descriptor"]["sel"] = 2
    cfg["fitting_net"]["numb_aparam"] = 2
    data = model_record(cfg)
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

    path = tmp_path / "graph.pte"
    _write_archive(path, {}, {**lower.metadata, "dim_chg_spin": 2})
    with pytest.raises(ValueError, match="chg_spin_table_ranges"):
        InferenceSession(str(path))

    path = tmp_path / "graph.pt2"
    for width in (0, 4):
        _write_archive(path, {}, {**lower.metadata, "dim_aparam": width})
        with pytest.raises(ValueError, match="aparam"):
            read_archive(str(path), mode="inference")


@pytest.mark.parametrize(
    ("descriptor", "precision"),
    [("se_atten", "float32"), ("se_atten_v2", "float32"), ("se_atten_v2", "float64")],
)
def test_compressed_graph_uses_compute_precision_edge_geometry(
    descriptor: str, precision: str
) -> None:
    """Compressed full neighborhoods retain the descriptor's geometry precision."""
    config = copy.deepcopy(DPA1_CONFIG)
    config["descriptor"].update(type=descriptor, precision=precision)
    if descriptor == "se_atten":
        config["descriptor"]["tebd_input_mode"] = "strip"
    model = get_model(config).eval()
    model.get_descriptor().enable_compression(0.5)
    assert graph_edge_dtype(model, "graph") == precision
    target = resolve_export("model.pte", serialize_model(model, config), "graph")
    assert not model_uses_bounded_neighbors(target.model)
    assert graph_edge_dtype(target.model, target.lower_kind) == precision
