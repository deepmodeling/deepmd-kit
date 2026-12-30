# SPDX-License-Identifier: LGPL-3.0-or-later
"""Request-aware source CSR omission for compact canonical inference."""

import json
import zipfile
from unittest import (
    mock,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.serialization import (
    CANONICAL_LOWER_KIND,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.kernels.dpa4c.canonical import (
    op_available,
)
from deepmd.execution.kernels.dpa4c.graph_compress import (
    build_compression_artifacts,
)
from deepmd.execution.neighbor import (
    canonical_graph,
)
from deepmd.execution.neighbor.canonical_graph import (
    canonical_graph_from_pairs,
    canonical_index_words,
    validate_canonical_graph_shapes,
    validate_reciprocal_canonical_graph,
)
from deepmd.execution.neighbor.vesin.search import (
    VesinNeighborSearch,
)
from deepmd.execution.programs.archive import (
    ArchiveRecords,
)
from deepmd.execution.programs.contract import (
    CanonicalRoute,
    CanonicalStatus,
    ReadoutMode,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.export.compress import (
    compress_model,
)
from deepmd.export.metadata import (
    archive_metadata,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.infer.graph.program import (
    BoxedGraph,
)
from deepmd.infer.session import (
    loader,
)
from deepmd.infer.session.torch import (
    InferenceSession,
)

from ...cases.models.dpa4 import (
    four_atom_spin_inputs,
)

_GEOMETRY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]
_GPU = pytest.mark.skipif(
    DEVICE.type != "cuda" or not op_available(),
    reason="CUDA device and compiled canonical DPA4C operator are required",
)


def _nodes(count: int) -> torch.Tensor:
    return torch.tensor([count], dtype=torch.int64)


def _dpa4c_config(n_blocks: int, native_spin: bool) -> dict:
    config = {
        "type_map": ["Ni", "O"],
        "descriptor": {
            "type": "dpa4c",
            "n_blocks": n_blocks,
            "rcut": 4.0,
            "channels": 8,
            "lmax": 2,
            "n_radial": 4,
            "precision": "float32",
            "seed": 7,
        },
        "fitting_net": {
            "neuron": [8, 8],
            "precision": "float32",
            "resnet_dt": False,
            "seed": 7,
        },
    }
    if native_spin:
        config["spin"] = {"use_spin": [True, False], "scheme": "native"}
    return config


def _canonical_evaluator(
    *,
    requires_source_csr: bool = False,
    n_blocks: int = 1,
    native_spin: bool = False,
    long_range: bool = False,
) -> InferenceSession:
    """Load the deployment interface on CPU and record calls to the CUDA lower."""
    config = _dpa4c_config(n_blocks, native_spin)
    if long_range:
        config["long_range"] = {
            "type": "latent_charge",
            "periodic": True,
            "channels": 1,
            "kernel": {"type": "les", "alpha": 0.8},
            "charge_net": {"neuron": [8, 8], "precision": "float32", "seed": 23},
        }
    model = get_model(config).cpu().eval()
    route = CanonicalRoute(
        status=CanonicalStatus.SELECTED,
        evaluator="graph" if requires_source_csr else "dpa4c",
        requires_source_csr=requires_source_csr,
        requires_reciprocal=n_blocks > 1,
        readout=ReadoutMode.FUSED if long_range else None,
    )
    metadata = archive_metadata(
        model,
        lower_kind=CANONICAL_LOWER_KIND,
        canonical_route=route,
    )
    records = ArchiveRecords(metadata, "", config)
    program = mock.Mock(state_dict={})
    program.module.return_value = mock.Mock(return_value={})
    with mock.patch.object(loader, "load_pte", return_value=(program, records)):
        return InferenceSession(
            "model.pte",
            auto_batch_size=False,
            neighbor_graph_method="vesin",
            device="cpu",
        )


# ------------------------------------------------------- Graph construction


@pytest.mark.parametrize("edge_count", [0, 1, 2, 3, 4])
def test_canonical_graph_from_pairs_drops_only_source_csr(edge_count: int) -> None:
    """``with_source_csr=False`` keeps all non-source-CSR fields bit-identical."""
    center = torch.tensor([0, 0, 1, 2][:edge_count], dtype=torch.int64)
    source = torch.tensor([1, 2, 2, 0][:edge_count], dtype=torch.int64)
    vec = torch.tensor(_GEOMETRY[:edge_count], dtype=torch.float64).reshape(
        edge_count, 3
    )
    node_count = 3
    full = canonical_graph_from_pairs(
        center, source, vec, _nodes(node_count), node_count
    )
    lean = canonical_graph_from_pairs(
        center, source, vec, _nodes(node_count), node_count, with_source_csr=False
    )

    for field in ("n_node", "n_local", "source", "edge_vec", "destination_row_ptr"):
        torch.testing.assert_close(
            getattr(full, field), getattr(lean, field), rtol=0, atol=0
        )
    for tensor in (lean.source_row_ptr, lean.source_order):
        assert tensor.dtype == torch.int64
        assert tensor.shape == (2,)
        assert tensor.device == lean.source.device
        assert tensor.is_contiguous()
        torch.testing.assert_close(tensor, torch.zeros(2, dtype=torch.int64))
    assert lean.source.shape == (max(edge_count, 2),)
    assert lean.edge_vec.shape == (max(edge_count, 2), 3)
    validate_canonical_graph_shapes(full, node_count)
    validate_canonical_graph_shapes(lean, node_count)


@pytest.mark.parametrize("physical_edges", ["empty", "one", "self-images"])
def test_n1_storage2_boundary(physical_edges: str) -> None:
    """One node with two edge slots shares placeholder and full CSR shapes."""
    vectors = {
        "empty": [],
        "one": [[1.0, 0.0, 0.0]],
        "self-images": [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
    }[physical_edges]
    count = len(vectors)
    center = torch.zeros(count, dtype=torch.int64)
    source = torch.zeros(count, dtype=torch.int64)
    vec = torch.tensor(vectors, dtype=torch.float64).reshape(count, 3)

    full = canonical_graph_from_pairs(center, source, vec, _nodes(1), 1)
    lean = canonical_graph_from_pairs(
        center, source, vec, _nodes(1), 1, with_source_csr=False
    )

    for field in ("n_node", "n_local", "source", "edge_vec", "destination_row_ptr"):
        torch.testing.assert_close(
            getattr(full, field), getattr(lean, field), rtol=0, atol=0
        )
    assert full.source.shape == lean.source.shape == (2,)
    assert int(lean.destination_row_ptr[-1]) == count
    for tensor in (lean.source_row_ptr, lean.source_order):
        torch.testing.assert_close(tensor, torch.zeros(2, dtype=torch.int64))
    if count == 2:
        torch.testing.assert_close(
            full.source_order, torch.tensor([0, 1], dtype=torch.int64)
        )
        assert full.source_row_ptr.tolist() == [0, 2]
    validate_canonical_graph_shapes(full, 1)
    validate_canonical_graph_shapes(lean, 1)


@pytest.mark.parametrize("reciprocal", [False, True])
def test_multi_frame_and_reciprocity_without_source_csr(reciprocal: bool) -> None:
    """Multi-frame node counts and reciprocal validation ignore placeholder CSR."""
    n_node = torch.tensor([2, 2], dtype=torch.int64)
    center = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    source = torch.tensor([1, 0, 3, 2], dtype=torch.int64)
    vec = torch.tensor(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]],
        dtype=torch.float64,
    )
    if not reciprocal:
        center, source, vec = center[:3], source[:3], vec[:3]
    lean = canonical_graph_from_pairs(
        center, source, vec, n_node, 4, with_source_csr=False
    )
    assert lean.source_row_ptr.tolist() == [0, 0]
    assert lean.source_order.tolist() == [0, 0]
    torch.testing.assert_close(lean.n_node, n_node, rtol=0, atol=0)
    if reciprocal:
        validate_reciprocal_canonical_graph(lean)
    else:
        with pytest.raises(ValueError, match="bidirectional"):
            validate_reciprocal_canonical_graph(lean)


# ------------------------------------------------------- Gate and Vesin packing


@pytest.mark.parametrize("bounded", [False, True])
def test_ordinary_graph_source_csr(bounded: bool) -> None:
    """Only a full neighborhood needs the source ordering in ordinary graphs."""
    config = _dpa4c_config(1, False)
    if bounded:
        config["descriptor"] = {
            "type": "se_e2_a",
            "sel": [8, 6],
            "rcut": 4.0,
            "rcut_smth": 0.5,
            "seed": 7,
        }
    model = get_model(config)
    evaluator = InferenceSession(model, device="cpu")
    assert evaluator.metadata["lower_input_kind"] == "graph"
    assert evaluator.metadata["bounded_neighbors"] is bounded
    coords = np.array([_GEOMETRY])
    types = np.array([0, 1, 0, 1], dtype=np.int64)
    if bounded:
        graph = evaluator.graph.inputs.search.bounded_batch(
            coords, None, types, None
        ).graph
        assert graph.selection is not None
        assert graph.source_order is None
        assert graph.source_row_ptr is None
    else:
        assert evaluator.graph.inputs.wants_source_csr(False)
        graph, _ = evaluator.graph.inputs.search.full_graph(
            coords, None, types, canonical=False
        )
        assert graph.source_order is not None
        assert graph.source_row_ptr.tolist() == [0, 3, 6, 9, 12]


@pytest.mark.parametrize(
    ("options", "do_atomic_virial", "expected"),
    [
        ({"long_range": True}, False, False),
        ({"requires_source_csr": True}, False, True),
        ({"n_blocks": 2}, False, False),
        ({"n_blocks": 2}, True, True),
    ],
    ids=[
        "long-range-topology",
        "capability-required",
        "short-range-duo-ordinary",
        "short-range-duo-atomic-virial",
    ],
)
def test_wants_source_csr_gates(
    options: dict, do_atomic_virial: bool, expected: bool
) -> None:
    """The source ordering depends on the graph ABI and the requested outputs."""
    evaluator = _canonical_evaluator(**options)
    assert evaluator.graph.inputs.wants_source_csr(do_atomic_virial) is expected


@pytest.mark.parametrize("native_spin", [False, True], ids=["ordinary", "spin"])
@pytest.mark.parametrize("requires_source_csr", [False, True])
def test_real_vesin_request_sequence_packs_source_csr(
    requires_source_csr: bool, native_spin: bool
) -> None:
    """Real Vesin searches pack placeholders and full CSR per request."""
    pytest.importorskip("vesin_torch")

    evaluator = _canonical_evaluator(
        requires_source_csr=requires_source_csr, native_spin=native_spin
    )
    coords = np.array(
        [[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [6.0, 0.0, 0.0], [9.0, 0.0, 0.0]]]
    )
    atom_types = np.zeros((1, 4), dtype=np.int32)
    spins = np.arange(12, dtype=np.float64).reshape(1, 4, 3)
    for atomic in (False, True, False):
        evaluator.eval(
            coords,
            None,
            atom_types,
            atomic=atomic,
            spin=spins if native_spin else None,
        )
    packed = [call.args for call in evaluator.graph.runner.call_args_list]
    assert [int(inputs[5][-1]) for inputs in packed] == [6, 6, 6]
    assert [inputs[7].numel() for inputs in packed] == (
        [6, 6, 6] if requires_source_csr else [2, 6, 2]
    )
    assert [inputs[6].numel() for inputs in packed] == (
        [5, 5, 5] if requires_source_csr else [2, 5, 2]
    )
    for inputs in packed:
        assert len(inputs) == (9 if native_spin else 8)
        if native_spin:
            torch.testing.assert_close(inputs[8], torch.from_numpy(spins[0]).float())
        for index in range(6):
            torch.testing.assert_close(inputs[index], packed[0][index], rtol=0, atol=0)


# ------------------------------------------------------- GPU operator regressions


@_GPU
@pytest.mark.parametrize("physical_edges", [0, 1, 2], ids=["E0", "E1", "E2"])
def test_gpu_n1_storage2_boundary(
    physical_edges: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fused operator frame outputs match at the N=1 two-slot shape boundary."""
    from ..execution.kernels.dpa4c.support import (
        _build_descriptor,
        _energy_fitting,
        _fused_arguments,
    )

    operator = torch.ops.deepmd.dpa4c_canonical_compress_energy_force
    descriptor = _build_descriptor(8)
    descriptor._set_compression(build_compression_artifacts(descriptor))
    fitting = _energy_fitting(descriptor)
    vectors = {
        0: [],
        1: [[1.0, 0.0, 0.0]],
        2: [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
    }[physical_edges]
    center = torch.zeros(physical_edges, dtype=torch.int64, device="cuda")
    source = torch.zeros(physical_edges, dtype=torch.int64, device="cuda")
    vec = torch.tensor(vectors, dtype=torch.float32, device="cuda").reshape(
        physical_edges, 3
    )
    atype = torch.zeros(1, dtype=torch.int64, device="cuda")

    results = []
    for with_source_csr in (True, False):
        graph = canonical_graph_from_pairs(
            center,
            source,
            vec,
            torch.ones(1, dtype=torch.int64, device="cuda"),
            1,
            with_source_csr=with_source_csr,
        )
        arguments = _fused_arguments(
            monkeypatch,
            descriptor,
            fitting,
            graph,
            atype,
            fitting.bias_atom_e[:, 0],
        )
        energy, _atom_energy, force, virial, _atom_virial, _mag, _mask = operator(
            *arguments
        )
        results.append((energy, force, virial))

    full, lean = results
    for actual, expected in zip(lean, full, strict=True):
        torch.testing.assert_close(actual, expected)


@_GPU
@pytest.mark.parametrize(
    ("frames", "channels", "lmax", "radial_modes"),
    [(1, 8, 2, 0), (2, 64, 3, 4), (2, 128, 3, 4)],
)
def test_gpu_multinode_request_sequence(
    monkeypatch: pytest.MonkeyPatch,
    frames: int,
    channels: int,
    lmax: int,
    radial_modes: int,
) -> None:
    """Full -> placeholder -> full sequence preserves frame outputs and restores atom virial."""
    from ..execution.kernels.dpa4c.support import (
        _build_descriptor,
        _energy_fitting,
        _fused_arguments,
    )

    descriptor = _build_descriptor(channels, lmax=lmax, radial_modes=radial_modes)
    descriptor._set_compression(build_compression_artifacts(descriptor))
    fitting = _energy_fitting(descriptor)
    operator = torch.ops.deepmd.dpa4c_canonical_compress_energy_force

    position = torch.tensor(
        [[0.0, 0.0, 0.0], [1.1, 0.2, 0.0], [0.1, 1.2, 0.3], [8.0, 8.0, 8.0]],
        dtype=torch.float32,
        device="cuda",
    )
    center_one = torch.tensor([1, 0, 2, 1, 0, 2], device="cuda")
    source_one = torch.tensor([0, 2, 1, 2, 1, 0], device="cuda")
    center = torch.cat([center_one + 4 * frame for frame in range(frames)])
    source = torch.cat([source_one + 4 * frame for frame in range(frames)])
    edge_vec = (position[source_one] - position[center_one]).repeat(frames, 1)
    n_node = torch.full((frames,), 4, dtype=torch.int64, device="cuda")
    atype = torch.tensor([0, 1, 0, 1], device="cuda").repeat(frames)
    full = canonical_graph_from_pairs(center, source, edge_vec, n_node, 4 * frames)
    lean = canonical_graph_from_pairs(
        center, source, edge_vec, n_node, 4 * frames, with_source_csr=False
    )

    assert full.source_row_ptr.numel() == 4 * frames + 1
    assert full.source_order.numel() == 6 * frames
    assert lean.source_row_ptr.numel() == lean.source_order.numel() == 2

    results = []
    with torch.no_grad():
        for graph in (full, lean, full):
            arguments = _fused_arguments(
                monkeypatch,
                descriptor,
                fitting,
                graph,
                atype,
                fitting.bias_atom_e[:, 0],
            )
            results.append(tuple(value.clone() for value in operator(*arguments)))

    for index in (0, 1, 2, 3, 6):
        assert torch.isfinite(results[0][index]).all()
        assert torch.equal(results[0][index], results[1][index])
        assert torch.equal(results[0][index], results[2][index])
    assert torch.isfinite(results[0][4]).all()
    assert torch.equal(results[0][4], results[2][4])


# ------------------------------------------------------- Frozen end-to-end regressions


@pytest.fixture(
    scope="module",
    params=[(1, False), (2, True)],
    ids=["single", "duo-spin"],
)
def frozen_dpa4c_archive(tmp_path_factory, request):
    """Export ordinary single-block and native-spin Duo archives."""
    pytest.importorskip("vesin_torch")
    n_blocks, native_spin = request.param
    config = _dpa4c_config(n_blocks, native_spin)
    # The smallest compiled widths are eight for a single block and 32 for Duo.
    config["descriptor"]["channels"] = 8 if n_blocks == 1 else 32
    model = get_model(config).cuda().eval()
    generator = torch.Generator(device="cpu").manual_seed(29)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.numel() and not bool((parameter != 0).any()):
                parameter.copy_(
                    0.02
                    * torch.randn(parameter.shape, generator=generator).to(parameter)
                )
    archive = tmp_path_factory.mktemp("frozen_source_csr") / "model.pt2"
    compress_model(model, str(archive), model_def_script=config, with_comm=False)
    with zipfile.ZipFile(archive) as package:
        name = next(n for n in package.namelist() if n.endswith("extra/metadata.json"))
        metadata = json.loads(package.read(name))
    assert metadata["lower_input_kind"] == CANONICAL_LOWER_KIND
    assert metadata["canonical_evaluator"] == "dpa4c"
    assert metadata["has_message_passing"] is (n_blocks == 2)
    assert metadata["canonical_requires_reciprocal"] is (n_blocks == 2)
    assert metadata["canonical_requires_source_csr"] is False
    if native_spin:
        assert metadata["spin_scheme"] == "native"
    return archive, native_spin


@_GPU
@pytest.mark.parametrize(
    ("requires_source_csr", "periodic", "nframes"),
    [(False, False, 1), (False, True, 2), (True, True, 1)],
)
def test_gpu_frozen_request_sequence(
    frozen_dpa4c_archive,
    requires_source_csr: bool,
    periodic: bool,
    nframes: int,
    monkeypatch: pytest.MonkeyPatch,
    tf32_disabled,
) -> None:
    """Verify AOTI dispatch, ABI packing, reciprocity, and bitwise parity."""
    archive, native_spin = frozen_dpa4c_archive
    dp = DeepPot(str(archive), auto_batch_size=False, neighbor_graph_method="vesin")
    evaluator = dp.session
    assert evaluator.get_has_spin() is native_spin
    assert isinstance(evaluator.graph.runner, BoxedGraph)
    evaluator.graph.inputs.search._vesin_search = VesinNeighborSearch(
        skin=1.0, sorted=True
    )
    evaluator.metadata["canonical_requires_source_csr"] = requires_source_csr

    coord, atype, spin, _ = four_atom_spin_inputs()
    coord = np.repeat(coord, nframes, axis=0)
    spin = np.repeat(spin, nframes, axis=0)
    if nframes == 2:
        coord[1, 0] += [0.03, -0.02, 0.01]
        spin[1, 0] += [0.1, -0.05, 0.02]
    cell = np.tile(np.eye(3).reshape(1, 9) * 20.0, (nframes, 1)) if periodic else None

    packed = []
    references = []
    reciprocal_checks = []
    validate_reciprocal = canonical_graph.validate_reciprocal_canonical_graph

    def inspect_reciprocal(graph):
        reciprocal_checks.append(graph.source_order.numel())
        return validate_reciprocal(graph)

    monkeypatch.setattr(
        canonical_graph, "validate_reciprocal_canonical_graph", inspect_reciprocal
    )
    runner = evaluator.graph.runner

    def inspect_inputs(*inputs):
        # Eight core CUDA tensors; native spin appends the spin tensor at index 8.
        packed.append(
            tuple(value.clone() for value in inputs[: 9 if native_spin else 8])
        )
        full = list(inputs)
        source = canonical_index_words(inputs[3]).to(torch.int64)
        full[7] = torch.argsort(source, stable=True)
        full[6] = torch.searchsorted(
            source.index_select(0, full[7]),
            torch.arange(inputs[5].numel(), device=source.device),
        )
        reference = runner(*full)
        assert all(torch.isfinite(value).all() for value in reference.values())
        references.append(reference)
        return runner(*inputs)

    monkeypatch.setattr(evaluator.graph, "runner", inspect_inputs)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profile:
        results = [
            dp.eval(
                coord,
                cell,
                atype,
                atomic=atomic,
                **({"spin": spin} if native_spin else {}),
            )
            for atomic in (False, True, False)
        ]
        torch.cuda.synchronize()

    operators = {event.key: event.count for event in profile.key_averages()}
    assert operators["deepmd::dpa4c_canonical_compress_energy_force"] == 6
    assert not any("edge_force_virial" in name for name in operators)

    edges = 12 * nframes
    rows = 4 * nframes + 1
    assert [int(inputs[5][-1]) for inputs in packed] == [edges] * 3
    assert [inputs[7].numel() for inputs in packed] == (
        [edges] * 3 if requires_source_csr else [2, edges, 2]
    )
    assert [inputs[6].numel() for inputs in packed] == (
        [rows] * 3 if requires_source_csr else [2, rows, 2]
    )
    # Vesin emits both orientations of each image pair.
    assert not reciprocal_checks
    for inputs in packed:
        assert all(value.is_cuda for value in inputs)

    keys = (
        "energy",
        "force",
        "virial",
        "atom_energy",
        "atom_virial",
        "force_mag",
        "mask_mag",
    )
    for result, atomic, reference in zip(
        results, (False, True, False), references, strict=True
    ):
        indices = (
            (range(7) if atomic else (0, 1, 2, 5, 6))
            if native_spin
            else (range(5) if atomic else (0, 1, 2))
        )
        for value, index in zip(result, indices, strict=True):
            expected = (
                reference[keys[index]].detach().cpu().numpy().reshape(value.shape)
            )
            np.testing.assert_array_equal(value, expected)

    assert np.max(np.abs(results[1][1])) > 0
    assert np.max(np.abs(results[1][4])) > 0
    if native_spin:
        assert np.max(np.abs(results[1][5])) > 1e-8
        assert np.count_nonzero(results[1][5][0, atype[0] == 1]) == 0
