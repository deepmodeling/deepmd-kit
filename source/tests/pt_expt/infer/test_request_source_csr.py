# SPDX-License-Identifier: LGPL-3.0-or-later
"""Request-aware source CSR omission for compact canonical inference."""

import json
import zipfile

import numpy as np
import pytest
import torch

from deepmd.dpmodel.output_def import (
    OutputVariableCategory,
    OutputVariableDef,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.pt_expt.entrypoints.compress import (
    compress_model,
)
from deepmd.pt_expt.infer.deep_eval import DeepEval as PtExptDeepEval
from deepmd.pt_expt.kernels.dpa4c.canonical import (
    ensure_registered,
    op_available,
)
from deepmd.pt_expt.kernels.dpa4c.graph_compress import (
    build_compression_artifacts,
    cuda_shape_available,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.utils import (
    canonical_graph,
)
from deepmd.pt_expt.utils.canonical_graph import (
    CANONICAL_LOWER_KIND,
    canonical_graph_from_pairs,
    canonical_index_words,
    validate_canonical_graph_shapes,
    validate_reciprocal_canonical_graph,
)
from deepmd.pt_expt.utils.env import (
    DEVICE,
)
from deepmd.pt_expt.utils.vesin_search import (
    VesinNeighborSearch,
)

from ...dpa4_fixtures import (
    four_atom_spin_inputs,
)

_GEOMETRY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]
_OUT = OutputVariableDef("var", [1], category=OutputVariableCategory.OUT.value)
_DERV_C = OutputVariableDef("var", [1], category=OutputVariableCategory.DERV_C.value)
_DERV_C_REDU = OutputVariableDef(
    "var", [1], category=OutputVariableCategory.DERV_C_REDU.value
)

_GPU = pytest.mark.skipif(
    DEVICE.type != "cuda" or not op_available(),
    reason="CUDA device and compiled canonical DPA4C operator are required",
)


def _nodes(count: int) -> torch.Tensor:
    return torch.tensor([count], dtype=torch.int64)


def _make_evaluator(**metadata) -> PtExptDeepEval:
    evaluator = object.__new__(PtExptDeepEval)
    evaluator.metadata = {
        "dim_fparam": 0,
        "dim_aparam": 0,
        "dim_chg_spin": 0,
        "canonical_requires_reciprocal": False,
        "canonical_requires_source_csr": False,
        **metadata,
    }
    evaluator._device = torch.device("cpu")
    evaluator._dpmodel = None
    evaluator._is_spin = False
    evaluator._charge_state_fold = None
    return evaluator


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


@pytest.mark.parametrize(
    ("metadata", "do_atomic_virial", "expected"),
    [
        ({"lower_input_kind": "nlist"}, False, True),
        ({"lower_input_kind": "graph"}, False, True),
        (
            {
                "lower_input_kind": CANONICAL_LOWER_KIND,
                "topologies": ("all_pairs", "pme_mesh"),
            },
            False,
            False,
        ),
        (
            {
                "lower_input_kind": CANONICAL_LOWER_KIND,
                "canonical_requires_source_csr": True,
            },
            False,
            True,
        ),
        (
            {
                "lower_input_kind": CANONICAL_LOWER_KIND,
                "canonical_requires_source_csr": False,
                "has_message_passing": True,
                "canonical_requires_reciprocal": True,
            },
            False,
            False,
        ),
        (
            {
                "lower_input_kind": CANONICAL_LOWER_KIND,
                "canonical_requires_source_csr": False,
                "has_message_passing": True,
                "canonical_requires_reciprocal": True,
            },
            True,
            True,
        ),
    ],
    ids=[
        "nlist",
        "generic-graph",
        "long-range-topology",
        "capability-required",
        "short-range-duo-ordinary",
        "short-range-duo-atomic-virial",
    ],
)
def test_wants_source_csr_gates(
    metadata: dict, do_atomic_virial: bool, expected: bool
) -> None:
    """The source ordering depends on the graph ABI and the requested outputs."""
    evaluator = _make_evaluator(**metadata)
    assert evaluator._wants_source_csr(do_atomic_virial) is expected


@pytest.mark.parametrize("native_spin", [False, True], ids=["ordinary", "spin"])
@pytest.mark.parametrize("requires_source_csr", [False, True])
def test_real_vesin_request_sequence_packs_source_csr(
    requires_source_csr: bool, native_spin: bool
) -> None:
    """Real Vesin searches pack placeholders and full CSR per request."""
    pytest.importorskip("vesin_torch")

    evaluator = _make_evaluator(
        lower_input_kind=CANONICAL_LOWER_KIND,
        graph_edge_dtype="float32",
        canonical_requires_source_csr=requires_source_csr,
    )
    evaluator._is_spin = native_spin
    evaluator._neighbor_graph_method = "vesin"
    evaluator._vesin_search = VesinNeighborSearch(skin=0.0, sorted=True)
    evaluator._rcut = 1.1
    evaluator.model_path = "model.pte"
    evaluator._is_pt2 = False
    packed = []

    def forward(*inputs):
        packed.append(tuple(value.clone() for value in inputs[:8]))
        return {}

    evaluator.exported_module = forward
    coords = np.array(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]]
    )
    atom_types = np.zeros((1, 4), dtype=np.int32)
    spins = np.zeros((1, 4, 3), dtype=np.float64)
    for outputs in ([_OUT, _DERV_C_REDU], [_OUT, _DERV_C], [_OUT, _DERV_C_REDU]):
        evaluator._eval_model_graph(
            coords,
            None,
            atom_types,
            None,
            None,
            outputs,
            spins=spins if native_spin else None,
        )
    assert [int(inputs[5][-1]) for inputs in packed] == [6, 6, 6]
    assert [inputs[7].numel() for inputs in packed] == (
        [6, 6, 6] if requires_source_csr else [2, 6, 2]
    )
    assert [inputs[6].numel() for inputs in packed] == (
        [5, 5, 5] if requires_source_csr else [2, 5, 2]
    )
    for inputs in packed:
        for index in range(6):
            torch.testing.assert_close(inputs[index], packed[0][index], rtol=0, atol=0)


# ------------------------------------------------------- GPU operator regressions


@_GPU
@pytest.mark.parametrize("physical_edges", [0, 1, 2], ids=["E0", "E1", "E2"])
def test_gpu_n1_storage2_boundary(
    physical_edges: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fused operator frame outputs match at the N=1 two-slot shape boundary."""
    from ..descriptor.test_dpa4c_cuda import (
        _build_descriptor,
        _energy_fitting,
        _fused_arguments,
    )

    ensure_registered()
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
@pytest.mark.parametrize("frames", [1, 2])
@pytest.mark.parametrize(
    ("channels", "lmax", "radial_modes"),
    [(8, 2, 0), (64, 3, 4), (128, 3, 4)],
)
def test_gpu_multinode_request_sequence(
    monkeypatch: pytest.MonkeyPatch,
    frames: int,
    channels: int,
    lmax: int,
    radial_modes: int,
) -> None:
    """Full -> placeholder -> full sequence preserves frame outputs and restores atom virial."""
    from ..descriptor.test_dpa4c_cuda import (
        _build_descriptor,
        _energy_fitting,
        _fused_arguments,
    )

    ensure_registered()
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
    params=[(1, False), (1, True), (2, False), (2, True)],
    ids=["single", "single-spin", "duo", "duo-spin"],
)
def frozen_dpa4c_archive(tmp_path_factory, request):
    """Export nontrivial ordinary and native-spin single/Duo `.pt2` archives."""
    if DEVICE.type != "cuda" or not op_available():
        pytest.skip("CUDA device and compiled canonical DPA4C operator are required")
    pytest.importorskip("vesin_torch")
    n_blocks, native_spin = request.param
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
    model = get_model(config).cuda().eval()
    if not cuda_shape_available(model.get_descriptor()):
        pytest.skip(
            "custom non-preset DPA4C Duo shape requires DEEPMD_ENABLE_DPA4_ALL_SHAPES=ON"
        )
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
@pytest.mark.parametrize("requires_source_csr", [False, True])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("nframes", [1, 2])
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
    evaluator = dp.deep_eval
    assert evaluator._is_spin is native_spin and evaluator._is_pt2
    evaluator._vesin_search = VesinNeighborSearch(skin=1.0, sorted=True)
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
    runner = evaluator._pt2_runner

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

    monkeypatch.setattr(evaluator, "_pt2_runner", inspect_inputs)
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
