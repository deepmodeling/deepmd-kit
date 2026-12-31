# SPDX-License-Identifier: LGPL-3.0-or-later
"""Request-aware source CSR omission for compact canonical inference."""

import copy
import json
import zipfile
from pathlib import (
    Path,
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
from deepmd.execution.kernels.dpa4c import (
    canonical,
)
from deepmd.execution.kernels.dpa4c.canonical import (
    op_available,
)
from deepmd.execution.neighbor import (
    canonical_graph,
)
from deepmd.execution.neighbor.canonical_graph import (
    canonical_index_words,
)
from deepmd.execution.neighbor.vesin.search import (
    is_vesin_torch_available,
)
from deepmd.execution.programs.contract import (
    CanonicalInputs,
    CanonicalRoute,
    CanonicalStatus,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.export.compress import (
    compress_model,
)
from deepmd.export.serialization import (
    serialize_from_file,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.infer.graph.program import (
    BoxedGraph,
)
from deepmd.infer.session.torch import (
    InferenceSession,
)

from ...cases.models.dpa4 import (
    four_atom_spin_inputs,
)
from .metadata import (
    canonical_evaluator,
)

_GEOMETRY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]
_GPU = pytest.mark.skipif(
    DEVICE.type != "cuda" or not op_available(),
    reason="CUDA device and compiled canonical DPA4C operator are required",
)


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


def _canonical_evaluator(requires_source_csr: bool, native_spin: bool) -> DeepPot:
    """Bind a recording compact program to a real Vesin neighbor search."""
    config = _dpa4c_config(1, native_spin)
    model = get_model(config).cpu().eval()
    route = CanonicalRoute(
        status=CanonicalStatus.SELECTED,
        engine=None if requires_source_csr else canonical,
        requires_source_csr=requires_source_csr,
        requires_reciprocal=False,
    )
    return canonical_evaluator(model, config, route, method="vesin")


def _check_packed_requests(
    packed: list[CanonicalInputs], *, edges: int, nodes: int, required: bool
) -> None:
    """A source transpose is optional only for frame virials."""
    for inputs, atomic in zip(packed, (False, True, False), strict=True):
        assert int(inputs.destination_row_ptr[-1]) == edges
        assert inputs.source_order.numel() == (edges if atomic or required else 2)
        assert inputs.source_row_ptr.numel() == (nodes + 1 if atomic or required else 2)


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
    with InferenceSession(model, device="cpu") as evaluator:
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


@pytest.mark.parametrize("native_spin", [False, True], ids=["ordinary", "spin"])
@pytest.mark.parametrize("requires_source_csr", [False, True])
def test_real_vesin_request_sequence_packs_source_csr(
    requires_source_csr: bool, native_spin: bool
) -> None:
    """Real Vesin searches pack placeholders and full CSR per request."""
    if not is_vesin_torch_available(torch.device("cpu")):
        pytest.skip("Vesin is unavailable on CPU")

    coords = np.array(
        [[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [6.0, 0.0, 0.0], [9.0, 0.0, 0.0]]]
    )
    atom_types = np.zeros((1, 4), dtype=np.int32)
    spins = np.arange(12, dtype=np.float64).reshape(1, 4, 3)
    with _canonical_evaluator(requires_source_csr, native_spin) as dp:
        evaluator = dp.session
        # The recording program has no physical outputs. A declared yet
        # missing field must be diagnosed rather than returned as NaNs.
        for key in ("virial", "atom_virial", "virial"):
            with pytest.raises(RuntimeError, match=key):
                dp.predict(
                    coords,
                    None,
                    atom_types,
                    output=key,
                    spin=spins if native_spin else None,
                )
        packed = []
        for call in evaluator.graph.runner.call_args_list:
            assert len(call.args) == (9 if native_spin else 8)
            inputs = CanonicalInputs(*call.args)
            packed.append(inputs)
            if native_spin:
                torch.testing.assert_close(
                    inputs.spin, torch.from_numpy(spins[0]).float()
                )
        for inputs in packed[1:]:
            torch.testing.assert_close(inputs[:6], packed[0][:6], rtol=0, atol=0)
    _check_packed_requests(packed, edges=6, nodes=4, required=requires_source_csr)


@pytest.fixture(
    scope="module",
    params=[(1, False), (2, True)],
    ids=["single", "duo-spin"],
)
def frozen_dpa4c_archive(
    tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest
) -> tuple[Path, bool]:
    """Export ordinary single-block and native-spin Duo archives."""
    if not is_vesin_torch_available(DEVICE):
        pytest.skip(f"Vesin is unavailable on {DEVICE}")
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
def test_live_canonical_weights(
    frozen_dpa4c_archive: tuple[Path, bool], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A live engine reproduces the package and follows a replaced bias."""
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    archive, native_spin = frozen_dpa4c_archive
    coord, atype, spin, _ = four_atom_spin_inputs()
    moments = spin if native_spin else None
    record = serialize_from_file(str(archive))
    with (
        DeepPot(str(archive), neighbor_graph_method="vesin") as frozen,
        DeepPot(record, neighbor_graph_method="vesin", neighbor_skin=0.5) as live,
    ):
        assert live.metadata["canonical_evaluator"] == "dpa4c"
        shifted = coord.copy()
        shifted[0, 0, 0] += 0.05
        geometries = (coord, shifted)
        references = [
            frozen.predict(frame, None, atype, atomic=True, spin=moments)
            for frame in geometries
        ]
        assert not np.allclose(references[0]["force"], references[1]["force"])
        for index in (0, 1, 0, 1, 0):
            result = live.predict(
                geometries[index], None, atype, atomic=True, spin=moments
            )
            for name, value in references[index].items():
                np.testing.assert_allclose(result[name], value, atol=1e-6, rtol=1e-5)

        model = live.get_model()
        atomic = copy.deepcopy(model.atomic_model)
        atomic.fitting_net.bias_atom_e = atomic.fitting_net.bias_atom_e + 0.5
        model.atomic_model = atomic
        updated = live.predict(coord, None, atype, atomic=True, spin=moments)
        offsets = {"energy": 0.5 * atype.size, "atom_energy": 0.5}
        for name, value in references[0].items():
            expected = value + offsets[name] if name in offsets else value
            np.testing.assert_allclose(updated[name], expected, atol=1e-6, rtol=1e-5)


@_GPU
@pytest.mark.parametrize(
    ("requires_source_csr", "periodic", "nframes"),
    [(False, False, 1), (False, True, 2), (True, True, 1)],
)
def test_gpu_frozen_request_sequence(
    frozen_dpa4c_archive: tuple[Path, bool],
    requires_source_csr: bool,
    periodic: bool,
    nframes: int,
    monkeypatch: pytest.MonkeyPatch,
    tf32_disabled: None,
) -> None:
    """Verify AOTI dispatch, ABI packing, reciprocity, and bitwise parity."""
    archive, native_spin = frozen_dpa4c_archive
    dp = DeepPot(str(archive), auto_batch_size=False, neighbor_graph_method="vesin")
    evaluator = dp.session
    assert evaluator.has_spin is native_spin
    assert isinstance(evaluator.graph.runner, BoxedGraph)
    # Force the complete source transpose as a numerical control for frame requests.
    evaluator.metadata["canonical_requires_source_csr"] = requires_source_csr

    coord, atype, spin, neighbors = four_atom_spin_inputs()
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

    def inspect_reciprocal(graph: canonical_graph.CanonicalGraph) -> None:
        reciprocal_checks.append(graph.source_order.numel())
        validate_reciprocal(graph)

    monkeypatch.setattr(
        canonical_graph, "validate_reciprocal_canonical_graph", inspect_reciprocal
    )
    runner = evaluator.graph.runner

    def inspect_inputs(*inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        # The compact program can append communication tensors after spin.
        width = 9 if native_spin else 8
        fields = CanonicalInputs(*(value.clone() for value in inputs[:width]))
        packed.append(fields)
        source = canonical_index_words(fields.source).to(torch.int64)
        order = torch.argsort(source, stable=True)
        rows = torch.searchsorted(
            source.index_select(0, order),
            torch.arange(fields.destination_row_ptr.numel(), device=source.device),
        )
        full = fields._replace(source_order=order, source_row_ptr=rows)
        reference = runner(*full.tensor_args(), *inputs[width:])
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

    natoms = coord.shape[1]
    _check_packed_requests(
        packed,
        edges=12 * nframes,
        nodes=natoms * nframes,
        required=requires_source_csr,
    )
    # Vesin emits both orientations of each image pair.
    assert not reciprocal_checks
    # The 20 Å box excludes all periodic images of the four-atom cluster.
    expected = neighbors + np.arange(nframes)[:, None, None] * natoms
    for inputs in packed:
        assert all(value.is_cuda for value in inputs.tensor_args())
        np.testing.assert_array_equal(
            inputs.destination_row_ptr.cpu().numpy(),
            np.arange(nframes * natoms + 1) * 3,
        )
        source = canonical_index_words(inputs.source)[: expected.size].cpu().numpy()
        source = source.reshape(expected.shape)
        np.testing.assert_array_equal(np.sort(source, axis=-1), expected)
        vectors = coord.reshape(-1, 3)[source] - coord[:, :, None, :]
        np.testing.assert_allclose(
            inputs.edge_vec[: expected.size].cpu().numpy(),
            vectors.reshape(-1, 3),
            atol=1e-6,
        )

    for result, atomic, reference in zip(
        results, (False, True, False), references, strict=True
    ):
        shapes = {
            "energy": (nframes, 1),
            "force": (nframes, natoms, 3),
            "virial": (nframes, 9),
        }
        if atomic:
            shapes["atom_energy"] = (nframes, natoms, 1)
            shapes["atom_virial"] = (nframes, natoms, 9)
        if native_spin:
            shapes["force_mag"] = (nframes, natoms, 3)
            shapes["mask_mag"] = (nframes, natoms, 1)
        for value, (name, shape) in zip(result, shapes.items(), strict=True):
            assert value.shape == shape
            expected = reference[name].detach().cpu().numpy().reshape(shape)
            np.testing.assert_array_equal(value, expected, err_msg=name)

    assert np.max(np.abs(results[1][1])) > 0
    assert np.max(np.abs(results[1][4])) > 0
    if native_spin:
        assert np.max(np.abs(results[1][5])) > 1e-8
        assert np.count_nonzero(results[1][5][0, atype[0] == 1]) == 0
