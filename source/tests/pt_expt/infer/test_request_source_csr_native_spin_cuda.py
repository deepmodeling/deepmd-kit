# SPDX-License-Identifier: LGPL-3.0-or-later
"""Real frozen single/Duo requests restore source-attributed atom virials."""

import json
import zipfile
from importlib import (
    import_module,
)

import numpy as np
import pytest
import torch

from deepmd.infer import (
    DeepPot,
)
from deepmd.pt_expt.entrypoints.compress import (
    compress_model,
)
from deepmd.pt_expt.kernels.dpa4c.graph_compress import (
    op_available,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.utils import (
    canonical_graph,
)
from deepmd.pt_expt.utils.canonical_graph import (
    CANONICAL_LOWER_KIND,
    canonical_index_words,
)
from deepmd.pt_expt.utils.vesin_search import (
    VesinNeighborSearch,
)

from ...dpa4_fixtures import (
    four_atom_spin_inputs,
)

# Match the other standalone CUDA source-CSR regression modules.
import_module("deepmd.pt")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not op_available(),
    reason="CUDA and the compiled DPA4C operator are required",
)


@pytest.fixture(
    scope="module",
    params=[(1, False), (1, True), (2, False), (2, True)],
    ids=["single", "single-spin", "duo", "duo-spin"],
)
def native_spin_archive(tmp_path_factory, request):
    """Export nontrivial ordinary/native-spin models, not mock runners."""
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
    generator = torch.Generator(device="cpu").manual_seed(29)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.numel() and not bool((parameter != 0).any()):
                parameter.copy_(
                    0.02
                    * torch.randn(parameter.shape, generator=generator).to(parameter)
                )
    archive = tmp_path_factory.mktemp("native_spin_source_csr") / "model.pt2"
    compress_model(model, str(archive), model_def_script=config, with_comm=False)
    with zipfile.ZipFile(archive) as package:
        name = next(n for n in package.namelist() if n.endswith("extra/metadata.json"))
        metadata = json.loads(package.read(name))
    assert metadata["lower_input_kind"] == CANONICAL_LOWER_KIND
    assert metadata["canonical_evaluator"] == "dpa4c"
    if native_spin:
        assert metadata["spin_scheme"] == "native"
    assert metadata["has_message_passing"] is (n_blocks == 2)
    if n_blocks == 2:
        assert metadata["canonical_requires_reciprocal"] is True
    assert metadata["canonical_requires_source_csr"] is False
    return archive, native_spin


@pytest.mark.parametrize("capability", [False, True, None])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("nframes", [1, 2])
def test_native_spin_request_sequence(
    native_spin_archive,
    capability,
    periodic,
    nframes,
    monkeypatch: pytest.MonkeyPatch,
    tf32_disabled,
) -> None:
    """Inspect the actual GPU ABI and compare to the same runner with full CSR."""
    archive, native_spin = native_spin_archive
    dp = DeepPot(str(archive), auto_batch_size=False, neighbor_graph_method="vesin")
    evaluator = dp.deep_eval
    assert evaluator._is_spin is native_spin and evaluator._is_pt2
    # Reuse the search storage; CUDA searches can still permute edge order.
    evaluator._vesin_search = VesinNeighborSearch(skin=1.0, sorted=True)
    if capability is None:
        evaluator.metadata.pop("canonical_requires_source_csr")
    else:
        evaluator.metadata["canonical_requires_source_csr"] = capability
    coord, atype, spin, _ = four_atom_spin_inputs()
    coord = np.repeat(coord, nframes, axis=0)
    spin = np.repeat(spin, nframes, axis=0)
    if nframes == 2:
        # Distinct frames exercise flattened global CSR offsets, not a repeated
        # output that could hide accidental mixing of the two node sets.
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
        # The core graph has eight CUDA tensors; native spin adds the ninth.
        # A further ordinary-Duo argument can be a CPU communication plan.
        packed.append(
            tuple(value.clone() for value in inputs[: 9 if native_spin else 8])
        )
        # Compare the actual packed graph, not a separate neighbor search.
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
    # The generic edge_force_virial needs full CSR even without atom virials.
    # Record actual AOTI dispatch, not just the export's capability metadata.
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
        [2, edges, 2] if capability is False else [edges] * 3
    )
    assert [inputs[6].numel() for inputs in packed] == (
        [2, rows, 2] if capability is False else [rows] * 3
    )
    if evaluator.metadata["canonical_requires_reciprocal"]:
        assert reciprocal_checks == [inputs[7].numel() for inputs in packed]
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
    # Both geometry and active magnetic response must be nontrivial.
    assert np.max(np.abs(results[1][1])) > 0
    assert np.max(np.abs(results[1][4])) > 0
    if native_spin:
        assert np.max(np.abs(results[1][5])) > 1e-8
        assert np.count_nonzero(results[1][5][0, atype[0] == 1]) == 0
