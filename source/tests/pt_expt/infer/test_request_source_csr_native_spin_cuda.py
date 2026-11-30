# SPDX-License-Identifier: LGPL-3.0-or-later
"""Real frozen native-spin requests restore the source-attributed atom virial."""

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
from deepmd.pt_expt.utils.canonical_graph import (
    CANONICAL_LOWER_KIND,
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


@pytest.fixture(scope="module")
def native_spin_archive(tmp_path_factory):
    """Export one small, nontrivial native-spin model, not a mock runner."""
    pytest.importorskip("vesin_torch")
    config = {
        "type_map": ["Ni", "O"],
        "descriptor": {
            "type": "dpa4c",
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
        "spin": {"use_spin": [True, False], "scheme": "native"},
    }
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
    assert metadata["spin_scheme"] == "native"
    assert metadata["canonical_requires_source_csr"] is False
    return archive


@pytest.mark.parametrize("capability", [False, True, None])
def test_native_spin_request_sequence(
    native_spin_archive, capability, monkeypatch: pytest.MonkeyPatch, tf32_disabled
) -> None:
    """Inspect the actual GPU ABI and compare to the same runner with full CSR."""
    dp = DeepPot(
        str(native_spin_archive), auto_batch_size=False, neighbor_graph_method="vesin"
    )
    evaluator = dp.deep_eval
    assert evaluator._is_spin and evaluator._is_pt2
    # Reuse one cached neighbor order, so this isolates the CSR decision
    # rather than independent CUDA neighbor-search permutations.
    evaluator._vesin_search = VesinNeighborSearch(skin=1.0, sorted=True)
    if capability is None:
        evaluator.metadata.pop("canonical_requires_source_csr")
    else:
        evaluator.metadata["canonical_requires_source_csr"] = capability
    coord, atype, spin, _ = four_atom_spin_inputs()

    with monkeypatch.context() as patch:
        patch.setattr(evaluator, "_wants_source_csr", lambda atomic: True)
        reference = dp.eval(coord, None, atype, atomic=True, spin=spin)
    assert all(np.isfinite(value).all() for value in reference)

    packed = []
    runner = evaluator._pt2_runner

    def inspect_inputs(*inputs):
        packed.append(tuple(value.clone() for value in inputs[:9]))
        return runner(*inputs)

    monkeypatch.setattr(evaluator, "_pt2_runner", inspect_inputs)
    results = [
        dp.eval(coord, None, atype, atomic=atomic, spin=spin)
        for atomic in (False, True, False)
    ]
    assert [int(inputs[5][-1]) for inputs in packed] == [12, 12, 12]
    assert [inputs[7].numel() for inputs in packed] == (
        [2, 12, 2] if capability is False else [12, 12, 12]
    )
    assert [inputs[6].numel() for inputs in packed] == (
        [2, 5, 2] if capability is False else [5, 5, 5]
    )
    for inputs in packed:
        assert all(value.is_cuda for value in inputs)
        for index in (*range(6), 8):
            assert torch.equal(inputs[index], packed[0][index])
    for result, atomic in zip(results, (False, True, False), strict=True):
        indices = range(7) if atomic else (0, 1, 2, 5, 6)
        for value, index in zip(result, indices, strict=True):
            np.testing.assert_array_equal(value, reference[index])
    # Both geometry and active magnetic response must be nontrivial.
    assert np.max(np.abs(reference[1])) > 0
    assert np.max(np.abs(reference[5])) > 1e-8
    assert np.max(np.abs(reference[4])) > 0
    assert np.count_nonzero(reference[5][0, atype[0] == 1]) == 0
