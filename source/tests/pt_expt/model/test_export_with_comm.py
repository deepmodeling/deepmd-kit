# SPDX-License-Identifier: LGPL-3.0-or-later
"""AOTInductor round trip for a model with inter-rank communication.

The regular and MPI programs must agree when the single-rank exchange
reproduces the mapping from ghost atoms to their local owners.
"""

import copy
import json
import os
import zipfile
from pathlib import (
    Path,
)

import pytest
import torch

from deepmd.pt_expt.export.inputs import (
    TraceInputs,
)
from deepmd.pt_expt.export.metadata import (
    Communication,
    communication,
)
from deepmd.pt_expt.export.serialization import (
    deserialize_to_file,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.runtime.env import (
    DEVICE,
)

from ..export_helpers import (
    trace_model,
)

_DPA3_CONFIG = {
    "type_map": ["O", "H"],
    "descriptor": {
        "type": "dpa3",
        "repflow": {
            "n_dim": 8,
            "e_dim": 6,
            "a_dim": 4,
            "nlayers": 1,
            "e_rcut": 4.0,
            "e_rcut_smth": 0.5,
            "e_sel": 12,
            "a_rcut": 3.5,
            "a_rcut_smth": 0.5,
            "a_sel": 8,
            "axis_neuron": 4,
            "update_angle": False,
        },
        "use_loc_mapping": False,
    },
    "fitting_net": {"neuron": [16, 16], "seed": 1},
}


def _self_comm_dict(
    owners: torch.Tensor, nlocal: int, nswap: int = 1
) -> dict[str, torch.Tensor]:
    """Split a live host owner list into consecutive self exchanges.

    The caller retains the contiguous owner buffer until the exchange and
    its backward pass finish. The address table borrows the group pointers.
    """
    assert owners.device.type == "cpu" and owners.dtype == torch.int32
    assert owners.ndim == 1 and owners.is_contiguous()
    groups = owners.tensor_split(nswap)
    counts = owners.new_tensor([group.numel() for group in groups])
    return {
        "send_list": owners.new_tensor(
            [group.data_ptr() for group in groups], dtype=torch.int64
        ),
        "send_proc": owners.new_zeros(nswap),
        "recv_proc": owners.new_zeros(nswap),
        "send_num": counts,
        "recv_num": counts.clone(),
        "communicator": owners.new_zeros(1, dtype=torch.int64),
        "nlocal": owners.new_tensor(nlocal),
        "nghost": owners.new_tensor(owners.numel()),
    }


def _self_exchange(
    owners: torch.Tensor, nlocal: int, nswap: int
) -> tuple[torch.Tensor, ...]:
    return tuple(_self_comm_dict(owners, nlocal, nswap).values())


@pytest.mark.skipif(
    os.environ.get("CI") == "true",
    reason="AOTInductor compile is slow (~30s); run locally only by default.",
)
def test_pt2_dual_artifact_for_gnn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A single-rank border exchange reproduces the dense ghost mapping."""
    from torch._inductor import (
        aoti_load_package,
    )

    model = get_model(_DPA3_CONFIG).to("cpu").eval()
    pt2_path = str(tmp_path / "test_dpa3.pt2")
    deserialize_to_file(pt2_path, {"model": model.serialize()})

    border_path = tmp_path / "border.pt2"
    with zipfile.ZipFile(pt2_path) as archive:
        assert {name.partition("/")[0] for name in archive.namelist()} == {"model"}
        meta = json.loads(archive.read("model/extra/metadata.json"))
        border_path.write_bytes(
            archive.read("model/data/deepmd/forward_lower_with_comm.pt2")
        )
    assert meta["has_comm_artifact"] is True
    regular = aoti_load_package(pt2_path)

    # In a ten-angstrom cell each atom sees only the other atom's image.
    # The two ghost rows carry different species and therefore distinct features.
    nloc = 2
    coord = torch.zeros((1, 4, 3), dtype=torch.float64, device=DEVICE)
    coord[0, :, 0] = coord.new_tensor([1.0, 9.0, 11.0, -1.0])
    atype = torch.tensor([[0, 1, 0, 1]], dtype=torch.int64, device=DEVICE)
    mapping = torch.tensor([[0, 1, 0, 1]], dtype=torch.int64, device=DEVICE)
    nlist = torch.full(
        (1, nloc, sum(model.get_sel())), -1, dtype=torch.int64, device=DEVICE
    )
    nlist[0, :, 0] = nlist.new_tensor([3, 2])
    sample = (coord, atype, nlist, mapping, None, None, None)

    expected = regular(*sample)
    monkeypatch.setenv("AOTI_RUNTIME_CHECK_INPUTS", "1")
    with_comm = aoti_load_package(str(border_path))
    owners = mapping[0, nloc:].to(device="cpu", dtype=torch.int32).contiguous()
    for nswap in (1, 2, 6):
        comm = _self_exchange(owners, nloc, nswap)
        torch.testing.assert_close(
            with_comm(*sample, *comm), expected, rtol=0, atol=1e-10
        )

    # Swapping the two owners must change the energy on the same geometry.
    owners.copy_(owners.flip(0))
    swapped = with_comm(*sample, *_self_exchange(owners, nloc, 2))
    assert not torch.allclose(swapped["energy"], expected["energy"], rtol=0, atol=1e-10)


def test_border_inputs_without_ghosts() -> None:
    """Empty swaps retain valid host addresses and leave the node rows intact."""
    inputs = TraceInputs()
    inputs.add_communication(nloc=4, nghost=0, nswap=5)
    send_list, send_proc, recv_proc, send_num, recv_num, comm, nlocal, nghost = (
        inputs.args
    )
    assert all(value.device.type == "cpu" for value in inputs.args)
    for value in (send_list, send_proc, recv_proc, send_num, recv_num):
        assert value.shape == (5,)
    assert torch.all(send_list != 0)
    assert not send_num.any() and not recv_num.any()
    assert comm.shape == (1,)
    assert nlocal.item() == 4
    assert nghost.item() == 0

    rows = torch.arange(12, dtype=torch.float64, device=DEVICE).reshape(4, 3)
    result = torch.ops.deepmd_export.border_op(
        *inputs.args[:5], rows.clone(), *inputs.args[5:]
    )
    torch.testing.assert_close(result, rows)


def test_hybrid_gnn_uses_separate_border_program() -> None:
    """A single GNN child requires a border program for the entire hybrid."""
    config = {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "hybrid",
            "list": [
                # Non-GNN child.
                {
                    "type": "se_e2_a",
                    "sel": [12, 12],
                    "rcut": 4.0,
                    "rcut_smth": 0.5,
                    "neuron": [4, 8],
                    "axis_neuron": 4,
                    "seed": 1,
                },
                # GNN child (DPA3).
                {
                    "type": "dpa3",
                    "repflow": {
                        "n_dim": 4,
                        "e_dim": 4,
                        "a_dim": 4,
                        "nlayers": 1,
                        "e_rcut": 4.0,
                        "e_rcut_smth": 0.5,
                        "e_sel": 8,
                        "a_rcut": 3.5,
                        "a_rcut_smth": 0.5,
                        "a_sel": 4,
                        "axis_neuron": 4,
                        "update_angle": False,
                    },
                    "use_loc_mapping": False,
                },
            ],
        },
        "fitting_net": {"neuron": [8, 8], "seed": 1},
    }
    model = get_model(config).to("cpu").eval()
    assert communication(model, "nlist") is Communication.SEPARATE


def test_dense_border_program_round_trip(tmp_path: Path) -> None:
    """The serialized graph retains the dense ABI and eight border inputs."""
    model = get_model(_DPA3_CONFIG).to("cpu").eval()
    lower = trace_model({"model": model.serialize()}, with_comm=True)
    assert lower.metadata["has_comm_artifact"] is True
    assert "energy" in lower.metadata["output_keys"]
    path = tmp_path / "border.pte"
    torch.export.save(lower.program, path)
    loaded = torch.export.load(path)
    assert len(loaded.graph_signature.user_inputs) == 15


_DPA2_CHILD_CONFIG = {
    "descriptor": {
        "type": "dpa2",
        "repinit": {
            "rcut": 4.0,
            "rcut_smth": 0.5,
            "nsel": 10,
            "neuron": [4, 8],
            "axis_neuron": 2,
        },
        "repformer": {
            "rcut": 3.0,
            "rcut_smth": 0.5,
            "nsel": 6,
            "nlayers": 1,
            "g1_dim": 8,
            "g2_dim": 4,
        },
    },
    "fitting_net": {"neuron": [8, 8], "seed": 1},
}


def _build_two_dpa2_linear_model() -> torch.nn.Module:
    """Linear composition of two DPA2 children."""
    config = {
        "type": "linear_ener",
        "type_map": ["O", "H"],
        "models": [
            copy.deepcopy(_DPA2_CHILD_CONFIG),
            copy.deepcopy(_DPA2_CHILD_CONFIG),
        ],
        "weights": "mean",
    }
    return get_model(config).to("cpu").eval()


def test_linear_dpa2_border_programs() -> None:
    """Both graph and dense DPA2 compositions exchange ghost features."""
    model = _build_two_dpa2_linear_model()
    assert communication(model, "graph") is Communication.SEPARATE
    assert communication(model, "nlist") is Communication.SEPARATE


def test_bridged_dpa4_border_program() -> None:
    """DPA4 supports cross-rank exchanges only on the graph lower."""
    from .test_zbl_bridging import (
        ZBL_CONFIG,
    )

    model = get_model(copy.deepcopy(ZBL_CONFIG)).to("cpu").eval()
    assert communication(model, "graph") is Communication.SEPARATE
    assert communication(model, "nlist") is Communication.LOCAL
