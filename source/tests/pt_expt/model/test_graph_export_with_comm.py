# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph export of separate border programs and native-spin halo exchanges."""

import copy

import pytest
import torch

from deepmd.pt_expt.export.metadata import (
    Communication,
    communication,
)
from deepmd.pt_expt.model.get_model import get_model as _get_pt_expt_model
from deepmd.pt_expt.runtime.env import (
    DEVICE,
)

from ..export_helpers import (
    graph_example,
    trace_model,
)
from .test_dpa4_export import (
    _DPA4_CONFIG,
)
from .test_export_with_comm import (
    _self_exchange,
)

# DPA2 exchanges repformer features on both dense and graph lowers.
DPA2_CONFIG = {
    "type_map": ["O", "H"],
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

# A single DPA1 descriptor evaluates the graph without cross-rank exchange.
DPA1_CONFIG = {
    "type_map": ["O", "H"],
    "descriptor": {
        "type": "se_atten",
        "sel": 10,
        "rcut_smth": 2.0,
        "rcut": 4.0,
        "neuron": [2, 4],
        "axis_neuron": 2,
        "attn": 4,
        "attn_layer": 0,
        "attn_dotr": True,
        "attn_mask": False,
        "activation_function": "tanh",
        "scaling_factor": 1.0,
        "normalize": True,
        "temperature": 1.0,
        "type_one_side": True,
        "seed": 1,
    },
    "fitting_net": {
        "neuron": [4, 4],
        "resnet_dt": True,
        "seed": 1,
    },
}


def test_graph_with_comm_n_local_is_separate_device_input() -> None:
    """Owned-node reductions use a device count and atom parameters use all rows."""
    config = copy.deepcopy(DPA2_CONFIG)
    config["fitting_net"]["numb_aparam"] = 1
    model = _get_pt_expt_model(config).eval()
    lower = trace_model(
        {"model": model.serialize()},
        with_comm=True,
        do_atomic_virial=True,
        lower_kind="graph",
    )
    args, _ = lower.program.example_inputs
    assert lower.input_names[2] == "n_local"
    assert args[2].device.type == DEVICE.type
    assert all(t.device.type == "cpu" for t in args[-8:])
    loaded = lower.program.module()
    placeholders = loaded.graph.find_nodes(op="placeholder")
    assert len(placeholders) == 21, (
        f"graph with-comm program must accept 21 positional inputs "
        f"(13 graph-base incl. n_local + 8 comm); got {len(placeholders)}"
    )

    # Site three is part of the connected cluster. Removing it from the
    # owned prefix changes the reduction while the same two ghosts exchange.
    nlocal, nghost = 4, 2
    sample = graph_example(
        model, nframes=1, nloc=nlocal + nghost, dtype=torch.float64, device=DEVICE
    )
    aparam = sample.named()["aparam"]
    assert aparam.shape == (nlocal + nghost, 1)
    owners = torch.arange(nghost, dtype=torch.int32, device="cpu")

    def run(n_local_val: int, nswap: int) -> torch.Tensor:
        comm = _self_exchange(owners, nlocal, nswap)
        n_local = torch.tensor([n_local_val], dtype=torch.int64, device=DEVICE)
        out = loaded(*sample.args[:2], n_local, *sample.args[3:], *comm)
        return out["energy"]

    e_full = run(nlocal, 1)
    torch.testing.assert_close(run(nlocal, 2), e_full)
    e_fewer = run(nlocal - 1, 2)
    assert torch.isfinite(e_full).all() and torch.isfinite(e_fewer).all()
    assert not torch.allclose(e_full, e_fewer), (
        "owned-energy reduction must consume the dedicated n_local input"
    )

    aparam.fill_(1.0)
    assert not torch.allclose(run(nlocal, 1), e_full)


_NATIVE_SPIN_CONFIG = {
    **copy.deepcopy(_DPA4_CONFIG),
    "spin": {"use_spin": [True, False], "scheme": "native"},
}


def test_native_spin_graph_communicates_in_main_program() -> None:
    """Native spin exchanges graph features in the main program."""
    model = _get_pt_expt_model(copy.deepcopy(_NATIVE_SPIN_CONFIG)).to("cpu").eval()
    assert model.atomic_model.has_message_passing_across_ranks()
    assert communication(model, "graph") is Communication.MAIN
    assert communication(model, "nlist") is Communication.LOCAL


def _dpa4c_native_spin_config(n_blocks: int) -> dict:
    return {
        "type_map": ["Ni", "O"],
        "descriptor": {
            "type": "dpa4c",
            "rcut": 4.0,
            "channels": 8,
            "lmax": 2,
            "n_radial": 4,
            "n_blocks": n_blocks,
            "precision": "float64",
            "seed": 7,
        },
        "fitting_net": {"neuron": [8, 8], "precision": "float64", "seed": 7},
        "spin": {"use_spin": [True, False], "scheme": "native"},
    }


@pytest.mark.parametrize(
    ("config", "reads_border"),
    [
        (_NATIVE_SPIN_CONFIG, True),
        (_dpa4c_native_spin_config(1), False),
        (_dpa4c_native_spin_config(2), True),
    ],
    ids=["dpa4", "dpa4c_one_block", "dpa4c_two_blocks"],
)
def test_native_spin_graph_lower_takes_border_plan(
    config: dict, reads_border: bool
) -> None:
    """The graph-spin ABI ends with the border plan when further blocks exchange.

    The communicator, send list and swap table follow the 14 graph-spin
    arguments only when the main program performs a halo exchange.
    """
    from deepmd.dpmodel.model.model import get_model as _get_dp_model

    dp_cfg = copy.deepcopy(config)
    dp_cfg.pop("type", None)  # generic builder; the dpa4 alias routes alike
    data = {
        "model": _get_dp_model(dp_cfg).serialize(),
        "model_def_script": copy.deepcopy(config),
    }
    lower = trace_model(data, lower_kind="graph")
    assert lower.metadata["graph_main_halo"] is reads_border
    assert lower.metadata["has_comm_artifact"] is False
    assert lower.metadata["has_message_passing"] is reads_border
    placeholders = lower.program.module().graph.find_nodes(op="placeholder")
    expected = 17 if reads_border else 14
    assert len(placeholders) == expected, (
        f"graph-spin program must accept {expected} positional inputs; got "
        f"{len(placeholders)}"
    )
    for key in ("energy", "force", "force_mag", "mask_mag"):
        assert key in lower.metadata["output_keys"], (
            f"{key} missing from the graph-spin outputs"
        )
