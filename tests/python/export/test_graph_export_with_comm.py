# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph export of separate border programs and native-spin halo exchanges."""

import copy

import pytest
import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.graph import (
    GraphInputs,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)

from ...cases.data.exchange import (
    _self_exchange,
)
from ...cases.models.bounded_descriptors import (
    DPA2_CONFIG,
)
from ...cases.models.dpa4 import (
    dpa4_model_config,
)
from .export_helpers import (
    graph_example,
    trace_model,
)


def test_graph_with_comm_n_local_is_separate_device_input() -> None:
    """Owned-node reductions use a device count and atom parameters use all rows."""
    config = copy.deepcopy(DPA2_CONFIG)
    config["fitting_net"]["numb_aparam"] = 1
    model = get_model(config).eval()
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
    assert lower.input_names == (
        *GraphInputs.program_fields(magnetic=False),
        "send_list",
        "send_proc",
        "recv_proc",
        "send_num",
        "recv_num",
        "communicator",
        "nlocal",
        "nghost",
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
    **dpa4_model_config(),
    "spin": {"use_spin": [True, False], "scheme": "native"},
}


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
    from deepmd.config.factory import get_model as _get_dp_model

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
    assert lower.metadata["spin_scheme"] == "native"
    assert "virtual_scale" not in lower.metadata
    expected = GraphInputs.program_fields(magnetic=True)
    if reads_border:
        expected += ("communicator", "halo_send", "halo_swaps")
    assert lower.input_names == expected
    for key in ("energy", "force", "force_mag", "mask_mag"):
        assert key in lower.metadata["output_keys"], (
            f"{key} missing from the graph-spin outputs"
        )
