# SPDX-License-Identifier: LGPL-3.0-or-later
import torch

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
