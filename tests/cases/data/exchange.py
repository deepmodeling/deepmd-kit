# SPDX-License-Identifier: LGPL-3.0-or-later
import torch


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
    comm = _self_comm_dict(owners, nlocal, nswap)
    return (
        comm["send_list"],
        comm["send_proc"],
        comm["recv_proc"],
        comm["send_num"],
        comm["recv_num"],
        comm["communicator"],
        comm["nlocal"],
        comm["nghost"],
    )
