# SPDX-License-Identifier: LGPL-3.0-or-later
"""Decode model state written by pt_expt."""

from typing import (
    Any,
)


def merge_network_aliases(state: dict[str, Any]) -> None:
    """Retain one copy of each registered network after checking its aliases.

    The optimizer path names each network by its numeric index. The evaluation
    list registers the same layers again. DPA4 fitting networks register a third
    path. Separately stored copies must agree in dtype, shape and value.
    """
    import torch

    for key in tuple(state):
        owner, marker, path = key.rpartition("._module_networks.")
        if not marker or owner == "model":
            continue
        aliases = (
            ("_networks", "networks")
            if owner.endswith(".fitting_net.nets")
            else ("_networks",)
        )
        for name in aliases:
            alias = f"{owner}.{name}.{path}"
            if alias not in state:
                continue
            weight = state[key]
            other = state.pop(alias)
            if (
                not isinstance(weight, torch.Tensor)
                or not isinstance(other, torch.Tensor)
                or weight.dtype != other.dtype
                or not (weight.is_set_to(other) or torch.equal(weight, other))
            ):
                raise ValueError(
                    f"Conflicting checkpoint weights at {key!r} and {alias!r}."
                )
