# SPDX-License-Identifier: LGPL-3.0-or-later
"""Validate and load precompiled PyTorch programs on the selected device."""

from __future__ import (
    annotations,
)

import json
from typing import (
    TYPE_CHECKING,
)

from deepmd.execution.runtime.torch_version import (
    TORCH_VERSION,
    torch,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.deploy.manifest import (
        Entry,
    )
    from deepmd.deploy.package import (
        Package,
    )


def load_program(
    package: Package, entry: Entry, target: torch.device
) -> Callable[..., dict[str, torch.Tensor]]:
    """Validate the compiled target and ordered dynamic signature before use."""
    installed = TORCH_VERSION.public
    if entry.torch_version != installed:
        raise ValueError(
            f"{entry.entry_id} requires PyTorch {entry.torch_version}, got {installed}"
        )
    names = [slot.name for slot in entry.outputs]
    names.extend(slot.validity for slot in entry.outputs if slot.validity)
    names.extend(slot.contributors for slot in entry.outputs if slot.contributors)
    from torch._inductor.package import (
        AOTICompiledModel,
    )
    from torch.utils._pytree import (
        treespec_loads,
    )

    path = package.program_path(entry.program)
    device = target.index if target.index is not None else -1
    loader = torch._C._aoti.AOTIModelPackageLoader(str(path), "model", False, 1, device)
    program = AOTICompiledModel(loader)
    metadata = program.get_metadata()
    if metadata["AOTI_DEVICE_KEY"] != target.type:
        raise ValueError(f"{entry.program} does not target {target.type}")
    if target.type == "cuda":
        major, minor = torch.cuda.get_device_capability(target)
        capability = f"{major}{minor}"
        if metadata.get("AOTI_COMPUTE_CAPABILITY") != capability:
            raise ValueError(
                f"{entry.program} does not target CUDA capability {capability}"
            )
    inputs, outputs = map(treespec_loads, loader.get_call_spec())
    result = outputs.unflatten(range(outputs.num_leaves))
    # Candidate and selected rows share tensor names and dtypes. Only the
    # physical slot widths distinguish their semantics and type segments.
    widths = json.loads(metadata.get("DEEPMD_NEIGHBOR_SLOTS", "[]"))
    if (
        json.loads(metadata.get("DEEPMD_INPUT_SIGNATURE", "null"))
        != [[slot.name, slot.dtype] for slot in entry.arguments]
        or ("DEEPMD_NEIGHBOR_SLOTS" in metadata) != (entry.layout == "selected")
        or not isinstance(widths, list)
        or any(type(width) is not int for width in widths)
        or tuple(widths) != (entry.neighbor_slots or ())
        or inputs.unflatten(range(inputs.num_leaves))
        != (tuple(range(len(entry.arguments))), {})
        or not isinstance(result, dict)
        or list(result) != names
    ):
        raise ValueError(
            f"Call signature differs from deployment entry {entry.entry_id}"
        )
    return program


def program_input(value: torch.Tensor) -> torch.Tensor:
    """Match AOTI's dense strides, including singleton and empty axes.

    PyTorch accepts any stride on a dimension with one element and on
    tensors with no elements. A contiguous view can therefore still have
    a zero stride from broadcasting. Only these axes need a metadata change.
    """
    if not value.is_contiguous():
        return value.contiguous()
    if min(value.shape, default=2) > 1:
        return value
    size = 1
    strides = []
    for extent in reversed(value.shape):
        strides.append(size)
        size *= max(1, extent)
    strides.reverse()
    if value.stride() == tuple(strides):
        return value
    return value.as_strided(value.shape, strides)
