# SPDX-License-Identifier: LGPL-3.0-or-later
"""Isolated-site reference energies for deployment."""

from itertools import (
    chain,
)
from typing import (
    Any,
)

import numpy as np
import torch
from torch.fx.experimental.proxy_tensor import (
    get_proxy_mode,
)

from deepmd.dpmodel.atomic_model.dp_atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.common import (
    PRECISION_DICT,
)
from deepmd.pt_expt.common import (
    module_tensor_versions,
)


def uses_fp64_vacuum(atomic: Any) -> bool:
    """Whether a per-type reference needs a separate FP64 evaluation."""
    fitting = atomic.fitting_net
    return (
        fitting.needs_vacuum_descriptor()
        and not atomic.training
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and get_proxy_mode() is None
        and fitting.uniform_conditioning()
        and any(
            PRECISION_DICT.get(getattr(module, "precision", None)) is np.float32
            for module in chain((fitting,), atomic.descriptor.modules())
        )
    )


def _fp64_record(value: Any) -> Any:
    """Promote both layer specifications and weights of a portable record."""
    if isinstance(value, dict):
        record = {
            key: _fp64_record(item)
            for key, item in value.items()
            if key != "compress" or value.get("@class") != "Descriptor"
        }
        if "precision" in record:
            record["precision"] = "float64"
        if "use_amp" in record:
            record["use_amp"] = False
        return record
    if isinstance(value, list):
        return [_fp64_record(item) for item in value]
    if isinstance(value, np.ndarray) and value.dtype in (np.float16, np.float32):
        return value.astype(np.float64)
    return value


def static_vacuum_bias(atomic: Any) -> torch.Tensor:
    """Return the folded fitting bias on its original device, with shape (ntypes, dim_out).

    A rounding error in the isolated-site energy repeats at every site of
    the same type. Evaluate the portable model in FP64 on the CPU, free of
    accelerator bindings and tabulation, and let the atomic model fold all
    additive site energies with the same masks and reference conditions.
    """
    reference = DPAtomicModel(
        descriptor=DPAtomicModel.base_descriptor_cls.deserialize(
            _fp64_record(atomic.descriptor.serialize())
        ),
        fitting=DPAtomicModel.base_fitting_cls.deserialize(
            _fp64_record(atomic.fitting_net.serialize())
        ),
        type_map=atomic.type_map,
        preset_out_bias=atomic.preset_out_bias,
        atom_exclude_types=atomic.atom_exclude_types,
    )
    if not atomic.uses_graph_lower() and reference.uses_graph_lower():
        reference.descriptor.disable_graph_lower()
    reference.fold_vacuum_reference()
    return atomic.fitting_net.bias_atom_e.new_tensor(reference.fitting_net.bias_atom_e)


def cached_vacuum_bias(atomic: Any) -> torch.Tensor:
    """Reuse a static bias while the model tensors and graph route are unchanged."""
    versions = module_tensor_versions(atomic)
    if versions is None:
        return static_vacuum_bias(atomic)
    key = (atomic.fitting_net.bias_atom_e.device, atomic.uses_graph_lower(), versions)
    cached = getattr(atomic, "_vacuum_bias_cache", None)
    if cached is None or cached[0] != key:
        cached = (key, static_vacuum_bias(atomic))
        atomic._vacuum_bias_cache = cached
    return cached[1]
