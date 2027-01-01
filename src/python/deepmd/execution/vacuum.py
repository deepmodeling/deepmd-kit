# SPDX-License-Identifier: LGPL-3.0-or-later
"""Isolated-site reference energies for deployment."""

from itertools import (
    chain,
)
from typing import (
    Any,
)

import ml_dtypes
import numpy as np
import torch
from torch.fx.experimental.proxy_tensor import (
    get_proxy_mode,
)

from deepmd.dpmodel.precision import (
    PRECISION_DICT,
)
from deepmd.execution.contract import (
    has_portable_components,
)
from deepmd.execution.layers.module import (
    cached_inference_weights,
)
from deepmd.execution.runtime.target import (
    kernel_target,
)

_LOW_PRECISIONS = frozenset((np.float16, ml_dtypes.bfloat16, np.float32))


def _is_low_precision(module: Any) -> bool:
    """Whether a component declares a floating precision narrower than FP64."""
    precision = getattr(module, "precision", None)
    return (
        isinstance(precision, str)
        and PRECISION_DICT.get(precision.lower()) in _LOW_PRECISIONS
    )


def can_fold_vacuum_in_fp64(atomic: Any) -> bool:
    """Whether a uniform vacuum reference should be evaluated in FP64."""
    fitting = atomic.fitting_net
    return (
        not torch.compiler.is_compiling()
        and get_proxy_mode() is None
        and fitting.needs_vacuum_descriptor()
        and fitting.uniform_conditioning()
        and any(
            _is_low_precision(module)
            for module in chain(fitting.modules(), atomic.descriptor.modules())
        )
        and has_portable_components(atomic)
    )


def uses_fp64_vacuum(atomic: Any) -> bool:
    """Whether a per-type reference needs a separate FP64 evaluation."""
    return (
        not atomic.training
        and not torch.is_grad_enabled()
        and can_fold_vacuum_in_fp64(atomic)
    )


def _vacuum_precision(value: Any) -> Any:
    """Promote lower-precision floating arrays and component precisions to FP64."""
    if isinstance(value, dict):
        # The isolated-site reference uses the original embedding functions.
        return {
            key: "float64" if key == "precision" else _vacuum_precision(item)
            for key, item in value.items()
            if key != "compress" or not isinstance(item, dict)
        }
    if isinstance(value, list):
        return [_vacuum_precision(item) for item in value]
    if (
        isinstance(value, (np.ndarray, np.generic))
        and value.dtype.type in _LOW_PRECISIONS
    ):
        return value.astype(np.float64)
    return value


def static_vacuum_bias(atomic: Any) -> torch.Tensor:
    """Return the folded fitting bias on its original device, with shape (ntypes, dim_out).

    A rounding error in the isolated-site energy repeats at every site of
    the same type. Use the model's own descriptor and readout on an isolated
    CPU snapshot without accelerator bindings or tabulation.
    """
    with kernel_target(torch.device("cpu")):
        reference = type(atomic)(
            descriptor=atomic.base_descriptor_cls.deserialize(
                _vacuum_precision(atomic.descriptor.serialize())
            ),
            fitting=atomic.base_fitting_cls.deserialize(
                _vacuum_precision(atomic.fitting_net.serialize())
            ),
            type_map=atomic.type_map,
            preset_out_bias=atomic.preset_out_bias,
            recorded_vacuum_ref=atomic.fitting_net.vacuum_ref,
            atom_exclude_types=atomic.atom_exclude_types,
        ).eval()
        if not atomic.uses_full_neighbors() and reference.uses_full_neighbors():
            reference.descriptor.select_ranked_neighbors()
        reference.fold_vacuum_reference()
        return reference.fitting_net.bias_atom_e.to(atomic.fitting_net.bias_atom_e)


def cached_vacuum_bias(atomic: Any) -> torch.Tensor:
    """Reuse a static bias while the model tensors and graph route are unchanged."""
    bias = atomic.fitting_net.bias_atom_e
    return cached_inference_weights(
        atomic,
        lambda: static_vacuum_bias(atomic),
        device=bias.device,
        layout=(bias.dtype, atomic.uses_full_neighbors()),
    )


def fused_atom_bias(atomic_model: Any, learned: Any) -> torch.Tensor:
    """Collect the per-type energy bias a fused pipeline adds to every atom.

    The learned term supplies a fitting bias and its own output offset.
    A sum also includes the parent and analytical term offsets.

    Parameters
    ----------
    atomic_model : BaseAtomicModel
        Atomic model of the evaluated model.
    learned : DPAtomicModel
        Its learned descriptor-fitting part, which is ``atomic_model`` itself
        unless the model is a bridged composition.

    Returns
    -------
    torch.Tensor
        Energy bias with shape ``(ntypes,)`` in eV.
    """
    fitting = learned.fitting_net
    static = uses_fp64_vacuum(learned)
    bias = cached_vacuum_bias(learned) if static else fitting.bias_atom_e
    atom_bias = bias[:, 0] + learned.out_bias[0, :, 0]
    if learned is not atomic_model:
        atom_bias = atom_bias + atomic_model.fused_parent_bias(learned)[:, 0]
    # Tracing and autograd require tensor operations on the live parameters.
    if not static and fitting.vacuum_ref and fitting.uniform_conditioning():
        descriptor, site_energy = learned._vacuum_descriptor_and_energy()
        onsite_energy = learned._vacuum_onsite_spin_energy(bias.dtype, bias.device)
        atom_bias = atom_bias - fitting.vacuum_property(descriptor)[:, 0]
        for energy in (site_energy, onsite_energy):
            if energy is not None:
                atom_bias = atom_bias - energy[:, 0].to(atom_bias)
    return atom_bias
