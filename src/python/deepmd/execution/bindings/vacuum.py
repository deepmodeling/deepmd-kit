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
from deepmd.dpmodel.precision import (
    PRECISION_DICT,
)
from deepmd.dpmodel.serialization import (
    network_record,
)
from deepmd.execution.bindings.module import (
    cached_inference_weights,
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


def static_vacuum_bias(atomic: Any) -> torch.Tensor:
    """Return the folded fitting bias on its original device, with shape (ntypes, dim_out).

    A rounding error in the isolated-site energy repeats at every site of
    the same type. Evaluate the portable model in FP64 on the CPU, free of
    accelerator bindings and tabulation, and let the atomic model fold all
    additive site energies with the same masks and reference conditions.
    """
    reference = DPAtomicModel(
        descriptor=DPAtomicModel.base_descriptor_cls.deserialize(
            network_record(atomic.descriptor.serialize(), fp64=True)
        ),
        fitting=DPAtomicModel.base_fitting_cls.deserialize(
            network_record(atomic.fitting_net.serialize(), fp64=True)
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
    bias = atomic.fitting_net.bias_atom_e
    return cached_inference_weights(
        atomic,
        lambda: static_vacuum_bias(atomic),
        device=bias.device,
        layout=(bias.dtype, atomic.uses_graph_lower()),
    )


def fused_atom_bias(atomic_model: Any, learned: Any) -> torch.Tensor:
    """Collect the per-type energy bias a fused pipeline adds to every atom.

    The fitting net carries its own bias and every atomic model an output
    bias; a bridged composition keeps the statistics on the composition and
    leaves the one of its learned part at zero, so the sum covers both forms.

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
    atom_bias = bias[:, 0] + atomic_model.out_bias[0, :, 0]
    if learned is not atomic_model:
        atom_bias = atom_bias + learned.out_bias[0, :, 0]
    # Tracing and autograd require tensor operations on the live parameters.
    if not static and fitting.vacuum_ref and fitting.uniform_conditioning():
        descriptor, site_energy = learned._vacuum_descriptor_and_energy()
        onsite_energy = learned._vacuum_onsite_spin_energy(bias.dtype, bias.device)
        atom_bias = atom_bias - fitting.vacuum_property(descriptor)[:, 0]
        for energy in (site_energy, onsite_energy):
            if energy is not None:
                atom_bias = atom_bias - energy[:, 0].to(atom_bias)
    return atom_bias
