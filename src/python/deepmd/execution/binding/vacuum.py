# SPDX-License-Identifier: LGPL-3.0-or-later
"""Isolated-site reference energies for deployment."""

from typing import (
    Any,
)

import torch
from torch.fx.experimental.proxy_tensor import (
    get_proxy_mode,
)

from deepmd.dpmodel.composition.terms.vacuum import (
    requires_fp64_reference,
    static_vacuum_bias,
)
from deepmd.dpmodel.nn.state.module import (
    cached_inference_weights,
)


def uses_fp64_vacuum(atomic: Any) -> bool:
    """Use a static per-type bias only outside tracing and gradient evaluation."""
    return (
        not atomic.training
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and get_proxy_mode() is None
        and atomic.fitting_net.needs_vacuum_descriptor()
        and requires_fp64_reference(atomic)
    )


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
