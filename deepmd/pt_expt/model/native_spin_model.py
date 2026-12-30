# SPDX-License-Identifier: LGPL-3.0-or-later
"""Native-spin energy and derivatives on neighbor graphs."""

from typing import (
    Any,
)

import torch

from deepmd.dpmodel.common import (
    get_xp_precision,
)
from deepmd.dpmodel.model.native_spin_model import (
    make_native_spin_model,
)
from deepmd.pt_expt.model.ener_model import (
    EnergyModel,
    trace_canonical_graph,
)
from deepmd.pt_expt.model.model import (
    BaseModel,
)


@BaseModel.register("native_spin")
class NativeSpinEnergyModel(make_native_spin_model(EnergyModel)):
    """Differentiate the graph energy with respect to positions and native spins."""

    def forward(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        spin: torch.Tensor,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
        *,
        request: frozenset[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Evaluate a rectangular batch of positions and magnetic moments.

        Parameters
        ----------
        coord, spin
            Positions and moments with shape ``(nf, nloc, 3)`` or ``(nf, nloc * 3)``.
        atype
            Atom types with shape ``(nf, nloc)``.
        box
            Optional periodic cells with shape ``(nf, 9)``.
        fparam, aparam
            Optional frame and atom parameters with shapes ``(nf, ndf)`` and
            ``(nf, nloc, nda)``.
        do_atomic_virial
            Whether to include the per-atom virial.
        charge_spin
            Optional frame-level electronic condition, independent of the
            per-atom magnetic moments.
        request
            Public prediction names, or ``None`` for all enabled outputs.

        Returns
        -------
        dict[str, torch.Tensor]
            The requested energies, forces, virials and magnetic activity
            mask, together with the atom validity mask. The forces are the
            negative energy derivatives with respect to positions and moments.
            :meth:`enable_hessian` adds the Cartesian Hessian at fixed moments.
        """
        model_ret = self.call_common(
            coord,
            atype,
            box=box,
            fparam=fparam,
            aparam=aparam,
            do_atomic_virial=do_atomic_virial,
            charge_spin=charge_spin,
            spin=spin,
            request=request,
        )
        return self._translate_eager_call(
            model_ret, atype, do_atomic_virial=do_atomic_virial, request=request
        )

    def forward_ragged(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        n_node: torch.Tensor,
        spin: torch.Tensor,
        box: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        do_atomic_virial: bool = False,
        charge_spin: torch.Tensor | None = None,
        *,
        request: frozenset[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return native-spin predictions on a flat, frame-segmented node axis."""
        return super().forward_ragged(
            coord,
            atype,
            n_node,
            box=box,
            fparam=fparam,
            aparam=aparam,
            do_atomic_virial=do_atomic_virial,
            charge_spin=charge_spin,
            spin=spin,
            request=request,
        )

    def forward_lower_canonical_graph_exportable(
        self,
        atype: torch.Tensor,
        n_node: torch.Tensor,
        n_local: torch.Tensor,
        source: torch.Tensor,
        edge_vec: torch.Tensor,
        destination_row_ptr: torch.Tensor,
        source_row_ptr: torch.Tensor,
        source_order: torch.Tensor,
        spin: torch.Tensor,
        charge_spin: torch.Tensor | None = None,
        communicator: torch.Tensor | None = None,
        halo_send: torch.Tensor | None = None,
        halo_swaps: torch.Tensor | None = None,
        *,
        do_atomic_virial: bool,
        n_global: torch.Tensor | None = None,
        **make_fx_kwargs: Any,
    ) -> torch.nn.Module:
        """Trace the compact canonical spin lower into an exportable module.

        The compact ABI places ``spin`` at index 8 after the dual-CSR graph.
        The ordinary graph ABI places it at index 10. Optional inputs follow
        in the order of the frame condition, the communicator and its border
        plan, and the global atom counts.

        Fused canonical evaluators return the magnetic
        force directly. The graph evaluator differentiates the energy with
        respect to the moments. All paths derive ``mask_mag`` from atom types.

        Parameters
        ----------
        atype, n_node, n_local, source, edge_vec
            Compact graph node and edge tensors.
        destination_row_ptr, source_row_ptr, source_order
            Compact dual-CSR topology.
        spin
            ``(N, 3)`` per-node moment. Ghost rows carry their owner's moment.
        charge_spin
            For a model that reads its charge/spin condition as an input, a
            sample condition with shape ``(nf, dim_chg_spin)``, float64;
            ``None`` otherwise.
        communicator, halo_send, halo_swaps
            For a model with further message-passing blocks, a sample
            communicator and border plan, given together; ``None`` otherwise.
        do_atomic_virial
            Whether the traced output includes per-node virial.
        n_global
            Optional global atom counts with shape ``(nf,)``, passed last.
        **make_fx_kwargs
            Additional arguments passed to :func:`make_fx`.

        Returns
        -------
        torch.nn.Module
            Traced module returning the energy-model outputs together with
            ``force_mag`` and ``mask_mag``.
        """
        border = (communicator, halo_send, halo_swaps)
        if any(value is None for value in border) and any(
            value is not None for value in border
        ):
            raise ValueError(
                "the compact spin lower takes the communicator and the border "
                "plan of further message-passing blocks together"
            )

        # The frame condition has a fixed FP64 interface. The descriptor
        # consumes it in the same precision as the moments and geometry.
        cast_condition = False
        if charge_spin is not None:
            descriptor = self.get_descriptor()
            cast_condition = (
                descriptor.has_additive_spin_energy()
                and not getattr(descriptor, "use_amp_infer", False)
                and get_xp_precision(torch, descriptor.precision) == torch.float32
                and get_xp_precision(torch, self.get_fitting_net().precision.lower())
                == torch.float32
            )

        inputs = {
            "atype": atype,
            "n_node": n_node,
            "n_local": n_local,
            "source": source,
            "edge_vec": edge_vec,
            "destination_row_ptr": destination_row_ptr,
            "source_row_ptr": source_row_ptr,
            "source_order": source_order,
            "spin": spin,
            "charge_spin": charge_spin,
            "communicator": communicator,
            "halo_send": halo_send,
            "halo_swaps": halo_swaps,
            "n_global": n_global,
        }
        return trace_canonical_graph(
            self,
            inputs,
            do_atomic_virial=do_atomic_virial,
            cast_condition=cast_condition,
            **make_fx_kwargs,
        )
