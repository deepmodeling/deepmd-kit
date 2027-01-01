# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.long_range import BaseLongRange as BaseLongRangeDP
from deepmd.dpmodel.long_range.latent_charge import (
    LatentChargeLongRange as LatentChargeLongRangeDP,
)
from deepmd.execution.heads import (
    LatentChargeFitting,
)
from deepmd.execution.layers.module import (
    Module,
    cached_inference_weights,
    matching_weights,
    share_parameters,
)
from deepmd.execution.layers.radial import (
    BaseInteractionKernel,
    LESKernel,
    SOGKernel,
)

if TYPE_CHECKING:
    from deepmd.execution.contract import (
        ReadoutMode,
    )


class BaseLongRange(Module, BaseLongRangeDP, registry=BaseLongRangeDP):
    """Differentiable long-range contribution to the atomic energy."""


class LatentChargeLongRange(BaseLongRange, LatentChargeLongRangeDP):
    """Energy of interacting latent charges on direct and reciprocal grids."""

    calibration_buffers = ("k_grid_bounds",)
    charge_fitting_cls = LatentChargeFitting
    kernel_cls = BaseInteractionKernel
    charge_net: LatentChargeFitting
    kernel: LESKernel | SOGKernel

    @property
    def finetune_constants(self) -> tuple[str, ...]:
        """Only an unsized fixed grid can inherit the source's sampled bounds."""
        return () if self.needs_grid_stats() else ("k_grid_bounds",)

    def topology_params(self) -> dict[str, dict[str, Any]]:
        """Reuse the host grid parameters while the kernel and bounds are unchanged."""
        bounds = self.k_grid_bounds
        if (
            not self.periodic
            or self.training
            or (bounds is not None and bounds.is_inference())
        ):
            return super().topology_params()
        # The grid depends on the interaction kernel and the task's own
        # settings and bounds. The charge network does not enter its sizing.
        return cached_inference_weights(
            self.kernel,
            super().topology_params,
            device=next(self.kernel.parameters()).device,
            layout=(
                self.k_grid_mode,
                self.pme_spacing,
                self.kspace_tolerance,
                self.decouple_k_grid,
                self.frozen_k_max,
                None if bounds is None else (id(bounds), bounds._version),
            ),
        )

    def operator_constraint(
        self, n_frames: int, like: torch.Tensor, charge_spin: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, int]:
        """The total charge of every frame and the constrained channel of the operator.

        Parameters
        ----------
        n_frames
            The number of frames.
        like
            A tensor giving the device of the total charges.
        charge_spin
            The per-frame electronic state for an unfolded constraint.

        Returns
        -------
        tuple[torch.Tensor, int]
            The total charges with shape ``(n_frames,)``, float64 and
            contiguous, and the constrained channel, or -1 without a
            constraint, in which case the total charges are zero.
        """
        total_charge = like.new_zeros(n_frames, dtype=torch.float64)
        if self.charge_constraint is None:
            return total_charge, -1
        total_charge = self._total_charge(n_frames, total_charge, None, charge_spin)
        return total_charge.contiguous(), int(self.charge_constraint["channel"])

    def copy_case_embd(self, case_embd: torch.Tensor | None) -> None:
        """Use the local fitting's resolved case code for a new charge network."""
        if case_embd is not None:
            self.charge_net.case_embd.copy_(case_embd)

    def _check_shared_kernel(self, source: "LatentChargeLongRange") -> None:
        if type(self.kernel) is not type(source.kernel):
            raise ValueError("Shared long-range kernels require matching types.")

    def validate_sharing(self, source: "LatentChargeLongRange", level: int) -> None:
        """Check the charge readout and kernel independently of task grids."""
        self._check_shared_kernel(source)
        self.charge_net.validate_sharing(source.charge_net, level)
        matching_weights(self.kernel, source.kernel)

    def share_params(
        self,
        base_class: "LatentChargeLongRange",
        shared_level: int,
        model_prob: float | None = 1.0,
        resume: bool = False,
    ) -> None:
        """Share the charge readout and kernel while keeping task conditions and grids."""
        self._check_shared_kernel(base_class)
        self.charge_net.share_params(
            base_class.charge_net,
            shared_level,
            model_prob=model_prob,
            resume=resume,
        )
        share_parameters(self.kernel, base_class.kernel)

    def canonical_readout(
        self, *, fused: bool, composed: bool
    ) -> tuple["ReadoutMode", tuple[torch.nn.Module, ...]] | str:
        """Choose a fused scalar projection or the explicit charge-network pullback."""
        from deepmd.execution.contract import (
            ReadoutMode,
            has_portable_long_range,
        )
        from deepmd.execution.kernels.fitting.graph import (
            fitting_rejection,
        )
        from deepmd.execution.kernels.long_range import (
            MAX_CHANNELS,
            MAX_GAUSSIANS,
            MAX_ORDER,
            kernel_eligible,
            op_available,
        )
        from deepmd.execution.programs.compiler import (
            has_module_hooks,
        )

        if not has_portable_long_range(self) or has_module_hooks(*self.modules()):
            return "the latent-charge module uses custom components or module hooks"
        if not (
            kernel_eligible(self.kernel)
            and self.charge_net.dim_out <= MAX_CHANNELS
            and self.pme_order <= MAX_ORDER
            and self.charge_net.numb_fparam == 0
            and self.charge_net.numb_aparam == 0
        ):
            return (
                "the latent-charge operator requires LES or SOG with up to "
                f"{MAX_GAUSSIANS} Gaussians, at most {MAX_CHANNELS} charge "
                f"channels, B-spline order at most {MAX_ORDER}, and a charge "
                "network without frame or atomic parameters"
            )
        if fused:
            reason = fitting_rejection(self.charge_net, gated=False)
            if reason is None:
                return ReadoutMode.FUSED, (self.charge_net,)
            if not composed:
                return (
                    "the fused long-range operator cannot use this charge "
                    f"network: {reason}"
                )
        elif not composed:
            return "the loaded library lacks the required fused long-range operator"
        if not op_available():
            return "the loaded library lacks the latent-charge operator"
        return ReadoutMode.COMPOSED, ()

    def canonical_head(self) -> tuple[Any, ...]:
        """Pack the charge projection in the scalar fitting layout."""
        from deepmd.execution.kernels.fitting.graph import (
            fitting_operator_arguments,
        )

        net = fitting_operator_arguments(self.charge_net, gated=False)
        return net.canonical_head(self.charge_net.bias_atom_e[:, 0])

    def energy_force_from_coord(
        self,
        descriptor: torch.Tensor,
        atype: torch.Tensor,
        node_mask: torch.Tensor,
        n_node: torch.Tensor,
        coord: torch.Tensor,
        communicator: torch.Tensor | None = None,
        box: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate the module for inference from the positions of the nodes.

        The CUDA kernel sums nonperiodic pairs without storing the pair list.
        The CPU reference enumerates pairs explicitly. Periodic frames use a
        mesh sized by the cell. The operator applies the charge constraint and
        returns the force at fixed charges and the gradient with respect to the
        predicted charges. The charge network propagates that gradient back to
        the descriptor so the caller can add the charge response to the force.

        Parameters
        ----------
        descriptor
            Invariant node features with shape ``(N, dim_descrpt)``.
        atype
            Node types with shape ``(N,)``.
        node_mask
            Nodes carrying charges with shape ``(N,)``.
        n_node
            Per-frame node counts with shape ``(nf,)``; the frames occupy
            contiguous spans of the node axis.
        coord
            Node positions with shape ``(N, 3)`` in Å.
        communicator
            The MPI communicator of a frame decomposed into domains, one per
            rank, whose charged nodes are those of every rank, in the form of
            :func:`~deepmd.execution.kernels.long_range.latent_charge_sum`;
            ``None`` for a single domain. The CPU reference accepts only
            ``None`` or a zero handle.
        box
            The cells of the frames with shape ``(nf, 9)``, float64 on the
            CPU, a zero row marking a non-periodic frame, or ``None`` when no
            frame is periodic. Pass periodic and nonperiodic frames in
            separate calls. A nonperiodic module ignores the cells.

        Returns
        -------
        atom_energy
            Per-node energy with shape ``(N, 1)`` in eV, float64.
        descriptor_gradient
            Derivative of the energy with respect to the descriptor through
            the charges, with the shape and precision of ``descriptor``.
        force
            Force at fixed charges with shape ``(N, 3)`` in eV/Å, float32.
        atom_virial
            Per-node virial at fixed charges with shape ``(N, 9)`` in eV,
            float32. Nonperiodic pairs split their virial equally between
            endpoints. Periodic frames use Fᵢ ⊗ rᵢ and share the remaining
            cell virial equally among charged nodes.
        virial
            Per-frame virial at fixed charges with shape ``(nf, 9)`` in eV,
            float32; across domains, the share of the nodes of this rank.
        """
        from deepmd.execution.kernels.long_range import (
            interaction_arguments,
            latent_charge_sum_prepared,
        )

        leaf = descriptor.detach().requires_grad_(True)
        with torch.enable_grad():
            charge = self.charge_net.call_graph(leaf, atype)["latent_charge"]
        # The composed readout folds any charge state into the module.
        field = interaction_arguments(self, coord, box, None, n_node.shape[0])
        result = latent_charge_sum_prepared(
            field,
            charge.detach().to(torch.float32).contiguous(),
            node_mask.contiguous(),
            n_node,
            communicator,
        )
        atom_energy, charge_gradient, force, atom_virial, virial = result
        (descriptor_gradient,) = torch.autograd.grad(
            charge, leaf, charge_gradient.to(charge.dtype)
        )
        return (
            atom_energy,
            descriptor_gradient,
            force,
            atom_virial,
            virial,
        )
