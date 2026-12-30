# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.long_range import BaseLongRange as BaseLongRangeDP
from deepmd.dpmodel.long_range.kernel import (
    COULOMB_CONSTANT,
)
from deepmd.dpmodel.long_range.latent_charge import (
    LatentChargeLongRange as LatentChargeLongRangeDP,
)
from deepmd.dpmodel.stats import (
    DEFAULT_STAT_PROTECT,
)
from deepmd.execution.bindings.module import (
    Module,
    cached_inference_weights,
)
from deepmd.execution.bindings.state import (
    share_parameters,
)
from deepmd.execution.heads import (
    LatentChargeFitting,
)

from .kernel import (
    BaseInteractionKernel,
    LESKernel,
    SOGKernel,
)

if TYPE_CHECKING:
    from deepmd.execution.programs.contract import (
        ReadoutMode,
    )


class BaseLongRange(Module, BaseLongRangeDP, registry=BaseLongRangeDP):
    """Differentiable long-range contribution to the atomic energy."""


class LatentChargeLongRange(BaseLongRange, LatentChargeLongRangeDP):
    """Energy of interacting latent charges on direct and reciprocal grids."""

    charge_fitting_cls = LatentChargeFitting
    kernel_cls = BaseInteractionKernel
    charge_net: LatentChargeFitting
    kernel: LESKernel | SOGKernel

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

    def share_params(
        self,
        base_class: "LatentChargeLongRange",
        shared_level: int,
        model_prob: float | None = 1.0,
        protection: float = DEFAULT_STAT_PROTECT,
        resume: bool = False,
    ) -> None:
        """Share the charge readout and kernel while keeping task conditions and grids."""
        if type(self.kernel) is not type(base_class.kernel):
            raise ValueError("Shared long-range kernels require matching types.")
        self.charge_net.share_params(
            base_class.charge_net,
            shared_level,
            model_prob=model_prob,
            protection=protection,
            resume=resume,
        )
        share_parameters(self.kernel, base_class.kernel)

    def canonical_readout(
        self, *, fused: bool, composed: bool
    ) -> tuple["ReadoutMode", tuple[torch.nn.Module, ...]] | str:
        """Choose a fused scalar projection or the explicit charge-network pullback."""
        from deepmd.execution.kernels.fitting.graph import (
            fitting_eligible,
        )
        from deepmd.execution.kernels.long_range import (
            MAX_CHANNELS,
            MAX_GAUSSIANS,
            MAX_ORDER,
            kernel_eligible,
            op_available,
        )
        from deepmd.execution.programs.contract import (
            ReadoutMode,
        )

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
        if fused and fitting_eligible(self.charge_net, gated=False):
            return ReadoutMode.FUSED, (self.charge_net,)
        if composed:
            if not op_available():
                return "the loaded library lacks the latent-charge operator"
            return ReadoutMode.COMPOSED, ()
        return (
            "this model requires the fused long-range operator and a "
            "single-channel float32 charge network with tanh or SiLU hidden "
            "layers of widths divisible by four, without width-doubling "
            "residuals or resnet_dt"
        )

    def canonical_head(self) -> tuple[Any, ...]:
        """Pack the charge projection in the scalar fitting layout."""
        from deepmd.execution.kernels.fitting.graph import (
            fitting_operator_arguments,
        )

        net = fitting_operator_arguments(self.charge_net, gated=False)
        return (
            net.canonical_weights(),
            net.biases,
            net.residuals,
            net.head_weight,
            net.head_bias,
            self.charge_net.bias_atom_e[:, 0].to(torch.float64).contiguous(),
            net.activation,
        )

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

        The operator sums a non-periodic frame directly over its pairs, which
        it enumerates itself, so that the memory is linear in the node count,
        and a periodic frame on the mesh of its cell. It applies the
        constraint and returns the force at fixed charges and the derivative
        of the energy with respect to the charges the network predicts;
        pulled back through the charge network, that derivative is the
        derivative of the energy with respect to the descriptor, through which
        the caller adds the response of the charges to the positions.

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
            ``None`` for a single domain.
        box
            The cells of the frames with shape ``(nf, 9)``, float64 on the
            CPU, a zero row marking a non-periodic frame, or ``None`` when no
            frame is periodic. A module that does not serve periodic systems
            evaluates every frame as non-periodic.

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
            float32, each pair term split half to each of its nodes.
        virial
            Per-frame virial at fixed charges with shape ``(nf, 9)`` in eV,
            float32; across domains, the share of the nodes of this rank.
        """
        from deepmd.execution.kernels.long_range import (
            latent_charge_sum,
        )

        leaf = descriptor.detach().requires_grad_(True)
        with torch.enable_grad():
            # The pullback includes the cast from the compact descriptor precision.
            features = self._charge_descriptor(leaf)
            charge = self.charge_net.call_graph(features, atype)["latent_charge"]
        total_charge, channel = self.operator_constraint(n_node.shape[0], coord)
        atom_energy, charge_gradient, force, atom_virial, virial = latent_charge_sum(
            coord.to(torch.float64).contiguous(),
            charge.detach().to(torch.float32).contiguous(),
            node_mask.contiguous(),
            n_node,
            total_charge,
            self.kernel,
            channel,
            COULOMB_CONSTANT,
            communicator,
            # A module that does not serve periodic systems sums every frame
            # directly.
            box if self.periodic else None,
            self.pme_order,
            self.mesh_spacing() if self.periodic else 1.0,
        )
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
