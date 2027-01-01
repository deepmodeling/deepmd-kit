# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind a frozen DPA4C graph and its optional scalar readout."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
    replace,
)
from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.atomistic.charge_state import (
    check_folded_charge_spin,
)
from deepmd.dpmodel.composition.evaluation.computation import (
    DirectValues,
)
from deepmd.dpmodel.composition.evaluation.model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
    LinearEnergyModel,
    NativeSpinEnergyModel,
)
from deepmd.dpmodel.composition.terms.learned import (
    DPAtomicModel,
)
from deepmd.dpmodel.composition.terms.linear import (
    LinearEnergyAtomicModel,
)
from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from deepmd.execution.binding.vacuum import (
    fused_atom_bias,
)
from deepmd.execution.compile.capture import (
    has_module_hooks,
)
from deepmd.execution.kernels.device.nv.readout.dpa4c import (
    graph_layout_supported,
)
from deepmd.execution.kernels.dpa4c.availability import (
    cuda_shape_available,
)
from deepmd.execution.kernels.dpa4c.profile import (
    supports_compression_profile,
)
from deepmd.execution.kernels.dpa4c.tables import (
    compressed_operator_arguments,
)
from deepmd.execution.kernels.matching.compact import (
    resolve_readout,
)
from deepmd.execution.kernels.matching.composition import (
    fused_energy_force_enabled,
    fused_operators_enabled,
)
from deepmd.execution.kernels.matching.registration import (
    operator_available,
)
from deepmd.execution.kernels.readout.fitting import (
    FittingLayout,
    fitting_layout,
    node_tile,
)
from deepmd.execution.kernels.readout.long_range import (
    charge_constraint_arguments,
    interaction_parameters,
)
from deepmd.tensors.segments import (
    masked_endpoint_csr,
)

if TYPE_CHECKING:
    from deepmd.atomistic.frames import (
        AtomicFrames,
    )
    from deepmd.dpmodel.composition.terms.site import (
        BaseAtomicModel,
    )
    from deepmd.dpmodel.neighbor.local.graph import (
        NeighborGraph,
    )
    from deepmd.dpmodel.neighbor.local.neighborhood import (
        CandidateSearch,
    )
    from deepmd.execution.binding.evaluator import (
        Evaluator,
    )
    from deepmd.execution.geometry.candidates import (
        CandidateRows,
    )
    from deepmd.execution.kernels.matching.compact import (
        ModelParts,
    )

_DESCRIPTOR = ("dpa4c_graph_compress", "dpa4c_graph_compress_backward")


@dataclass(frozen=True, slots=True)
class FrameEnergy:
    """Evaluate one graph with live fitting weights and frozen radial tables."""

    atomic: BaseAtomicModel
    parts: ModelParts
    fitting: FittingLayout
    outputs: tuple[str, ...]
    charge: FittingLayout | None
    operator = "dpa4c_frames"

    def constants(self) -> tuple[torch.Tensor, ...]:
        desc = self.parts.learned.descriptor
        fitting = self.fitting.pack()
        layout = [int(desc.lmax), fitting.activation, node_tile()]
        extra = ()
        if desc.compress_data.is_cuda:
            pair = self.parts.pair
            extra = (
                desc.compress_blocks,
                desc.compress_data.new_empty(0) if pair is None else pair.pair_table,
            )
        if self.charge is not None:
            module = self.parts.learned.long_range
            # No dynamic conditions are present. The constraint supplies
            # the same total charge for every frame.
            total, channel = charge_constraint_arguments(module, 1, desc.compress_data)
            kernel, coefficients, spacing, prefactor = interaction_parameters(module)
            head = self.charge.pack()
            extra += (
                torch.tensor(
                    [
                        int(module.periodic),
                        kernel,
                        channel,
                        module.pme_order,
                        head.activation,
                        *head.residuals,
                    ],
                    dtype=torch.int64,
                    device="cpu",
                ),
                torch.tensor([prefactor, spacing], dtype=torch.float64, device="cpu"),
                total,
                coefficients,
                *head.weights,
                *head.biases,
                head.head_weight,
                head.head_bias,
                module.charge_net.bias_atom_e[:, 0].double().contiguous(),
            )
        # The launcher reads scalars. Both loaders retain them on the host.
        return (
            *compressed_operator_arguments(desc),
            torch.tensor(
                (*desc._compression_scalars, *desc.block_rcut[1:]),
                dtype=torch.float64,
                device="cpu",
            ),
            torch.tensor(
                [*layout, *fitting.residuals], dtype=torch.int64, device="cpu"
            ),
            *fitting.weights,
            *fitting.biases,
            fitting.head_weight,
            fitting.head_bias,
            fused_atom_bias(self.atomic, self.parts.learned).double().contiguous(),
            *extra,
        )

    @torch.no_grad()
    def __call__(
        self, frames: AtomicFrames, *, candidates: CandidateRows | None = None
    ) -> DirectValues:
        state = frames.conditions.get("charge_spin")
        if state is not None and self.atomic.fixed_charge_spin is not None:
            check_folded_charge_spin(
                state.values, frames.nframes, self.atomic.fixed_charge_spin
            )
        args = [frames.positions, frames.atom_types.long()]
        if frames.pbc:
            args.append(frames.cell)
        if candidates is not None:
            candidates.checked_centers(*frames.atom_types.shape, frames.pbc)
            args.extend((candidates.offsets, candidates.source, candidates.shifts))
            args = [value.contiguous() for value in args]
        if self.parts.learned.descriptor.spin is not None:
            args.append(frames.conditions["spin"].values)
        sites = tuple(
            name
            for name in self.outputs
            if name in ("atom_energy", "force", "atom_virial", "force_mag")
        )
        names = (*self.outputs, *(f"valid:{name}" for name in sites))
        values = torch.ops.deepmd.dpa4c_frames(args, self.constants(), names)
        count = len(self.outputs)
        return DirectValues(
            outputs=dict(zip(self.outputs, values[:count], strict=True)),
            output_validity=dict(zip(sites, values[count:], strict=True)),
        )


def _bind_descriptor(evaluate: Evaluator) -> Evaluator:
    """Organize the destination rows required by a separately bound descriptor."""
    computation = evaluate.computation

    def neighborhood(
        frames: AtomicFrames, *, candidates: CandidateSearch | None = None
    ) -> tuple[NeighborGraph, torch.Tensor, torch.Tensor]:
        graph, types, index = computation.neighborhood(frames, candidates=candidates)
        order, rows = masked_endpoint_csr(
            graph.edge_index[1], graph.edge_mask, types.shape[0]
        )
        return (
            replace(graph, destination_order=order, destination_row_ptr=rows),
            types,
            index,
        )

    return replace(
        evaluate,
        computation=replace(computation, neighborhood=neighborhood),
        operators=(*_DESCRIPTOR, "graph_fitting", "graph_fitting_backward"),
    )


def select(evaluate: Evaluator, parts: ModelParts) -> Evaluator:
    """Require the derivative and feature contract of every external reader."""
    model = evaluate.model
    request = evaluate.request
    atomic = model.atomic_model
    learned, pair = parts
    desc = learned.descriptor
    device = evaluate.target.device
    cuda = device.type == "cuda"
    magnetic = type(model) is NativeSpinEnergyModel
    if (
        evaluate.target.layout == "domain"
        or type(model) not in (EnergyModel, LinearEnergyModel, NativeSpinEnergyModel)
        or type(atomic) not in (DPAtomicModel, LinearEnergyAtomicModel)
        or type(learned) is not DPAtomicModel
        or type(desc) is not DescrptDPA4C
        or model.training
        or desc.training
        or (desc.spin is not None) != magnetic
        or (magnetic and not cuda)
        or desc.exclude_types
        or request.parameter_gradients
        or request.feature_gradients
        or evaluate.responses.hessian is not None
        or evaluate.responses.hvp is not None
        or model_uses_bounded_neighbors(model)
        or has_module_hooks(*model.modules())
        or not fused_operators_enabled()
        or not supports_compression_profile(desc)
        or (cuda and not cuda_shape_available(desc))
    ):
        return evaluate

    # The ordinary response combines the descriptor pullback with every
    # readout's direct geometry term when the complete kernel is ineligible.
    bound = evaluate
    if graph_layout_supported(desc) and all(
        operator_available(name, device=device) for name in _DESCRIPTOR
    ):
        bound = _bind_descriptor(evaluate)
    conditions = set(evaluate.frame_requirements.conditions)
    if evaluate.computation.fixed_charge_spin is not None:
        conditions.discard("charge_spin")
    if (
        (evaluate.target.layout != "padded" and not cuda)
        or request.features
        or not set(request.outputs)
        <= {"energy", "atom_energy", "force", "virial", "atom_virial", "force_mag"}
        or (atomic.has_long_range() and not cuda)
        or atomic.atom_excl is not None
        or atomic.pair_excl is not None
        or learned.fitting_net.vacuum_ref
        or conditions != ({"spin"} if magnetic else set())
        or not fused_energy_force_enabled()
        or not operator_available(FrameEnergy.operator, device=device)
    ):
        return bound
    charge = None
    if cuda:
        if pair is not None and (
            pair.precision != "float32" or pair.pair_table.dtype != torch.float32
        ):
            return bound
        if learned.has_long_range():
            field = learned.long_range
            readout = resolve_readout(
                parts,
                as_compressed=True,
                fused=True,
                composed=False,
                vectors=False,
                charge_input=False,
            )
            if (
                isinstance(readout, str)
                or evaluate.target.layout != "padded"
                or (field.periodic and field.k_grid_mode != "pme")
            ):
                return bound
            charge = fitting_layout(field.charge_net, gated=False)
            if not isinstance(charge, FittingLayout):
                return bound
            operators = ("dpa4c_canonical_compress_long_range_energy_force",)
        else:
            operators = ("dpa4c_canonical_compress_energy_force",)
    else:
        if bound is evaluate or atomic is not learned:
            return bound
        readout = (
            ("graph_fitting_energy_gradient", "canonical_edge_force_virial")
            if evaluate.responses.source is not None
            else ("graph_fitting",)
        )
        operators = ("neighbor_graph", *readout)
    if not all(operator_available(name, device=device) for name in operators):
        return bound
    layout = fitting_layout(learned.fitting_net, gated=False)
    if not isinstance(layout, FittingLayout):
        return bound
    return replace(
        bound, kernel=FrameEnergy(atomic, parts, layout, request.outputs, charge)
    )
