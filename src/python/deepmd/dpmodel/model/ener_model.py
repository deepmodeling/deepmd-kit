# SPDX-License-Identifier: LGPL-3.0-or-later
from functools import (
    partial,
)
from typing import (
    ClassVar,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
    xp_take_rows,
    xp_type_indices,
)
from deepmd.dpmodel.atomic_model.dp_atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.atomic_model.geometry import (
    build_batch_graph,
    prepare_graph_fields,
    restore_model_output,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    learned_atomic_models,
)
from deepmd.dpmodel.computation import (
    Computation,
    DirectValues,
    Response,
)
from deepmd.dpmodel.conditions import (
    bind_model_conditions,
)
from deepmd.dpmodel.fitting.invar_fitting import (
    InvarFitting,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.model.edge_transform_output import (
    reduce_atomic_outputs,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    ModelOutputDef,
)
from deepmd.quantities import (
    ENERGY,
    FORCE,
    VIRIAL,
    QuantitySpec,
)
from deepmd.structures import (
    AtomicFrames,
    FrameRequirements,
)

from .dp_model import (
    DPModel,
)


def _condition(frames: AtomicFrames, name: str) -> Array | None:
    observed = frames.conditions.get(name)
    if observed is None:
        return None
    if observed.frame_present is not None or observed.row_present is not None:
        raise ValueError(f"Resolve missing {name} values before energy evaluation")
    return observed.values


class EnergyOutput:
    """Energy derivatives requested from an instance of a model."""

    output_kind: ClassVar[str] = "ener"
    full_graph_head: ClassVar[bool] = True
    fitting_type = InvarFitting
    hess_fitting_def: FittingOutputDef | None = None

    output_specs: ClassVar[dict[str, QuantitySpec]] = {
        "energy": ENERGY,
        "atom_energy": QuantitySpec(("atom",), "eV"),
        "force": FORCE,
        "virial": VIRIAL,
        "hessian": QuantitySpec(("atom", "xyz", "atom", "xyz"), "eV/Å²"),
        "hvp": QuantitySpec(("real_atom", "xyz", "probe"), "eV/Å²"),
    }
    reference_columns: ClassVar[dict[str, str]] = {
        "energy": "energy",
        "atom_energy": "atom_ener",
        "force": "force",
        "virial": "virial",
        "hessian": "hessian",
    }
    responses: ClassVar[dict[str, Response]] = {
        "force": Response("energy", "force"),
        "virial": Response("energy", "virial"),
        "hessian": Response("energy", "hessian"),
        "hvp": Response("energy", "hvp"),
    }

    @property
    def feature_specs(self) -> dict[str, QuantitySpec]:
        """The descriptor exposes its actual invariant channel width."""
        if not isinstance(self.atomic_model, DPAtomicModel):
            return {}
        width = self.atomic_model.descriptor.get_dim_out()
        return {"descriptor": QuantitySpec(("atom", width))}

    @property
    def input_specs(self) -> dict[str, QuantitySpec]:
        """Return all conditions recognized by this model, including fixed ones."""
        atomic = self.atomic_model
        conditions = {}
        if width := atomic.get_dim_fparam():
            conditions["fparam"] = QuantitySpec((width,))
        if width := atomic.get_dim_aparam():
            conditions["aparam"] = QuantitySpec(("atom", width))
        if atomic.has_chg_spin_ebd():
            conditions["charge_spin"] = QuantitySpec((2,), value_kind="index")
        if self.has_spin():
            conditions["spin"] = QuantitySpec(("atom", "xyz"), "μB")
        return conditions

    def select_computation(
        self, direct_outputs: tuple[str, ...], features: tuple[str, ...]
    ) -> Computation:
        """Select one graph calculation for the requested energies and features."""
        atomic = self.atomic_model
        if self.has_spin():
            raise ValueError("This computation requires a nonmagnetic energy model")
        shape = self.atomic_output_def()["energy"].shape
        if direct_outputs and shape != [1]:
            raise ValueError(f"Expected a scalar energy with shape [1], got {shape}")
        conditions = self.input_specs
        if not direct_outputs:
            conditions.pop("fparam", None)
            conditions.pop("aparam", None)
        learned = learned_atomic_models(atomic)
        training = getattr(self, "training", False)
        observe = training and any(
            (clamp := getattr(term.descriptor, "contact_clamp", None)) is not None
            and not clamp.frozen
            for term in learned
        )
        return Computation(
            partial(
                self._direct_energy, outputs=direct_outputs, descriptor=bool(features)
            ),
            FrameRequirements(conditions),
            deterministic=not training
            or all(
                not term.has_experts() and not term.requires_complete_frames()
                for term in learned
            ),
            type_map=tuple(self.get_type_map()),
            neighborhood=partial(
                build_batch_graph,
                atomic,
                bounded_neighbors=model_uses_bounded_neighbors(self),
            ),
            observe_contacts=atomic.observe_contacts if observe else None,
        )

    def _direct_energy(
        self,
        frames: AtomicFrames,
        graph: NeighborGraph,
        nodes: Array,
        index: Array,
        *,
        outputs: tuple[str, ...],
        descriptor: bool,
    ) -> DirectValues:
        """Read features and calibrated site energies on a single neighborhood."""
        atomic = self.atomic_model
        types = frames.atom_types
        nf, width = types.shape
        cell = frames.cell if frames.pbc else None
        fparam = _condition(frames, "fparam") if outputs else None
        aparam = _condition(frames, "aparam") if outputs else None
        fparam, charge_spin = bind_model_conditions(
            atomic,
            types,
            nf,
            fparam=fparam,
            aparam=aparam,
            charge_spin=_condition(frames, "charge_spin"),
        )
        values = DirectValues()
        if outputs:
            aparam, _, topologies = prepare_graph_fields(
                atomic, graph, nodes, index, frames.positions, cell, aparam, None
            )
            site = atomic(
                graph,
                nodes,
                fparam=fparam,
                aparam=aparam,
                charge_spin=charge_spin,
                topologies=topologies,
                feature_outputs=values.features if descriptor else None,
            )
            if "energy" in outputs:
                totals = reduce_atomic_outputs(
                    site,
                    self.atomic_output_def(),
                    graph.n_node,
                    node_capacity=nodes.shape[0],
                )
                values.outputs["energy"] = totals["energy_redu"][:, 0]
            if "atom_energy" in outputs:
                restored = restore_model_output(
                    site, {}, index, nf, width, extra_nodes=("energy", "mask")
                )
                values.outputs["atom_energy"] = restored["energy"][..., 0]
                values.output_validity["atom_energy"] = restored["mask"] != 0
        else:
            values.features = atomic.forward_common_embedding_graph(
                graph, nodes, charge_spin=charge_spin, output="descriptor"
            )
        if descriptor:
            values.features = restore_model_output(
                values.features, {}, index, nf, width, extra_nodes=("descriptor",)
            )
            values.feature_validity["descriptor"] = types >= 0
        return values

    @property
    def _hessian_enabled(self) -> bool:
        return self.hess_fitting_def is not None

    def enable_hessian(self) -> None:
        """Request the Cartesian Hessian without changing shared fitting state."""
        if self.hess_fitting_def is None:
            self.hess_fitting_def = self.atomic_output_def().copy()
            self.hess_fitting_def["energy"].r_hessian = True

    def atomic_output_def(self) -> FittingOutputDef:
        if self.hess_fitting_def is not None:
            return self.hess_fitting_def
        return super().atomic_output_def()


class MagneticEnergyOutput:
    """Report magnetic activity on physical atoms for either spin geometry."""

    @staticmethod
    def has_spin() -> bool:
        """Return whether the energy depends on per-atom magnetic moments."""
        return True

    def model_output_def(self) -> ModelOutputDef:
        """Request magnetic derivatives without modifying the backbone definition."""
        definition = self.atomic_output_def().copy()
        definition["energy"].magnetic = True
        return ModelOutputDef(definition)

    def magnetic_mask(self, atype: Array) -> Array:
        """Look up magnetic species on flat or batched sites, excluding padding.

        Activity is independent of the sign or magnitude of virtual displacements.
        The result has shape ``atype.shape + (1,)``.
        """
        xp = array_api_compat.array_namespace(atype)
        atype = xp_type_indices(atype)
        real = atype >= 0
        indices = xp.reshape(xp.where(real, atype, 0), (-1,))
        mask = xp.asarray(self.spin_mask, device=array_api_compat.device(atype))
        active = xp.reshape(xp_take_rows(mask, indices), atype.shape)
        return (real & (active != 0))[..., None]


@BaseModel.register("ener")
class EnergyModel(EnergyOutput, DPModel):
    r"""Predict atomic energies and their sum :math:`E = \sum_i E_i`.

    The reference model returns atomic and total energies. A differentiable
    backend also evaluates forces and virials. For a uniform deformation
    :math:`\mathbf r \mapsto (I + \epsilon)\mathbf r` applied to positions
    and cell vectors, the conventions are

    .. math::

        \mathbf F_i = -\frac{\partial E}{\partial \mathbf r_i},
        \qquad
        \Xi_{ab} = -\left.\frac{\partial E}{\partial \epsilon_{ab}}\right|_{\epsilon=0}.

    When the energy depends on the deformation only through Cartesian
    coordinates, :math:`\boldsymbol{\Xi} = \sum_i \mathbf F_i \otimes \mathbf r_i`.
    """
