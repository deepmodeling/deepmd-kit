# SPDX-License-Identifier: LGPL-3.0-or-later
"""Public model predictions and Array API evaluation on atomic graphs."""

from collections.abc import (
    Callable,
)
from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
    NativeOP,
    xp_type_indices,
)
from deepmd.dpmodel.atomic_model.base_atomic_model import (
    BaseAtomicModel,
)
from deepmd.dpmodel.atomic_model.dp_atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.atomic_model.geometry import (
    AtomicNeighborhood,
    build_batch_graph,
    check_single_domain_ownership,
    grid_input_coordinates,
    prepare_graph_fields,
    restore_model_output,
    topology_cell,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    LinearEnergyAtomicModel,
    learned_atomic_models,
)
from deepmd.dpmodel.computation import (
    Computation,
    DirectValues,
    FeatureOutputs,
    Neighborhood,
    Response,
    RowExchange,
)
from deepmd.dpmodel.conditions import (
    bind_frame_parameters,
    bind_model_charge_spin,
    bind_model_conditions,
)
from deepmd.dpmodel.descriptor.base_descriptor import (
    BaseDescriptor,
)
from deepmd.dpmodel.descriptor.features import (
    TypeEmbedding,
)
from deepmd.dpmodel.fitting.base_fitting import (
    BaseFitting,
)
from deepmd.dpmodel.fitting.general_fitting import (
    GeneralFitting,
)
from deepmd.dpmodel.model.atomic_binding import (
    AtomicModelBinding,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
    model_output_kind,
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.model.edge_transform_output import (
    fit_output_to_model_output_graph,
    reduce_atomic_outputs,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    NeighborSelection,
    cast_topology_geometry,
    has_periodic_topology,
    prepare_grid,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    needs_ranked_view,
)
from deepmd.dpmodel.neighbor.neighbor_list import (
    NeighborList,
)
from deepmd.dpmodel.output_def import (
    TENSOR_OUTPUT_KINDS,
    OutputVariableDef,
    get_reduce_name,
    translate_output,
)
from deepmd.dpmodel.sharing import (
    get_atomic_model_attr,
)
from deepmd.quantities import (
    QuantitySpec,
)
from deepmd.structures import (
    AtomicFrames,
    FrameRequirements,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.update_sel import (
        UpdateSel,
    )
    from deepmd.dpmodel.stats.samples import (
        StatSampler,
    )


def _condition(frames: AtomicFrames, name: str) -> Array | None:
    observed = frames.conditions.get(name)
    if observed is None:
        return None
    if observed.frame_present is not None or observed.row_present is not None:
        raise ValueError(f"Resolve missing {name} values before evaluation")
    return observed.values


def _element_tables(atomic: BaseAtomicModel) -> dict[str, TypeEmbedding]:
    """Preserve component positions and apply the same type maps as prediction."""
    names = tuple(atomic.get_type_map())
    tables = {}
    if isinstance(atomic, LinearEnergyAtomicModel):
        terms = zip(atomic.models, atomic.mapping_list, strict=True)
        for index, (term, rows) in enumerate(terms):
            for path, table in _element_tables(term).items():
                tables[f"models.{index}.{path}"] = table.select(rows, names)
    elif isinstance(atomic, DPAtomicModel):
        return atomic.descriptor.type_embeddings(names, "descriptor")
    return tables


class DPModelBase:
    """Public predictions and fitting statistics shared by the backend models."""

    # Physical site geometry constrains eligibility. The head or a saved
    # program selects whether to exercise it for an optional full cutoff.
    allows_full_neighbors = True
    site_offsets: Callable[[AtomicFrames], Array] | None = None
    full_graph_head = False
    output_kind: str | None = None
    fitting_type: ClassVar[type[BaseFitting] | None] = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        atomic = self.atomic_model
        if isinstance(atomic, DPAtomicModel):
            if self.output_kind is None:
                self.output_kind = atomic.fitting_net.output_kind
            if not self.full_graph_head:
                self.full_graph_head = atomic.fitting_net.full_graph_head
        # A full neighbor search uses the shared cutoff. A molecular descriptor
        # reports a nominal radius for its complete frame of coordinates.
        requires_full = atomic.requires_full_neighbors()
        if requires_full and atomic.requires_complete_frames():
            raise ValueError(
                "A model cannot combine complete molecular frames with a full "
                "neighbor list. Choose local terms that support a bounded "
                "neighbor selection."
            )
        if requires_full and not self.can_use_full_neighbors():
            raise ValueError(
                "A model requiring a full neighbor list cannot include a "
                "component that requires bounded neighbor selection."
            )
        # A native-spin energy may own a linear composition with no single
        # fitting. Its learned components are validated when assembled.
        if (
            self.fitting_type is not None
            and isinstance(atomic, DPAtomicModel)
            and not isinstance(atomic.fitting_net, self.fitting_type)
        ):
            raise TypeError(
                f"{self.output_kind} requires a {self.fitting_type.__name__} "
                f"fitting, got {type(atomic.fitting_net).__name__}"
            )
        if self.output_kind == "ener" and not atomic.fitting_output_def().is_energy(
            scalar=False
        ):
            raise ValueError(
                "An energy model requires differentiable energy predictions."
            )

        if self.output_kind != "ener":
            self._define_outputs()

    def _define_outputs(self) -> None:
        """Bind names, references and physical axes once for this fitting."""
        self.responses: dict[str, Response] = {}
        self._readout = self.model_output_def().readout(self.output_kind)
        if self._readout is None:
            self.output_specs = {}
            self.reference_columns = {}
            if self.output_kind == "population":
                self.output_specs["population"] = QuantitySpec(
                    ("atom", ("alpha", "beta")), "1"
                )
                self.reference_columns["population"] = "atom_population"
            return

        field, atomic, frame = self._readout
        # A named property can have three invariant channels and even share
        # the name of a tensor without transforming as a Cartesian vector.
        if self.output_kind in TENSOR_OUTPUT_KINDS:
            axes = ("xyz",) * len(field.shape)
            self.reference_columns = {atomic: f"atomic_{field.name}", frame: field.name}
        else:
            axes = tuple(field.shape)
            self.reference_columns = {atomic: atomic, frame: frame}
        self.output_specs = {
            atomic: QuantitySpec(("atom", *axes)),
            frame: QuantitySpec(axes),
        }
        if field.r_differentiable:
            name = f"{atomic}_force"
            self.output_specs[name] = QuantitySpec((*axes, "atom", "xyz"))
            self.responses[name] = Response(frame, "force")
        if field.c_differentiable:
            name = f"{atomic}_virial"
            self.output_specs[name] = QuantitySpec((*axes, "xyz", "xyz"))
            self.responses[name] = Response(frame, "virial")
            name = f"{atomic}_atom_virial"
            self.output_specs[name] = QuantitySpec((*axes, "atom", "xyz", "xyz"))
            self.responses[name] = Response(frame, "atom_virial", atomic)

    def _reduce_outputs(
        self,
        outputs: tuple[str, ...],
        site: dict[str, Array],
        counts: Array,
        index: Array,
        frames: AtomicFrames,
        values: DirectValues,
    ) -> None:
        """Restore source rows and reduce over the calibrated contributing sites."""
        readout = self._readout
        name = readout.field.name if readout else self.output_kind
        atomic = readout.atomic if readout else name
        fields = self.atomic_output_def()
        restored = restore_model_output(site, fields, index, *frames.atom_types.shape)
        contributors = restored["mask"] != 0
        if atomic in outputs:
            values.outputs[atomic] = restored[name]
            values.output_validity[atomic] = contributors
        if readout is not None and readout.frame in outputs:
            totals = reduce_atomic_outputs(
                site, fields, counts, node_capacity=index.shape[0]
            )
            values.outputs[readout.frame] = totals[get_reduce_name(name)]
            values.output_contributions[readout.frame] = contributors
            if readout.field.intensive:
                xp = array_api_compat.array_namespace(contributors)
                values.output_validity[readout.frame] = xp.any(contributors, axis=1)

    @property
    def feature_specs(self) -> dict[str, QuantitySpec]:
        """The first learned term supplies features in the enclosing type order."""
        if self.has_spin():
            return {}
        learned = learned_atomic_models(self.atomic_model)
        if not learned:
            return {}
        term = learned[0]
        specs = {"descriptor": QuantitySpec(("atom", term.descriptor.get_dim_out()))}
        if isinstance(term.fitting_net, GeneralFitting):
            width = term.fitting_net.feature_width
            specs["atomic_feature"] = QuantitySpec(("atom", width))
            specs["structural_feature"] = QuantitySpec((width,))
        return specs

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
            conditions["charge_spin"] = QuantitySpec((2,), "1", value_kind="index")
        if self.has_spin():
            conditions["spin"] = QuantitySpec(("atom", "xyz"), "μB")
        return conditions

    def select_computation(
        self, direct_outputs: tuple[str, ...], features: tuple[str, ...]
    ) -> Computation:
        """Select one graph calculation for the requested outputs and features."""
        atomic = self.atomic_model
        if direct_outputs and self.output_kind == "ener":
            shape = self.atomic_output_def()["energy"].shape
            if shape != [1]:
                raise ValueError(
                    f"Expected a scalar energy with shape [1], got {shape}"
                )
        conditions = self.input_specs
        if not direct_outputs and features == ("descriptor",):
            conditions.pop("fparam", None)
            conditions.pop("aparam", None)
        learned = learned_atomic_models(atomic)
        training = getattr(self, "training", False)
        mat_terms = tuple(term.has_experts() for term in learned) if training else ()
        observe = training and any(
            (clamp := getattr(term.descriptor, "contact_clamp", None)) is not None
            and not clamp.frozen
            for term in learned
        )
        topologies = atomic.required_topologies()
        periodic = not atomic.requires_complete_frames() and (
            not topologies or has_periodic_topology(topologies)
        )
        return Computation(
            partial(self._direct_values, outputs=direct_outputs, features=features),
            FrameRequirements(conditions),
            deterministic=not training
            or not any(
                getattr(module, "active_dropout_options", ())
                for module in self.modules()
            ),
            mat_terms=mat_terms if any(mat_terms) else (),
            type_map=tuple(self.get_type_map()),
            boundaries=(True, False) if periodic else (False,),
            topologies=topologies,
            cutoff=self.get_rcut() if needs_ranked_view(atomic) else None,
            bounded_neighbors=model_uses_bounded_neighbors(self),
            min_frame_size=atomic.min_frame_size(),
            fixed_charge_spin=self.fixed_charge_spin,
            neighborhood=self._select_neighborhood(),
            virial_geometry=self._virial_geometry,
            magnetic_mask=self.magnetic_mask if self.has_spin() else None,
            site_offsets=self.site_offsets,
            observe_contacts=atomic.observe_contacts if observe else None,
        )

    def needs_first_atom_type(self) -> bool:
        """Resolve the original slot identity needed by ranked type embeddings."""
        from deepmd.dpmodel.descriptor.se import (
            TypeEmbeddingBlock,
        )

        return model_uses_bounded_neighbors(self) and any(
            isinstance(block, TypeEmbeddingBlock) and block.uses_first_atom_type()
            for term in learned_atomic_models(self.atomic_model)
            for leaf in term.descriptor.iter_leaf_descriptors()
            for block in leaf._environment_blocks()
        )

    def _select_neighborhood(self) -> Neighborhood:
        return AtomicNeighborhood(self.atomic_model, model_uses_bounded_neighbors(self))

    def _virial_geometry(
        self, frames: AtomicFrames, graph: NeighborGraph, index: Array
    ) -> tuple[NeighborGraph, Array | None, Array | None]:
        """Identify the physical endpoints and the centers for a moment correction."""
        if graph.selection is not None and self.atomic_model.uses_multihop_geometry():
            return graph, graph.selection.centers, None
        return graph, None, None

    def _site_outputs(
        self,
        graph: NeighborGraph,
        nodes: Array,
        *,
        fparam: Array | None,
        aparam: Array | None,
        charge_spin: Array | None,
        spin: Array | None,
        topologies: dict[str, Any] | None,
        feature_outputs: FeatureOutputs | None,
        exchange: RowExchange | None,
        mat_draws: tuple[Array | None, ...] | None,
    ) -> tuple[dict[str, Array], Array]:
        """Return physical atomic outputs and the corresponding frame counts."""
        return self.atomic_model(
            graph,
            nodes,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            spin=spin,
            topologies=topologies,
            feature_outputs=feature_outputs,
            comm_dict=exchange,
            mat_draws=mat_draws,
        ), graph.n_node

    def _direct_values(
        self,
        frames: AtomicFrames,
        graph: NeighborGraph,
        nodes: Array,
        index: Array,
        *,
        outputs: tuple[str, ...],
        features: tuple[str, ...],
        exchange: RowExchange | None = None,
        bind_topologies: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        mat_draws: tuple[Array | None, ...] | None = None,
    ) -> DirectValues:
        """Read features and calibrated site predictions on a single neighborhood."""
        atomic = self.atomic_model
        types = frames.atom_types
        nf, width = types.shape
        cell = frames.cell if frames.pbc else None
        selected = FeatureOutputs(features, only=not outputs) if features else None
        needs_fitting = bool(outputs) or selected.needs_fitting
        fparam = _condition(frames, "fparam") if needs_fitting else None
        aparam = _condition(frames, "aparam") if needs_fitting else None
        spin = _condition(frames, "spin") if self.has_spin() else None
        fparam, charge_spin = bind_model_conditions(
            atomic,
            types,
            nf,
            fparam=fparam,
            aparam=aparam,
            charge_spin=_condition(frames, "charge_spin"),
            spin=spin,
        )
        aparam, spin, topologies = prepare_graph_fields(
            atomic,
            graph,
            nodes,
            index,
            frames.positions,
            cell,
            aparam,
            spin,
            interactions=bool(outputs),
            exchange=exchange,
        )
        if selected is not None and selected.needs_fitting and aparam is not None:
            # Excluded atoms retain their conditions. Only vacant rows may
            # contain placeholders that must not enter the hidden layers.
            xp = array_api_compat.array_namespace(nodes)
            aparam = xp.where(nodes[:, None] >= 0, aparam, xp.zeros_like(aparam))
        if topologies and bind_topologies is not None:
            topologies = bind_topologies(topologies)
        site, counts = self._site_outputs(
            graph,
            nodes,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            spin=spin,
            topologies=topologies,
            feature_outputs=selected,
            exchange=exchange,
            mat_draws=mat_draws,
        )
        values = DirectValues()
        if outputs:
            self._reduce_outputs(outputs, site, counts, index, frames, values)
        if selected is not None:
            values.features = restore_model_output(
                selected.values,
                {},
                index,
                nf,
                width,
                extra_nodes=("descriptor", "atomic_feature"),
            )
            real = types >= 0
            for name in features:
                if name != "structural_feature":
                    values.feature_validity[name] = real
            if selected.contributors is not None:
                values.feature_contributions = restore_model_output(
                    {"structural_feature": selected.contributors},
                    {},
                    index,
                    nf,
                    width,
                    extra_nodes=("structural_feature",),
                )
        return values

    def can_use_full_neighbors(self) -> bool:
        """Check both the physical sites and the shared atomic neighborhood."""
        return self.allows_full_neighbors and self.atomic_model.uses_full_neighbors()

    def restore_neighborhood(self, bounded: bool | None) -> None:
        """Bind the neighborhood of a portable record before evaluating its weights.

        An unmarked record uses the saved selection limits unless a term
        requires the full cutoff. Construction defaults for live models do
        not determine the meaning of a saved record.
        """
        if self.atomic_model.requires_full_neighbors():
            if bounded:
                raise ValueError(
                    f"{type(self).__name__} requires all neighbors within the cutoff."
                )
            return
        if bounded is None:
            bounded = True
        # A composition can already have the recorded neighborhood through
        # independent child choices. Preserve those choices when they agree.
        if bounded == model_uses_bounded_neighbors(self):
            return
        if bounded:
            for term in learned_atomic_models(self.atomic_model):
                term.descriptor.select_ranked_neighbors()
        elif self.can_use_full_neighbors():
            self.full_graph_head = True
        if bounded != model_uses_bounded_neighbors(self):
            neighborhood = "bounded" if bounded else "full"
            raise ValueError(
                f"{type(self).__name__} cannot evaluate the recorded {neighborhood} neighborhood."
            )

    def get_numb_dos(self) -> int:
        """Return the spectral width, or zero for a non-DOS model."""
        if model_output_kind(self) == "dos":
            return self.get_fitting_net().dim_out
        return 0

    def get_var_name(self) -> str | None:
        """Return the configured name of a property, independent of its spelling."""
        if self.output_kind == "property":
            return self.get_fitting_net().var_name
        return None

    def get_task_dim(self) -> int:
        """Return the number of components of a property."""
        if model_output_kind(self) != "property":
            return super().get_task_dim()
        return self.get_fitting_net().dim_out

    def get_intensive(self) -> bool:
        """Return whether the property is normalized by the number of atoms."""
        name = self.get_var_name()
        return name is not None and self.model_output_def()[name].intensive

    def translated_output_def(self) -> dict[str, OutputVariableDef]:
        """Return definitions keyed by the public names of this model."""
        return self.model_output_def().translated(model_output_kind(self))

    def _translate_eager_call(
        self,
        model_ret: dict[str, Array | None],
        atype: Array,
        do_atomic_virial: bool = False,
        *,
        request: frozenset[str] | None = None,
    ) -> dict[str, Array]:
        """Expose local predictions, including any model-specific atom masks."""
        return translate_output(
            self.model_output_def(),
            model_ret,
            model_output_kind(self),
            do_atomic_virial=do_atomic_virial,
            request=request,
        )

    def call(
        self,
        coord: Array,
        atype: Array,
        box: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
        do_atomic_virial: bool = False,
        charge_spin: Array | None = None,
        neighbor_list: NeighborList | None = None,
        *,
        request: frozenset[str] | None = None,
    ) -> dict[str, Array]:
        """Evaluate local atoms using the model's neighborhood contract.

        A custom neighbor builder requires a bounded local term.
        """
        result = self.call_common(
            coord,
            atype,
            box,
            fparam=fparam,
            aparam=aparam,
            do_atomic_virial=do_atomic_virial,
            charge_spin=charge_spin,
            neighbor_list=neighbor_list,
            request=request,
        )
        return self._translate_eager_call(
            result, atype, do_atomic_virial=do_atomic_virial, request=request
        )

    @classmethod
    def update_sel(cls, config: dict, selector: "UpdateSel") -> dict:
        """Resolve the learned and tabulated terms of one task."""
        if "models" in config:
            children = []
            for i, child in enumerate(config["models"]):
                component = selector.child("models", i, type_map=child.get("type_map"))
                # An analytical interaction inherits its learned sibling's
                # geometry. A pair table has its own mixed capacity.
                if "descriptor" in child:
                    child = cls.resolve_selection(child, component)
                elif "sel" in child:
                    child = {**child, "sel": component.capacity(child, mixed_type=True)}
                children.append(child)
            return {**config, "models": children}

        descriptor = cls._descriptor_base.resolve_selection(
            config["descriptor"], selector.child("descriptor")
        )
        return {**config, "descriptor": descriptor}

    def get_fitting_net(self) -> BaseFitting:
        """Get the fitting network."""
        fitting = get_atomic_model_attr(self, "fitting_net")
        if fitting is None:
            raise ValueError("The model has no learned fitting network.")
        return fitting

    def type_embeddings(self) -> dict[str, TypeEmbedding]:
        """Evaluate the current learned tables in model order without a frame."""
        return _element_tables(self.atomic_model)

    def get_descriptor(self) -> BaseDescriptor:
        """Get the descriptor."""
        descriptor = get_atomic_model_attr(self, "descriptor")
        if descriptor is None:
            raise ValueError("The model has no learned descriptor.")
        return descriptor

    def fitting_stat_sampler(
        self, sampled_func: Callable[[], list[dict]] | list[dict]
    ) -> "StatSampler":
        """Prepare the model's site parameters for fresh or recalibrated readouts."""
        return self.atomic_model.prepare_stat_sampler(sampled_func)

    def compute_fitting_input_stats(
        self, sampled_func: Callable[[], list[dict]] | list[dict]
    ) -> None:
        """Recompute the input statistics of all learned readouts."""
        self.atomic_model.compute_fitting_input_stats(
            self.fitting_stat_sampler(sampled_func)
        )


class ArrayModel(AtomicModelBinding, NativeOP, BaseModel):
    """Bind flat graph inputs to an Array API model at its physical precision."""

    def call_lower_graph(
        self,
        atype: Array,
        n_node: Array,
        edge_index: Array,
        edge_vec: Array,
        edge_mask: Array,
        n_local: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
        comm_dict: dict | None = None,
        charge_spin: Array | None = None,
        spin: Array | None = None,
        topologies: dict[str, Any] | None = None,
        n_global: Array | None = None,
        *,
        selection: NeighborSelection | None = None,
        coord: Array | None = None,
        token_mask: Array | None = None,
        embedding_output: str | None = None,
    ) -> dict[str, Array | None]:
        """Evaluate a flat graph with per-frame reductions and flat atomic outputs.

        Parameters
        ----------
        atype, n_node
            Flat types and per-frame node counts including halos.
        edge_index, edge_vec, edge_mask
            Source and destination indices with shape (2, E), displacements
            with shape (E, 3) and validity with shape (E,). The source is
            the neighbor and the destination is the center. Model-level
            exclusions must be reflected in the mask.
        n_local
            Number of owned nodes at the start of each frame, or all by default.
        n_global
            Atom counts for intensive conditioning across all ranks.
        fparam, aparam
            Frame parameters and flat node parameters.
        charge_spin, spin
            Frame conditions and flat atomic spin vectors.
        topologies
            Additional interactions built on the same node axis.
        selection
            Ranked image geometry and limits for a bounded neighborhood.
        coord, token_mask
            Packed positions and token columns for complete molecular frames.
        embedding_output
            Select embeddings instead of predictions.
        """
        atype = xp_type_indices(atype)
        nframes = n_node.shape[0]
        fparam = bind_frame_parameters(self.atomic_model, nframes, fparam)
        charge_spin = bind_model_charge_spin(self.atomic_model, nframes, charge_spin)
        # Ranked edges may already be in the descriptor's working precision.
        # The center coordinates retain the physical input precision, which
        # also determines the precision of the conditions and atomic outputs.
        geometry = edge_vec if selection is None else selection.centers
        geometry, _, fparam, aparam, charge_spin, spin, input_prec = (
            self._input_type_cast(
                geometry,
                fparam=fparam,
                aparam=aparam,
                charge_spin=charge_spin,
                spin=spin,
            )
        )
        if n_local is not None and (coord is not None or topologies):
            check_single_domain_ownership(
                n_node, n_local, topologies if coord is None else None
            )
        if coord is not None:
            xp = array_api_compat.array_namespace(coord)
            coord = xp.astype(coord, geometry.dtype, copy=False)
        if topologies:
            topologies = {
                name: cast_topology_geometry(topology, geometry.dtype)
                for name, topology in topologies.items()
            }
        graph = NeighborGraph(
            n_node=n_node,
            edge_index=edge_index,
            edge_vec=geometry if selection is None else edge_vec,
            edge_mask=edge_mask,
            n_local=n_local,
            n_global=n_global,
            selection=selection,
            coord=coord,
            token_mask=token_mask,
        )
        result = self.forward_common_atomic_graph(
            graph,
            atype,
            fparam=fparam,
            aparam=aparam,
            comm_dict=comm_dict,
            charge_spin=charge_spin,
            spin=spin,
            topologies=topologies,
            embedding_output=embedding_output,
        )
        if embedding_output is not None:
            return result
        return self._output_type_cast(result, input_prec)


@BaseModel.register("standard")
class DPModel(DPModelBase, ArrayModel):
    """Evaluate rectangular inputs and reduce the atomic model's predictions."""

    atomic_model_cls = DPAtomicModel

    def call_common(
        self,
        coord: Array,
        atype: Array,
        box: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
        do_atomic_virial: bool = False,
        charge_spin: Array | None = None,
        neighbor_list: NeighborList | None = None,
        neighbor_graph_method: str | None = None,
        spin: Array | None = None,
        request: frozenset[str] | None = None,
        *,
        embedding_output: str | None = None,
        grid: Array | None = None,
    ) -> dict[str, Array | None]:
        """Evaluate all frames and return predictions in their original layout.

        Parameters
        ----------
        coord, atype
            Coordinates with shape (nf, nloc, 3) or (nf, 3 * nloc) and atom
            types with shape (nf, nloc). Negative types mark padding.
        box
            Periodic cells with shape (nf, 3, 3) or (nf, 9).
        fparam, aparam
            Frame and atom parameters, respectively.
        do_atomic_virial, request
            Output selection applied by the public model interface. NumPy
            returns predictions without computing derivatives.
        charge_spin, spin
            Frame conditions with shape (nf, 2) and atomic spin vectors.
        neighbor_list
            An optional provider of bounded neighbor rows.
        neighbor_graph_method
            Candidate search algorithm. Full neighborhoods accept "dense"
            (default) and "ase"; bounded neighborhoods accept "auto"
            (default) and "dense". Cannot be combined with ``neighbor_list``.
        embedding_output
            Select "descriptor", "atomic_feature" or "all" to return
            embeddings at their native precision instead of predictions.
        grid
            Query positions with shape (nf, ngrid, 3) or (nf, 3 * ngrid).
        """
        atype = xp_type_indices(atype)
        nf, nloc = atype.shape
        fparam, charge_spin = bind_model_conditions(
            self.atomic_model,
            atype,
            nf,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            spin=spin,
        )
        if grid is not None:
            if not self.has_grid():
                raise ValueError("The model does not accept grid queries.")
            if spin is not None:
                raise ValueError("Grid queries cannot use spin.")
            coord, box, grid = grid_input_coordinates(coord, box, grid, aparam)
            coord, atype = prepare_grid(coord, atype, grid, self.get_ntypes() - 1)
        coord, local_box, fparam, aparam, charge_spin, spin, input_prec = (
            self._input_type_cast(coord, box, fparam, aparam, charge_spin, spin)
        )
        atomic = self.atomic_model
        if spin is not None and atomic.requires_complete_frames():
            raise ValueError("Molecular frames do not support spin.")
        bounded = neighbor_list is not None or model_uses_bounded_neighbors(self)
        graph, types, index = build_batch_graph(
            atomic,
            coord,
            atype,
            local_box,
            bounded_neighbors=bounded,
            method=neighbor_graph_method,
            neighbor_list=neighbor_list,
            n_sources=nloc if grid is not None else None,
        )
        aparam, spin, topologies = prepare_graph_fields(
            atomic,
            graph,
            types,
            index,
            coord,
            topology_cell(atomic, box, local_box),
            aparam,
            spin,
            interactions=embedding_output is None,
        )
        result = self.forward_common_atomic_graph(
            graph,
            types,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            spin=spin,
            topologies=topologies,
            embedding_output=embedding_output,
        )
        if embedding_output is not None:
            return restore_model_output(
                result,
                {},
                index,
                nf,
                nloc,
                extra_nodes=("descriptor", "atomic_feature"),
                grid=grid,
            )
        result = restore_model_output(
            result, self.model_output_def(), index, nf, nloc, grid=grid
        )
        return self._output_type_cast(result, input_prec)

    def forward_common_atomic_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        fparam: Array | None = None,
        aparam: Array | None = None,
        comm_dict: dict | None = None,
        charge_spin: Array | None = None,
        spin: Array | None = None,
        topologies: dict[str, Any] | None = None,
        *,
        embedding_output: str | None = None,
    ) -> dict[str, Array | None]:
        """Evaluate a prepared graph at model precision and reduce owned sites."""
        if embedding_output is not None:
            return self.atomic_model.forward_common_embedding_graph(
                graph,
                atype,
                fparam=fparam,
                aparam=aparam,
                charge_spin=charge_spin,
                output=embedding_output,
            )
        predictions = self.atomic_model(
            graph,
            atype,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            spin=spin,
            comm_dict=comm_dict,
            topologies=topologies,
        )
        return fit_output_to_model_output_graph(
            predictions, self.atomic_output_def(), graph
        )
