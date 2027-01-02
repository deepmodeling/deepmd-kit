# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model outputs and selected computations on atomic graphs."""

from collections.abc import (
    Callable,
)
from dataclasses import (
    dataclass,
    replace,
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

from deepmd.atomistic.frames import (
    AtomicFrames,
    FrameRequirements,
)
from deepmd.atomistic.quantities import (
    QuantitySpec,
)
from deepmd.dpmodel.assembly.sharing import (
    get_atomic_model_attr,
)
from deepmd.dpmodel.composition.evaluation.computation import (
    Computation,
    DirectValues,
    FeatureOutputs,
    Neighborhood,
    Response,
)
from deepmd.dpmodel.composition.evaluation.model import (
    model_output_kind,
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.composition.evaluation.participation import (
    response_graphs,
)
from deepmd.dpmodel.composition.evaluation.reduction import (
    reduce_atomic_outputs,
)
from deepmd.dpmodel.composition.terms.learned import (
    DPAtomicModel,
)
from deepmd.dpmodel.composition.terms.linear import (
    LinearEnergyAtomicModel,
    learned_atomic_models,
)
from deepmd.dpmodel.composition.terms.site import (
    BaseAtomicModel,
)
from deepmd.dpmodel.conditions.inputs import (
    bind_model_conditions,
)
from deepmd.dpmodel.definition.precision import (
    GLOBAL_ENER_FLOAT_PRECISION,
)
from deepmd.dpmodel.descriptor.representation.backbone import (
    BaseDescriptor,
)
from deepmd.dpmodel.descriptor.representation.features import (
    TypeEmbedding,
)
from deepmd.dpmodel.fitting.projection.network import (
    GeneralFitting,
)
from deepmd.dpmodel.fitting.projection.readout import (
    BaseFitting,
)
from deepmd.dpmodel.fitting.projection.site_outputs import (
    TENSOR_OUTPUT_KINDS,
    OutputVariableDef,
    get_reduce_name,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.neighbor.local.neighborhood import (
    AtomicNeighborhood,
    prepare_graph_fields,
    restore_model_output,
)
from deepmd.dpmodel.neighbor.local.ownership import (
    FrameExchange,
    RowExchange,
)
from deepmd.dpmodel.neighbor.local.selection import (
    needs_ranked_view,
)
from deepmd.dpmodel.neighbor.topology.requirements import (
    has_periodic_topology,
)
from deepmd.tensors.array_api import (
    Array,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.local.capacity import (
        CapacityResolver,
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


def _edge_geometry(
    component: BaseAtomicModel | BaseDescriptor,
    graph: NeighborGraph,
    types: Array,
    *,
    paired: bool,
) -> list[tuple[NeighborGraph, str | None]]:
    """Resolve the same local views as the site calculation without evaluating it."""
    if isinstance(component, LinearEnergyAtomicModel):
        weights = component.constant_weights()
        indices = [
            i for i in range(len(component.models)) if weights is None or weights[i]
        ]
        inputs = component._child_inputs(graph, types, indices)
        return [
            view
            for i, (child, nodes) in zip(indices, inputs, strict=True)
            for view in _edge_geometry(component.models[i], child, nodes, paired=paired)
        ]
    if isinstance(component, DPAtomicModel):
        component = component.descriptor
    if not isinstance(component, BaseDescriptor):
        return [(graph, None)]
    views = []
    for leaf, child in response_graphs(component, graph, paired=paired):
        layers = leaf.response_layers(child, types)
        if layers is not None:
            xp = array_api_compat.array_namespace(child.edge_mask)
            active = xp.zeros_like(child.edge_mask)
            for mask in layers:
                active = active | mask
            child = replace(child, edge_mask=active)
        precision = None
        if child.selection is None:
            precision = getattr(leaf, "geometry_precision", None) or getattr(
                leaf, "precision", None
            )
        views.append((child, precision))
    return views


@dataclass(frozen=True, slots=True)
class AtomicEvaluation:
    """Selected readouts and the site calculation that supplies their inputs."""

    model: "DPModelBase"
    outputs: tuple[str, ...]
    features: tuple[str, ...]
    sites: Callable
    graph_neighborhood: Neighborhood | None

    def bind_functions(self, choose: Callable) -> "AtomicEvaluation":
        if self.sites is not self.model.atomic_model:
            return self
        return replace(self, sites=self.model.atomic_model.bind_functions(choose))

    def __call__(
        self,
        frames: AtomicFrames,
        graph: NeighborGraph,
        nodes: Array,
        index: Array,
        **kwargs: Any,
    ) -> DirectValues:
        return self.model(
            frames,
            graph,
            nodes,
            index,
            outputs=self.outputs,
            features=self.features,
            sites_fn=self.sites,
            **kwargs,
        )


class DPModelBase:
    """Predictions and fitting statistics for physical and virtual sites."""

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
            totals, contributor_count = reduce_atomic_outputs(
                site, fields, counts, node_capacity=index.shape[0]
            )
            values.outputs[readout.frame] = totals[get_reduce_name(name)]
            values.output_contributions[readout.frame] = contributors
            if contributor_count is not None:
                values.output_validity[readout.frame] = contributor_count > 0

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
        from deepmd.dpmodel.composition.evaluation.selection import (
            has_graph_reduction,
        )

        atomic = self.atomic_model
        if direct_outputs and self.output_kind == "ener":
            shape = self.atomic_output_def()["energy"].shape
            if shape != [1]:
                raise ValueError(
                    f"Expected a scalar energy with shape [1], got {shape}"
                )
        conditions = self.input_specs
        descriptor_only = not direct_outputs and features == ("descriptor",)
        if descriptor_only:
            conditions.pop("fparam", None)
            conditions.pop("aparam", None)
        learned = learned_atomic_models(atomic)
        training = getattr(self, "training", False)
        mat_terms = tuple(term.samples_mat() for term in learned) if training else ()
        observe = training and any(
            (clamp := getattr(term.descriptor, "contact_clamp", None)) is not None
            and not clamp.frozen
            for term in learned
        )
        topologies = atomic.required_topologies()
        reciprocal = has_periodic_topology(topologies)
        periodic = not atomic.requires_complete_frames() and (
            not topologies or reciprocal
        )
        neighborhood = self._select_neighborhood()
        bounded = model_uses_bounded_neighbors(self)
        local = needs_ranked_view(atomic)
        precisions = {}
        if any(self.output_specs[name].row_axis is None for name in direct_outputs):
            precisions["Frame reduction"] = GLOBAL_ENER_FLOAT_PRECISION.__name__
        # Feature-only requests evaluate the first learned term. Mixed
        # descriptors can reconstruct each child's endpoints at a different
        # precision, even when their shared graph has no single edge dtype.
        for index, term in enumerate(learned if direct_outputs else learned[:1]):
            for child, leaf in enumerate(term.descriptor.iter_leaf_descriptors()):
                if bounded and needs_ranked_view(leaf):
                    operation = f"Ranked neighbor geometry {index}.{child}"
                    precision = leaf.ranked_edge_precision()
                else:
                    operation = f"Descriptor {index}.{child}"
                    precision = getattr(leaf, "precision", None)
                if precision:
                    precisions[operation] = precision
            precision = getattr(term.fitting_net, "precision", None)
            if not descriptor_only and precision:
                precisions[f"Fitting {index}"] = precision
        # The compact program replaces the frame call and reduction together.
        # A feature projection or a different frame equation needs the full call.
        graph_neighborhood = (
            neighborhood if not features and has_graph_reduction(self) else None
        )
        return Computation(
            AtomicEvaluation(
                self, direct_outputs, features, atomic, graph_neighborhood
            ),
            FrameRequirements(
                conditions, precision={"cell": "float64"} if reciprocal else {}
            ),
            deterministic=not training
            or not any(
                getattr(module, "active_dropout_options", ())
                for module in self.modules()
            ),
            mat_terms=mat_terms if any(mat_terms) else (),
            training_autocast=training
            and any(
                leaf.training and leaf.supports_autocast()
                for term in learned
                for leaf in term.descriptor.iter_leaf_descriptors()
            ),
            type_map=tuple(self.get_type_map()),
            boundaries=(True, False) if periodic else (False,),
            topologies=topologies,
            cutoff=self.get_rcut() if local else None,
            bounded_neighbors=bounded,
            min_frame_size=atomic.min_frame_size(),
            charge_state_source=atomic,
            neighborhood=neighborhood,
            virial_geometry=self._virial_geometry,
            magnetic_mask=self.magnetic_mask if self.has_spin() else None,
            site_offsets=self.site_offsets,
            observe_contacts=atomic.observe_contacts if observe else None,
            operation_precisions=precisions,
            edge_geometry=partial(
                _edge_geometry, atomic, paired=self.site_offsets is not None
            ),
        )

    def needs_first_atom_type(self) -> bool:
        """Resolve the original slot identity needed by ranked type embeddings."""
        from deepmd.dpmodel.descriptor.se.embedding import (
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
        sites_fn: Callable | None = None,
    ) -> tuple[dict[str, Array], Array]:
        """Return physical atomic outputs and the corresponding frame counts."""
        if sites_fn is None:
            sites_fn = self.atomic_model
        return sites_fn(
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

    def forward(
        self,
        frames: AtomicFrames,
        graph: NeighborGraph,
        nodes: Array,
        index: Array,
        *,
        outputs: tuple[str, ...],
        features: tuple[str, ...],
        exchange: FrameExchange | None = None,
        bind_topologies: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        mat_draws: tuple[Array | None, ...] | None = None,
        sites_fn: Callable | None = None,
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
            sites_fn=sites_fn,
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

    @classmethod
    def update_sel(cls, config: dict, selector: "CapacityResolver") -> dict:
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

        descriptor = BaseDescriptor.resolve_selection(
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
