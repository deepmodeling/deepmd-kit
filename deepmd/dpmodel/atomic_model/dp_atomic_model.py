# SPDX-License-Identifier: LGPL-3.0-or-later
import dataclasses
from collections.abc import (
    Callable,
)
from contextlib import (
    nullcontext,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
    )

import array_api_compat
import numpy as np

from deepmd.config.output_bias import (
    preset_assigns,
)
from deepmd.dpmodel.array_api import (
    Array,
    xp_asarray_nodetach,
    xp_take_first_n,
    xp_uniform,
)
from deepmd.dpmodel.common import (
    GLOBAL_NP_FLOAT_PRECISION,
    PRECISION_DICT,
    get_xp_precision,
    to_numpy_array,
)
from deepmd.dpmodel.descriptor.base_descriptor import (
    BaseDescriptor,
)
from deepmd.dpmodel.elements.vacuum_reference import (
    reference_charge_spin,
    reference_spin,
    resolve_vacuum_ref,
    store_reference_charge_spin,
)
from deepmd.dpmodel.fitting.base_fitting import (
    BaseFitting,
)
from deepmd.dpmodel.fitting.dipole_fitting import (
    DipoleFitting,
)
from deepmd.dpmodel.fitting.polarizability_fitting import (
    PolarFitting,
)
from deepmd.dpmodel.fitting.property_fitting import (
    PropertyFittingNet,
)
from deepmd.dpmodel.long_range import (
    BaseLongRange,
    check_long_range_support,
)
from deepmd.dpmodel.nn.expert_route import (
    ExpertCondition,
    frame_type_counts,
    node_reference_index,
    reference_keys,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
)
from deepmd.utils.path import (
    DPPath,
)
from deepmd.utils.version import (
    check_version_compatibility,
)

from .base_atomic_model import (
    BaseAtomicModel,
)


def check_property_name(name: str) -> None:
    """Reserve atom validity and frame counts for model metadata."""
    if name in {"mask", "n_node"}:
        raise ValueError(f"property_name {name!r} is reserved for model metadata.")


def _extend_graph_aparam(
    aparam: Array,
    n_node: Array,
    n_local: Array,
    n_total: int,
) -> Array:
    """Expand frame-local atomic parameters onto a local-plus-halo node axis."""
    import array_api_compat

    from deepmd.dpmodel.neighbor.graph import (
        frame_id_from_n_node,
        node_ownership_mask,
    )

    xp = array_api_compat.array_namespace(aparam, n_node, n_local)
    frame_id = frame_id_from_n_node(n_node, n_total=n_total)
    frame_end = xp.cumulative_sum(n_node)
    frame_start = frame_end - n_node
    node_index = xp.arange(
        n_total,
        dtype=n_node.dtype,
        device=array_api_compat.device(n_node),
    )
    index_in_frame = node_index - xp.take(frame_start, frame_id, axis=0)
    local_capacity = aparam.shape[1]
    sentinel = xp.zeros(
        (aparam.shape[0], 1, aparam.shape[2]),
        dtype=aparam.dtype,
        device=array_api_compat.device(aparam),
    )
    padded_aparam = xp.concat([aparam, sentinel], axis=1)
    padded_capacity = local_capacity + 1
    local_index = index_in_frame % padded_capacity
    flat_index = frame_id * padded_capacity + local_index
    flat_aparam = xp.reshape(padded_aparam, (-1, aparam.shape[-1]))
    gathered = xp.take(flat_aparam, flat_index, axis=0)
    ownership = node_ownership_mask(n_node, n_local, n_total)
    return xp.where(ownership[:, None], gathered, xp.zeros_like(gathered))


@BaseAtomicModel.register("standard")
class DPAtomicModel(BaseAtomicModel):
    r"""Model give atomic prediction of some physical property.

    The atomic model computes atomic properties by first extracting a descriptor
    from the atomic environment, then passing it through a fitting network:

    .. math::
        \mathcal{D}^i = \mathcal{D}(\mathbf{R}^i, \mathbf{R}_j, \alpha_j),

    .. math::
        \mathbf{y}^i = \mathcal{F}(\mathcal{D}^i),

    where :math:`\mathcal{D}^i` is the descriptor for atom :math:`i`,
    :math:`\alpha_j` is the atom type of neighbor :math:`j`,
    :math:`\mathcal{F}` is the fitting network, and
    :math:`\mathbf{y}^i` is the predicted atomic property (energy, dipole, etc.).

    An energy model may carry a long-range module beside its fitting: it reads
    the same descriptor and adds its own atomic energy to the fitting output,
    so the atomic energy :math:`E^i` is the complete potential, including the
    interactions without a cutoff. The module is evaluated on the
    NeighborGraph route.

    Parameters
    ----------
    descriptor
            Descriptor
    fitting_net
            Fitting net
    type_map
            Mapping atom type to the name (str) of the type.
            For example `type_map[1]` gives the name of the type 1.
    long_range
            Long-range module added to the energy output of the fitting.

    """

    CONFIG_DERIVED_ARRAYS = (
        "vacuum_charge_spin",
        "vacuum_spin",
        "_folded_vacuum_site_energy",
        "_folded_vacuum_onsite_energy",
    )

    def __init__(
        self,
        descriptor: BaseDescriptor,
        fitting: BaseFitting,
        type_map: list[str],
        long_range: BaseLongRange | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(type_map, **kwargs)
        self.descriptor = descriptor
        self.fitting_net = fitting
        if isinstance(fitting, PropertyFittingNet):
            check_property_name(fitting.var_name)
        self._has_energy_output = self.fitting_output_def().is_energy()
        self.fitting_net.reinit_exclude(self.atom_exclude_types)
        self._check_experts()
        self.long_range = long_range
        self.type_map = type_map
        self.add_chg_spin_ebd: bool = self.descriptor.has_chg_spin_ebd()
        # Structural capability: only descriptors with a native spin
        # conditioning mechanism (currently DPA4) accept a ``spin`` kwarg on
        # ``call_graph`` at all -- unlike ``charge_spin``, which every
        # descriptor's dense ``call()`` accepts (and ignores) for interface
        # stability, the graph-native ``call_graph`` signature is
        # per-descriptor, so ``forward_atomic_graph`` must not pass the
        # keyword to a descriptor whose ``call_graph`` does not declare it
        # (that would be a ``TypeError``, not a no-op). Queried via the
        # ``supports_native_spin`` capability method declared on
        # ``BaseDescriptor`` (concrete default ``False``; DPA4 overrides).
        self._supports_native_spin: bool = self.descriptor.supports_native_spin()
        # Only descriptors with electronic conditioning accept charge_spin.
        self.supports_charge_spin: bool = self.descriptor.supports_charge_spin()
        self.add_spin_ebd: bool = (
            self._supports_native_spin and self.descriptor.use_spin is not None
        )
        if self.long_range is not None:
            self._check_long_range()
        super().init_out_stat()
        if isinstance(fitting, DipoleFitting) and any(
            preset_assigns(self.preset_out_bias, key) for key in self.bias_keys
        ):
            raise ValueError(
                "Dipole models do not apply an output bias and cannot use "
                "assigned preset_out_bias values."
            )
        # === Reference of the isolated atoms ===
        # The fitting references its output only when the preset fixes the
        # bias of that output; the conditions of the reference atoms follow.
        resolve_vacuum_ref(self.fitting_net, self.preset_out_bias)
        self.init_vacuum_conditions()

    def _check_experts(self) -> None:
        """Validate what an MoE descriptor requires of the model."""
        # The reference of an isolated atom takes the weights of the atom it
        # references, which may follow its frame, so the references are
        # appended to the graph rather than tabulated by type.
        if (
            self.descriptor.has_experts()
            and not self.descriptor.supports_graph_vacuum()
        ):
            raise ValueError(
                "an MoE descriptor supplies the reference of an "
                "isolated atom on the graph (`supports_graph_vacuum`)"
            )

    def has_experts(self) -> bool:
        """Whether the descriptor or the fitting has MoE."""
        return self.descriptor.has_experts() or self.fitting_net.has_experts()

    def has_expert_router(self) -> bool:
        """Whether a router mixes experts in the descriptor or in the fitting."""
        return (
            self.descriptor.has_expert_router() or self.fitting_net.has_expert_router()
        )

    def _check_long_range(self) -> None:
        """Validate that the long-range module can join this descriptor and fitting."""
        from deepmd.dpmodel.neighbor.graph import (
            ALL_PAIRS,
        )

        if not self._has_energy_output:
            raise ValueError(
                "A long-range module requires a differentiable scalar energy output."
            )
        check_long_range_support(self.descriptor)
        self._required_l1_channels()
        if not self.descriptor.uses_graph_lower():
            raise NotImplementedError(
                "a long-range module is evaluated on the NeighborGraph lower, "
                "which this descriptor does not provide"
            )
        if self.atom_exclude_types:
            raise NotImplementedError(
                "`atom_exclude_types` is not supported with a long-range module, "
                "which attributes each pair energy to both atoms of the pair"
            )
        if self.pair_exclude_types and any(
            name != ALL_PAIRS for name in self.long_range.required_topologies()
        ):
            raise NotImplementedError(
                "`pair_exclude_types` is not supported with a long-range module "
                "that serves periodic systems, whose reciprocal-space sum is "
                "global and excludes no pair"
            )
        if self.long_range.uses_charge_spin() and not self.add_chg_spin_ebd:
            raise ValueError(
                "the long-range module reads the total charge from "
                "`charge_spin`, but the descriptor is not configured with the "
                "charge/spin condition (`add_chg_spin_ebd`)"
            )

    def init_vacuum_conditions(self) -> None:
        """Build the conditioning inputs of the reference atoms for the type map.

        A table exists for every condition the descriptor takes when the
        fitting references the isolated atoms (see
        :mod:`deepmd.dpmodel.elements.vacuum_reference`). With the native spin, a type
        whose spin moment the preset does not name must be named by its
        element symbol. A type whose charge/spin condition the preset does not
        name is referenced to the default condition of the model; that
        condition is stored with the preset, so it belongs to the model from
        then on rather than following a later change of the default condition.
        """
        self._folded_vacuum_site_energy: np.ndarray | None = None
        self._folded_vacuum_onsite_energy: np.ndarray | None = None
        vacuum_ref = self.fitting_net.vacuum_ref
        self.vacuum_charge_spin = (
            reference_charge_spin(
                self.type_map,
                self.preset_out_bias,
                self.get_default_chg_spin(),
                self.fitting_net.var_name,
            )
            if vacuum_ref and self.add_chg_spin_ebd
            else None
        )
        if self.vacuum_charge_spin is not None:
            store_reference_charge_spin(
                self.type_map,
                self.preset_out_bias,
                self.vacuum_charge_spin,
                self.fitting_net.var_name,
            )
            # A descriptor that measures a learned quantity from the reference
            # state of an element needs the same table the reference atoms
            # take, so that the quantity vanishes at the reference exactly.
            self.descriptor.set_reference_charge_spin(self.vacuum_charge_spin)
        self.vacuum_spin = (
            reference_spin(self.type_map, self.preset_out_bias)
            if vacuum_ref and self.add_spin_ebd
            else None
        )

    def vacuum_conditions(self) -> dict[str, Array]:
        """Conditioning inputs of the isolated reference atom of every type.

        Returns
        -------
        dict[str, Array]
            The charge/spin conditions with shape (ntypes, 2) under
            ``charge_spin`` and the spin vectors with shape (ntypes, 3) under
            ``spin``, for the conditions the descriptor takes.
        """
        conditions = {}
        if self.vacuum_charge_spin is not None:
            conditions["charge_spin"] = self.vacuum_charge_spin
        if self.vacuum_spin is not None:
            conditions["spin"] = self.vacuum_spin
        return conditions

    def adam_route_patterns(self) -> list[str]:
        """Prefix the descriptor's and fitting's AdamW patterns with their paths."""
        return [
            *(f"descriptor.{p}" for p in self.descriptor.adam_route_patterns()),
            *(f"fitting_net.{p}" for p in self.fitting_net.adam_route_patterns()),
        ]

    def adamw_route_patterns(self) -> list[str]:
        """Prefix the descriptor's and fitting's explicit AdamW override patterns."""
        return [
            *(f"descriptor.{p}" for p in self.descriptor.adamw_route_patterns()),
            *(f"fitting_net.{p}" for p in self.fitting_net.adamw_route_patterns()),
        ]

    def has_chg_spin_ebd(self) -> bool:
        """Check if the model has charge spin embedding."""
        return self.add_chg_spin_ebd

    def get_dim_chg_spin(self) -> int:
        """Get the dimension of charge_spin input."""
        if self.add_chg_spin_ebd:
            return self.descriptor.get_dim_chg_spin()
        return 0

    def get_default_chg_spin(self) -> list[float] | None:
        """Get the default charge_spin values."""
        if self.add_chg_spin_ebd:
            return self.descriptor.get_default_chg_spin()
        return None

    def requires_full_neighbor_list(self) -> bool:
        """Delegate the neighbor requirement to the descriptor."""
        return self.descriptor.requires_full_neighbor_list()

    @property
    def uses_neighbor_slots(self) -> bool:
        """Read the effective neighborhood after loading or sharing the descriptor."""
        return self.descriptor.uses_neighbor_slots

    def uses_graph_lower(self) -> bool:
        """Delegates to this model's own descriptor."""
        return bool(self.descriptor.uses_graph_lower())

    def supports_graph_lower(self) -> bool:
        """Query the descriptor independently of the selected neighborhood."""
        return self.descriptor.supports_graph_lower()

    def uses_fused_csr(self) -> bool:
        """Request CSR for a tabulated full-neighborhood descriptor."""
        return self.uses_graph_lower() and self.descriptor.get_geo_compress()

    def supports_ranked_graph(self) -> bool:
        """Require both a selected neighborhood and a flat fitting interface."""
        return self.descriptor.supports_ranked_graph() and callable(
            getattr(type(self.fitting_net), "call_graph", None)
        )

    def supports_ranked_export(self) -> bool:
        """Whether the descriptor and fitting support a ranked graph program."""
        return self.supports_ranked_graph() and self.descriptor.supports_ranked_export()

    def ranked_edge_precision(self) -> str | None:
        """Return the endpoint precision of the descriptor."""
        return self.descriptor.ranked_edge_precision()

    def uses_multihop_geometry(self) -> bool:
        """Report the spatial reach of an atomic prediction."""
        return self.descriptor.uses_multihop_geometry()

    def min_frame_size(self) -> int:
        """Minimum number of valid atoms per frame."""
        return self.descriptor.min_frame_size()

    def requires_complete_frames(self) -> bool:
        """Delegate the molecular geometry requirement to the descriptor."""
        return self.descriptor.requires_complete_frames()

    def observe_contacts(self, graph: Any, atype: Array) -> None:
        """Delegates to the contact clamp of this model's own descriptor, if any."""
        clamp = getattr(self.descriptor, "contact_clamp", None)
        if clamp is not None:
            from deepmd.dpmodel.neighbor.graph import (
                frame_id_from_n_node,
            )

            clamp.observe_edges(
                graph.edge_vec,
                graph.edge_index,
                atype,
                graph.edge_mask,
                frame_id_from_n_node(graph.n_node, n_total=atype.shape[0]),
            )

    def fused_decomposition(self) -> "tuple[DPAtomicModel, None]":
        """A descriptor-fitting model is its own learned part.

        The learned part carries the long-range module of the model, if any;
        a fused pipeline that does not evaluate long-range modules declines a
        learned part with one.
        """
        return self, None

    @property
    def requires_global_count(self) -> bool:
        """Return the descriptor's frame normalization requirement."""
        return self.descriptor.requires_global_count

    def has_long_range(self) -> bool:
        """Whether this model carries a long-range module."""
        return self.long_range is not None

    def requires_l1(self) -> bool:
        """Whether the long-range module needs the descriptor's vector channels."""
        return self.long_range is not None and self.long_range.requires_l1()

    def _required_l1_channels(self) -> int:
        """Resolve the vector width for a live or restored descriptor."""
        if not self.requires_l1():
            return 0
        channels = self.descriptor.get_l1_channels()
        if not channels:
            raise ValueError("The long-range module requires degree-one node features")
        if getattr(self.descriptor, "compress", False):
            self.check_compression_features()
        return channels

    def compression_feature_error(self) -> str | None:
        """Check the compressed descriptor against its long-range consumer."""
        if self.requires_l1() and not self.descriptor.supports_compressed_l1():
            return "Descriptor compression does not provide degree-one node features."
        return None

    def required_topologies(self) -> tuple[str, ...]:
        """The topologies of the long-range module."""
        if self.long_range is None:
            return ()
        return self.long_range.required_topologies()

    def topology_params(self) -> dict[str, dict[str, Any]]:
        """The build parameters of the topologies of the long-range module."""
        if self.long_range is None:
            return {}
        return self.long_range.topology_params()

    def has_message_passing_across_ranks(self) -> bool:
        """Delegates to this model's own descriptor."""
        return bool(self.descriptor.has_message_passing_across_ranks())

    def supports_edge_parallel(self) -> bool:
        """Delegates to this model's own descriptor.

        A long-range module sums over complete systems, so a model carrying
        one does not run under domain decomposition.
        """
        return self.long_range is None and bool(
            self.descriptor.supports_edge_parallel()
        )

    def dense_lower_supports_comm(self) -> bool:
        """Delegates to this model's own descriptor; a long-range module has no dense lower."""
        return self.long_range is None and bool(
            self.descriptor.dense_lower_supports_comm()
        )

    def uses_compact_edge_pairs(self) -> bool:
        """Delegates to this model's own descriptor."""
        return bool(self.descriptor.uses_compact_edge_pairs())

    def graph_edge_dtype(self) -> str:
        """Delegates to this model's own descriptor."""
        return str(self.descriptor.graph_edge_dtype())

    def supports_graph_export(self) -> bool:
        """Delegates to this model's own descriptor."""
        return bool(self.descriptor.supports_graph_export())

    def supports_canonical_graph(self) -> bool:
        """Delegates to this model's own descriptor, without pair exclusion."""
        return self.pair_excl is None and bool(
            self.descriptor.supports_canonical_graph()
        )

    def compression_needs_min_nbor_dist(self) -> bool:
        """Delegates to this model's own descriptor."""
        return bool(self.descriptor.compression_needs_min_nbor_dist())

    def supports_native_spin(self) -> bool:
        """Delegates to this model's own descriptor (cached at construction)."""
        return self._supports_native_spin

    def fitting_output_def(self) -> FittingOutputDef:
        """Get the output def of the fitting net."""
        return self.fitting_net.output_def()

    def get_compute_stats_distinguish_types(self) -> bool:
        """Return whether the fitted output statistics are element-specific."""
        fitting = self.fitting_net
        if isinstance(fitting, PropertyFittingNet):
            return fitting.get_distinguish_types()
        return True

    def get_intensive(self) -> bool:
        """Return whether the supervised property is intensive."""
        fitting = self.fitting_net
        return isinstance(fitting, PropertyFittingNet) and fitting.intensive

    def apply_out_stat(self, ret: dict[str, Array], atype: Array) -> dict[str, Array]:
        """Restore physical units on rectangular or flat atomic outputs."""
        fitting = self.fitting_net
        if isinstance(fitting, DipoleFitting):
            # A constant vector offset would break rotational equivariance.
            return ret
        if isinstance(fitting, PropertyFittingNet):
            bias, std = self._fetch_out_stat(self.bias_keys)
            index = atype if fitting.get_distinguish_types() else 0
            for key in self.bias_keys:
                ret[key] = ret[key] * std[key][index] + bias[key][index]
            return ret
        if isinstance(fitting, PolarFitting):
            if fitting.shift_diag:
                self._shift_polar_diagonal(ret, atype)
            return ret
        return super().apply_out_stat(ret, atype)

    def _shift_polar_diagonal(self, ret: dict[str, Array], atype: Array) -> None:
        """Add the isotropic projection of each type's polarizability bias."""
        xp = array_api_compat.array_namespace(atype)
        bias, _ = self._fetch_out_stat(self.bias_keys)
        for key, matrix in bias.items():
            # Only the trace component of the bias is rotation invariant.
            # The scale has a trailing singleton axis for each atomic site.
            trace_mean = xp.mean(xp.linalg.diagonal(matrix), axis=-1)
            shift = trace_mean[atype][..., None] * self.fitting_net.scale[atype]
            eye = xp.eye(3, dtype=matrix.dtype, device=array_api_compat.device(matrix))
            ret[key] = ret[key] + shift[..., None] * eye

    def get_rcut(self) -> float:
        """Get the cut-off radius."""
        return self.descriptor.get_rcut()

    def get_sel(self) -> list[int]:
        """Get the neighbor selection."""
        return self.descriptor.get_sel()

    def set_case_embd(self, case_idx: int) -> None:
        """
        Set the case embedding of this atomic model by the given case_idx,
        typically concatenated with the output of the descriptor and fed into the fitting net.
        """
        self.fitting_net.set_case_embd(case_idx)
        if self.long_range is not None:
            self.long_range.set_case_embd(case_idx)

    def mixed_types(self) -> bool:
        """If true, the model
        1. assumes total number of atoms aligned across frames;
        2. uses a neighbor list that does not distinguish different atomic types.

        If false, the model
        1. assumes total number of atoms of each atom type aligned across frames;
        2. uses a neighbor list that distinguishes different atomic types.

        """
        return self.descriptor.mixed_types()

    def has_message_passing(self) -> bool:
        """Returns whether the atomic model has message passing."""
        return self.descriptor.has_message_passing()

    def need_sorted_nlist_for_lower(self) -> bool:
        """Returns whether the atomic model needs sorted nlist when using `forward_lower`."""
        return self.descriptor.need_sorted_nlist_for_lower()

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Call descriptor enable_compression().

        Compression must preserve all features read by the long-range
        module, whose own networks remain unchanged. A compressed
        descriptor folds the charge/spin condition into its tables, so a
        constraint that reads the total charge from the condition is folded
        to the same state, the default condition of the descriptor.

        Parameters
        ----------
        min_nbor_dist
            The nearest distance between atoms
        table_extrapolate
            The scale of model extrapolation
        table_stride_1
            The uniform stride of the first table
        table_stride_2
            The uniform stride of the second table
        check_frequency
            The overflow check frequency
        """
        self.check_compression_features()
        self.descriptor.enable_compression(
            min_nbor_dist,
            table_extrapolate,
            table_stride_1,
            table_stride_2,
            check_frequency,
        )
        if self.long_range is not None and self.long_range.uses_charge_spin():
            self.long_range.fold_charge_state(self.descriptor.get_default_chg_spin())

    @staticmethod
    def _descriptor_amp_context(descriptor: BaseDescriptor) -> nullcontext:
        """Provide the backend precision scope for physical or reference rows."""
        return nullcontext()

    def forward_atomic(
        self,
        extended_coord: Array,
        extended_atype: Array,
        nlist: Array,
        mapping: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
        comm_dict: dict | None = None,
        charge_spin: Array | None = None,
        *,
        embedding_output: str | None = None,
        node_mask: Array | None = None,
    ) -> dict[str, Array]:
        """Models' atomic predictions.

        Parameters
        ----------
        extended_coord
            coordinates in extended region
        extended_atype
            atomic type in extended region
        nlist
            neighbor list. nf x nloc x nsel
        mapping
            mapps the extended indices to local indices. nf x nall
        fparam
            frame parameter. nf x ndf
        aparam
            atomic parameter. nf x nloc x nda
        comm_dict
            MPI communication metadata for parallel inference. ``None`` for
            non-parallel inference (default). Forwarded to the descriptor.
        charge_spin
            charge and spin parameter for descriptor. nf x 2
        embedding_output
            Stop at the descriptor or last hidden fitting activation, or
            return both features and the masked sum of activations for "all".
        node_mask
            Sites counted in the structural feature, with shape (nf, nloc).

        Returns
        -------
        result_dict
            the result dict, defined by the `FittingOutputDef`.

        """
        self.check_nlist_lower()
        if self.long_range is not None:
            raise NotImplementedError(
                "a long-range module is evaluated on the NeighborGraph lower "
                "only; the dense (nlist) lower cannot evaluate this model"
            )
        nframes, nloc, nnei = nlist.shape
        atype = xp_take_first_n(extended_atype, 1, nloc)

        # Handle default charge_spin if descriptor supports it
        if self.add_chg_spin_ebd and charge_spin is None:
            default_cs = self.descriptor.get_default_chg_spin()
            if default_cs is not None:
                xp = array_api_compat.array_namespace(extended_coord)
                cs_array = xp.asarray(
                    default_cs,
                    dtype=extended_coord.dtype,
                    device=array_api_compat.device(extended_coord),
                )
                charge_spin = xp.tile(xp.reshape(cs_array, (1, -1)), (nframes, 1))

        with self._descriptor_amp_context(self.descriptor):
            site_energy = None
            if self.descriptor.has_additive_energy():
                descriptor, rot_mat, g2, h2, _, site_energy = (
                    self.descriptor.call_with_energy(
                        extended_coord,
                        extended_atype,
                        nlist,
                        mapping=mapping,
                        comm_dict=comm_dict,
                        charge_spin=charge_spin if self.add_chg_spin_ebd else None,
                    )
                )
            else:
                descriptor, rot_mat, g2, h2, _ = self.descriptor(
                    extended_coord,
                    extended_atype,
                    nlist,
                    mapping=mapping,
                    comm_dict=comm_dict,
                    charge_spin=charge_spin if self.add_chg_spin_ebd else None,
                )
        if embedding_output == "descriptor":
            return {"descriptor": descriptor}
        # The vacuum descriptor of every type is handed to a fitting that
        # references its atoms; other fittings do not take the keyword.
        fitting_kwargs: dict[str, Any] = {}
        vac_site_energy = None
        if self.fitting_net.needs_vacuum_descriptor():
            vac_desc, vac_site_energy = self._vacuum_descriptor_and_energy()
            fitting_kwargs["vacuum_descriptor"] = vac_desc
        if embedding_output is not None:
            fitting_kwargs["return_middle_output"] = True
        ret = self.fitting_net(
            descriptor,
            atype,
            gr=rot_mat,
            g2=g2,
            h2=h2,
            fparam=fparam,
            aparam=aparam,
            **fitting_kwargs,
        )
        if embedding_output is not None:
            feature = ret["middle_output"]
            if embedding_output == "atomic_feature":
                return {"atomic_feature": feature}
            xp = array_api_compat.array_namespace(feature)
            assert node_mask is not None
            return {
                "descriptor": descriptor,
                "atomic_feature": feature,
                "structural_feature": xp.sum(
                    xp.where(node_mask[..., None], feature, xp.zeros_like(feature)),
                    axis=1,
                ),
            }
        if site_energy is not None and self._has_energy_output:
            vac_e = (
                vac_site_energy
                if vac_site_energy is not None
                else self._folded_vacuum_site_energy
            )
            self._apply_additive_energy(ret, site_energy, atype, vac_e)
        return ret

    def _live_atom_mask(self, atype: Array, dtype: Any) -> Array:
        """Return the real, non-excluded atom mask with a trailing singleton axis."""
        xp = array_api_compat.array_namespace(atype)
        ntypes = self.get_ntypes()
        valid = (atype >= 0) & (atype < ntypes)
        mask = xp.astype(valid, dtype)[..., None]
        if self.atom_excl is not None or self.fitting_net.exclude_types:
            safe_atype = xp.where(valid, atype, xp.zeros_like(atype))
            if self.atom_excl is not None:
                mask = mask * xp.astype(
                    self.atom_excl.build_type_exclude_mask(safe_atype)[..., None],
                    dtype,
                )
            if self.fitting_net.exclude_types:
                mask = mask * xp.astype(
                    self.fitting_net.emask.build_type_exclude_mask(safe_atype)[
                        ..., None
                    ],
                    dtype,
                )
        return mask

    def _apply_additive_energy(
        self,
        ret: dict[str, Array],
        energy: Array,
        atype: Array,
        vac_energy: Array | np.ndarray | None = None,
        reference_index: Array | None = None,
    ) -> None:
        """Apply vacuum reference subtraction, live/exclude masking, and add to ``ret['energy']``."""
        xp_e = array_api_compat.array_namespace(energy)
        device = array_api_compat.device(energy)
        if (
            bool(getattr(self.fitting_net, "vacuum_ref", False))
            and vac_energy is not None
        ):
            vac_arr = xp_e.astype(
                xp_asarray_nodetach(xp_e, vac_energy, device=device),
                energy.dtype,
            )
            if reference_index is None:
                vac_e_padded = xp_e.concat(
                    [
                        vac_arr,
                        xp_e.zeros(
                            (1, vac_arr.shape[-1]),
                            dtype=energy.dtype,
                            device=device,
                        ),
                    ],
                    axis=0,
                )
                safe_idx = xp_e.where(
                    (atype >= 0) & (atype < self.get_ntypes()),
                    atype,
                    xp_e.full_like(atype, self.get_ntypes()),
                )
                vac_ref_e = xp_e.reshape(
                    xp_e.take(
                        vac_e_padded,
                        xp_e.reshape(xp_e.astype(safe_idx, xp_e.int64), (-1,)),
                        axis=0,
                    ),
                    (*atype.shape, vac_e_padded.shape[-1]),
                )
            else:
                vac_ref_e = vac_arr
            energy = energy - vac_ref_e
        if energy.ndim == 2:
            count = ret["energy"].shape[0]
            atype = atype[:count]
            energy = energy[:count]
        live_mask = self._live_atom_mask(atype, energy.dtype)
        ret["energy"] = ret["energy"] + xp_e.astype(
            energy * live_mask, ret["energy"].dtype
        )

    def _vacuum_descriptor_and_energy(self) -> tuple[Array, Array | None]:
        """Evaluate vacuum descriptor and optional additive site energy for every type."""
        if self.requires_complete_frames():
            raise ValueError(
                "A molecular descriptor cannot evaluate isolated reference atoms."
            )
        bias = self.fitting_net.bias_atom_e
        xp = array_api_compat.array_namespace(bias)
        device = array_api_compat.device(bias)
        ntypes = self.get_ntypes()
        atype = xp.arange(ntypes, dtype=xp.int64, device=device)
        conditions = {
            name: xp.asarray(table, dtype=bias.dtype, device=device)
            for name, table in self.vacuum_conditions().items()
        }
        # Tabulation and dynamic empty-row enumeration must follow the
        # descriptor implementation serving the physical input. Portable
        # uncompressed models also serve as CPU references for bias folding.
        ranked = self.descriptor.supports_ranked_graph() and (
            array_api_compat.is_torch_array(bias)
            or (
                array_api_compat.is_numpy_array(bias)
                and not getattr(self.descriptor, "compress", False)
            )
        )
        if ranked or (
            self.uses_graph_lower() and self.descriptor.supports_graph_vacuum()
        ):
            from deepmd.dpmodel.neighbor.graph import (
                NeighborGraph,
                NeighborSelection,
            )

            # Each reference is a separate frame. The physical neighborhood
            # may be unbounded even when the reference uses vacant slots.
            selection = None
            dtype = bias.dtype
            if ranked:
                precision = self.ranked_edge_precision()
                if precision is not None:
                    dtype = get_xp_precision(xp, precision)
                selection = NeighborSelection(
                    self.descriptor.get_nsel(),
                    xp.zeros((ntypes, 3), dtype=bias.dtype, device=device),
                    None,
                    sources=xp.zeros((0, 3), dtype=dtype, device=device)
                    if precision is None
                    else None,
                )
            guards = 0 if ranked else 2
            graph = NeighborGraph(
                n_node=xp.ones((ntypes,), dtype=xp.int64, device=device),
                edge_index=xp.zeros((2, guards), dtype=xp.int64, device=device),
                edge_vec=xp.zeros((guards, 3), dtype=dtype, device=device),
                edge_mask=xp.zeros((guards,), dtype=xp.bool, device=device),
                destination_sorted=True,
                selection=selection,
            )
            with self._descriptor_amp_context(self.descriptor):
                features = self.descriptor.call_graph(
                    graph,
                    atype,
                    type_embedding=self.descriptor.graph_type_embedding_table(),
                    **conditions,
                )
                return features.invariant, features.site_energy

        self.check_nlist_lower()
        coord = xp.zeros((ntypes, 1, 3), dtype=bias.dtype, device=device)
        atype = xp.reshape(atype, (ntypes, 1))
        nlist = xp.full(
            (ntypes, 1, self.descriptor.get_nnei()),
            -1,
            dtype=xp.int64,
            device=device,
        )
        mapping = xp.zeros((ntypes, 1), dtype=xp.int64, device=device)
        if "spin" in conditions:
            conditions["spin"] = conditions["spin"][:, None, :]
        with self._descriptor_amp_context(self.descriptor):
            if self.descriptor.has_additive_energy():
                descriptor, _, _, _, _, site_e = self.descriptor.call_with_energy(
                    coord, atype, nlist, mapping=mapping, **conditions
                )
                return xp.reshape(descriptor, (ntypes, -1)), (
                    None if site_e is None else xp.reshape(site_e, (ntypes, -1))
                )
            descriptor = self.descriptor(
                coord, atype, nlist, mapping=mapping, **conditions
            )[0]
            return xp.reshape(descriptor, (ntypes, -1)), None

    def vacuum_descriptor(self) -> Array:
        """Descriptor of an isolated atom of every type.

        Every type is evaluated as a single-atom frame without neighbors,
        conditioned as its reference atom: the charge/spin condition of
        :meth:`vacuum_conditions` when the descriptor takes it, and the spin
        vector of its reference atom when it takes the native spin (see
        :func:`~deepmd.dpmodel.elements.vacuum_reference.reference_spin`).

        Descriptors that opt into graph vacuum evaluation use isolated nodes,
        independently of their advertised neighbor capacity; other descriptors
        retain their configured all-masked dense neighbor list.

        Returns
        -------
        Array
            The vacuum descriptor with shape (ntypes, dim_descrpt), in the
            array namespace, precision and device of the fitting bias.
        """
        return self._vacuum_descriptor_and_energy()[0]

    def _vacuum_onsite_spin_energy(
        self,
        dtype: Any,
        device: Any,
        xp: Any | None = None,
    ) -> Array | None:
        """Evaluate the descriptor's additive on-site spin energy on vacuum reference atoms."""
        if not self.descriptor.has_onsite_spin_energy():
            return None
        if xp is None:
            xp = array_api_compat.array_namespace(self.fitting_net.bias_atom_e)
        ntypes = self.get_ntypes()
        atype = xp.arange(ntypes, dtype=xp.int64, device=device)
        vac_spin = self.vacuum_conditions().get("spin")
        if vac_spin is None:
            vac_spin = xp.zeros((ntypes, 3), dtype=dtype, device=device)
        else:
            vac_spin = xp.asarray(vac_spin, dtype=dtype, device=device)
        return self.descriptor.onsite_spin_energy(vac_spin, atype)

    def require_zero_additive_at_reference(
        self,
        orig_bias: np.ndarray | None = None,
        vac_desc: Array | None = None,
        vac_site_e: Array | None = None,
    ) -> None:
        """Verify that folded fitting and additive energies reproduce ``orig_bias`` at reference atoms."""
        if orig_bias is None or vac_desc is None:
            return
        fitting = self.fitting_net
        bias = fitting.bias_atom_e
        xp = array_api_compat.array_namespace(vac_desc)
        device = array_api_compat.device(vac_desc)
        ntypes = self.get_ntypes()
        atype = xp.reshape(
            xp.arange(ntypes, dtype=xp.int64, device=device), (ntypes, 1)
        )
        ret = fitting.call(
            xp.reshape(vac_desc, (ntypes, 1, vac_desc.shape[-1])),
            atype,
        )
        fit_out = ret["energy"]
        vac_onsite = self._vacuum_onsite_spin_energy(
            bias.dtype, array_api_compat.device(bias)
        )
        for energy in (vac_site_e, vac_onsite):
            if energy is not None:
                self._apply_additive_energy(
                    ret, xp.reshape(energy, (ntypes, 1, -1)), atype
                )
        total = to_numpy_array(xp.reshape(ret["energy"], (ntypes, -1))).astype(
            np.float64
        )
        active = to_numpy_array(
            xp.reshape(self._live_atom_mask(atype, vac_desc.dtype), (ntypes, 1))
        ).astype(np.float64)
        # Direct fitting evaluation applies fitting exclusions but bypasses
        # the atomic model's final mask.
        if self.atom_excl is not None:
            total *= to_numpy_array(self.atom_excl.build_type_exclude_mask(atype))
        expected = orig_bias * active
        residual = float(np.max(np.abs(total - expected)))
        # vac_desc and bias sit in GLOBAL_NP_FLOAT_PRECISION (float64) even when
        # fitting/descriptor internals run in narrower precision (e.g. float32).
        dtypes = {
            np.dtype(to_numpy_array(arr).dtype)
            for arr in (vac_desc, bias, fit_out, vac_site_e, vac_onsite)
            if arr is not None
        }
        for module in (fitting, self.descriptor):
            prec = getattr(module, "precision", None)
            if isinstance(prec, str) and prec.lower() in PRECISION_DICT:
                dtypes.add(np.dtype(PRECISION_DICT[prec.lower()]))
        scale = max(
            1.0,
            float(np.max(np.abs(expected))),
            float(np.max(np.abs(to_numpy_array(bias) * active))),
            float(np.max(np.abs(total))),
        )
        if any(dt.itemsize < 4 for dt in dtypes):
            tol = 1e-2 * scale
        elif np.dtype(np.float32) in dtypes:
            tol = max(1e-4, 1e-5 * scale)
        else:
            tol = 1e-9 * scale
        if not np.isfinite(residual) or not np.isfinite(tol) or residual > tol:
            raise ValueError(
                "Vacuum reference fold left a non-zero additive energy residual "
                f"at isolated reference atoms: max|res|={residual:.3e} > tol={tol:.1e}"
            )

    def fold_vacuum_reference(self) -> None:
        """Fold the vacuum reference so deployment carries no isolated reference atoms.

        Under uniform conditioning, both the fitting reference and any static
        additive descriptor energies are folded into ``fitting.bias_atom_e``.
        With ``fparam`` / ``aparam``, the fitting caches ``vacuum_table`` and
        the static additive vacuum energies are cached once on the atomic model
        so inference never re-evaluates the descriptor on isolated reference
        atoms.
        """
        fitting = self.fitting_net
        if not fitting.needs_vacuum_descriptor():
            return
        fold_energy = self._has_energy_output and fitting.vacuum_ref
        orig_bias = (
            to_numpy_array(fitting.bias_atom_e).astype(np.float64, copy=True)
            if fold_energy
            else None
        )
        vac_desc, vac_site_e = self._vacuum_descriptor_and_energy()
        vac_onsite = (
            self._vacuum_onsite_spin_energy(
                fitting.bias_atom_e.dtype,
                array_api_compat.device(fitting.bias_atom_e),
            )
            if fold_energy
            else None
        )
        fitting.fold_vacuum_reference(vac_desc)
        if not fold_energy:
            return
        if not bool(getattr(fitting, "vacuum_ref", False)):
            xp_b = array_api_compat.array_namespace(fitting.bias_atom_e)
            dev_b = array_api_compat.device(fitting.bias_atom_e)
            active = to_numpy_array(
                self._live_atom_mask(
                    xp_b.arange(self.get_ntypes(), dtype=xp_b.int64, device=dev_b),
                    fitting.bias_atom_e.dtype,
                )
            ).astype(GLOBAL_NP_FLOAT_PRECISION)
            delta_bias = np.zeros_like(to_numpy_array(fitting.bias_atom_e))
            for energy in (vac_site_e, vac_onsite):
                if energy is not None:
                    delta_bias = delta_bias + to_numpy_array(energy).astype(
                        GLOBAL_NP_FLOAT_PRECISION
                    )
            delta_bias = delta_bias * active
            if np.any(delta_bias):
                fitting["bias_atom_e"] = (
                    to_numpy_array(fitting.bias_atom_e) - delta_bias
                )
            assert orig_bias is not None
            self.require_zero_additive_at_reference(orig_bias, vac_desc, vac_site_e)
        else:
            self._folded_vacuum_site_energy = (
                None
                if vac_site_e is None
                else to_numpy_array(vac_site_e).astype(
                    GLOBAL_NP_FLOAT_PRECISION, copy=True
                )
            )
            self._folded_vacuum_onsite_energy = (
                None
                if vac_onsite is None
                else to_numpy_array(vac_onsite).astype(
                    GLOBAL_NP_FLOAT_PRECISION, copy=True
                )
            )

    def append_vacuum_frames(
        self,
        graph: "NeighborGraph",
        atype: Array,
        charge_spin: Array | None,
        spin: Array | None,
        reference_type: Array | None = None,
    ) -> tuple["NeighborGraph", Array, Array | None, Array | None]:
        """Append isolated reference atoms as single-node frames.

        The reference nodes follow the node axis of the real frames, padding
        included, as single-node frames: one node per reference type without
        neighbors, conditioned as its reference atom (the charge/spin
        condition of :meth:`vacuum_conditions` for the charge/spin
        conditioning, the spin vector of its reference atom for the native
        spin). Node-wise
        operations of the descriptor leave the real nodes unaffected, so the
        descriptor rows of the reference nodes are the vacuum descriptors of
        the reference types.

        Parameters
        ----------
        graph : NeighborGraph
            Neighbor graph of the real frames.
        atype : Array
            Flat node types with shape (N,).
        charge_spin : Array, optional
            Charge/spin condition of the real frames with shape (nf, 2) or
            (1, 2); None takes the descriptor default.
        spin : Array, optional
            Per-node spin vectors with shape (N, 3), or None.
        reference_type : Array, optional
            Types of the reference atoms with shape (R,); None appends one
            atom of every type in type order.

        Returns
        -------
        tuple
            The extended graph, node types, charge/spin conditions and spin
            vectors, each with the reference entries appended.
        """
        from deepmd.dpmodel.neighbor.graph import (
            append_isolated_frames,
        )

        xp = array_api_compat.array_namespace(atype, graph.edge_vec)
        device = array_api_compat.device(atype)
        dtype = graph.edge_vec.dtype
        nf = graph.n_node.shape[0]
        conditions = self.vacuum_conditions()
        if reference_type is None:
            reference_type = xp.arange(
                self.get_ntypes(), dtype=atype.dtype, device=device
            )
        graph = append_isolated_frames(graph, atype.shape[0], reference_type.shape[0])
        atype = xp.concat([atype, xp.astype(reference_type, atype.dtype)], axis=0)
        if self.add_chg_spin_ebd:
            if charge_spin is None:
                default_cs = self.descriptor.get_default_chg_spin()
                if default_cs is None:
                    raise ValueError("`charge_spin` is required for this descriptor.")
                charge_spin = xp.reshape(
                    xp.asarray(default_cs, dtype=dtype, device=device), (1, 2)
                )
            # one row per real frame, one for the padding frame, one per reference
            charge_spin = xp.concat(
                [
                    xp.broadcast_to(
                        xp.astype(xp.reshape(charge_spin, (-1, 2)), dtype), (nf, 2)
                    ),
                    xp.zeros((1, 2), dtype=dtype, device=device),
                    xp.take(
                        xp.asarray(
                            conditions["charge_spin"], dtype=dtype, device=device
                        ),
                        reference_type,
                        axis=0,
                    ),
                ],
                axis=0,
            )
        if self.add_spin_ebd and spin is not None:
            spin = xp.concat(
                [
                    xp.reshape(spin, (-1, 3)),
                    xp.take(
                        xp.asarray(conditions["spin"], dtype=spin.dtype, device=device),
                        reference_type,
                        axis=0,
                    ),
                ],
                axis=0,
            )
        return graph, atype, charge_spin, spin

    def forward_atomic_graph(
        self,
        graph: "NeighborGraph",
        atype: Array,
        fparam: Array | None = None,
        aparam: Array | None = None,
        charge_spin: Array | None = None,
        spin: Array | None = None,
        comm_dict: dict | None = None,
        topologies: dict[str, Any] | None = None,
        node_mask: Array | None = None,
        embedding_output: str | None = None,
    ) -> dict[str, Array]:
        """Graph analogue of :meth:`forward_atomic` on the flat node axis.

        Runs the descriptor ``call_graph`` then the fitting ``call_graph`` PER NODE
        and returns the raw fitting dict on the flat ``(N, *)`` axis (no reduction
        or masking; the wrapper handles those). ``fparam`` is gathered to nodes by
        ``frame_id`` so each node sees its frame's parameter. The atomic energy
        of the long-range module is added to the energy output of the fitting.

        Parameters
        ----------
        graph
            neighbor graph for the local atoms (ghost-free)
        atype
            flat local atom types. N
        fparam
            frame parameter. nf x ndf
        aparam
            atomic parameter. N x nda
        charge_spin
            frame-level charge/spin conditioning, forwarded to the
            descriptor's ``call_graph`` only when
            ``self.supports_charge_spin``; ignored (not
            forwarded, never a ``TypeError``) for descriptors without that
            capability, keeping the interface stable for all of them.
        spin
            flat (N, 3) per-node spin, forwarded to the descriptor's
            ``call_graph``; None for spin-less models.
        comm_dict
            MPI communication metadata forwarded to the descriptor's
            ``call_graph`` (the message-passing part). ``None`` for
            non-parallel inference (default). Mirrors :meth:`forward_atomic`'s
            ``comm_dict`` on the dense route.
        topologies
            the topologies of :meth:`required_topologies` by name.
        node_mask
            flat mask of the real, owned and not excluded nodes: they carry
            the fields of the long-range module, and an MoE descriptor
            references the types they hold in every frame.
        embedding_output
            Stop at the requested representation. A descriptor request needs
            neither the fitting network nor the isolated-atom reference.

        Returns
        -------
        result_dict
            the result dict on the flat node axis, defined by the `FittingOutputDef`;
            for a complete embedding request, the ``descriptor`` (N, d) and the
            ``atomic_feature`` (N, h), the activation after the last hidden
            layer of the fitting network.

        """
        from deepmd.dpmodel.neighbor.graph import (
            frame_id_from_n_node,
        )

        xp = array_api_compat.array_namespace(graph.edge_vec)
        self.check_graph_selection(graph)
        if graph.selection is not None:
            precision = self.ranked_edge_precision()
            dtype = get_xp_precision(xp, precision) if precision is not None else None
            if dtype is not None and graph.edge_vec.dtype != dtype:
                raise ValueError(
                    f"Ranked displacements require endpoints in descriptor precision "
                    f"{dtype}, got {graph.edge_vec.dtype}."
                )
            if (
                comm_dict is not None
                and "owner_index" not in comm_dict
                and graph.n_node.shape[0] != 1
            ):
                raise ValueError(
                    "A domain-decomposed neighborhood requires a single frame."
                )
        n_real = atype.shape[0]
        # === Step 1. Conditioning of the real nodes ===
        fparam_node = None
        if fparam is not None:
            # Pass the STATIC flat node count (``atype.shape[0] == N``) so the
            # helper does not fall back to ``int(sum(n_node))``: that int() on a
            # traced tensor breaks make_fx / torch.export
            # (``GuardOnDataDependentSymNode``) for the graph .pt2 export and
            # compiled-training paths when ``numb_fparam > 0``.
            frame_id = frame_id_from_n_node(graph.n_node, n_total=atype.shape[0])
            fparam_node = xp.take(fparam, frame_id, axis=0)  # (N, ndf)
        aparam_node = aparam
        if aparam is not None and graph.n_local is not None and aparam.ndim == 3:
            aparam_node = _extend_graph_aparam(
                aparam,
                graph.n_node,
                graph.n_local,
                atype.shape[0],
            )
        # The long-range module reads the frame conditions of the real frames,
        # with the defaults the descriptor and fitting fall back on.
        n_node = graph.n_node
        l1_channels = 0
        if self.long_range is not None and embedding_output is None:
            l1_channels = self._required_l1_channels()
            # The constraint and a compressed descriptor serve one charge
            # state; compressing the atomic model folds both to it.
            if self.long_range.uses_charge_spin() and self.get_dim_chg_spin() == 0:
                raise ValueError(
                    "the descriptor folds the charge/spin condition into its "
                    "compressed tables, while the long-range charge constraint "
                    "still reads it; compress the atomic model, which folds "
                    "both to one state"
                )
            fparam, charge_spin_frame = self._frame_conditions(
                fparam, charge_spin, n_node.shape[0], graph.edge_vec
            )
        # === Step 2. Vacuum reference nodes and expert conditions ===
        # Opted-in descriptors evaluate the reference in the same graph call.
        # Legacy descriptors must retain the dense reference used by folding.
        # The weights of an MoE descriptor follow the frame under a router and
        # under the merge-aware training (MAT) of a training forward; every
        # atom is then referenced to an isolated atom of its type in its own
        # frame.
        vacuum_ref = (
            embedding_output != "descriptor"
            and self.fitting_net.needs_vacuum_descriptor()
        )
        graph_vacuum = vacuum_ref and self.descriptor.supports_graph_vacuum()
        real_spin = spin
        descriptor_kwargs = {}
        fitting_kwargs = {}
        reference_index = None
        training = getattr(self, "training", False)
        frame_weights = self.descriptor.has_expert_router() or (
            training and self.descriptor.has_experts()
        )
        if frame_weights or (training and self.fitting_net.has_experts()):
            condition = self.expert_condition(graph, atype, charge_spin, training)
            if self.fitting_net.has_experts():
                fitting_kwargs["condition"] = condition
        if frame_weights:
            if vacuum_ref:
                graph, atype, charge_spin, spin, condition, reference_index = (
                    self.append_frame_vacuum_frames(
                        graph, atype, spin, condition, node_mask
                    )
                )
            descriptor_kwargs["condition"] = condition
        elif graph_vacuum:
            graph, atype, charge_spin, spin = self.append_vacuum_frames(
                graph, atype, charge_spin, spin
            )
        # === Step 3. Descriptor ===
        # Descriptor-owned: dpa1/dpa2 hand out their full tebd table; DPA4
        # embeds types internally from ``atype`` and returns None.
        type_embedding = self.descriptor.graph_type_embedding_table()
        if self.supports_native_spin():
            descriptor_kwargs["spin"] = spin
        if self.supports_charge_spin:
            descriptor_kwargs["charge_spin"] = charge_spin
        if l1_channels:
            descriptor_kwargs["return_l1"] = True
        with self._descriptor_amp_context(self.descriptor):
            features = self.descriptor.call_graph(
                graph,
                atype,
                type_embedding=type_embedding,
                comm_dict=comm_dict,
                **descriptor_kwargs,
            )
        if embedding_output == "descriptor":
            return {"descriptor": features.invariant}
        gg, rot_mat = features.invariant, features.rot_mat
        site_energy, l1 = features.site_energy, features.l1
        if l1_channels:
            expected = (atype.shape[0], 3, l1_channels)
            if l1 is None or l1.shape != expected:
                raise ValueError(
                    f"Expected degree-one node features with shape {expected}, "
                    f"got {None if l1 is None else l1.shape}."
                )
        vacuum_kwargs = {}
        vac_site_energy = None
        if reference_index is not None or graph_vacuum:
            # Expert routes append a reference for each frame and atom type.
            # All node features use the same prefix of real rows.
            vac_desc = gg[n_real:]
            if site_energy is not None:
                vac_site_energy = site_energy[n_real:]
                site_energy = site_energy[:n_real]
            if reference_index is not None:
                vac_desc = xp.take(vac_desc, reference_index, axis=0)[:, None, :]
                if vac_site_energy is not None:
                    vac_site_energy = xp.take(vac_site_energy, reference_index, axis=0)
            vacuum_kwargs["vacuum_descriptor"] = vac_desc
            gg = gg[:n_real]
            atype = atype[:n_real]
            rot_mat = None if rot_mat is None else rot_mat[:n_real]
            l1 = None if l1 is None else l1[:n_real]
        elif vacuum_ref:
            vac_desc, vac_site_energy = self._vacuum_descriptor_and_energy()
            vacuum_kwargs["vacuum_descriptor"] = vac_desc
        # === Step 4. Fitting ===
        middle_kwargs = (
            {"return_middle_output": True} if embedding_output is not None else {}
        )
        ret = self.fitting_net.call_graph(
            gg,
            atype,
            gr=rot_mat,
            g2=None,
            h2=None,
            fparam=fparam_node,
            aparam=aparam_node,
            **vacuum_kwargs,
            **middle_kwargs,
            **fitting_kwargs,
        )
        # The embeddings are the descriptor and the last hidden activation of
        # the fitting network, which the long-range module does not change.
        if embedding_output == "atomic_feature":
            return {"atomic_feature": ret["middle_output"]}
        if embedding_output is not None:
            return {"descriptor": gg, "atomic_feature": ret["middle_output"]}
        # === Step 4b. Additive descriptor site & on-site spin energies ===
        if site_energy is not None and self._has_energy_output:
            vac_e = (
                vac_site_energy
                if vac_site_energy is not None
                else self._folded_vacuum_site_energy
            )
            self._apply_additive_energy(ret, site_energy, atype, vac_e, reference_index)
        if (
            self.descriptor.has_onsite_spin_energy()
            and real_spin is not None
            and self._has_energy_output
        ):
            count = ret["energy"].shape[0]
            atype_e = atype[:count]
            onsite_e = self.descriptor.onsite_spin_energy(real_spin[:count], atype_e)
            if onsite_e is not None:
                vac_onsite = None
                if bool(getattr(self.fitting_net, "vacuum_ref", False)):
                    vac_onsite = (
                        self._folded_vacuum_onsite_energy
                        if self._folded_vacuum_onsite_energy is not None
                        else self._vacuum_onsite_spin_energy(
                            onsite_e.dtype, array_api_compat.device(onsite_e), xp=xp
                        )
                    )
                self._apply_additive_energy(ret, onsite_e, atype_e, vac_onsite)
        # === Step 5. Long-range module ===
        # The module reads the descriptor of the real nodes; the reference
        # nodes appended above take no part in it.
        if self.long_range is not None:
            if topologies is None or node_mask is None:
                raise ValueError(
                    "the long-range module of this model reads the topologies "
                    f"{self.required_topologies()} and the node mask, which were "
                    "not given"
                )
            ret["energy"] = ret["energy"] + self.long_range.call_graph(
                gg,
                atype,
                node_mask,
                n_node,
                topologies,
                fparam=fparam,
                aparam=aparam_node,
                charge_spin=charge_spin_frame,
                l1=l1,
            )
        return ret

    def expert_condition(
        self,
        graph: "NeighborGraph",
        atype: Array,
        charge_spin: Array | None,
        training: bool,
    ) -> ExpertCondition:
        """
        Conditions of the frames of the real nodes, which the MoE reads.

        A training forward draws one sample per frame, by which the
        descriptor and the fitting train the same frames merge-aware (MAT),
        without their element-specific weights.

        Parameters
        ----------
        graph
            Neighbor graph of the real frames.
        atype
            Flat node types with shape (N,).
        charge_spin
            Charge/spin condition with shape (nf, 2) or (1, 2), or None for
            the default.
        training
            Whether the forward is a training forward.

        Returns
        -------
        ExpertCondition
            The conditions of the real nodes.
        """
        from deepmd.dpmodel.neighbor.graph import (
            frame_id_from_n_node,
        )

        nf = graph.n_node.shape[0]
        return ExpertCondition(
            node_frame=frame_id_from_n_node(graph.n_node, n_total=atype.shape[0]),
            charge_spin=self._frame_charge_spin(charge_spin, nf, graph.edge_vec),
            mat_draw=xp_uniform(graph.edge_vec, nf) if training else None,
        )

    def append_frame_vacuum_frames(
        self,
        graph: "NeighborGraph",
        atype: Array,
        spin: Array | None,
        condition: ExpertCondition,
        node_mask: Array | None,
    ) -> tuple[
        "NeighborGraph", Array, Array | None, Array | None, ExpertCondition, Array
    ]:
        """
        Append the reference of every atom of an MoE descriptor.

        The reference of an atom is an isolated atom of its type with the
        MoE weights of the frame of the atom, so one single-node frame is
        appended per (frame, type) pair present. Its features take the
        reference state of the type (see :meth:`append_vacuum_frames`).

        Parameters
        ----------
        graph
            Neighbor graph of the real frames.
        atype
            Flat node types with shape (N,).
        spin
            Per-node spin vectors with shape (N, 3), or None.
        condition
            Conditions of the real nodes; its charge/spin conditions are
            those of the real frames.
        node_mask
            Mask of the nodes whose types are referenced, with shape (N,);
            None references the types of all nodes.

        Returns
        -------
        tuple
            The extended graph, node types, charge/spin conditions, spin
            vectors and conditions, and the index of the reference of every
            real node among the appended nodes, with shape (N,).
        """
        xp = array_api_compat.array_namespace(atype, graph.edge_vec)
        ntypes = self.get_ntypes()
        node_type = xp.maximum(atype, xp.zeros_like(atype))
        counts = frame_type_counts(
            node_type,
            xp.ones_like(node_type) if node_mask is None else node_mask,
            condition.node_frame,
            graph.n_node.shape[0],
            ntypes,
        )
        keys, rank = reference_keys(counts)
        reference_index = node_reference_index(
            node_type, condition.node_frame, rank, ntypes
        )
        graph, atype, charge_spin, spin = self.append_vacuum_frames(
            graph, atype, condition.charge_spin, spin, reference_type=keys % ntypes
        )
        condition = dataclasses.replace(
            condition,
            node_frame=xp.concat([condition.node_frame, keys // ntypes], axis=0),
        )
        return graph, atype, charge_spin, spin, condition, reference_index

    def get_embedding_spec(self, xp: Any, edge_dtype: Any) -> tuple[int, Any]:
        """Return the width and output dtype of the graph's node descriptors."""
        return self.descriptor.get_dim_out(), self.descriptor.graph_output_dtype(
            xp, edge_dtype
        )

    def forward_embedding_graph(
        self,
        graph: "NeighborGraph",
        atype: Array,
        node_mask: Array,
        fparam: Array | None = None,
        aparam: Array | None = None,
        charge_spin: Array | None = None,
        *,
        output: str = "all",
    ) -> dict[str, Array]:
        """Descriptor, atomic feature and structural feature of the nodes.

        The forward of :meth:`forward_atomic_graph` stops after the fitting
        network, and the structural feature sums the atomic feature over the
        counted nodes of every frame.

        Parameters
        ----------
        graph
            neighbor graph for the local atoms (ghost-free)
        atype
            flat local atom types, clamped to valid types. N
        node_mask
            flat mask of the counted nodes, over which the structural feature
            sums. N
        fparam
            frame parameter. nf x ndf
        aparam
            atomic parameter. N x nda
        charge_spin
            frame-level charge/spin conditioning.
        output
            The node descriptor, the last hidden fitting activation
            (``"atomic_feature"``), or ``"all"`` including their frame sum.

        Returns
        -------
        dict[str, Array]
            ``descriptor`` (N, d), ``atomic_feature`` (N, h) and
            ``structural_feature`` (nf, h).
        """
        from deepmd.dpmodel.neighbor.graph import (
            frame_id_from_n_node,
            segment_sum,
        )

        xp = array_api_compat.array_namespace(graph.edge_vec)
        ret = self.forward_atomic_graph(
            graph,
            atype,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            node_mask=node_mask,
            embedding_output=output,
        )
        if output != "all":
            return ret
        atomic_feature = ret["atomic_feature"]
        ret["structural_feature"] = segment_sum(
            xp.where(node_mask[:, None], atomic_feature, xp.zeros_like(atomic_feature)),
            frame_id_from_n_node(graph.n_node, n_total=atype.shape[0]),
            graph.n_node.shape[0],
        )
        return ret

    def _frame_conditions(
        self,
        fparam: Array | None,
        charge_spin: Array | None,
        nf: int,
        reference: Array,
    ) -> tuple[Array | None, Array | None]:
        """Frame parameters and charge/spin condition with their defaults resolved.

        Parameters
        ----------
        fparam
            Frame parameters with shape (nf, numb_fparam), or None.
        charge_spin
            Charge/spin condition with shape (nf, 2) or (1, 2), or None.
        nf
            The number of frames.
        reference
            An array giving the namespace, dtype and device of the defaults.

        Returns
        -------
        tuple
            The frame parameters with shape (nf, numb_fparam) and the
            charge/spin condition with shape (nf, 2), each None when the model
            takes no such input or it has no default.
        """
        xp = array_api_compat.array_namespace(reference)
        device = array_api_compat.device(reference)
        if fparam is None and self.has_default_fparam():
            default_fparam = xp.asarray(
                self.get_default_fparam(), dtype=reference.dtype, device=device
            )
            fparam = xp.tile(xp.reshape(default_fparam, (1, -1)), (nf, 1))
        return fparam, self._frame_charge_spin(charge_spin, nf, reference)

    def _frame_charge_spin(
        self, charge_spin: Array | None, nf: int, reference: Array
    ) -> Array | None:
        """Charge/spin condition of every frame with its default resolved.

        Parameters
        ----------
        charge_spin
            Charge/spin condition with shape (nf, 2) or (1, 2), or None.
        nf
            The number of frames.
        reference
            An array giving the namespace, dtype and device of the default.

        Returns
        -------
        Array or None
            The condition with shape (nf, 2), or None when the model takes no
            charge/spin condition or it has no default.
        """
        if not self.add_chg_spin_ebd:
            return None
        xp = array_api_compat.array_namespace(reference)
        if charge_spin is None:
            default_cs = self.descriptor.get_default_chg_spin()
            if default_cs is None:
                return None
            charge_spin = xp.asarray(
                default_cs,
                dtype=reference.dtype,
                device=array_api_compat.device(reference),
            )
        return xp.broadcast_to(xp.reshape(charge_spin, (-1, 2)), (nf, 2))

    def compute_or_load_stat(
        self,
        sampled_func: Callable[[], list[dict]],
        stat_file_path: DPPath | None = None,
        compute_or_load_out_stat: bool = True,
        preset_observed_type: list[str] | None = None,
    ) -> None:
        """Compute or load the statistics parameters of the model,
        such as mean and standard deviation of descriptors or the energy bias of the fitting net.

        Parameters
        ----------
        sampled_func
            The lazy sampled function to get data frames from different data systems.
        stat_file_path
            The path to the stat file.
        compute_or_load_out_stat : bool
            Whether to compute the output statistics.
            If False, it will only compute the input statistics
            (e.g. mean and standard deviation of descriptors).
        """
        if stat_file_path is not None and self.type_map is not None:
            stat_file_path /= " ".join(self.type_map)

        wrapped_sampler = self._make_wrapped_sampler(sampled_func)
        self.descriptor.compute_input_stats(wrapped_sampler, stat_file_path)
        self.fitting_net.compute_input_stats(
            wrapped_sampler, stat_file_path=stat_file_path
        )
        if self.long_range is not None:
            self.long_range.compute_input_stats(
                wrapped_sampler, stat_file_path=stat_file_path
            )
        self._collect_and_set_observed_type(
            wrapped_sampler, stat_file_path, preset_observed_type
        )
        if compute_or_load_out_stat:
            self.compute_or_load_out_stat(wrapped_sampler, stat_file_path)

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Change the type related params to new ones, according to `type_map` and the original one in the model.
        If there are new types in `type_map`, statistics will be updated accordingly to `model_with_new_type_stat` for these new types.
        """
        super().change_type_map(
            type_map=type_map, model_with_new_type_stat=model_with_new_type_stat
        )
        self.type_map = type_map
        self.descriptor.change_type_map(
            type_map=type_map,
            model_with_new_type_stat=model_with_new_type_stat.descriptor
            if model_with_new_type_stat is not None
            else None,
        )
        self.fitting_net.change_type_map(type_map=type_map)
        if self.long_range is not None:
            self.long_range.change_type_map(type_map=type_map)
        self.init_vacuum_conditions()

    def compute_fitting_input_stat(
        self,
        sample_merged: Callable[[], list[dict]] | list[dict],
        stat_file_path: DPPath | None = None,
    ) -> None:
        """Compute the input statistics (e.g. mean and stddev) for the fittings from packed data.

        The networks of the long-range module take the inputs of the fitting
        and receive their statistics as well.

        Parameters
        ----------
        sample_merged : Union[Callable[[], list[dict]], list[dict]]
            - list[dict]: A list of data samples from various data systems.
                Each element, ``merged[i]``, is a data dictionary containing
                ``keys``: ``np.ndarray`` originating from the ``i``-th data system.
            - Callable[[], list[dict]]: A lazy function that returns data samples
                in the above format only when needed.
        stat_file_path : Optional[DPPath]
            The path to the stat file.
        """
        self.fitting_net.compute_input_stats(
            sample_merged,
            protection=self.data_stat_protect,
            stat_file_path=stat_file_path,
        )
        if self.long_range is not None:
            self.long_range.compute_input_stats(
                sample_merged,
                protection=self.data_stat_protect,
                stat_file_path=stat_file_path,
            )

    def compute_long_range_input_stat(
        self,
        sampled_func: Callable[[], list[dict]],
        stat_file_path: DPPath | None = None,
    ) -> None:
        """Compute the input statistics of the long-range module alone.

        A fine-tuning run that adds a long-range module to a pretrained model
        calls it for the new module, whose statistics, unlike those of the
        inherited descriptor and fitting, the pretrained model cannot provide.

        Parameters
        ----------
        sampled_func
            The lazy sampled function to get data frames from different data
            systems.
        stat_file_path
            The path to the stat file.
        """
        self.long_range.compute_input_stats(
            self._make_wrapped_sampler(sampled_func),
            protection=self.data_stat_protect,
            stat_file_path=stat_file_path,
        )

    def serialize(self) -> dict:
        dd = super().serialize()
        dd.update(
            {
                "@class": "Model",
                "type": "standard",
                "@version": 2,
                "type_map": self.type_map,
                "descriptor": self.descriptor.serialize(),
                "fitting": self.fitting_net.serialize(),
            }
        )
        # A record with a long-range module is version 3, which a reader that
        # cannot evaluate the module rejects; every other record keeps
        # version 2.
        if self.long_range is not None:
            dd["@version"] = 3
            dd["long_range"] = self.long_range.serialize()
        return dd

    # for subclass overridden
    base_descriptor_cls = BaseDescriptor
    """The base descriptor class."""
    base_fitting_cls = BaseFitting
    """The base fitting class."""
    base_long_range_cls: type | None = BaseLongRange
    """The base long-range module class; ``None`` for a backend without one."""

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> "DPAtomicModel":
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), 3, 2)
        data.pop("@class")
        data.pop("type")
        descriptor_obj = cls.base_descriptor_cls.deserialize(data.pop("descriptor"))
        fitting_obj = cls.base_fitting_cls.deserialize(data.pop("fitting"))
        data["descriptor"] = descriptor_obj
        data["fitting"] = fitting_obj
        long_range = data.pop("long_range", None)
        if long_range is not None:
            if cls.base_long_range_cls is None:
                raise NotImplementedError(
                    "this backend cannot evaluate the long-range module of the "
                    "model record"
                )
            data["long_range"] = cls.base_long_range_cls.deserialize(long_range)
        obj = super().deserialize(data)
        return obj

    def get_dim_fparam(self) -> int:
        """Get the number (dimension) of frame parameters of this atomic model."""
        return self.fitting_net.get_dim_fparam()

    def get_dim_aparam(self) -> int:
        """Get the number (dimension) of atomic parameters of this atomic model."""
        return self.fitting_net.get_dim_aparam()

    def has_default_fparam(self) -> bool:
        """Check if the model has default frame parameters."""
        return self.fitting_net.has_default_fparam()

    def get_default_fparam(self) -> list[float] | None:
        """Get the default frame parameters."""
        return self.fitting_net.get_default_fparam()

    def get_sel_type(self) -> list[int]:
        """Get the selected atom types of this model.

        Only atoms with selected atom types have atomic contribution
        to the result of the model.
        If returning an empty list, all atom types are selected.
        """
        return self.fitting_net.get_sel_type()

    def is_aparam_nall(self) -> bool:
        """Check whether the shape of atomic parameters is (nframes, nall, ndim).

        If False, the shape is (nframes, nloc, ndim).
        """
        return False
