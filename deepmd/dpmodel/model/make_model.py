# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)
from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.atomic_model.dp_atomic_model import (
        DPAtomicModel,
    )

import array_api_compat
from typing_extensions import (
    Self,
)

from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.atomic_model.base_atomic_model import (
    BaseAtomicModel,
)
from deepmd.dpmodel.common import (
    GLOBAL_ENER_FLOAT_PRECISION,
    GLOBAL_NP_FLOAT_PRECISION,
    PRECISION_DICT,
    RESERVED_PRECISION_DICT,
    get_xp_precision,
)
from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    NeighborSelection,
    build_bounded_graph,
    build_external_graph,
    build_neighbor_graph,
    build_neighbor_graph_ase,
    cast_topology_geometry,
    compact_nodes,
    expand_node_values,
    pack_molecules,
    prepare_grid,
)
from deepmd.dpmodel.neighbor.neighbor_list import (
    NeighborList,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    ModelOutputDef,
    OutputVariableCategory,
    OutputVariableDef,
    OutputVariableOperation,
    check_operation_applied,
)
from deepmd.utils.path import (
    DPPath,
)

from .edge_transform_output import (
    fit_output_to_model_output_graph,
)


def grid_input_coordinates(
    coord: Array,
    box: Array | None,
    grid: Array | None,
    aparam: Array | None = None,
) -> tuple[Array, Array | None, Array | None]:
    """Align grid geometry before promotion to model precision.

    Query points and periodic images must share the precision of the atom
    positions before neighbor ranking. Integral positions use float64 to
    preserve fractional cell vectors and query coordinates.
    """
    if grid is None:
        return coord, box, None
    if aparam is not None:
        raise ValueError("Grid queries do not accept atomic parameters.")
    xp = array_api_compat.array_namespace(coord, grid)
    if xp.isdtype(coord.dtype, "integral"):
        coord = xp.astype(coord, xp.float64)
    if box is not None:
        box = xp.astype(box, coord.dtype, copy=False)
    return coord, box, xp.astype(grid, coord.dtype, copy=False)


def _build_ranked_graph(
    atomic: BaseAtomicModel,
    coord: Array,
    atype: Array,
    box: Array | None,
    *,
    neighbor_list: NeighborList | None,
    preserve_holes: bool | None,
    n_sources: int | None,
) -> NeighborGraph:
    """Select mixed rows before exclusions, type quotas and child cutoffs."""
    xp = array_api_compat.array_namespace(coord)
    precision = atomic.ranked_edge_precision()
    edge_dtype = get_xp_precision(xp, precision) if precision is not None else None
    sort_neighbors = atomic.need_sorted_nlist_for_lower()
    if neighbor_list is not None:
        if n_sources is not None:
            raise ValueError("External neighbor lists cannot supply query points.")
        return build_external_graph(
            neighbor_list,
            coord,
            atype,
            box,
            atomic.get_rcut(),
            atomic.get_sel(),
            pair_excl=atomic.pair_excl,
            edge_dtype=edge_dtype,
            coord_dtype=coord.dtype,
            sort_neighbors=sort_neighbors,
            mixed_types=atomic.mixed_types(),
        )
    return build_bounded_graph(
        coord,
        atype,
        box,
        atomic.get_rcut(),
        atomic.get_nsel(),
        edge_dtype=edge_dtype,
        pair_excl=atomic.pair_excl,
        preserve_holes=not sort_neighbors if preserve_holes is None else preserve_holes,
        n_sources=n_sources,
    )


def build_batch_graph(
    atomic: BaseAtomicModel,
    coord: Array,
    atype: Array,
    box: Array | None,
    *,
    method: str | None = None,
    neighbor_list: NeighborList | None = None,
    preserve_holes: bool | None = None,
    n_sources: int | None = None,
) -> tuple[NeighborGraph, Array, Array]:
    """Build a graph, flat types and their indices in the rectangular input.

    Full neighborhoods use the requested search or an all-pairs search by
    default. Bounded neighborhoods retain the original columns because vacant
    slots can depend on the type at the first column. A molecular component
    instead reads that information from the token mask of its packed graph.

    Parameters
    ----------
    atomic
        Atomic model defining the cutoff, selection and pair exclusions.
    coord, atype
        Coordinates with shape (nf, nloc, 3) or (nf, 3 * nloc) and types
        with shape (nf, nloc). Negative types mark padding.
    box
        Periodic cells or None for nonperiodic frames.
    method
        Explicit full-cutoff search, either "dense" or "ase".
    neighbor_list
        External source of bounded neighbor rows.
    preserve_holes
        Whether excluded neighbors keep their rank. By default a model that
        sorts the surviving neighbors removes holes.
    n_sources
        Number of atom columns preceding any query points.
    """
    xp = array_api_compat.array_namespace(atype)
    flat = xp.reshape(atype, (-1,))
    if method is not None or atomic.requires_full_neighbor_list():
        if neighbor_list is not None:
            atomic.check_bounded_neighbors()
            raise ValueError(
                "neighbor_list cannot be combined with a full neighbor graph."
            )
        if not (atomic.mixed_types() and atomic.uses_graph_lower()):
            raise NotImplementedError(
                "A full neighbor graph requires every component to support "
                "a mixed-type neighborhood without selection limits."
            )
        if method in (None, "dense"):
            graph = build_neighbor_graph(
                coord,
                atype,
                box,
                atomic.get_rcut(),
                pair_excl=atomic.pair_excl,
                n_sources=n_sources,
            )
        elif method == "ase":
            if n_sources is not None:
                raise ValueError("ASE neighbor searches cannot supply query points.")
            graph = build_neighbor_graph_ase(
                coord, atype, box, atomic.get_rcut(), pair_excl=atomic.pair_excl
            )
        else:
            raise ValueError(
                f"Unknown neighbor_graph_method {method!r}. Expected 'dense' or 'ase'."
            )
        graph, index = compact_nodes(graph, flat >= 0)
        return graph, xp.take(flat, index, axis=0), index

    molecule = None
    if atomic.requires_complete_frames():
        molecule, types, index = pack_molecules(
            coord,
            atype,
            box,
            min_frame_size=atomic.min_frame_size(),
            max_frame_size=atomic.max_frame_size(),
        )
        assert index is not None
        if not atomic.uses_neighbor_slots:
            return molecule, types, index
        box = None
    graph = _build_ranked_graph(
        atomic,
        coord,
        atype,
        box,
        neighbor_list=neighbor_list,
        preserve_holes=preserve_holes,
        n_sources=n_sources,
    )
    if molecule is not None:
        if index.shape[0] != flat.shape[0]:
            graph, _ = compact_nodes(graph, flat >= 0)
        graph.coord = molecule.coord
        graph.token_mask = molecule.token_mask
        return graph, types, index
    index = xp.arange(
        flat.shape[0], dtype=xp.int64, device=array_api_compat.device(flat)
    )
    return graph, flat, index


def prepare_graph_fields(
    atomic: BaseAtomicModel,
    graph: NeighborGraph,
    types: Array,
    index: Array,
    coord: Array,
    box: Array | None,
    aparam: Array | None,
    spin: Array | None,
    *,
    embedding_output: str | None = None,
) -> tuple[Array | None, Array | None, dict[str, Any] | None]:
    """Align atom parameters, spins and additional interactions with the graph.

    The input arrays use the original rectangular layout. The graph types and
    node indices retain the real atoms in frame order after any compaction.
    Embeddings depend only on the local features.
    """
    xp = array_api_compat.array_namespace(coord)
    nsites = array_api_compat.size(coord) // 3

    def nodes(value: Array, width: int) -> Array:
        flat = xp.reshape(value, (nsites, width))
        if index.shape[0] == nsites:
            return flat
        return xp.take(flat, index, axis=0)

    topologies = None
    if embedding_output is None and atomic.required_topologies():
        topologies = atomic.build_topologies(
            nodes(coord, 3),
            graph.n_node,
            box,
            atype=types,
            node_mask=types >= 0,
            pair_excl=atomic.pair_excl,
        )
    return (
        nodes(aparam, atomic.get_dim_aparam()) if aparam is not None else None,
        nodes(spin, 3) if spin is not None else None,
        topologies,
    )


def restore_model_output(
    result: dict[str, Array],
    fields: dict[str, OutputVariableDef],
    node_index: Array,
    nf: int,
    nloc: int,
    *,
    extra_nodes: tuple[str, ...] = (),
    grid: Array | None = None,
) -> dict[str, Array]:
    """Restore node fields to their input columns, filling padding with zeros.

    A single-atom batch can have the same number of nodes and frames.
    The output definition distinguishes their axes independently of sizes.
    With a grid, the first nloc columns contain the atoms and the remaining
    columns contain the queries. Each field selects its own output columns.
    """
    xp = array_api_compat.array_namespace(node_index)
    width = nloc
    if grid is not None:
        width += grid.shape[1] if grid.ndim == 3 else grid.shape[1] // 3
    size = nf * width
    compact = node_index.shape[0] != size
    for key, value in result.items():
        field = fields.get(key)
        if value is None or (
            key not in extra_nodes and (field is None or not field.is_node_output())
        ):
            continue
        if compact:
            value = expand_node_values(value, node_index, size)
        value = xp.reshape(value, (nf, width, *value.shape[1:]))
        if grid is not None:
            query = field is not None and field.is_query_output()
            value = value[:, nloc:, ...] if query else value[:, :nloc, ...]
        result[key] = value
    return result


class ModelBase:
    """Manage atomic model state, statistics, precision and output definitions.

    The class binding supplies the backend implementation for construction
    and deserialization. Compositions may instead supply a live instance.
    """

    atomic_model_cls: type[BaseAtomicModel]

    def __init__(
        self,
        *args: Any,
        # underscore to prevent conflict with normal inputs
        atomic_model_: BaseAtomicModel | None = None,
        **kwargs: Any,
    ) -> None:
        self.model_def_script = ""
        self.min_nbor_dist = None
        self.atomic_model = (
            atomic_model_
            if atomic_model_ is not None
            else self.atomic_model_cls(*args, **kwargs)
        )
        self.precision_dict = PRECISION_DICT
        self.global_np_float_precision = GLOBAL_NP_FLOAT_PRECISION
        self.global_ener_float_precision = GLOBAL_ENER_FLOAT_PRECISION

    def adam_route_patterns(self) -> list[str]:
        """Prefix the atomic model's AdamW patterns with its parameter path."""
        return [f"atomic_model.{p}" for p in self.atomic_model.adam_route_patterns()]

    def adamw_route_patterns(self) -> list[str]:
        """Prefix the atomic model's explicit AdamW override patterns with its parameter path."""
        return [f"atomic_model.{p}" for p in self.atomic_model.adamw_route_patterns()]

    def model_output_def(self) -> ModelOutputDef:
        """Get the output def for the model."""
        return ModelOutputDef(self.atomic_output_def())

    def model_output_type(self) -> list[str]:
        """Get the output type for the model."""
        output_def = self.model_output_def()
        var_defs = output_def.var_defs
        vars = [
            kk
            for kk, vv in var_defs.items()
            if vv.category == OutputVariableCategory.OUT
        ]
        return vars

    def enable_compression(
        self,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Tabulate embeddings after resolving the domain for all components.

        Parameters
        ----------
        table_extrapolate
            The scale of model extrapolation
        table_stride_1
            The uniform stride of the first table
        table_stride_2
            The uniform stride of the second table
        check_frequency
            The overflow check frequency
        """
        minimum = self.get_min_nbor_dist()
        if minimum is None:
            if self.compression_needs_min_nbor_dist():
                raise ValueError(
                    "Set model.min_nbor_dist to the minimum neighbor distance "
                    "in the training data before enabling compression."
                )
            # Fixed-domain tables ignore the distance argument.
            minimum = 0.0
        self.atomic_model.enable_compression(
            minimum,
            table_extrapolate,
            table_stride_1,
            table_stride_2,
            check_frequency,
        )

    def compression_needs_min_nbor_dist(self) -> bool:
        """Delegates to the atomic model."""
        return bool(self.atomic_model.compression_needs_min_nbor_dist())

    def get_out_bias(self) -> Array:
        """Get the output bias."""
        return self.atomic_model.get_out_bias()

    def get_observed_type_list(self) -> list[str]:
        """Get observed types (elements) of the model during data statistics.

        Bias-based fallback for old models without metadata.

        Returns
        -------
        list[str]
            A list of the observed type names in this model.
        """
        type_map = self.get_type_map()
        out_bias = self.get_out_bias()[0]
        assert out_bias is not None, "No out_bias found in the model."
        assert out_bias.ndim == 2, "The supported out_bias should be a 2D array."
        assert out_bias.shape[0] == len(type_map), (
            "The out_bias shape does not match the type_map length."
        )
        xp = array_api_compat.array_namespace(out_bias)
        bias_mask = xp.any(xp.abs(out_bias) > 1e-6, axis=-1)
        return [type_map[i] for i in range(len(type_map)) if bias_mask[i]]

    def set_out_bias(self, out_bias: Array) -> None:
        """Set the output bias."""
        self.atomic_model.set_out_bias(out_bias)

    def change_out_bias(
        self,
        merged: Any,
        bias_adjust_mode: str = "change-by-statistic",
        preset_out_bias: dict | None = None,
        *,
        atomic_forward: Callable[..., dict[str, Array]] | None = None,
    ) -> None:
        """Change the output bias according to the input data and the pretrained model.

        Parameters
        ----------
        merged
            The merged data samples.
        bias_adjust_mode : str
            The mode for changing output bias:
            'change-by-statistic' or 'set-by-statistic'.
        preset_out_bias : dict, optional
            Per-call preset override. Omit to use the configured preset;
            pass an empty dict to fit without fixing preset outputs.
            Non-finite stored cells covered by the checkpoint preset are
            recovered before residual fitting; finite values are retained.
        atomic_forward
            Prediction on the label axis when an enclosing model transforms
            the physical inputs before calling this backbone.
        """
        if atomic_forward is None:
            atomic_forward = partial(
                self.atomic_model._predict_for_bias,
                bounded_neighbors=model_uses_bounded_neighbors(self),
            )
        self.atomic_model.change_out_bias(
            merged,
            bias_adjust_mode=bias_adjust_mode,
            preset_out_bias=preset_out_bias,
            atomic_forward=atomic_forward,
        )

    def _input_type_cast(
        self,
        coord: Array,
        box: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
        charge_spin: Array | None = None,
        spin: Array | None = None,
    ) -> tuple[
        Array,
        Array | None,
        Array | None,
        Array | None,
        Array | None,
        Array | None,
        Any,
    ]:
        """Cast the input data to global float type."""
        xp = array_api_compat.array_namespace(coord)
        input_dtype = coord.dtype
        global_dtype = get_xp_precision(
            xp, RESERVED_PRECISION_DICT[self.global_np_float_precision]
        )
        # Conditions share the precision of the input geometry before
        # promotion to the model precision.
        _lst: list[Array | None] = [
            xp.astype(vv, input_dtype) if vv is not None else None
            for vv in [box, fparam, aparam, charge_spin, spin]
        ]
        box, fparam, aparam, charge_spin, spin = _lst
        if input_dtype == global_dtype:
            return coord, box, fparam, aparam, charge_spin, spin, input_dtype
        else:
            return (
                xp.astype(coord, global_dtype),
                xp.astype(box, global_dtype) if box is not None else None,
                xp.astype(fparam, global_dtype) if fparam is not None else None,
                xp.astype(aparam, global_dtype) if aparam is not None else None,
                xp.astype(charge_spin, global_dtype)
                if charge_spin is not None
                else None,
                xp.astype(spin, global_dtype) if spin is not None else None,
                input_dtype,
            )

    def _output_type_cast(
        self,
        model_ret: dict[str, Array],
        input_prec: Any,
    ) -> dict[str, Array]:
        """Convert the model output to the input prec.

        Parameters
        ----------
        model_ret
            The model output.
        input_prec
            The input dtype returned by ``_input_type_cast``.
        """
        model_ret_not_none = [vv for vv in model_ret.values() if vv is not None]
        if not model_ret_not_none:
            return model_ret
        xp = array_api_compat.array_namespace(model_ret_not_none[0])
        global_dtype = get_xp_precision(
            xp, RESERVED_PRECISION_DICT[self.global_np_float_precision]
        )
        ener_dtype = get_xp_precision(
            xp, RESERVED_PRECISION_DICT[self.global_ener_float_precision]
        )
        do_cast = input_prec != global_dtype
        odef = self.model_output_def()
        for kk in odef.keys():
            if kk not in model_ret.keys():
                # do not return energy_derv_c if not do_atomic_virial
                continue
            if check_operation_applied(odef[kk], OutputVariableOperation.REDU):
                model_ret[kk] = (
                    xp.astype(model_ret[kk], ener_dtype)
                    if model_ret[kk] is not None
                    else None
                )
            elif do_cast:
                model_ret[kk] = (
                    xp.astype(model_ret[kk], input_prec)
                    if model_ret[kk] is not None
                    else None
                )
        return model_ret

    def do_grad_r(
        self,
        var_name: str | None = None,
    ) -> bool:
        """Tell if the output variable `var_name` is r_differentiable.
        if var_name is None, returns if any of the variable is r_differentiable.
        """
        return self.atomic_model.do_grad_r(var_name)

    def do_grad_c(
        self,
        var_name: str | None = None,
    ) -> bool:
        """Tell if the output variable `var_name` is c_differentiable.
        if var_name is None, returns if any of the variable is c_differentiable.
        """
        return self.atomic_model.do_grad_c(var_name)

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Change the type related params to new ones, according to `type_map` and the original one in the model.
        If there are new types in `type_map`, statistics will be updated accordingly to `model_with_new_type_stat` for these new types.
        """
        self.atomic_model.change_type_map(
            type_map=type_map,
            model_with_new_type_stat=model_with_new_type_stat.atomic_model
            if model_with_new_type_stat is not None
            else None,
        )

    def serialize(self) -> dict:
        return self.atomic_model.serialize()

    @classmethod
    def deserialize(cls, data: dict) -> Self:
        return cls(atomic_model_=cls.atomic_model_cls.deserialize(data))

    def set_case_embd(self, case_idx: int) -> None:
        self.atomic_model.set_case_embd(case_idx)

    def get_dim_fparam(self) -> int:
        """Get the number (dimension) of frame parameters of this atomic model."""
        return self.atomic_model.get_dim_fparam()

    def get_dim_aparam(self) -> int:
        """Get the number (dimension) of atomic parameters of this atomic model."""
        return self.atomic_model.get_dim_aparam()

    def get_numb_dos(self) -> int:
        """Get the number of DOS. Zero for models without a DOS output."""
        return 0

    def has_default_fparam(self) -> bool:
        """Check if the model has default frame parameters."""
        return self.atomic_model.has_default_fparam()

    def get_default_fparam(self) -> list[float] | None:
        """Get the default frame parameters."""
        return self.atomic_model.get_default_fparam()

    def has_chg_spin_ebd(self) -> bool:
        """Check if the model has charge spin embedding."""
        return self.atomic_model.has_chg_spin_ebd()

    def get_dim_chg_spin(self) -> int:
        """Get the dimension of charge_spin input."""
        return self.atomic_model.get_dim_chg_spin()

    def get_default_chg_spin(self) -> list[float] | None:
        """Get the default charge_spin values."""
        return self.atomic_model.get_default_chg_spin()

    def get_sel_type(self) -> list[int]:
        """Get the selected atom types of this model.

        Only atoms with selected atom types have atomic contribution
        to the result of the model.
        If returning an empty list, all atom types are selected.
        """
        return self.atomic_model.get_sel_type()

    def is_aparam_nall(self) -> bool:
        """Check whether the shape of atomic parameters is (nframes, nall, ndim).

        If False, the shape is (nframes, nloc, ndim).
        """
        return self.atomic_model.is_aparam_nall()

    def get_dp_atomic_model(self) -> "DPAtomicModel | None":
        """Get the underlying DPAtomicModel with descriptor and fitting_net.

        Returns the ``atomic_model`` if it is a ``DPAtomicModel`` instance
        (i.e. has both ``descriptor`` and ``fitting_net``).  Returns ``None``
        for composite atomic models such as ``LinearEnergyAtomicModel``.
        """
        from deepmd.dpmodel.atomic_model.dp_atomic_model import (
            DPAtomicModel,
        )

        if isinstance(self.atomic_model, DPAtomicModel):
            return self.atomic_model
        return None

    def get_rcut(self) -> float:
        """Get the cut-off radius."""
        return self.atomic_model.get_rcut()

    def get_type_map(self) -> list[str]:
        """Get the type map."""
        return self.atomic_model.get_type_map()

    def get_nsel(self) -> int:
        """Returns the total number of selected neighboring atoms in the cut-off radius."""
        return self.atomic_model.get_nsel()

    def get_nnei(self) -> int:
        """Returns the total number of selected neighboring atoms in the cut-off radius."""
        return self.atomic_model.get_nnei()

    def get_sel(self) -> list[int]:
        """Returns the number of selected atoms for each type."""
        return self.atomic_model.get_sel()

    def mixed_types(self) -> bool:
        """If true, the model
        1. assumes total number of atoms aligned across frames;
        2. uses a neighbor list that does not distinguish different atomic types.

        If false, the model
        1. assumes total number of atoms of each atom type aligned across frames;
        2. uses a neighbor list that distinguishes different atomic types.

        """
        return self.atomic_model.mixed_types()

    def has_message_passing(self) -> bool:
        """Returns whether the model has message passing."""
        return self.atomic_model.has_message_passing()

    def need_sorted_nlist_for_lower(self) -> bool:
        """Return whether bounded neighbors must be ordered by distance."""
        return self.atomic_model.need_sorted_nlist_for_lower()

    def atomic_output_def(self) -> FittingOutputDef:
        """Get the output def of the atomic model."""
        return self.atomic_model.atomic_output_def()

    def fold_vacuum_reference(self) -> None:
        """Fold the vacuum reference of the atomic model into its fitting bias."""
        self.atomic_model.fold_vacuum_reference()

    def compute_or_load_stat(
        self,
        sampled_func: Callable[[], Any],
        stat_file_path: DPPath | None = None,
        preset_observed_type: list[str] | None = None,
    ) -> None:
        """Compute or load the statistics parameters of the model.

        Parameters
        ----------
        sampled_func
            The lazy sampled function to get data frames from different
            data systems.
        stat_file_path
            The path to the stat file.
        preset_observed_type
            User-specified observed types that take highest priority.
        """
        self.atomic_model.compute_or_load_stat(
            sampled_func, stat_file_path, preset_observed_type=preset_observed_type
        )

    def get_model_def_script(self) -> str:
        """Get the model definition script."""
        return self.model_def_script

    def get_min_nbor_dist(self) -> float | None:
        """Get the minimum distance between two atoms."""
        return self.min_nbor_dist

    def get_ntypes(self) -> int:
        """Get the number of types."""
        return len(self.get_type_map())


class Model(ModelBase):
    """Evaluate the Array API model on rectangular inputs or a prepared graph."""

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
    ) -> dict[str, Array]:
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
            "dense" and "ase" request all neighbors inside the cutoff.
            When omitted, the model uses its recorded neighborhood or
            bounded selection unless a component needs the full cutoff.
        embedding_output
            Select "descriptor", "atomic_feature" or "all" to return
            embeddings at their native precision instead of predictions.
        grid
            Query positions with shape (nf, ngrid, 3) or (nf, 3 * ngrid).
        """
        nf, nloc = atype.shape
        if grid is not None:
            if not self.has_grid():
                raise ValueError("The model does not accept grid queries.")
            if spin is not None:
                raise ValueError("Grid queries cannot use spin.")
            coord, box, grid = grid_input_coordinates(coord, box, grid, aparam)
            coord, atype = prepare_grid(coord, atype, grid, self.get_ntypes() - 1)
        coord, box, fparam, aparam, charge_spin, spin, input_prec = (
            self._input_type_cast(coord, box, fparam, aparam, charge_spin, spin)
        )
        atomic = self.atomic_model
        if spin is not None and atomic.requires_complete_frames():
            raise ValueError("Molecular frames do not support spin.")
        if neighbor_graph_method is None and not model_uses_bounded_neighbors(self):
            neighbor_graph_method = "dense"
        graph, types, index = build_batch_graph(
            atomic,
            coord,
            atype,
            box,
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
            box,
            aparam,
            spin,
            embedding_output=embedding_output,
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
            result, self.model_output_def().get_data(), index, nf, nloc, grid=grid
        )
        return self._output_type_cast(result, input_prec)

    call = call_common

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
    ) -> dict[str, Array]:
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
        predictions = self.atomic_model.forward_common_atomic_graph(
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
            predictions, self.atomic_output_def(), graph, mask=predictions.get("mask")
        )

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
    ) -> dict[str, Array]:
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
        if coord is not None:
            xp = array_api_compat.array_namespace(coord)
            coord = xp.astype(coord, geometry.dtype, copy=False)
            if n_local is not None and xp.any(n_local != n_node):
                raise ValueError("Every node of a complete molecule must be owned.")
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


def make_model(
    T_AtomicModel: type[BaseAtomicModel],
    T_Bases: tuple[type, ...] = (),
) -> type:
    """Bind a plugin atomic model to the rectangular and graph interfaces.

    Parameters
    ----------
    T_AtomicModel
        Atomic implementation used for construction and deserialization.
    T_Bases
        Additional bases such as a backend plugin registry.
    """

    class PluginModel(Model, *T_Bases):
        atomic_model_cls = T_AtomicModel

    return PluginModel
