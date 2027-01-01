# SPDX-License-Identifier: LGPL-3.0-or-later
"""Descriptor normalization from bounded neighborhoods."""

import logging
from collections.abc import (
    Callable,
    Sequence,
)
from dataclasses import (
    dataclass,
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.math.safe_gradient import (
    safe_for_vector_norm,
)
from deepmd.dpmodel.neighbor.environment.matrix import (
    raw_edge_env_mat,
)
from deepmd.dpmodel.neighbor.local.dense import (
    build_bounded_graph,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    apply_pair_exclusion,
)
from deepmd.dpmodel.neighbor.local.selection import (
    ranked_graph_view,
    type_slots,
)
from deepmd.dpmodel.neighbor.local.virtual_sites import (
    build_site_graph,
    site_selection,
)
from deepmd.dpmodel.stats.moments import (
    StatItem,
    merge_statistic,
    valid_moments,
)
from deepmd.dpmodel.stats.samples import (
    StatCache,
    StatSampler,
)
from deepmd.tensors.array_api import (
    Array,
    to_numpy_array,
    xp_add_at,
    xp_take_rows,
    xp_type_indices,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.descriptor.blocks.normalization import (
        DescriptorOp,
    )

log = logging.getLogger(__name__)


def canonical_pair_exclusions(
    pairs: Sequence[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    """Sort and deduplicate unordered type pairs into a hashable tuple."""
    return tuple(sorted({(min(i, j), max(i, j)) for i, j in pairs}))


def pair_exclusion_stat_path(
    path: StatCache | None, pairs: Sequence[tuple[int, int]]
) -> StatCache | None:
    """Separate input statistics for children with different visible pairs."""
    if path is None or not pairs:
        return path
    excluded = list(canonical_pair_exclusions(pairs))
    return path.scope({"pair_exclude_types": excluded})


@dataclass(frozen=True)
class SelectionStep:
    """One ranked-view restriction applied by an enclosing model or descriptor."""

    limit: int
    prefix: bool
    rcut: float | None = None
    pair_exclude_types: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class ParentNeighborhood:
    """Bounded parent search and view chain shared across descendant blocks.

    The root search applies model-level pair exclusions before each child
    step restricts the graph with :func:`ranked_graph_view`, matching the
    bounded forward selection of composite models and descriptors.
    """

    rcut: float
    limit: int
    preserve_holes: bool = False
    nonperiodic: bool = False
    pair_exclude_types: tuple[tuple[int, int], ...] | None = None
    steps: tuple[SelectionStep, ...] = ()

    def child_view(
        self,
        limit: int,
        *,
        prefix: bool,
        rcut: float | None = None,
        pair_exclude_types: Sequence[tuple[int, int]] = (),
    ) -> "ParentNeighborhood":
        """Append one ranked-view step and optional post-view exclusions."""
        step = SelectionStep(
            limit,
            prefix,
            rcut,
            canonical_pair_exclusions(pair_exclude_types),
        )
        return replace(self, steps=(*self.steps, step))

    def remap_types(self, type_ids: Sequence[int]) -> "ParentNeighborhood":
        """Translate root and step pair exclusions into a child's type order."""

        def remap(
            pairs: tuple[tuple[int, int], ...],
        ) -> tuple[tuple[int, int], ...]:
            return canonical_pair_exclusions(
                [(type_ids[i], type_ids[j]) for i, j in pairs]
            )

        return replace(
            self,
            pair_exclude_types=(
                None
                if self.pair_exclude_types is None
                else remap(self.pair_exclude_types)
            ),
            steps=tuple(
                replace(step, pair_exclude_types=remap(step.pair_exclude_types))
                if step.pair_exclude_types
                else step
                for step in self.steps
            ),
        )

    def select(
        self,
        graph: NeighborGraph,
        cache: dict[tuple[SelectionStep, ...], NeighborGraph],
        atype: Array | None = None,
        ntypes: int = 0,
    ) -> NeighborGraph:
        """Apply this selection chain to a built parent graph."""
        current = graph
        applied: tuple[SelectionStep, ...] = ()
        for step in self.steps:
            applied = (*applied, step)
            if applied in cache:
                current = cache[applied]
                continue
            current = ranked_graph_view(
                current,
                step.limit,
                precision=None,
                rcut=step.rcut,
                prefix=step.prefix,
            )
            if step.pair_exclude_types:
                assert atype is not None
                current = apply_pair_exclusion(
                    current, atype, PairExclusions(ntypes, step.pair_exclude_types)
                )
            cache[applied] = current
        return current

    def cache_key(self, descriptor: "DescriptorOp") -> dict[str, Any]:
        """Return parent selection settings that can alter the sampled edges.

        Returns an empty mapping when the parent selection is equivalent to
        sampling ``descriptor`` directly, keeping standalone cache keys intact.
        """
        nsel = descriptor.get_nsel()
        rcut = descriptor.get_rcut()
        view_rcut = min(
            (step.rcut for step in self.steps if step.rcut is not None),
            default=self.rcut,
        )
        view_rcut = min(self.rcut, view_rcut)
        prefixes = [step.limit for step in self.steps if step.prefix]
        cap = min(prefixes) if prefixes else None
        key: dict[str, Any] = {}
        if self.nonperiodic:
            key["nonperiodic"] = True
        if self.limit != nsel:
            key["parent_nsel"] = self.limit
        if (
            cap is not None
            and cap < self.limit
            and (not descriptor.mixed_types() or cap != nsel)
        ):
            key["parent_prefix"] = cap
        if self.preserve_holes and cap is not None and cap < self.limit:
            key["parent_preserve_holes"] = True
        if view_rcut != rcut:
            key["view_rcut"] = view_rcut
        if self.pair_exclude_types or any(
            step.pair_exclude_types for step in self.steps
        ):
            if self.preserve_holes:
                key["parent_preserve_holes"] = True
            if self.pair_exclude_types is not None:
                key["root_pair_exclude_types"] = [
                    list(pair) for pair in self.pair_exclude_types
                ]
            key["selection_steps"] = [
                [
                    step.limit,
                    step.prefix,
                    step.rcut,
                    [list(pair) for pair in step.pair_exclude_types],
                ]
                for step in self.steps
            ]
        return key


def _build_sample_graph(
    system: dict,
    ntypes: int,
    rcut: float,
    limit: int,
    *,
    preserve_holes: bool = False,
    nonperiodic: bool = False,
    pair_exclude_types: Sequence[tuple[int, int]] | None = None,
) -> tuple[NeighborGraph, Array]:
    """Build the dense bounded neighborhood and flat center types for one system."""
    coord = system["coord"]
    atype = xp_type_indices(system["atype"])
    box = system.get("box")
    if nonperiodic:
        if box is not None:
            xp_box = array_api_compat.array_namespace(box)
            if bool(xp_box.any(box != 0)):
                raise ValueError(
                    "A molecular descriptor cannot evaluate periodic frames."
                )
        box = None
    excluded = (
        system.get("pair_exclude_types", ())
        if pair_exclude_types is None
        else pair_exclude_types
    )
    pair_excl = PairExclusions(ntypes, excluded) if len(excluded) else None
    xp = array_api_compat.array_namespace(coord)
    # Sample using all-pairs distances. Rounding cell coordinates can
    # otherwise change the candidate set as the system size grows.
    if (site_offsets := system.get("site_offsets")) is not None:
        # An image of a virtual site has its owner's lattice rank.
        # Wrapping the two sites independently changes cutoff ties.
        dtype = xp.result_type(coord, site_offsets)
        graph, types = build_site_graph(
            coord,
            atype,
            site_offsets,
            system["ntypes_real"],
            box=box,
            rcut=rcut,
            limit=limit,
            pair_excl=pair_excl,
            coord_dtype=dtype,
            edge_dtype=dtype,
            allow_bins=False,
        )
        # Replace fixed-spin strain vectors with site displacements so
        # shorter child cutoffs test actual site-to-site distances.
        return replace(graph, selection=site_selection(graph)), types
    graph = build_bounded_graph(
        coord,
        atype,
        box,
        rcut,
        limit,
        edge_dtype=coord.dtype,
        allow_bins=False,
        preserve_holes=preserve_holes,
        pair_excl=pair_excl,
        n_sources=system.get("n_sources"),
    )
    return graph, xp.reshape(atype, (-1,))


def compute_env_stats(
    descriptor: "DescriptorOp",
    merged: Callable[[], list[dict]] | list[dict],
    path: StatCache | None = None,
) -> None:
    """Fit a standalone descriptor or one bound to a parent neighborhood."""
    selection = (
        merged.selection
        if isinstance(merged, StatSampler) and merged.selection is not None
        else ParentNeighborhood(descriptor.get_rcut(), descriptor.get_nsel())
    )
    compute_group_env_stats([(descriptor, selection)], merged, path)


def compute_group_env_stats(
    targets: Sequence[tuple["DescriptorOp", ParentNeighborhood]],
    merged: Callable[[], list[dict]] | list[dict],
    path: StatCache | None = None,
) -> None:
    """Fit every free normalization term using the parent graph of its descriptor."""
    stats = [
        EnvMatStat(block, selection=selection)
        for block, selection in targets
        if not (block.set_davg_zero and block.set_stddev_constant)
    ]
    _collect_moments(
        [
            (stat, None if path is None else path.scope(stat.settings()))
            for stat in stats
        ],
        merged,
    )
    for stat in stats:
        stat.apply(shared=False)


def _collect_moments(
    blocks: Sequence[tuple["EnvMatStat", StatCache | None]],
    data: Callable[[], list[dict]] | list[dict],
) -> None:
    """Build one parent graph per system for all uncached child views."""
    query_type = data.query_type if isinstance(data, StatSampler) else None
    pending = []
    for stat, path in blocks:
        centers = stat._load_cached(path, query_type)
        if centers:
            totals = np.zeros(
                (stat.descriptor.get_ntypes(), 1 + 2 * stat.last_dim), dtype=np.float64
            )
            pending.append((stat, path, centers, totals))
    if not pending:
        return

    sampled = data() if callable(data) else data
    if not sampled:
        raise ValueError("Environment statistics require at least one sample.")
    root = pending[0][0].selection
    ntypes = pending[0][0].descriptor.get_ntypes()
    for system in sampled:
        graph, atype = _build_sample_graph(
            system,
            ntypes,
            root.rcut,
            root.limit,
            preserve_holes=root.preserve_holes,
            nonperiodic=root.nonperiodic,
            pair_exclude_types=root.pair_exclude_types,
        )
        views: dict[tuple[SelectionStep, ...], NeighborGraph] = {}
        for stat, _, _, totals in pending:
            view = stat.selection.select(graph, views, atype, ntypes)
            types, env = stat._sample_env_mat(view, atype)
            totals += _slot_moments(atype, types, env, ntypes)

    # Identical environment transformations may occupy several blocks.
    saved = set()
    for stat, path, centers, totals in pending:
        if path is not None:
            key = (str(path), centers)
            if key in saved:
                path = None
            saved.add(key)
        stat._finish_measured(totals, path, centers)


def merge_env_stat(
    base_obj: "DescriptorOp",
    link_obj: "DescriptorOp",
    model_prob: float | None = 1.0,
) -> None:
    """Pool environment statistics of two tasks in the parameter owner.

    The base accumulates observations in units of the first sampled task's
    probability. All linked tasks retain the same normalization buffers.

    Parameters
    ----------
    base_obj : DescriptorOp
        The base descriptor whose stats will be updated.
    link_obj : DescriptorOp
        The linked descriptor whose stats will be merged in.
    model_prob : float or None
        Relative sampling weight, or ``None`` for the first sampled task
        after a zero-probability owner.
    """
    if base_obj.stats is None or link_obj.stats is None:
        return
    if base_obj.set_stddev_constant and base_obj.set_davg_zero:
        return

    merged = EnvMatStat(base_obj)
    merged.stats = {
        key: merge_statistic(item, link_obj.stats[key], model_prob)
        for key, item in base_obj.stats.items()
    }
    merged.apply(shared=True)


def _slot_moments(atype: Array, types: Array, env: Array, ntypes: int) -> np.ndarray:
    """Count centers and pool occupied rows without materializing vacant slots.

    Negative padding types map to a discarded row. The center counts include
    isolated atoms, whereas the moment sums only depend on occupied edges.
    """
    if array_api_compat.is_numpy_array(atype):
        centers = np.bincount(atype[atype >= 0], minlength=ntypes)
        components = np.asarray(env, dtype=np.float64).T
        moment_rows = [
            np.bincount(types, weights=values, minlength=ntypes)
            for rows in (components, np.square(components))
            for values in rows
        ]
        return np.stack((centers, *moment_rows), axis=1)
    xp = array_api_compat.array_namespace(atype)
    device = array_api_compat.device(atype)
    centers = xp_add_at(
        xp.zeros((ntypes + 1,), dtype=xp.float64, device=device),
        xp.where(atype < 0, ntypes, atype),
        xp.ones_like(atype, dtype=xp.float64),
    )
    values = xp.astype(env, xp.float64, copy=False)
    rows = xp.concat((values, xp.square(values)), axis=1)
    moments = xp_add_at(
        xp.zeros((ntypes, rows.shape[1]), dtype=rows.dtype, device=device),
        types,
        rows,
    )
    return to_numpy_array(xp.concat((centers[:-1, None], moments), axis=1))


class EnvMatStat:
    """Sample radial and angular statistics on a descriptor's bounded neighborhood.

    Each block samples its own cutoff and neighbor quota, including blocks
    whose forward pass uses all neighbors within the cutoff.

    Parameters
    ----------
    descriptor
        Descriptor or block that defines the sampling neighborhood.
    """

    def __init__(
        self,
        descriptor: "DescriptorOp",
        *,
        selection: ParentNeighborhood | None = None,
    ) -> None:
        self.stats: dict[str, StatItem] = {}
        self.descriptor = descriptor
        self.selection = selection or ParentNeighborhood(
            descriptor.get_rcut(), descriptor.get_nsel()
        )
        mean, _ = descriptor.get_stat_mean_and_stddev()
        self.last_dim = mean.shape[-1]
        if self.last_dim not in (1, 4):
            raise ValueError(
                f"Expected 1 radial or 4 full components, got {self.last_dim}."
            )
        self.use_exp_switch = bool(getattr(descriptor, "use_exp_switch", False))

    def _sample_env_mat(
        self, graph: NeighborGraph, types: Array
    ) -> tuple[Array, Array]:
        """Return one center type and one environment row per occupied slot."""
        xp = array_api_compat.array_namespace(types)
        # Apply descriptor-level exclusions after parent and prefix selection so
        # excluded pairs cannot be backfilled by more distant parent candidates.
        graph = apply_pair_exclusion(graph, types, self.descriptor.emask)
        if self.descriptor.mixed_types():
            edges = xp.nonzero(graph.edge_mask)[0]
        else:
            # The mixed limit applies before the per-species quotas. Stable
            # grouping retains species order and distance order within a block.
            groups = type_slots(graph, types, self.descriptor.get_sel())
            edges = xp.concat([group.edges for group in groups], axis=0)
            centers = xp_take_rows(graph.edge_index[1, :], edges)
            edges = xp_take_rows(edges, xp.argsort(centers, stable=True))

        dst = xp_take_rows(graph.edge_index[1, :], edges)
        vec = xp_take_rows(graph.edge_vec, edges)
        env, _ = raw_edge_env_mat(
            vec,
            safe_for_vector_norm(vec, axis=-1, keepdims=True),
            self.descriptor.get_rcut(),
            self.descriptor.get_rcut_smth(),
            self.descriptor.get_env_protection(),
            radial_only=self.last_dim == 1,
            use_exp_switch=self.use_exp_switch,
        )
        return xp_take_rows(types, dst), env

    def _moments_from_totals(
        self,
        totals: np.ndarray,
        centers: tuple[int, ...],
    ) -> dict[str, StatItem]:
        """Convert accumulated counts and sums into radial and angular moments."""
        nsel = self.descriptor.get_nsel()
        moments = {}
        sums, squares = np.split(totals[:, 1:], 2, axis=1)
        for i in centers:
            nslots = totals[i, 0] * nsel
            moments[f"r_{i}"] = StatItem(nslots, sums[i, 0], squares[i, 0])
            if self.last_dim == 4:
                moments[f"a_{i}"] = StatItem(
                    3 * nslots, sums[i, 1:].sum(), squares[i, 1:].sum()
                )
        return moments

    def _load_moments(
        self, path: StatCache, centers: tuple[int, ...]
    ) -> dict[str, StatItem] | None:
        """Validate all components measured from one population of centers."""
        components = ("r", "a") if self.last_dim == 4 else ("r",)
        keys = [f"{component}_{i}" for i in centers for component in components]
        items = path.load_required_items(keys)
        if items is None:
            return None
        moments = {}
        for key, row in items.items():
            if valid_moments(row, ()):
                moments[key] = StatItem(*row.tolist())
            elif path.mode == "r":
                raise ValueError(
                    f"Invalid environment statistics {path / key}: expected finite "
                    "count, sum and squared sum with nonnegative count and squared "
                    "sum and an all-zero row for an absent type."
                )
            else:
                return None
        # Each center contributes a full row of slots, including padding.
        nsel = self.descriptor.get_nsel()
        for i in centers:
            radial = f"r_{i}"
            slots = moments[radial].number
            if slots and (nsel == 0 or slots % nsel):
                if path.mode == "r":
                    raise ValueError(
                        f"Invalid environment statistics {path / radial}: "
                        f"expected {nsel} slots per center, got {slots} total."
                    )
                return None
            angular = f"a_{i}"
            if self.last_dim == 1 or moments[angular].number == 3 * slots:
                continue
            if path.mode == "r":
                raise ValueError(
                    f"Invalid environment statistics {path / angular}: "
                    f"expected three angular components per radial slot in r_{i}."
                )
            return None
        return moments

    def _load_cached(
        self, path: StatCache | None, query_type: int | None
    ) -> tuple[int, ...]:
        """Restore independent atom and query groups and return centers to measure."""
        if self.stats:
            raise ValueError("The statistics have already been computed.")
        centers = tuple(range(self.descriptor.get_ntypes()))
        if path is None:
            return centers

        # Atom rows share a sample. Query points can be supplied independently,
        # so refreshing either population must preserve the other.
        atoms = tuple(i for i in centers if i != query_type)
        moments = self._load_moments(path, atoms) or {}
        if query_type is not None:
            query = self._load_moments(path, (query_type,))
            if query and query[f"r_{query_type}"].number > 0:
                moments.update(query)
            elif path.mode == "r":
                raise ValueError(
                    f"Read-only statistics cache {path} has no observations "
                    f"for query type {query_type}."
                )
        self.stats = moments
        if moments:
            log.info("Loaded environment statistics from %s.", path)
        return tuple(i for i in centers if f"r_{i}" not in moments)

    def _finish_measured(
        self,
        totals: np.ndarray,
        path: StatCache | None,
        centers: tuple[int, ...],
    ) -> None:
        """Record and persist moments of the populations requiring measurement."""
        measured = self._moments_from_totals(totals, centers)
        self.stats.update(measured)
        if path is None:
            return
        path.save_items(
            {
                key: np.array([item.number, item.sum, item.squared_sum])
                for key, item in measured.items()
            },
        )
        log.info("Saved environment statistics to %s.", path)

    def load_or_compute_stats(
        self,
        data: Callable[[], list[dict]] | list[dict],
        path: StatCache | None = None,
    ) -> None:
        """Restore environment moments or estimate them from the supplied sample.

        Atom types may be absent from the sample. A requested query type
        requires observations in a read-only cache. Update mode repairs
        the query and atom groups independently.

        Parameters
        ----------
        data
            Sample rows or a lazy sampler of physical inputs.
        path
            Cache directory for this descriptor configuration.

        Raises
        ------
        FileNotFoundError
            If a read-only cache is missing its statistics group or any
            required dataset.
        ValueError
            If a read-only cache contains malformed moments or lacks
            query observations.
        """
        _collect_moments([(self, path)], data)

    def settings(self) -> dict[str, Any]:
        """Identify the sampled neighborhood and the radial transformation."""
        dscpt_type = "se_a" if self.last_dim == 4 else "se_r"
        settings = {
            "type": dscpt_type,
            "ntypes": self.descriptor.get_ntypes(),
            "rcut": self.descriptor.get_rcut(),
            "rcut_smth": self.descriptor.get_rcut_smth(),
            "nsel": self.descriptor.get_nsel(),
            "sel": self.descriptor.get_sel(),
            "mixed_types": self.descriptor.mixed_types(),
        }
        protection = self.descriptor.get_env_protection()
        if protection:
            settings["env_protection"] = protection
        if self.use_exp_switch:
            settings["use_exp_switch"] = True
        excluded = self.descriptor.emask.get_exclude_types()
        if excluded:
            settings["exclude_types"] = sorted(excluded)
        settings.update(self.selection.cache_key(self.descriptor))
        return settings

    def __call__(self) -> tuple[np.ndarray, np.ndarray]:
        """Repeat each type's radial and angular normalization across slots."""
        ntypes = self.descriptor.get_ntypes()
        shape = (ntypes, self.descriptor.get_nsel(), self.last_dim)
        mean = np.zeros(shape, dtype=np.float64)
        stddev = np.empty(shape, dtype=np.float64)
        for type_i in range(ntypes):
            radial = self.stats[f"r_{type_i}"]
            mean[type_i, :, 0] = radial.compute_avg()
            stddev[type_i, :, 0] = radial.compute_std()
            if self.last_dim == 4:
                # A common scale and zero offset preserve rotational symmetry.
                stddev[type_i, :, 1:] = self.stats[f"a_{type_i}"].compute_rms()
        return mean, stddev

    def apply(self, *, shared: bool) -> None:
        """Store the raw moments and update the descriptor's free buffers.

        Shared buffers retain their identity so tasks already linked to this
        descriptor see each subsequent contribution to the pooled statistics.
        """

        def update(target: Array, values: np.ndarray) -> Array:
            xp = array_api_compat.array_namespace(target)
            result = xp.asarray(
                values,
                dtype=target.dtype,
                device=array_api_compat.device(target),
                copy=None if shared else True,
            )
            if shared:
                target[...] = result
                return target
            return result

        descriptor = self.descriptor
        descriptor.stats = self.stats
        offset, scale = descriptor.get_stat_mean_and_stddev()
        mean, stddev = self()
        if not descriptor.set_davg_zero:
            offset = update(offset, mean)
        if not descriptor.set_stddev_constant:
            scale = update(scale, stddev)
        if not shared:
            descriptor.set_stat_mean_and_stddev(offset, scale)
