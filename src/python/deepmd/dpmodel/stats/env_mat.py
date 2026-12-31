# SPDX-License-Identifier: LGPL-3.0-or-later
"""Descriptor normalization from bounded neighborhoods."""

import logging
from collections.abc import (
    Callable,
    Sequence,
)
from typing import (
    TYPE_CHECKING,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.array_api import (
    Array,
    to_numpy_array,
    xp_add_at,
    xp_take_rows,
)
from deepmd.dpmodel.math.safe_gradient import (
    safe_for_vector_norm,
)
from deepmd.dpmodel.neighbor.env_mat import (
    raw_edge_env_mat,
)
from deepmd.dpmodel.neighbor.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    build_bounded_graph,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    type_slots,
)
from deepmd.dpmodel.neighbor.spin import (
    build_site_graph,
)
from deepmd.dpmodel.sharing import (
    merge_statistic,
)
from deepmd.dpmodel.stats import (
    StatItem,
    get_hash,
)
from deepmd.dpmodel.stats.cache import (
    load_required_items,
    save_items,
    valid_moments,
)
from deepmd.dpmodel.stats.samples import (
    StatSampler,
)
from deepmd.files.paths import (
    DPPath,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.descriptor.descriptor import (
        DescriptorOp,
    )

log = logging.getLogger(__name__)


def pair_exclusion_stat_path(
    path: DPPath | None, pairs: Sequence[tuple[int, int]]
) -> DPPath | None:
    """Separate input statistics for children with different visible pairs."""
    if path is None or not pairs:
        return path
    excluded = sorted({tuple(sorted(pair)) for pair in pairs})
    return path / get_hash({"pair_exclude_types": excluded})


def compute_env_stats(
    descriptor: "DescriptorOp",
    merged: Callable[[], list[dict]] | list[dict],
    path: DPPath | None = None,
) -> None:
    """Load or sample environment moments and set the free normalization terms.

    The descriptor retains the raw moments for pooling across training tasks.
    A fully prescribed normalization needs neither a cache nor a sample.
    """
    if descriptor.set_davg_zero and descriptor.set_stddev_constant:
        return
    stat = EnvMatStat(descriptor)
    if path is not None:
        path = path / stat.get_hash()
    stat.load_or_compute_stats(merged, path)
    stat.apply(shared=False)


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

    def __init__(self, descriptor: "DescriptorOp") -> None:
        self.stats: dict[str, StatItem] = {}
        self.descriptor = descriptor
        mean, _ = descriptor.get_stat_mean_and_stddev()
        self.last_dim = mean.shape[-1]
        if self.last_dim not in (1, 4):
            raise ValueError(
                f"Expected 1 radial or 4 full components, got {self.last_dim}."
            )
        self.use_exp_switch = bool(getattr(descriptor, "use_exp_switch", False))

    def _sample_graph(
        self, system: dict, pair_excl: PairExclusions
    ) -> tuple[NeighborGraph, Array]:
        """Build the descriptor's bounded neighborhood and flat center types."""
        coord = system["coord"]
        atype = system["atype"]
        box = system.get("box")
        xp = array_api_compat.array_namespace(coord)
        # Sample using all-pairs distances. Rounding cell coordinates can
        # otherwise change the candidate set as the system size grows.
        if (site_offsets := system.get("site_offsets")) is not None:
            # An image of a virtual site has its owner's lattice rank.
            # Wrapping the two sites independently changes cutoff ties.
            dtype = xp.result_type(coord, site_offsets)
            return build_site_graph(
                coord,
                atype,
                site_offsets,
                system["ntypes_real"],
                box=box,
                rcut=self.descriptor.get_rcut(),
                limit=self.descriptor.get_nsel(),
                pair_excl=pair_excl,
                coord_dtype=dtype,
                edge_dtype=dtype,
                method="dense",
            )
        graph = build_bounded_graph(
            coord,
            atype,
            box,
            self.descriptor.get_rcut(),
            self.descriptor.get_nsel(),
            edge_dtype=coord.dtype,
            method="dense",
            pair_excl=pair_excl,
            n_sources=system.get("n_sources"),
        )
        return graph, xp.reshape(atype, (-1,))

    def _sample_env_mat(
        self, graph: NeighborGraph, types: Array
    ) -> tuple[Array, Array]:
        """Return one center type and one environment row per occupied slot."""
        xp = array_api_compat.array_namespace(types)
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

    def _measure(
        self,
        data: list[dict],
        *,
        center_type: int | None = None,
    ) -> dict[str, StatItem]:
        """Pool sampled moments over all systems by center type."""
        if not data:
            raise ValueError("Environment statistics require at least one sample.")
        nsel = self.descriptor.get_nsel()
        ntypes = self.descriptor.get_ntypes()
        totals = np.zeros((ntypes, 1 + 2 * self.last_dim), dtype=np.float64)
        for system in data:
            # Both exclusions zero the raw samples after distance selection.
            # For a given center they exclude an entire neighbor species, so
            # the per-species quotas cannot refill the excluded slots.
            pair_excl = self.descriptor.emask
            excluded = system.get("pair_exclude_types", ())
            if len(excluded):
                pair_excl = PairExclusions(
                    ntypes, [*pair_excl.get_exclude_types(), *excluded]
                )
            graph, atype = self._sample_graph(system, pair_excl)
            types, env = self._sample_env_mat(graph, atype)
            totals += _slot_moments(atype, types, env, ntypes)

        moments = {}
        sums, squares = np.split(totals[:, 1:], 2, axis=1)
        centers = range(ntypes) if center_type is None else (center_type,)
        for i in centers:
            nslots = totals[i, 0] * nsel
            moments[f"r_{i}"] = StatItem(nslots, sums[i, 0], squares[i, 0])
            if self.last_dim == 4:
                moments[f"a_{i}"] = StatItem(
                    3 * nslots, sums[i, 1:].sum(), squares[i, 1:].sum()
                )
        return moments

    def _keys(self, center_type: int | None = None) -> list[str]:
        """Get the dataset names for one center type or all types."""
        ntypes = self.descriptor.get_ntypes()
        centers = range(ntypes) if center_type is None else (center_type,)
        components = ("r", "a") if self.last_dim == 4 else ("r",)
        return [
            f"{component}_{type_i}" for type_i in centers for component in components
        ]

    def _load_moments(self, path: DPPath) -> dict[str, StatItem] | None:
        """Reject a malformed observation before constructing any defaulted fields."""
        items = load_required_items(path, self._keys())
        if items is None:
            return None
        moments = {}
        for key, row in items.items():
            if valid_moments(row, ()):
                moments[key] = StatItem(*row)
            elif path.mode == "r":
                raise ValueError(
                    f"Invalid environment statistics {path / key}: expected finite "
                    "count, sum and squared sum with nonnegative count and squared "
                    "sum and an all-zero row for an absent type."
                )
            else:
                return None
        return moments

    def load_or_compute_stats(
        self,
        data: Callable[[], list[dict]] | list[dict],
        path: DPPath | None = None,
    ) -> None:
        """Restore environment moments or estimate them from the supplied sample.

        A complete group may contain empty rows for a query type. Recompute
        those rows together and retain the cached moments of the atom types.
        In read mode the computed rows remain in memory.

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
            If a read-only cache contains malformed moments.
        """
        if self.stats:
            raise ValueError("The statistics have already been computed.")
        center_type = None
        moments = self._load_moments(path) if path is not None else None
        if moments is not None:
            self.stats = moments
            log.info("Loaded environment statistics from %s.", path)
            # Only query centers require observations for every component.
            center_type = data.query_type if isinstance(data, StatSampler) else None
            if center_type is None or all(
                0 < self.stats[key].number < np.inf for key in self._keys(center_type)
            ):
                return

        sampled = data() if callable(data) else data
        measured = self._measure(sampled, center_type=center_type)
        self.stats.update(measured)
        if path is None:
            return
        if path.mode == "r":
            log.warning(
                "Query statistics for type %d were recomputed in memory because "
                "the statistics cache %s is read-only.",
                center_type,
                path,
            )
            return
        save_items(
            path,
            {
                key: np.array([item.number, item.sum, item.squared_sum])
                for key, item in measured.items()
            },
        )
        log.info("Saved environment statistics to %s.", path)

    def get_hash(self) -> str:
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
        return get_hash(settings)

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
                stddev[type_i, :, 1:] = self.stats[f"a_{type_i}"].compute_std()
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
