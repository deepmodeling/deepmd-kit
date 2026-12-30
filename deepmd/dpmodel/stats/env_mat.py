# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Iterator,
    Sequence,
)
from typing import (
    TYPE_CHECKING,
    Union,
)

import array_api_compat
import numpy as np

from deepmd.common import (
    get_hash,
)
from deepmd.dpmodel.array_api import (
    Array,
    xp_take_rows,
)
from deepmd.dpmodel.math.safe_gradient import (
    safe_for_vector_norm,
)
from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    build_bounded_graph,
)
from deepmd.dpmodel.neighbor.graph.env import (
    raw_edge_env_mat,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    type_slots,
)
from deepmd.dpmodel.stats.environment import EnvMatStat as BaseEnvMatStat
from deepmd.dpmodel.stats.environment import (
    StatItem,
)
from deepmd.utils.path import (
    DPPath,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.descriptor import (
        Descriptor,
        DescriptorBlock,
    )


def pair_exclusion_stat_path(
    path: DPPath | None, pairs: Sequence[tuple[int, int]]
) -> DPPath | None:
    """Separate input statistics for children with different visible pairs."""
    if path is None or not pairs:
        return path
    excluded = sorted({tuple(sorted(pair)) for pair in pairs})
    return path / get_hash({"pair_exclude_types": excluded})


def merge_env_stat(
    base_obj: Union["Descriptor", "DescriptorBlock"],
    link_obj: Union["Descriptor", "DescriptorBlock"],
    model_prob: float = 1.0,
) -> None:
    """Merge descriptor env mat stats from link_obj into base_obj.

    Uses probability-weighted merging: merged = base_stats + link_stats * model_prob,
    where model_prob = link_prob / base_prob.
    Mutates base_obj.stats for chaining (3+ models).

    Parameters
    ----------
    base_obj : Descriptor or DescriptorBlock
        The base descriptor whose stats will be updated.
    link_obj : Descriptor or DescriptorBlock
        The linked descriptor whose stats will be merged in.
    model_prob : float
        The probability weight ratio (link_prob / base_prob).
    """
    if (
        getattr(base_obj, "stats", None) is None
        or getattr(link_obj, "stats", None) is None
    ):
        return
    if base_obj.set_stddev_constant and base_obj.set_davg_zero:
        return

    merged = EnvMatStatSe(base_obj)
    merged.stats = {
        key: item + link_obj.stats[key] * model_prob
        for key, item in base_obj.stats.items()
    }
    mean, stddev = merged()
    base_obj.stats = merged.stats

    # Earlier tasks already reference these buffers. Every merge updates
    # their contents in place, respecting the independent offset and scale
    # constraints of the descriptor.
    offset, scale = base_obj.get_stat_mean_and_stddev()
    xp = array_api_compat.array_namespace(scale)
    device = array_api_compat.device(scale)
    if not base_obj.set_davg_zero:
        offset[...] = xp.asarray(mean, dtype=offset.dtype, device=device)
    if not base_obj.set_stddev_constant:
        scale[...] = xp.asarray(stddev, dtype=scale.dtype, device=device)


class EnvMatStat(BaseEnvMatStat):
    r"""Environment statistics estimating :math:`\mu=\langle R\rangle` and scale."""

    def compute_stat(
        self, env_mat: dict[str, Array], *, nslots: int | None = None
    ) -> dict[str, StatItem]:
        """Compute component moments, including implicit zero rows in the count.

        Parameters
        ----------
        env_mat
            Radial and angular samples with shape (n_edges, n_components).
        nslots
            Total number of slots for these centers, including vacant and
            excluded slots. By default every slot has an explicit row.
        """
        stats = {}
        for key, values in env_mat.items():
            xp = array_api_compat.array_namespace(values)
            count = (
                array_api_compat.size(values)
                if nslots is None
                else nslots * values.shape[1]
            )
            stats[key] = StatItem(
                number=count,
                sum=float(xp.sum(values)),
                squared_sum=float(xp.sum(xp.square(values))),
            )
        return stats


class EnvMatStatSe(EnvMatStat):
    """Sample radial and angular statistics on a descriptor's bounded neighborhood.

    Each block samples its own cutoff and neighbor quota, including blocks
    whose forward pass uses all neighbors within the cutoff.

    Parameters
    ----------
    descriptor
        Descriptor or block that defines the sampling neighborhood.
    """

    def __init__(self, descriptor: Union["Descriptor", "DescriptorBlock"]) -> None:
        super().__init__()
        self.descriptor = descriptor
        self.last_dim = descriptor.ndescrpt // descriptor.nnei

    def _sample_graph(
        self,
        coord: Array,
        atype: Array,
        box: Array | None,
        pair_excl: PairExcludeMask,
        n_sources: int | None,
        site_offsets: Array | None,
    ) -> tuple[NeighborGraph, Array]:
        """Build the descriptor's bounded neighborhood and flat center types."""
        xp = array_api_compat.array_namespace(coord)
        # Sample using all-pairs distances. Rounding cell coordinates can
        # otherwise change the candidate set as the system size grows.
        if site_offsets is not None:
            from deepmd.dpmodel.model.spin_graph import (
                build_site_graph,
            )

            # An image of a virtual site has its owner's lattice rank.
            # Wrapping the two sites independently changes cutoff ties.
            dtype = xp.result_type(coord, site_offsets)
            return build_site_graph(
                coord,
                atype,
                site_offsets,
                self.descriptor.get_ntypes() // 2,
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
            n_sources=n_sources,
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
        )
        return xp_take_rows(types, dst), env

    def iter(
        self,
        data: list[dict[str, Array | list[tuple[int, int]] | int]],
        *,
        center_type: int | None = None,
    ) -> Iterator[dict[str, StatItem]]:
        """Yield moments for each center type in each sampled system."""
        if self.last_dim not in (1, 4):
            raise ValueError(
                f"Expected 1 radial or 4 full components, got {self.last_dim}."
            )
        nsel = self.descriptor.get_nsel()
        ntypes = self.descriptor.get_ntypes()
        centers = range(ntypes) if center_type is None else (center_type,)
        for system in data:
            atype = system["atype"]
            xp = array_api_compat.array_namespace(atype)
            # Both exclusions zero the raw samples after distance selection.
            # For a given center they exclude an entire neighbor species, so
            # the per-species quotas cannot refill the excluded slots.
            pair_excl = self.descriptor.emask
            excluded = system.get("pair_exclude_types", ())
            if len(excluded):
                pair_excl = PairExcludeMask(
                    ntypes, [*pair_excl.get_exclude_types(), *excluded]
                )
            graph, atype = self._sample_graph(
                system["coord"],
                atype,
                system.get("box"),
                pair_excl,
                system.get("n_sources"),
                system.get("site_offsets"),
            )
            types, env = self._sample_env_mat(graph, atype)
            # Each center, including an isolated site, contributes its full
            # quota. Negative padding types contribute neither rows nor counts.
            for type_i in centers:
                ncenters = int(xp.sum(xp.astype(atype == type_i, xp.int64)))
                rows = xp_take_rows(env, xp.nonzero(types == type_i)[0])
                samples = {f"r_{type_i}": rows[:, :1]}
                if self.last_dim == 4:
                    samples[f"a_{type_i}"] = rows[:, 1:]
                yield self.compute_stat(samples, nslots=ncenters * nsel)

    def get_stat_keys(self, center_type: int | None = None) -> list[str]:
        """Get the dataset names for one center type or all types."""
        ntypes = self.descriptor.get_ntypes()
        centers = range(ntypes) if center_type is None else (center_type,)
        components = ("r", "a") if self.last_dim == 4 else ("r",)
        return [
            f"{component}_{type_i}" for type_i in centers for component in components
        ]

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
        excluded = self.descriptor.emask.get_exclude_types()
        if excluded:
            settings["exclude_types"] = sorted(excluded)
        return get_hash(settings)

    def __call__(self) -> tuple[Array, Array]:
        avgs = self.get_avg()
        stds = self.get_std()

        all_davg = []
        all_dstd = []

        for type_i in range(self.descriptor.get_ntypes()):
            if self.last_dim == 4:
                davgunit = [[avgs[f"r_{type_i}"], 0, 0, 0]]
                dstdunit = [
                    [
                        stds[f"r_{type_i}"],
                        stds[f"a_{type_i}"],
                        stds[f"a_{type_i}"],
                        stds[f"a_{type_i}"],
                    ]
                ]
            elif self.last_dim == 1:
                davgunit = [[avgs[f"r_{type_i}"]]]
                dstdunit = [
                    [
                        stds[f"r_{type_i}"],
                    ]
                ]
            davg = np.tile(davgunit, [self.descriptor.get_nsel(), 1])
            dstd = np.tile(dstdunit, [self.descriptor.get_nsel(), 1])
            all_davg.append(davg)
            all_dstd.append(dstd)

        mean = np.stack(all_davg)
        stddev = np.stack(all_dstd)
        return mean, stddev
