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
from deepmd.dpmodel.neighbor.env_mat import (
    EnvMat,
)
from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
)
from deepmd.dpmodel.neighbor.graph import (
    build_bounded_graph,
)
from deepmd.dpmodel.neighbor.graph.env import (
    raw_edge_env_mat,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    type_slots,
)
from deepmd.dpmodel.neighbor.nlist import (
    extend_input_and_build_neighbor_list,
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


def merge_descriptor_stats(
    base_class: Union["Descriptor", "DescriptorBlock"],
    link_class: Union["Descriptor", "DescriptorBlock"],
    model_prob: float,
) -> None:
    """Merge the statistics of every environment block in a shared descriptor."""
    merge_env_stat(base_class, link_class, model_prob)
    for attr in (
        "se_atten",
        "seat",
        "se_ttebd",
        "repinit",
        "repinit_three_body",
        "repformers",
        "repflows",
    ):
        if hasattr(base_class, attr) and hasattr(link_class, attr):
            merge_descriptor_stats(
                getattr(base_class, attr),
                getattr(link_class, attr),
                model_prob,
            )
    if hasattr(base_class, "descrpt_list") and hasattr(link_class, "descrpt_list"):
        for base_item, link_item in zip(
            base_class.descrpt_list,
            link_class.descrpt_list,
            strict=True,
        ):
            merge_descriptor_stats(base_item, link_item, model_prob)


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

    # Parameter sharing observes the same independent constraints on the
    # offset and scale as the descriptor's own input statistics.
    offset, scale = base_obj.get_stat_mean_and_stddev()
    xp = array_api_compat.array_namespace(scale)
    device = array_api_compat.device(scale)
    if not base_obj.set_davg_zero:
        offset = xp.asarray(mean, dtype=offset.dtype, device=device)
    if not base_obj.set_stddev_constant:
        scale = xp.asarray(stddev, dtype=scale.dtype, device=device)
    base_obj.set_stat_mean_and_stddev(offset, scale)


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
    use_graph
        Use compact graph edges for a four-component environment. Both
        representations count all slots of every real center.
    """

    def __init__(
        self,
        descriptor: Union["Descriptor", "DescriptorBlock"],
        use_graph: bool = False,
    ) -> None:
        super().__init__()
        self.descriptor = descriptor
        self.last_dim = descriptor.ndescrpt // descriptor.nnei
        if use_graph and self.last_dim != 4:
            raise ValueError(
                "Graph statistics require a four-component environment matrix."
            )
        self.use_graph = use_graph

    def _dense_env_mat(
        self,
        coord: Array,
        atype: Array,
        box: Array | None,
        pair_excl: PairExcludeMask,
    ) -> tuple[Array, Array]:
        """Return one type and a full set of padded rows per center."""
        xp = array_api_compat.array_namespace(coord)
        coord_ext, atype_ext, _, nlist = extend_input_and_build_neighbor_list(
            coord,
            atype,
            self.descriptor.get_rcut(),
            self.descriptor.get_sel(),
            mixed_types=self.descriptor.mixed_types(),
            box=box,
            pair_excl=pair_excl,
        )
        env, _, _ = EnvMat(
            self.descriptor.get_rcut(),
            self.descriptor.get_rcut_smth(),
            protection=self.descriptor.get_env_protection(),
        ).call(coord_ext, atype_ext, nlist, radial_only=self.last_dim == 1)
        return xp.reshape(atype, (-1,)), xp.reshape(
            env, (-1, self.descriptor.get_nsel(), self.last_dim)
        )

    def _graph_env_mat(
        self,
        coord: Array,
        atype: Array,
        box: Array | None,
        pair_excl: PairExcludeMask,
    ) -> tuple[Array, Array]:
        """Return one center type and one environment row per occupied slot."""
        xp = array_api_compat.array_namespace(coord)
        # Sample using all-pairs distances. Rounding cell coordinates can
        # otherwise change the candidate set as the system size grows.
        graph = build_bounded_graph(
            coord,
            atype,
            box,
            self.descriptor.get_rcut(),
            self.descriptor.get_nsel(),
            edge_dtype=coord.dtype,
            method="dense",
            pair_excl=pair_excl,
        )
        types = xp.reshape(atype, (-1,))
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
        )
        return xp_take_rows(types, dst), env

    def iter(
        self, data: list[dict[str, Array | list[tuple[int, int]]]]
    ) -> Iterator[dict[str, StatItem]]:
        """Yield moments for each center type in each sampled system."""
        if self.last_dim not in (1, 4):
            raise ValueError(
                f"Expected 1 radial or 4 full components, got {self.last_dim}."
            )
        sample = self._graph_env_mat if self.use_graph else self._dense_env_mat
        nsel = self.descriptor.get_nsel()
        ntypes = self.descriptor.get_ntypes()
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
            types, env = sample(system["coord"], atype, system.get("box"), pair_excl)
            for type_i in range(ntypes):
                rows = xp_take_rows(env, xp.nonzero(types == type_i)[0])
                rows = xp.reshape(rows, (-1, self.last_dim))
                samples = {f"r_{type_i}": rows[:, :1]}
                if self.last_dim == 4:
                    samples[f"a_{type_i}"] = rows[:, 1:]
                # The dense rows include all vacancies. Compact rows omit
                # them, even for real centers with no neighbors at all.
                nslots = None
                if self.use_graph:
                    ncenters = int(xp.sum(xp.astype(atype == type_i, xp.int64)))
                    nslots = ncenters * nsel
                yield self.compute_stat(samples, nslots=nslots)

    def get_stat_keys(self) -> list[str]:
        """Get the dataset names required for a complete statistics cache."""
        components = ("r", "a") if self.last_dim == 4 else ("r",)
        return [
            f"{component}_{type_i}"
            for type_i in range(self.descriptor.get_ntypes())
            for component in components
        ]

    def get_hash(self) -> str:
        """Get the hash of the environment matrix.

        Returns
        -------
        str
            The hash of the environment matrix.
        """
        dscpt_type = "se_a" if self.last_dim == 4 else "se_r"
        settings = {
            "type": dscpt_type,
            "ntypes": self.descriptor.get_ntypes(),
            "rcut": round(self.descriptor.get_rcut(), 2),
            "rcut_smth": round(self.descriptor.rcut_smth, 2),
            "nsel": self.descriptor.get_nsel(),
            "sel": self.descriptor.get_sel(),
            "mixed_types": self.descriptor.mixed_types(),
        }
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
