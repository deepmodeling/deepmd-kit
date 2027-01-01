# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.composition.terms.learned import (
    DPAtomicModel,
)
from deepmd.dpmodel.composition.terms.linear import (
    LinearEnergyAtomicModel,
)
from deepmd.dpmodel.composition.terms.pairtab import (
    PairTabAtomicModel,
    neighbor_distances,
    pair_distances,
)
from deepmd.dpmodel.composition.terms.site import (
    BaseAtomicModel,
)
from deepmd.dpmodel.neighbor.environment.matrix import (
    compute_smooth_weight,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.options.model.short_range import (
    DEFAULT_SMIN_ALPHA,
)
from deepmd.tensors.array_api import (
    Array,
    xp_stop_gradient,
    xp_take_rows,
)
from deepmd.tensors.segments import (
    segment_max,
    segment_sum,
)


@BaseAtomicModel.register("zbl")
class DPZBLLinearEnergyAtomicModel(LinearEnergyAtomicModel):
    """Interpolate learned and tabulated pair energies by soft minimum distance.

    Parameters
    ----------
    dp_model
        Learned atomic energy.
    zbl_model
        Tabulated pair energy for short distances.
    sw_rmin
        Lower end of the switching interval in Å.
    sw_rmax
        Upper end of the switching interval in Å.
    type_map
        Element order shared by both contributions.
    smin_alpha
        Smoothing length in Å for the soft minimum neighbor distance.
    """

    _record_version = 2
    _unversioned_record = 1

    def __init__(
        self,
        dp_model: DPAtomicModel,
        zbl_model: PairTabAtomicModel,
        sw_rmin: float,
        sw_rmax: float,
        type_map: list[str],
        smin_alpha: float = DEFAULT_SMIN_ALPHA,
        **kwargs: Any,
    ) -> None:
        if not np.isfinite(smin_alpha) or smin_alpha <= 0:
            raise ValueError(
                f"smin_alpha must be finite and positive, got {smin_alpha}."
            )
        if not 0 <= sw_rmin < sw_rmax < np.inf:
            raise ValueError(
                f"Expected finite radii 0 <= sw_rmin < sw_rmax, got {sw_rmin} and {sw_rmax}."
            )
        super().__init__(models=[dp_model, zbl_model], type_map=type_map, **kwargs)

        self.sw_rmin = sw_rmin
        self.sw_rmax = sw_rmax
        self.smin_alpha = smin_alpha

    def serialize(self) -> dict:
        dd = super().serialize()
        dd.update(
            {
                "@class": "Model",
                "type": "zbl",
                "sw_rmin": self.sw_rmin,
                "sw_rmax": self.sw_rmax,
                "smin_alpha": self.smin_alpha,
            }
        )
        return dd

    @staticmethod
    def _child_arguments(models: list[BaseAtomicModel]) -> dict[str, Any]:
        learned, table = models
        return {"dp_model": learned, "zbl_model": table}

    @staticmethod
    def _resolve_weights(weights: str | list[float], count: int) -> None:
        """Keep the recorded weights as metadata. Geometry determines both fractions."""
        return None

    def _switch_index(self) -> int:
        """Use the wider child neighborhood, favoring the table for equal widths."""
        return 1 if self.models[1].get_nsel() >= self.models[0].get_nsel() else 0

    def _switch_distance(
        self, distance: Array, valid: Array, center: Array, n_centers: int
    ) -> Array:
        """Blend using the weighted distance relative to the nearest neighbor.

        With d = r - r_min, the soft minimum is r_min + sum(p * d),
        where p is proportional to exp(-d / alpha). Shifting both the logits
        and the mean preserves the derivative for gaps as small as one ULP.
        The choice of origin cancels algebraically and needs no gradient.
        """
        xp = array_api_compat.array_namespace(distance)
        negative = xp.where(valid, -xp_stop_gradient(distance), -xp.inf)
        nearest = -segment_max(negative, center, n_centers)
        occupied = nearest != xp.inf
        origin = xp.where(occupied, nearest, 0.0)
        delta = xp.where(valid, distance - xp_take_rows(origin, center), 0.0)
        weights = xp.where(valid, xp.exp(-delta / self.smin_alpha), 0.0)
        norm = segment_sum(weights, center, n_centers)
        moment = segment_sum(weights * delta, center, n_centers)
        sigma = origin + moment / xp.where(occupied, norm, 1.0)
        return xp.where(occupied, sigma, self.sw_rmax)

    def _switch_weights(self, sigma: Array) -> list[Array]:
        weight = compute_smooth_weight(sigma, self.sw_rmin, self.sw_rmax)[..., None]
        return [1 - weight, weight]

    def _graph_weights(self, inputs: list[tuple[NeighborGraph, Array]]) -> list[Array]:
        return self._switch_weights(self._graph_switch_distance(inputs))

    def _graph_switch_distance(
        self, inputs: list[tuple[NeighborGraph, Array]]
    ) -> Array:
        """Differentiate the switch through distances in coordinate precision."""
        graph, types = inputs[self._switch_index()]
        dst = graph.edge_index[1, :]
        vectors = graph.edge_vec
        if graph.selection is not None and graph.selection.displacements is not None:
            vectors = graph.selection.displacements
        return self._switch_distance(
            pair_distances(vectors), graph.edge_mask, dst, types.shape[0]
        )

    def _compute_weight(
        self,
        extended_coord: Array,
        extended_atype: Array,
        nlists_: list[Array],
    ) -> list[Array]:
        """Return the two interpolation weights with shape (nframes, nloc, 1)."""
        xp = array_api_compat.array_namespace(extended_coord, extended_atype)
        nlist = nlists_[self._switch_index()]
        nf, nloc, width = nlist.shape
        distance = neighbor_distances(
            extended_coord, xp.maximum(nlist, xp.zeros_like(nlist))
        )
        centers = xp.arange(
            nf * nloc, dtype=xp.int64, device=array_api_compat.device(nlist)
        )
        center = xp.broadcast_to(centers[:, None], (nf * nloc, width))
        sigma = self._switch_distance(
            xp.reshape(distance, (-1,)),
            xp.reshape(nlist >= 0, (-1,)),
            xp.reshape(center, (-1,)),
            nf * nloc,
        )
        return [xp.reshape(w, (nf, nloc, 1)) for w in self._switch_weights(sigma)]
