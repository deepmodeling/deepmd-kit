# SPDX-License-Identifier: LGPL-3.0-or-later
r"""Limit extrapolation of a learned energy below the data edge of each type pair.

A bridged model adds an analytical pair repulsion to a learned energy. For
each type pair, bin the per-frame minima below the covalent distance in
intervals of 10⁻⁶ Å. Keep the smallest value in each of the K lowest
occupied bins. The data edge e is the last retained value, or the covalent
distance if fewer than K bins are occupied. The edge is at least one bin
width. The learned term reads the separation

.. math::

   \tilde r=\begin{cases}r, & r\ge e,\\[2pt]
   \dfrac{1+a}{2}\,e+(1-a)\,e\,S(t), & r<e,\end{cases}\qquad
   t=\operatorname{clip}\!\left(\frac{r-a\,e}{(1-a)\,e},\,0,\,1\right),

with :math:`S(t)=7t^5-14t^6+10t^7-\tfrac52t^8`, the antiderivative of the
septic smootherstep :math:`h(t)=35t^4-84t^5+70t^6-20t^7`. Hence
:math:`d\tilde r/dr=h(t)`: one at the edge, zero at and below :math:`a\,e`, and
never above one in between, so :math:`\tilde r` is a non-decreasing C⁴ function
of :math:`r` that is frozen at :math:`(1+a)\,e/2` for every closer pair. Below
the edge the learned part therefore only ever reads separations between
:math:`(1+a)\,e/2` and :math:`e`, and the analytical term alone carries the
repulsion of a closer pair. The directions of the bonds are read unchanged.

The cumulative contact record is updated before evaluating each training
batch. A bin may contain contacts from several frames. Rounding can move
a recomputed contact across a bin boundary.
"""

from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import array_api_compat
import numpy as np
import torch

from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.elements.radii import (
    covalent_radii_from_type_map,
)
from deepmd.dpmodel.nn.state.module import (
    Module,
    set_buffer,
)
from deepmd.dpmodel.options.model.short_range import (
    CONTACT_RESOLUTION,
    DEFAULT_CLAMP,
    DEFAULT_SUPPORT,
    clamp_fraction,
    contact_support,
)
from deepmd.tensors.array_api import (
    Array,
    to_numpy_array,
    xp_asarray_nodetach,
    xp_check_all,
    xp_take_along_axis,
)
from deepmd.tensors.segments import (
    segment_max,
)

#: Edge of every pair that involves the padding type, in Å. Such edges are
#: masked wherever they occur; a positive value keeps their profile finite.
PADDING_EDGE = 1.0


#: Float64 multiplication defines bin membership for every device.
CONTACT_BIN_SCALE = 1.0 / CONTACT_RESOLUTION


def _row_order(xp: Any, rows: Array, values: Array) -> Array:
    """Order entries by row and, within a row, by ascending value."""
    order = xp.argsort(values, stable=True)
    return xp.take(order, xp.argsort(xp.take(rows, order), stable=True))


def _distinct_slots(
    values: Array, independent: Array, rows: Array | None = None
) -> Array:
    """Mask duplicates in sorted rows with independent copies ordered first."""
    xp = array_api_compat.array_namespace(values)
    bins = xp.floor(values * CONTACT_BIN_SCALE)
    repeated = (bins[..., 1:] == bins[..., :-1]) & (
        ~independent[..., 1:] | (values[..., 1:] == values[..., :-1])
    )
    if rows is not None:
        repeated = repeated & (rows[1:] == rows[:-1])
    repeated = xp.concat([xp.zeros_like(independent[..., :1]), repeated], axis=-1)
    return xp.where(repeated, xp.full_like(values, xp.inf), values)


def _smallest_distinct(
    records: Array,
    batch: tuple[Array, Array] | None = None,
) -> Array:
    """Merge rank records or a single record and sparse per-frame minima.

    Observations in the same bin compete for one slot. A checkpoint can
    contain distinct occupied slots in a single bin due to rounding at a
    bin boundary. Retain such slots across observations and rank merges
    until displaced by smaller contacts.
    """
    xp = array_api_compat.array_namespace(records)
    stride, _, count = records.shape[-3:]
    bins = xp.floor(records * CONTACT_BIN_SCALE)
    independent = xp.concat(
        [
            xp.zeros_like(records[..., :1], dtype=xp.bool),
            (bins[..., 1:] == bins[..., :-1]) & (records[..., 1:] != records[..., :-1]),
        ],
        axis=-1,
    )
    if batch is None:
        # Keep each pair's ranks and slots together. An equal value may be
        # independent on just one rank. Give that copy priority in the stable
        # distance sort so the slot survives regardless of rank order.
        def by_pair(array: Array) -> Array:
            return xp.reshape(
                xp.permute_dims(array, (1, 2, 0, 3)), (stride, stride, -1)
            )

        values, independent = by_pair(records), by_pair(independent)
        priority = xp.argsort(xp.astype(~independent, xp.int32), axis=-1)
        distances = xp_take_along_axis(values, priority, axis=-1)
        order = xp.argsort(distances, axis=-1, stable=True)
        ordered = xp_take_along_axis(distances, order, axis=-1)
        indices = xp_take_along_axis(priority, order, axis=-1)
        flags = xp_take_along_axis(independent, indices, axis=-1)
        return xp.sort(_distinct_slots(ordered, flags), axis=-1)[..., :count]

    # A single record already precedes equal observations in the stable sort.
    device = array_api_compat.device(records)
    n_rows = stride * stride
    row_ids = xp.arange(n_rows, dtype=xp.int64, device=device)
    rows = xp.concat([xp.repeat(row_ids, count), batch[0]])
    values = xp.concat([xp.reshape(records, (-1,)), batch[1]])
    flags = xp.concat(
        [xp.reshape(independent, (-1,)), xp.zeros_like(batch[1], dtype=xp.bool)]
    )
    order = _row_order(xp, rows, values)
    rows = xp.take(rows, order)
    values = _distinct_slots(xp.take(values, order), xp.take(flags, order), rows)
    first = xp.searchsorted(rows, row_ids)
    slots = first[:, None] + xp.arange(count, dtype=first.dtype, device=device)
    order = _row_order(xp, rows, values)
    selected = xp.take(order, xp.reshape(slots, (-1,)))
    return xp.reshape(xp.take(values, selected), (stride, stride, count))


def contact_separation(
    distance: Array, edge: Array, inner: float
) -> tuple[Array, Array]:
    """Return clamped distances and a mask for the identity region.

    Distances and pair-specific edges have the same shape and units in Å.
    The fraction inner defines where the clamped distance becomes constant.
    """
    xp = array_api_compat.array_namespace(distance)
    width = (1.0 - inner) * edge
    t = xp.clip((distance - inner * edge) / width, 0.0, 1.0)
    t2 = t * t
    # S(t) = 7 t^5 - 14 t^6 + 10 t^7 - 2.5 t^8 in Horner form, S(1) = 1/2.
    rise = t2 * t2 * t * (7.0 + t * (-14.0 + t * (10.0 - 2.5 * t)))
    frozen = 0.5 * (1.0 + inner) * edge + width * rise
    # Both branches agree in value and in four derivatives at the edge, so
    # the selection keeps the read separation C⁴ there.
    identity = distance >= edge
    return xp.where(identity, distance, frozen), identity


class ContactClamp(Module):
    r"""Freeze the pair separations a learned model reads below its data edges.

    Parameters
    ----------
    type_map : list[str]
        Element symbols of the types; the index is the ``atype`` value.
    inner : float
        Fraction :math:`a` of the data edge at and below which the read
        separation is frozen, with ``0 < inner < 1``.
    support : int
        Number of occupied distance bins needed to set a data edge.

    Raises
    ------
    ValueError
        If ``inner`` lies outside ``(0, 1)``, ``support`` is below one or a
        type is not an element.
    """

    frozen: bool = False
    start: Array
    edges: Array
    contacts: Array

    def __init__(
        self,
        type_map: list[str],
        inner: float = DEFAULT_CLAMP,
        support: int = DEFAULT_SUPPORT,
    ) -> None:
        super().__init__()
        self.inner = clamp_fraction(inner)
        self.support = contact_support(support)
        self.type_map = list(type_map)
        self.ntypes = len(self.type_map)
        start = self.initial_edges(self.type_map)
        # Only the covalent start can be reconstructed from the type map.
        set_buffer(self, "start", start, persistent=False)
        set_buffer(self, "edges", start.copy())
        contacts = np.full((*start.shape, self.support), np.inf, dtype=np.float64)
        set_buffer(self, "contacts", contacts)

    def remap_types(self, indices: list[int]) -> None:
        """Select both type axes of every pair table, preserving the padding type.

        Parameters
        ----------
        indices
            Source type indices in target order, excluding the padding type.
        """
        xp = array_api_compat.array_namespace(self.start)
        rows = xp.asarray(
            [*indices, self.ntypes],
            dtype=xp.int64,
            device=array_api_compat.device(self.start),
        )

        def select(table: Array) -> Array:
            return xp.take(xp.take(table, rows, axis=0), rows, axis=1)

        set_buffer(self, "start", select(self.start), persistent=False)
        set_buffer(self, "edges", select(self.edges))
        set_buffer(self, "contacts", select(self.contacts))
        self.type_map = [self.type_map[i] for i in indices]
        self.ntypes = len(indices)

    def check_cutoff(self, rcut: float) -> None:
        """Require every initial contact edge to lie inside the cutoff in Å."""
        largest = 2.0 * float(np.max(covalent_radii_from_type_map(self.type_map)))
        if largest >= rcut:
            raise ValueError(
                f"The largest contact edge is {largest:.3f} Å, at or beyond "
                f"the smallest block cutoff {rcut} Å; enlarge `rcut`."
            )

    @staticmethod
    def initial_edges(type_map: list[str]) -> np.ndarray:
        """Tabulate the fixed covalent distance scale of each ordered pair.

        Parameters
        ----------
        type_map : list[str]
            Element symbols of the types.

        Returns
        -------
        np.ndarray
            Edges with shape ``(T + 1, T + 1)`` in Å, in float64: the covalent
            bond length of every pair of real types, :data:`PADDING_EDGE` on the
            row and column of the padding type ``T``.
        """
        radius = covalent_radii_from_type_map(type_map)
        ntypes = radius.shape[0]
        edges = np.full((ntypes + 1, ntypes + 1), PADDING_EDGE, dtype=np.float64)
        edges[:ntypes, :ntypes] = radius[:, None] + radius[None, :]
        return edges

    def pair_index(self, center_type: Array, neighbor_type: Array) -> Array:
        """Flat index ``center * (T + 1) + neighbor`` of every edge's type pair.

        Types outside ``[0, T)``, the padding conventions of the different
        neighbor graphs, address the padding row.

        Parameters
        ----------
        center_type : Array
            Type of the center atom of every edge, with shape (E,).
        neighbor_type : Array
            Type of the neighbor atom of every edge, with shape (E,).

        Returns
        -------
        Array
            Pair indices with shape (E,) in int64.
        """
        xp = array_api_compat.array_namespace(center_type)
        ntypes = self.ntypes
        stride = ntypes + 1

        def row(types: Array) -> Array:
            types = xp.astype(types, xp.int64)
            valid = (types >= 0) & (types < ntypes)
            return xp.where(valid, types, xp.full_like(types, ntypes))

        return row(center_type) * stride + row(neighbor_type)

    def call(self, distance: Array, center_type: Array, neighbor_type: Array) -> Array:
        """Map pair separations to the separations the learned part reads.

        Parameters
        ----------
        distance : Array
            Pair separations with shape (E,) or (E, 1) in Å.
        center_type : Array
            Type of the center atom of every edge, with shape (E,).
        neighbor_type : Array
            Type of the neighbor atom of every edge, with shape (E,).

        Returns
        -------
        Array
            Read separations with the shape and dtype of ``distance``.
        """
        read, _ = self.read_with_identity_mask(distance, center_type, neighbor_type)
        return read

    def read_with_identity_mask(
        self, distance: Array, center_type: Array, neighbor_type: Array
    ) -> tuple[Array, Array]:
        """Return the read separation and the mask of bonds at or above the edge."""
        xp = array_api_compat.array_namespace(distance)
        table = xp_asarray_nodetach(
            xp,
            self.edges,
            dtype=distance.dtype,
            device=distance.device,
        )
        edge = xp.take(
            xp.reshape(table, (-1,)), self.pair_index(center_type, neighbor_type)
        )
        edge = xp.reshape(edge, distance.shape)
        return contact_separation(distance, edge, self.inner)

    def edges_of(self, contacts: Array) -> Array:
        """Data edges of a contact record.

        Parameters
        ----------
        contacts : Array
            Record with shape ``(T + 1, T + 1, K)`` in Å, in float64.

        Returns
        -------
        Array
            Edges with shape ``(T + 1, T + 1)`` in Å: the ``K``-th recorded
            contact of every pair, capped at its covalent start and floored at
            :data:`CONTACT_RESOLUTION`, so that the ramp of a coincident contact
            keeps a positive width and the profile a finite derivative.
        """
        xp = array_api_compat.array_namespace(contacts)
        start = xp_asarray_nodetach(
            xp, self.start, dtype=xp.float64, device=array_api_compat.device(contacts)
        )
        edge = xp.minimum(start, contacts[..., self.support - 1])
        return xp.clip(edge, CONTACT_RESOLUTION)

    def merged(self, records: Array) -> Array:
        """Merge contact records, such as those of the ranks of a training.

        Parameters
        ----------
        records : Array
            Records with shape ``(R, T + 1, T + 1, K)`` in Å, in float64.

        Returns
        -------
        Array
            The record of all of them with shape ``(T + 1, T + 1, K)``: the
            ``K`` smallest distinct contacts of every pair.
        """
        return _smallest_distinct(records)

    def observed(
        self,
        distance: Array,
        center_type: Array,
        neighbor_type: Array,
        mask: Array,
        frame: Array,
    ) -> Array:
        """Return the contact record extended by the contacts of a batch.

        Parameters
        ----------
        distance : Array
            Pair separations of the batch with shape (E,) or (E, 1) in Å.
        center_type : Array
            Type of the center atom of every edge, with shape (E,).
        neighbor_type : Array
            Type of the neighbor atom of every edge, with shape (E,).
        mask : Array
            Whether each edge is a real pair, with shape (E,).
        frame : Array
            Training frame of every edge with shape (E,); frames are told apart
            within the batch only.

        Returns
        -------
        Array
            Record with shape ``(T + 1, T + 1, K)`` in Å, in float64 and in the
            namespace of ``distance``, symmetric in the two types.
        """
        xp = array_api_compat.array_namespace(distance)
        device = array_api_compat.device(distance)
        stride = self.ntypes + 1
        pair = self.pair_index(center_type, neighbor_type)
        start = xp.reshape(
            xp_asarray_nodetach(xp, self.start, dtype=xp.float64, device=device),
            (-1,),
        )
        separation = xp.astype(xp.reshape(distance, (-1,)), xp.float64)
        # Pairs of the padding type keep their fixed edge, and a contact at or
        # beyond the covalent start never sets an edge.
        keep = (
            xp.astype(xp.reshape(mask, (-1,)), xp.bool)
            & (pair // stride < self.ntypes)
            & (pair % stride < self.ntypes)
            & (separation >= 0)
            & (separation < xp.take(start, pair))
        )
        index = xp.nonzero(keep)[0]
        pair = xp.take(pair, index)
        separation = xp.take(separation, index)
        frame = xp.astype(xp.take(xp.reshape(frame, (-1,)), index), xp.int64)
        # Group the shortest contacts by frame and unordered pair. Sorting
        # the columns separately avoids overflow for sparse int64 frame IDs.
        pair = xp.minimum(pair, (pair % stride) * stride + pair // stride)
        order = _row_order(xp, frame, pair)
        frame, pair = xp.take(frame, order), xp.take(pair, order)
        changed = (frame[1:] != frame[:-1]) | (pair[1:] != pair[:-1])
        first = xp.concat([xp.ones_like(pair[:1], dtype=xp.bool), changed])
        group = xp.cumulative_sum(xp.astype(first, xp.int64)) - 1
        pair = xp.take(pair, xp.nonzero(first)[0])
        shortest = -segment_max(-xp.take(separation, order), group, pair.shape[0])

        # Both orders of a pair receive the same per-frame minimum.
        pair = xp.concat([pair, (pair % stride) * stride + pair // stride])
        shortest = xp.concat([shortest, shortest])
        record = xp_asarray_nodetach(xp, self.contacts, dtype=xp.float64, device=device)
        return _smallest_distinct(record, (pair, shortest))

    @torch.no_grad()
    def observe(
        self,
        distance: Array,
        center_type: Array,
        neighbor_type: Array,
        mask: Array,
        frame: Array,
        *,
        record: Callable | None = None,
    ) -> None:
        """Store the cumulative record from :meth:`observed` and recompute the edges."""
        if self.frozen:
            return
        if record is not None:
            contacts = record(self, distance, center_type, neighbor_type, mask, frame)
            if contacts is not None:
                self.adopt(contacts)
                return
        self.adopt(self.observed(distance, center_type, neighbor_type, mask, frame))

    @torch.no_grad()
    def observe_edges(
        self,
        edge_vec: Array,
        edge_index: Array,
        atype: Array,
        edge_mask: Array,
        node_frame: Array,
        *,
        nframes: int | None = None,
        record: Callable | None = None,
    ) -> None:
        """Record the contacts of a training graph and update the edges.

        Parameters
        ----------
        edge_vec : Array
            Edge vectors with shape (E, 3) in Å.
        edge_index : Array
            ``[source, destination]`` node indices with shape (2, E); the
            destination is the center of the edge.
        atype : Array
            Types of the nodes with shape (N,).
        edge_mask : Array
            Whether each edge is a real pair, with shape (E,).
        node_frame : Array
            Training frame of every node with shape (N,).
        nframes : int, optional
            Upper bound for zero-based frame indices in a training graph.
            Omit for arbitrary frame identifiers. Accelerated implementations
            can use the bound to size their workspace.
        record
            Optional graph reduction for this invocation.
        """
        if self.frozen:
            return
        if record is not None:
            contacts = record(
                self, edge_vec, edge_index, atype, edge_mask, node_frame, nframes
            )
            if contacts is not None:
                self.adopt(contacts)
                return
        xp = array_api_compat.array_namespace(edge_vec)
        frame = xp.take(node_frame, edge_index[1, :], axis=0)
        if nframes is not None:
            if nframes < 0:
                raise ValueError(f"Expected a nonnegative frame count, got {nframes}.")
            if xp.any(edge_mask & ((frame < 0) | (frame >= nframes))):
                raise ValueError(f"Expected active center frames in [0, {nframes}).")
        # Match the two-lane CUDA reduction for a three-component row.
        # A different summation order can cross a contact bin boundary.
        squared = edge_vec * edge_vec
        distance = xp.sqrt(squared[:, 0] + squared[:, 2] + squared[:, 1])
        self.observe(
            distance,
            xp.take(atype, edge_index[1, :], axis=0),
            xp.take(atype, edge_index[0, :], axis=0),
            edge_mask,
            frame,
        )

    def serialize(self) -> dict[str, Any]:
        """Serialize the clamp, including its contact record and edges."""
        return {
            "@class": "ContactClamp",
            "@version": 2,
            "type_map": self.type_map,
            "inner": self.inner,
            "support": self.support,
            "@variables": {
                "edges": to_numpy_array(self.edges).astype(np.float64),
                "contacts": to_numpy_array(self.contacts).astype(np.float64),
            },
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> "ContactClamp":
        """Rebuild a clamp from :meth:`serialize` output.

        Parameters
        ----------
        data : dict
            The serialized clamp.

        Returns
        -------
        ContactClamp
            The clamp with its contact record and edges.
        """
        data = dict(data)
        check_version_compatibility(data.pop("@version", 1), 2, 2)
        data.pop("@class", None)
        variables = data.pop("@variables")
        clamp = cls(**data)
        clamp._load_variables(variables)
        return clamp

    def _check_record(self, edges: Array, contacts: Array) -> None:
        """Check both tables before binding them or resizing their support."""
        shape = tuple(self.start.shape)
        if edges.shape != shape:
            raise ValueError(
                f"Expected contact_clamp.edges with shape {shape}, got {edges.shape}."
            )
        if contacts.shape[:-1] != shape or not contacts.shape[-1]:
            raise ValueError(
                f"Expected contact_clamp.contacts with shape {shape} followed by "
                f"a positive support, got {contacts.shape}."
            )
        xp = array_api_compat.array_namespace(edges, contacts)
        xp_check_all(
            xp.isfinite(edges) & (edges > 0),
            "Expected finite, positive contact_clamp.edges in Å.",
        )
        # An empty slot stores positive infinity. Coincident sites have distance zero.
        xp_check_all(
            contacts >= 0,
            "Expected nonnegative contact_clamp.contacts in Å or +inf for empty slots.",
        )

    def _load_variables(self, variables: dict[str, Any]) -> None:
        """Restore both contact tables for the configured elements and support."""
        edges = np.asarray(variables.get("edges"), dtype=np.float64)
        contacts = np.asarray(variables.get("contacts"), dtype=np.float64)
        self._check_record(edges, contacts)
        if contacts.shape[-1] != self.support:
            raise ValueError(
                f"Expected contact_clamp.contacts with support {self.support}, "
                f"got {contacts.shape[-1]}."
            )
        set_buffer(self, "edges", edges)
        set_buffer(self, "contacts", contacts)

    @torch.no_grad()
    def adopt(self, contacts: torch.Tensor) -> None:
        """Take over a contact record and the edges it sets.

        Parameters
        ----------
        contacts : torch.Tensor
            Record with shape ``(T + 1, T + 1, K)`` in Å.
        """
        self.contacts.copy_(
            torch.as_tensor(
                contacts, device=self.contacts.device, dtype=self.contacts.dtype
            )
        )
        self.edges.copy_(self.edges_of(self.contacts).to(dtype=self.edges.dtype))

    def validate_state_dict(self, state_dict: dict, prefix: str) -> None:
        """Validate the entire optional contact record before a parent binds it."""
        # An unbridged source has neither tensor. The target retains its
        # initial clamp only when the entire record is absent.
        edges_key, contacts_key = prefix + "edges", prefix + "contacts"
        if (edges_key in state_dict) != (contacts_key in state_dict):
            missing_key = contacts_key if edges_key in state_dict else edges_key
            raise ValueError(
                f"Incomplete contact clamp state: missing {missing_key!r}."
            )
        if contacts_key in state_dict:
            self._check_record(state_dict[edges_key], state_dict[contacts_key])

    def _load_from_state_dict(
        self, state_dict: dict, prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        self.validate_state_dict(state_dict, prefix)
        edges_key, contacts_key = prefix + "edges", prefix + "contacts"
        # An assigned tensor outlives the caller's inference mode. Keep
        # synthesized records writable for subsequent ordinary copy loads.
        with torch.inference_mode(False):
            if contacts_key not in state_dict:
                state_dict[edges_key] = self.edges.detach().clone()
                state_dict[contacts_key] = self.contacts.detach().clone()
            # A record of another support, such as that of a model fine-tuned with
            # a different ``bridging_support``, keeps its smallest contacts: it is
            # cut to the K smallest or padded with unfilled slots, and the edges
            # follow from it.
            contacts = state_dict[contacts_key]
            if contacts.shape[-1] != self.support:
                kept = contacts[..., : self.support]
                missing = self.support - kept.shape[-1]
                if missing > 0:
                    padding = kept.new_full((*kept.shape[:-1], missing), float("inf"))
                    kept = torch.cat([kept, padding], dim=-1)
                state_dict[contacts_key] = kept
                state_dict[edges_key] = self.edges_of(kept.to(torch.float64)).to(
                    dtype=self.edges.dtype
                )
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
