# SPDX-License-Identifier: LGPL-3.0-or-later
r"""Conditions that select and mix the weights of a mixture of experts (MoE).

An expert map (:mod:`deepmd.dpmodel.nn.experts.linear`) computes a row with
the weight

.. math::

    W + V_\mathrm{task} + U_{z} + \sum_k c_k A_k ,

where :math:`W` is shared, :math:`V_\mathrm{task}` is the task increment,
:math:`U_z` is the increment for element slot :math:`z`, and :math:`A_k`
are experts mixed by the router coefficients :math:`c_k`. The task, element
and frame state are independent of coordinates, preserving the smoothness
of the model.

Merging folds the task increment and the experts for a fixed scenario
into the shared weights. Element increments may be retained. Merge-aware
training (MAT) samples frames to evaluate without those increments.

Rows with the same element slot and frame state share their weights. Each
chunk uses one matrix. Grouping determines how many partially filled chunks
are required (:class:`RowLayout`).

:class:`ExpertComponent` combines the expert configuration
(:mod:`deepmd.dpmodel.nn.experts.configuration`) with the conditions of one forward
(:class:`ExpertCondition`). Its router (:class:`ConditionRouter`) supplies
coefficients for the routes of its units (:class:`UnitRoute`). A fixed
:class:`ExpertScenario` selects the terms to merge into the shared weights.
"""

from __future__ import (
    annotations,
)

import copy
import dataclasses
import logging
import math
from itertools import (
    chain,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import numpy as np
import torch

from deepmd.atomistic.charge_state import (
    validate_charge_state,
)
from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
    get_xp_precision,
    precision_name,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.nn.experts.configuration import (
    element_names,
    element_slots,
    n_element_increments,
    normalize_moe,
)
from deepmd.dpmodel.nn.experts.linear import (
    ChunkWeights,
    ExpertWeights,
    chunk_weights,
    init_task_increments,
    is_expert_parameter,
    load_task_variables,
    pair_task_increments,
    task_variables,
)
from deepmd.dpmodel.nn.state.module import (
    parameter_list,
    set_buffer,
    set_parameter,
)
from deepmd.dpmodel.nn.state.parameters import (
    parameter,
    parameter_device,
    parameter_placement,
    restore_parameters,
    serialize_parameters,
)
from deepmd.tensors.array_api import (
    Array,
    to_numpy_array,
    xp_add_at,
    xp_asarray_nodetach,
    xp_hint_dynamic_size,
    xp_matmul,
    xp_sigmoid,
    xp_softmax,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Sequence,
    )

log = logging.getLogger(__name__)

# Rows of one chunk of a row layout (see :class:`RowLayout`). A larger chunk
# holds fewer copies of the weights and pads more rows per group. Rows grouped
# by element slot alone form few large groups; rows grouped by the state of
# their frame as well form many small ones.
SLOT_ROW_CHUNK = 64
STATE_ROW_CHUNK = 32
# A layout of at most this many element slots, slot 0 included, takes a shape
# that follows from the number of rows alone.
STATIC_GROUPS = 16
# Value of ``ExpertScenario.elements`` that keeps every element increment.
ALL_ELEMENTS = "all"


@dataclasses.dataclass(frozen=True)
class ExpertCondition:
    """Conditions of the frames of one forward.

    Attributes
    ----------
    node_frame : Array
        Frame of every node with shape (N,). A reference node of an isolated
        atom takes the frame it is the reference of.
    charge_spin : Array or None
        Charge and spin multiplicity of the frames with shape (nf, 2), the
        default state of the model where none is given; None for a model
        that takes no charge/spin condition or has no default.
    mat_draw : Array or None
        One uniform sample in [0, 1) per frame with shape (nf,), drawn by a
        training forward for the merge-aware training (MAT). A component
        with the MAT probability ``p`` evaluates the frames whose sample is
        below ``p`` without its element-specific weights, so components of
        equal ``p`` train the same frames merge-aware. None uses the
        element-specific weights in every frame.
    """

    node_frame: Array
    charge_spin: Array | None = None
    mat_draw: Array | None = None

    def element_keep(self, mat_prob: float) -> Array | None:
        """Whether every node uses element-specific weights, with shape (N,).

        None when every node does.
        """
        keep = element_frames(self.mat_draw, mat_prob)
        if keep is None:
            return None
        xp = array_api_compat.array_namespace(keep)
        return xp.take(xp.astype(keep, xp.int64), self.node_frame, axis=0)


def element_frames(draw: Array | None, mat_prob: float) -> Array | None:
    """Return the frames retaining element increments, or None for all frames."""
    return None if draw is None or not mat_prob else draw >= mat_prob


def node_slots(
    node_type: Array, element_slot: Array | None, keep: Array | None = None
) -> Array | None:
    """
    Element slot of every node.

    Parameters
    ----------
    node_type : Array
        Node types with shape (N,).
    element_slot : Array or None
        Slot of each type from :func:`~deepmd.dpmodel.nn.experts.configuration.element_slots`.
    keep : Array, optional
        Whether every node uses element-specific weights, with shape (N,).

    Returns
    -------
    Array or None
        The slots with shape (N,); None without element increments.
    """
    if element_slot is None:
        return None
    xp = array_api_compat.array_namespace(node_type)
    slot = xp.take(
        element_slot,
        xp.maximum(node_type, xp.zeros_like(node_type)),
        axis=0,
    )
    return slot if keep is None else slot * xp.astype(keep, slot.dtype)


def frame_states(charge_spin: Array) -> tuple[Array, Array]:
    """
    Index the distinct charge/spin states of the frames.

    Parameters
    ----------
    charge_spin : Array
        Charge and spin multiplicity of the frames with shape (nf, 2).

    Returns
    -------
    state : Array
        Index of the state of every frame with shape (nf,); frames of equal
        charge and spin multiplicity share an index, and the indices of the
        ``S`` distinct states are ``0, ..., S - 1``.
    state_frame : Array
        A frame of every state with shape (nf,); meaningful below ``S``.
    """
    xp = array_api_compat.array_namespace(charge_spin)
    device = array_api_compat.device(charge_spin)
    nf = charge_spin.shape[0]
    # === Step 1. Sort the frames by charge, then by spin multiplicity ===
    order = xp.argsort(charge_spin[:, 1], stable=True)
    order = xp.take(
        order, xp.argsort(xp.take(charge_spin[:, 0], order), stable=True), axis=0
    )
    ordered = xp.take(charge_spin, order, axis=0)
    # === Step 2. Number the runs of equal states ===
    # A frame opens a run when it is the first one or differs from the frame
    # before it. Every frame is compared with a gathered predecessor, the
    # first one with itself, so the comparison holds for any number of frames.
    rank = xp.arange(nf, dtype=xp.int64, device=device)
    before = xp.take(ordered, xp.maximum(rank - 1, xp.zeros_like(rank)), axis=0)
    first = xp.astype(
        xp.logical_or(rank == 0, xp.any(ordered != before, axis=-1)), xp.int64
    )
    run = xp.cumulative_sum(first) - 1
    zeros = xp.zeros((nf,), dtype=xp.int64, device=device)
    state = xp_add_at(zeros, order, run)
    state_frame = xp_add_at(xp.zeros_like(zeros), run, order * first)
    return state, state_frame


@dataclasses.dataclass(frozen=True)
class ExpertScenario:
    """Scenario that an MoE model is merged for.

    Attributes
    ----------
    charge_spin : list[float] or None
        Charge and spin multiplicity of the frames of the scenario; None takes
        the default state of the model.
    elements : tuple[str, ...] or str
        Elements that keep an increment of their own in the merged model, or
        :data:`ALL_ELEMENTS` for every element with one. The other elements
        use the weights shared by the elements, so the merged model computes
        what the model computes on systems of the kept elements; without
        any, the merged model has no MoE.
    """

    charge_spin: list[float] | None = None
    elements: tuple[str, ...] | str = ()

    def __post_init__(self) -> None:
        if self.charge_spin is not None:
            object.__setattr__(
                self, "charge_spin", validate_charge_state(self.charge_spin)
            )

    def with_frame_state(self, model: Any) -> ExpertScenario:
        """Resolve one common state for all consumers of a frame."""
        if self.charge_spin is not None:
            return self
        default = model.get_default_chg_spin()
        if default is None:
            raise ValueError(
                "Provide charge_spin as [charge, multiplicity] or set default_chg_spin."
            )
        return dataclasses.replace(self, charge_spin=default)


class _ExpertMerge:
    """Fold each component once for a single resolved scenario."""

    def __init__(self, scenario: ExpertScenario) -> None:
        self.scenario = scenario
        self._merged: dict[torch.nn.Module, torch.nn.Module] = {}

    def __call__(self, component: Any) -> Any:
        if component in self._merged:
            return self._merged[component]
        state = next(chain(component.parameters(), component.buffers()), None)
        device = state.device if state is not None else parameter_device()
        with parameter_placement(device):
            merge_children = getattr(component, "_merge_expert_children", None)
            merged = (
                merge_children(self)
                if merge_children is not None
                else component.merge_experts(self.scenario)
            )
        # Reconstructed modules default to training, including fixed leaves
        # inside a trainable descriptor. Preserve each surviving module's mode.
        for name, module in merged.named_modules():
            module.training = component.get_submodule(name).training
        self._merged[component] = merged
        return merged


def merged_elements(
    scenario: ExpertScenario, moe: dict[str, Any], type_map: list[str] | None
) -> tuple[list[str], list[int]]:
    """
    Elements of a component that keep their increment in a merge.

    Parameters
    ----------
    scenario : ExpertScenario
        The scenario of the merge.
    moe : dict
        The normalized expert configuration of the component.
    type_map : list[str] or None
        Element symbol of every atom type of the component.

    Returns
    -------
    kept : list[str]
        The kept elements in the order of their slots; empty for a component
        without element increments.
    slots : list[int]
        The slots of the kept elements.

    Raises
    ------
    ValueError
        If the elements of the component are not known by name, the scenario
        names an element that has no increment in a component with element
        increments, or it drops all increments with ``mat_prob=0``.

    Notes
    -----
    With ``mat_prob=0``, keeping only a subset of the configured elements
    emits a warning. All other elements use shared weights.
    """
    if moe["element"] is False:
        return [], []
    owned = element_names(moe["element"], type_map)
    if owned is None:
        raise ValueError("merging element weights needs the `type_map` of the model")
    if scenario.elements == ALL_ELEMENTS:
        kept = owned
    else:
        missing = sorted(set(scenario.elements) - set(owned))
        if missing:
            raise ValueError(
                f"{missing} have no weights of their own to keep; the elements "
                f"with weights of their own are {owned}"
            )
        if not scenario.elements and not moe["mat_prob"]:
            raise ValueError(
                "With mat_prob=0, keep at least one element-specific increment "
                "when merging this component."
            )
        kept = [name for name in owned if name in scenario.elements]
        if len(kept) < len(owned) and not moe["mat_prob"]:
            log.warning(
                "With mat_prob=0, the merge keeps element-specific weights "
                "only for %s. Other elements use shared weights.",
                kept,
            )
    return kept, [owned.index(name) + 1 for name in kept]


def merged_moe(moe: dict[str, Any], kept: list[str]) -> dict[str, Any] | None:
    """
    Expert configuration of a merged component.

    Parameters
    ----------
    moe : dict
        The normalized expert configuration of the component.
    kept : list[str]
        The elements that keep their increment (see :func:`merged_elements`).

    Returns
    -------
    dict or None
        The configuration with the kept elements and no router; None when no
        element is kept, which is the plain component.
    """
    return {**moe, "n_experts": 0, "element": list(kept)} if kept else None


@dataclasses.dataclass(frozen=True)
class RowLayout:
    """Rows grouped into chunks of equal size that share their weights.

    Each group fills consecutive chunks of ``chunk`` rows. A batched
    product uses one weight matrix per chunk. Grouping determines how many
    partially filled chunks are required. Unfilled positions repeat a row
    whose extra outputs are discarded.

    Every nonempty chunk contains at least one of the ``N`` rows. Each
    group wastes at most ``chunk - 1`` rows of its last chunk. The smaller
    of these two bounds gives a static capacity independent of the data,
    so an exported graph can plan memory for a small number of groups.
    A dynamic layout holds exactly the chunks in use.

    Attributes
    ----------
    position : Array
        Row of the layout that every row fills, with shape (N,).
    source : Array
        Row that fills every row of the layout, with shape
        (n_chunks * chunk,).
    chunk_group : Array
        Group of every chunk with shape (n_chunks,).
    chunk : int
        Number of rows of a chunk.
    """

    position: Array
    source: Array
    chunk_group: Array
    chunk: int

    @classmethod
    def build(
        cls, group: Array, n_groups: int, *, chunk: int, static: bool
    ) -> RowLayout:
        """
        Lay out rows by their group.

        Parameters
        ----------
        group : Array
            Group of every row with shape (N,), in ``[0, n_groups)``.
        n_groups : int
            Number of groups.
        chunk : int
            Number of rows of a chunk.
        static : bool
            Whether the number of chunks follows from the number of rows
            alone.

        Returns
        -------
        RowLayout
            The layout of the rows.
        """
        xp = array_api_compat.array_namespace(group)
        device = array_api_compat.device(group)
        n_rows = group.shape[0]
        rows = xp.arange(n_rows, dtype=group.dtype, device=device)

        # === Step 1. Rows sorted by group ===
        # ``order`` lists the rows group by group; the rows of group ``g``
        # are the sorted rows ``[group_first[g], group_first[g] + counts[g])``.
        order = xp.argsort(group, stable=True)
        sorted_group = xp.take(group, order, axis=0)
        bounds = xp.searchsorted(
            sorted_group, xp.arange(n_groups + 1, dtype=group.dtype, device=device)
        )
        group_first = bounds[:-1]
        counts = bounds[1:] - group_first

        # === Step 2. Chunks of every group ===
        group_chunks = (counts + chunk - 1) // chunk
        chunk_end = xp.cumulative_sum(group_chunks)
        chunk_first = chunk_end - group_chunks
        if static:
            # Keep both bounds symbolic when exporting variable row counts.
            capacity = (n_rows + (chunk - 1) * n_groups) // chunk
            minimum = xp.sym_min if array_api_compat.is_torch_namespace(xp) else min
            chunks = xp.arange(
                minimum(n_rows, capacity), dtype=group.dtype, device=device
            )
        else:
            # Every chunk in use holds a row, so the rows bound their number.
            chunks = xp.nonzero(rows < chunk_end[-1])[0]
            xp_hint_dynamic_size(chunks)
        # Idle chunks repeat the last populated group. Every padded row
        # must use the weights of its own group. Evaluating unrelated rows
        # can overflow even when their output gradients are zero.
        chunk_group = xp.searchsorted(
            chunk_end, xp.minimum(chunks, chunk_end[-1] - 1), side="right"
        )

        # === Step 3. Rows of the layout ===
        # A row fills the layout row of its rank among the rows of its group.
        sorted_position = (
            xp.take(chunk_first, sorted_group, axis=0) * chunk
            + rows
            - xp.take(group_first, sorted_group, axis=0)
        )
        position = xp_add_at(xp.zeros_like(sorted_position), order, sorted_position)
        # A layout row is filled by the row of its rank in the group of its
        # chunk. Free rows repeat the first row of that group.
        rank = (chunks - xp.take(chunk_first, chunk_group, axis=0))[
            :, None
        ] * chunk + xp.arange(chunk, dtype=group.dtype, device=device)[None, :]
        sorted_row = xp.take(group_first, chunk_group, axis=0)[:, None] + xp.where(
            rank < xp.take(counts, chunk_group, axis=0)[:, None],
            rank,
            xp.zeros_like(rank),
        )
        source = xp.take(order, xp.reshape(sorted_row, (-1,)), axis=0)
        return cls(
            position=position, source=source, chunk_group=chunk_group, chunk=chunk
        )

    def to_chunks(self, x: Array) -> Array:
        """Rows (N, ...) into the rows (n_chunks * chunk, ...) of the layout."""
        xp = array_api_compat.array_namespace(x)
        return xp.take(x, self.source, axis=0)

    def from_chunks(self, x: Array) -> Array:
        """Rows (n_chunks * chunk, ...) of the layout back into rows (N, ...)."""
        xp = array_api_compat.array_namespace(x)
        return xp.take(x, self.position, axis=0)


def layout_rows(
    slot: Array | None,
    n_slots: int,
    state: Array | None = None,
    n_states: int = 1,
) -> tuple[RowLayout | None, Array | None, Array | None]:
    """
    Lay out rows by the conditions that select their weights.

    Rows of one element slot share their weights, and under a router that
    reads the state of the frames, rows of one element slot in frames of one
    state do.

    Parameters
    ----------
    slot : Array or None
        Element slot of every row with shape (N,), in ``[0, n_slots)``; None
        when the weights do not depend on the element.
    n_slots : int
        Number of element slots.
    state : Array or None
        State of the frame of every row with shape (N,), in
        ``[0, n_states)``; None when the weights do not depend on the frame.
    n_states : int
        Number of states.

    Returns
    -------
    layout : RowLayout or None
        The layout of the rows; None when all rows share one set of weights.
    chunk_slot : Array or None
        Element slot of every chunk with shape (n_chunks,); None without
        ``slot``.
    chunk_state : Array or None
        State of every chunk with shape (n_chunks,); None without ``state``.
    """
    if slot is None and state is None:
        return None, None, None
    if slot is None:
        n_slots = 1
        group = state
    elif state is None:
        group = slot
    else:
        group = state * n_slots + slot
    # The number of states follows the frames, so only a layout by element
    # slot has a number of groups that is known to be small.
    layout = RowLayout.build(
        group,
        n_states * n_slots,
        chunk=SLOT_ROW_CHUNK if state is None else STATE_ROW_CHUNK,
        static=state is None and n_slots <= STATIC_GROUPS,
    )
    return (
        layout,
        None if slot is None else layout.chunk_group % n_slots,
        None if state is None else layout.chunk_group // n_slots,
    )


@dataclasses.dataclass(frozen=True)
class UnitRoute:
    """MoE weights of the rows of one forward for one unit.

    A unit that owns expert maps (a feed-forward network, a fitting network)
    enters the route once (:meth:`enter`), so that its rows become the rows
    of the layout on which every map of the unit works, hands every map its
    weights (:meth:`map`, :meth:`maps`), and leaves the route with its output
    (:meth:`leave`).

    Attributes
    ----------
    layout : RowLayout or None
        Layout of the rows; None when all rows share one set of weights.
    weights : Sequence[ChunkWeights]
        Weights of every chunk for the expert maps the route is handed to,
        in their order.
    """

    layout: RowLayout | None
    weights: Sequence[ChunkWeights]

    @classmethod
    def build(
        cls,
        maps: Sequence[ExpertWeights],
        task: Sequence[tuple[Any, Any]],
        layout: RowLayout | None = None,
        chunk_slot: Array | None = None,
        chunk_coeff: Array | None = None,
    ) -> UnitRoute:
        """Combine one unit's task increments and per-chunk coefficients."""
        chunk = None if layout is None else layout.chunk
        return cls(layout, chunk_weights(maps, task, chunk, chunk_slot, chunk_coeff))

    def maps(self, start: int, stop: int | None = None) -> UnitRoute:
        """Route of the maps ``start`` to ``stop`` among those of this route."""
        return dataclasses.replace(self, weights=self.weights[start:stop])

    def map(self, index: int) -> ChunkWeights:
        """Weights of one map among those of this route."""
        return self.weights[index]

    def enter(self, x: Array) -> Array:
        """Rows of a unit as the maps of the unit take them."""
        return x if self.layout is None else self.layout.to_chunks(x)

    def leave(self, x: Array) -> Array:
        """Output of the maps of a unit as the rows the unit was given."""
        return x if self.layout is None else self.layout.from_chunks(x)


class ConditionRouter(torch.nn.Module):
    r"""
    Router of the expert coefficients.

    The router embeds the conditions of a row additively,

    .. math::

        u = e_\mathrm{task} + e_\mathrm{cs} W_\mathrm{cs} + E_z ,

    with the task embedding of the model, the charge/spin embedding of the
    frame and the embedding of the element slot :math:`z` of the atom (zero
    for slot 0), applies silu and ``layers - 1`` further silu layers of width
    ``dim``, and gives every unit the softmax of its own linear head over the
    experts.

    Parameters
    ----------
    n_units
        Number of units, each with coefficients of its own.
    n_experts
        Number of experts ``K`` of a unit.
    dim
        Width of the condition embedding.
    layers
        Number of silu activations before the heads: the first acts on the
        condition embedding, every further one on a linear map of width
        ``dim``.
    chg_spin_dim
        Width of the charge/spin embedding of the frames; ``0`` reads none.
    n_elements
        Number of element slots with an embedding; ``0`` reads no element.
    precision
        Parameter precision.
    seed
        Random seed for initialization.
    trainable
        Whether parameters are trainable.
    """

    parameter_names = (
        "adamw_chg_spin",
        "adamw_element",
        "adamw_hidden",
        "hidden_bias",
        "adamw_head",
        "head_bias",
    )

    def __init__(
        self,
        *,
        n_units: int,
        n_experts: int,
        dim: int = 64,
        layers: int = 1,
        chg_spin_dim: int = 0,
        n_elements: int = 0,
        precision: str = DEFAULT_PRECISION,
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        super().__init__()
        self.n_units = int(n_units)
        self.n_experts = int(n_experts)
        self.dim = int(dim)
        self.layers = int(layers)
        self.chg_spin_dim = int(chg_spin_dim)
        self.n_elements = int(n_elements)
        self.precision = precision
        self.trainable = bool(trainable)
        prec = PRECISION_DICT[self.precision.lower()]
        rng = np.random.default_rng(seed)

        def weight(name: str, value: np.ndarray | None) -> None:
            self.register_parameter(
                name, parameter(self, value, trainable=self.trainable, name=name)
            )

        # Unit-variance embeddings make ``u`` of order one.
        weight(
            "adamw_chg_spin",
            rng.normal(
                0.0, 1.0 / math.sqrt(self.chg_spin_dim), (self.chg_spin_dim, self.dim)
            ).astype(prec)
            if self.chg_spin_dim
            else None,
        )
        weight(
            "adamw_element",
            rng.normal(0.0, 1.0, (self.n_elements, self.dim)).astype(prec)
            if self.n_elements
            else None,
        )
        n_hidden = self.layers - 1
        weight(
            "adamw_hidden",
            rng.normal(
                0.0, 1.0 / math.sqrt(self.dim), (n_hidden, self.dim, self.dim)
            ).astype(prec)
            if n_hidden
            else None,
        )
        weight(
            "hidden_bias",
            np.zeros((n_hidden, self.dim), dtype=prec) if n_hidden else None,
        )
        n_out = self.n_units * self.n_experts
        weight(
            "adamw_head",
            rng.normal(0.0, 1.0 / math.sqrt(self.dim), (self.dim, n_out)).astype(prec),
        )
        weight("head_bias", np.zeros((n_out,), dtype=prec))

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        for weight in (
            self.adamw_chg_spin,
            self.adamw_element,
            self.adamw_hidden,
            self.adamw_head,
        ):
            if weight is not None:
                yield weight, "adamw"
        if self.hidden_bias is not None:
            yield self.hidden_bias, "adam"
        yield self.head_bias, "adam"

    def forward(
        self,
        task_embedding: Array,
        frame: Array | None = None,
        slot: Array | None = None,
        chg_spin_embedding: Array | None = None,
    ) -> Array:
        """
        Expert coefficients of every group of rows.

        Parameters
        ----------
        task_embedding
            Task embedding of the model with shape (dim,).
        frame
            A frame of every group with shape (G,), whose charge/spin state
            the group has; required when the router reads the charge/spin of
            the frames.
        slot
            Element slot of every group with shape (G,); required when the
            router reads the element.
        chg_spin_embedding
            Charge/spin embedding of the frames with shape (nf, chg_spin_dim);
            required when the router reads it.

        Returns
        -------
        Array
            Coefficients with shape (G, n_units, n_experts), with one group
            when the router reads neither.
        """
        xp = array_api_compat.array_namespace(task_embedding)
        dtype = get_xp_precision(xp, self.precision)

        # === Step 1. Condition embedding ===
        u = xp.astype(task_embedding, dtype)[None, :]
        if self.adamw_chg_spin is not None:
            state = xp_matmul(xp.astype(chg_spin_embedding, dtype), self.adamw_chg_spin)
            u = u + xp.take(state, frame, axis=0)
        if self.adamw_element is not None:
            # Slot 0 carries no element, so its embedding is zero.
            element = xp.take(
                self.adamw_element,
                xp.maximum(slot - 1, xp.zeros_like(slot)),
                axis=0,
            )
            u = u + element * xp.astype(slot > 0, dtype)[:, None]
        # === Step 2. Hidden layers and heads ===
        hidden = u * xp_sigmoid(u)
        if self.adamw_hidden is not None:
            weights = self.adamw_hidden
            biases = self.hidden_bias
            for i in range(weights.shape[0]):
                z = xp_matmul(hidden, weights[i, ...]) + biases[i, ...]
                hidden = z * xp_sigmoid(z)
        logits = xp_matmul(hidden, self.adamw_head) + self.head_bias
        return xp_softmax(
            xp.reshape(logits, (logits.shape[0], self.n_units, self.n_experts))
        )

    def serialize(self) -> dict[str, Any]:
        """Serialize the router to a dict."""
        return {
            "@class": "ConditionRouter",
            "@version": 1,
            "config": {
                "n_units": self.n_units,
                "n_experts": self.n_experts,
                "dim": self.dim,
                "layers": self.layers,
                "chg_spin_dim": self.chg_spin_dim,
                "n_elements": self.n_elements,
                "precision": precision_name(self.precision),
                "trainable": self.trainable,
                "seed": None,
            },
            "@variables": serialize_parameters(self),
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> ConditionRouter:
        """Deserialize a router from a dict."""
        data = data.copy()
        data_cls = data.pop("@class")
        if data_cls != "ConditionRouter":
            raise ValueError(f"Invalid class for ConditionRouter: {data_cls}")
        check_version_compatibility(int(data.pop("@version")), 1, 1)
        obj = cls(**data.pop("config"))
        restore_parameters(obj, data.pop("@variables"))
        return obj


class ExpertComponent:
    """
    Mixture of experts (MoE) of a descriptor or a fitting.

    A component owns units of expert maps (see :meth:`_expert_units`), and
    next to them the increment of its task for every map (``task_weight``
    and ``task_bias``), the router of the expert coefficients
    (``expert_router``) and the task embedding that the router reads
    (``adam_task_embedding``). The increments and the embedding are the task
    of the component: replicas that share the maps and the router keep their
    own. They start at zero, as the MoE weights of the maps, so a fresh
    component computes the plain component.

    A component with its ``ntypes`` and ``type_map`` set takes its ``moe``
    option with :meth:`_init_moe`, names its units in :meth:`_expert_units`,
    and builds the task and the router with :meth:`_init_task_and_router`. A
    component whose router reads the charge/spin state of the frames defines
    :meth:`router_reads_state` and :meth:`_state_embedding`.
    """

    moe: dict[str, Any] | None
    ntypes: int
    type_map: list[str] | None
    element_slot: list[int] | None
    n_elements: int

    # === Configuration ===

    def _init_moe(self, moe: dict[str, Any] | None, *, charge_spin: bool) -> None:
        """
        Take the ``moe`` option and assign every atom type its element slot.

        Parameters
        ----------
        moe
            Component options for :func:`~deepmd.dpmodel.nn.experts.configuration.normalize_moe`.
        charge_spin
            Whether the router reads the charge/spin state of the frames.
        """
        self.moe = normalize_moe(moe, charge_spin=charge_spin)
        # Element slot of every atom type; slot 0 takes no element increment.
        self._set_element_slots(
            None
            if self.moe is None
            else element_slots(self.moe["element"], self.ntypes, self.type_map)
        )
        self.n_elements = (
            0
            if self.moe is None
            else n_element_increments(self.moe["element"], self.ntypes)
        )

    def _set_element_slots(self, slots: list[int] | None) -> None:
        """Bind the device lookup table and retain the slot order for export."""
        self.element_slot = slots
        index = np.asarray(slots, dtype=np.int64) if slots is not None else None
        set_buffer(self, "_element_slots", index, persistent=False)

    def slot_elements(self) -> list[str] | None:
        """Return the component's element names in slot order, including unused slots.

        None denotes absent element weights or unnamed type-indexed slots.
        """
        if self.moe is None or self.moe["element"] is False:
            return None
        return element_names(self.moe["element"], self.type_map)

    def remap_element_slots(self, type_map: list[str]) -> None:
        """Reindex the types that address each expert slot before changing the map.

        The slots retain their original element order, including unused rows
        when the target keeps only a subset of the source elements.
        """
        if self.moe is None:
            return
        if self.moe["element"] is True:
            if self.type_map is None:
                raise ValueError("Remapping element slots requires a source type map.")
            self.moe = {**self.moe, "element": list(self.type_map)}
        self._set_element_slots(
            element_slots(self.moe["element"], len(type_map), type_map)
        )

    def _expert_counts(self) -> list[int] | None:
        """Return expert and element counts per map, or None without MoE."""
        return None if self.moe is None else [self.moe["n_experts"], self.n_elements]

    # === Units and maps ===

    def _expert_units(self) -> list[Any]:
        """The units of expert maps, each with router coefficients of its own."""
        raise NotImplementedError

    def _unit_maps(self) -> tuple[list[ExpertWeights], list[slice]]:
        """List the current maps once and retain each unit's task slice."""
        maps: list[ExpertWeights] = []
        spans = []
        for unit in self._expert_units():
            start = len(maps)
            maps.extend(unit.expert_maps())
            spans.append(slice(start, len(maps)))
        return maps, spans

    # === Task and router ===

    def _set_task_increments(
        self, weights: list[np.ndarray], biases: list[np.ndarray]
    ) -> None:
        self.task_weight = parameter_list(self, weights, trainable=self._task_trainable)
        self.task_bias = parameter_list(self, biases, trainable=self._task_trainable)

    def _reset_task_and_router(self) -> None:
        """Give every expert map a zero task increment and remove the router."""
        maps, _ = self._unit_maps()
        self._set_task_increments(*init_task_increments(maps))
        self.expert_router: ConditionRouter | None = None
        set_parameter(self, "adam_task_embedding", None)

    def _init_task_and_router(
        self,
        *,
        chg_spin_dim: int,
        precision: str,
        seed: int | list[int] | None,
        trainable: bool,
    ) -> None:
        """
        Build the task increments and, with experts, the router.

        Parameters
        ----------
        chg_spin_dim
            Width of the charge/spin embedding that the router reads; ``0``
            reads none.
        precision
            Precision of the router and of the task embedding.
        seed
            Random seed of the router.
        trainable
            Whether the router is trainable.
        """
        self._task_trainable = trainable
        self._reset_task_and_router()
        if self.moe is None or not self.moe["n_experts"]:
            return
        dim = self.moe["router"]["dim"]
        self.expert_router = ConditionRouter(
            n_units=len(self._expert_units()),
            n_experts=self.moe["n_experts"],
            dim=dim,
            layers=self.moe["router"]["layers"],
            chg_spin_dim=chg_spin_dim,
            n_elements=self.n_elements,
            precision=precision,
            seed=seed,
            trainable=trainable,
        )
        set_parameter(
            self,
            "adam_task_embedding",
            np.zeros((dim,), dtype=PRECISION_DICT[precision.lower()]),
            trainable=trainable,
        )

    def has_experts(self) -> bool:
        """Whether the component has MoE (``moe``)."""
        return self.moe is not None

    def has_expert_router(self) -> bool:
        """Whether a router mixes the experts of the component."""
        return self.expert_router is not None

    def expert_options(self) -> dict[str, Any]:
        """The ``moe`` option as the input of this component states it."""
        return {"moe": self.moe}

    def branch_local_parameters(self) -> list[Any]:
        """The task increments and the task embedding, which every branch owns."""
        embedding = (
            [] if self.adam_task_embedding is None else [self.adam_task_embedding]
        )
        return [*self.task_weight, *self.task_bias, *embedding]

    def propagated_element_banks(self) -> list[tuple[list[Any], tuple[float, ...]]]:
        """Banks with later message passing and cutoffs in reverse evaluation order."""
        return []

    def _element_parameters(self, maps: list[ExpertWeights]) -> list[Any]:
        """Collect per-element maps and the router shared across them."""
        banks = [
            bank
            for layer in maps
            for bank in (layer.element_weight, layer.element_bias)
            if bank is not None
        ]
        router = self.expert_router
        if router is not None and router.adamw_element is not None:
            banks.append(router.adamw_element)
        return banks

    def element_banks(self) -> tuple[list[Any], list[int]]:
        """
        Parameters with one row per element slot, and the slot of every type.

        Row ``z - 1`` of a bank belongs to slot ``z``. A forward reads the
        row of a slot only for the atoms of its types, so the gradient of
        the rows of the types absent from a batch is zero.

        Returns
        -------
        banks : list
            The element increments of every expert map and the element
            embedding of the router; empty without element increments.
        slots : list[int]
            The element slot of every atom type; slot 0 has no row.
        """
        if self.element_slot is None:
            return [], []
        maps, _ = self._unit_maps()
        return self._element_parameters(maps), list(self.element_slot)

    # === Charge/spin state of the frames ===

    def _state_embedding(self, charge_spin: Array) -> Array:
        """
        Embedding of charge/spin states that the router reads.

        Parameters
        ----------
        charge_spin
            Charge and spin multiplicity with shape (nf, 2).

        Returns
        -------
        Array
            The embedding with shape (nf, chg_spin_dim).
        """
        raise NotImplementedError

    # === Forward ===

    def _expert_route(
        self,
        node_type: Array,
        condition: ExpertCondition | None,
    ) -> list[UnitRoute] | None:
        """
        MoE weights of every row.

        A row takes the increment of the task of the component, the
        increment of the element slot of its type and the experts at the
        coefficients the router gives its element and, for a router that
        reads it, the charge/spin state of its frame. Rows of one element
        slot in frames of one state therefore share their weights. A frame
        that merge-aware training (MAT) selects uses nothing specific to the
        element: its rows take slot 0, in the maps and in the router.

        Parameters
        ----------
        node_type
            Atom type of every row with shape (N,).
        condition
            Conditions of the frames of the rows; required by a router that
            reads the charge/spin state. Without it every row keeps the slot
            of its type.

        Returns
        -------
        list[UnitRoute] or None
            One route per unit in model order, or None without MoE.

        Raises
        ------
        ValueError
            If the router reads the state of the frames and no conditions
            are given.
        """
        if self.moe is None:
            return None
        reads_state = self.router_reads_state()
        if reads_state and (condition is None or condition.charge_spin is None):
            raise ValueError(
                "This router requires an ExpertCondition with node_frame and "
                "charge_spin. Evaluate the atomic model on a neighbor graph or "
                "merge the model for a fixed charge and spin multiplicity."
            )
        xp = array_api_compat.array_namespace(node_type)
        device = array_api_compat.device(node_type)

        # === Step 1. Rows that share their weights ===
        keep = (
            None if condition is None else condition.element_keep(self.moe["mat_prob"])
        )
        slot = node_slots(node_type, self._element_slots, keep)
        state = state_frame = None
        n_states = 1
        if reads_state:
            frame_state, state_frame = frame_states(condition.charge_spin)
            state = xp.take(frame_state, condition.node_frame, axis=0)
            n_states = condition.charge_spin.shape[0]
        layout, chunk_slot, chunk_state = layout_rows(
            slot, 1 + self.n_elements, state, n_states
        )

        # === Step 2. Coefficients of the routed experts ===
        coeff = None
        if self.expert_router is not None:
            coeff = self.expert_router(
                xp_asarray_nodetach(xp, self.adam_task_embedding[...], device=device),
                xp.take(state_frame, chunk_state, axis=0) if reads_state else None,
                chunk_slot,
                self._state_embedding(condition.charge_spin) if reads_state else None,
            )

        # === Step 3. Task increments and coefficients in unit order ===
        maps, spans = self._unit_maps()
        task = pair_task_increments(
            maps,
            [xp_asarray_nodetach(xp, w[...], device=device) for w in self.task_weight],
            [xp_asarray_nodetach(xp, b[...], device=device) for b in self.task_bias],
        )
        return [
            UnitRoute.build(
                maps[span],
                task[span],
                layout,
                chunk_slot,
                None if coeff is None else coeff[:, index, :],
            )
            for index, span in enumerate(spans)
        ]

    # === Merge ===

    @torch.no_grad()
    def merge_experts(self, scenario: ExpertScenario) -> Any:
        """
        Component that this component computes in one scenario.

        The increments of the task and the experts at the coefficients of
        the scenario are added to the shared weights, and the router and the
        task embedding are dropped. Without kept elements the result is the
        plain component, which every atom evaluates with the weights shared
        by the elements. An element kept by the scenario retains an
        increment, with which its atoms use the weights they have in this
        component, so the result computes what this component computes on
        systems of the kept elements; it then has the expert configuration
        ``{"n_experts": 0, "element": [...]}``.

        Parameters
        ----------
        scenario
            The charge/spin state of the frames, for a router that reads it,
            and the elements that keep an increment.

        Returns
        -------
        Any
            The component with the selected state and merged weights.

        Raises
        ------
        ValueError
            If the scenario's elements cannot be kept or dropped.
        """
        if self.router_reads_state():
            scenario = scenario.with_frame_state(self)
        component = super().merge_experts(scenario)
        if self.moe is None:
            return component
        kept, keep = merged_elements(scenario, self.moe, self.type_map)

        # === Step 1. Coefficients of every element slot in the scenario ===
        coeff = None
        if self.expert_router is not None:
            n_slots = 1 + self.n_elements
            # Evaluate the same learned condition and router as the live model.
            # The fixed coefficients are consumed by the host-side weight fold.
            head = self.expert_router.adamw_head
            state = None
            if self.router_reads_state():
                state = self._state_embedding(
                    torch.tensor(
                        [scenario.charge_spin], device=head.device, dtype=torch.float64
                    )
                )
            coeff = to_numpy_array(
                self.expert_router(
                    torch.as_tensor(self.adam_task_embedding, device=head.device),
                    torch.zeros(n_slots, device=head.device, dtype=torch.int64),
                    torch.arange(n_slots, device=head.device, dtype=torch.int64),
                    state,
                )
            )  # (n_slots, n_units, n_experts)

        # === Step 2. Merge the maps of every unit ===
        merged = copy.deepcopy(component)
        maps, spans = self._unit_maps()
        task = pair_task_increments(maps, self.task_weight, self.task_bias)
        for index, (unit, span) in enumerate(
            zip(merged._expert_units(), spans, strict=True)
        ):
            unit.merge_experts(
                task[span],
                None if coeff is None else coeff[:, index, :],
                keep,
            )

        # === Step 3. Rebuild the component of the merged configuration ===
        merged.moe = merged_moe(self.moe, kept)
        merged._reset_task_and_router()
        merged._finish_merge()
        return type(self).deserialize(merged.serialize())

    def _finish_merge(self) -> None:
        """Complete the state of a merged component before reconstruction."""

    # === Serialization ===

    def _task_and_router_variables(self) -> dict[str, Any]:
        """
        The task increments, the task embedding and the router as variables.

        Returns
        -------
        dict
            The increments under the keys of
            :func:`~deepmd.dpmodel.nn.experts.linear.task_variables`, the
            embedding under ``adam_task_embedding`` and the variables of the
            router under the prefix ``expert_router.``; empty without MoE.
        """
        maps, _ = self._unit_maps()
        variables = task_variables(maps, self.task_weight, self.task_bias)
        if self.expert_router is not None:
            for key, value in serialize_parameters(self.expert_router).items():
                variables[f"expert_router.{key}"] = value
            variables["adam_task_embedding"] = to_numpy_array(self.adam_task_embedding)
        return variables

    def _load_task_and_router(self, variables: dict[str, Any]) -> dict[str, Any]:
        """
        Load the task increments, the task embedding and the router.

        Parameters
        ----------
        variables
            Variables of a record of the component, which hold those of
            :meth:`_task_and_router_variables`.

        Returns
        -------
        dict
            The variables that are not part of the task and the router.
        """
        maps, _ = self._unit_maps()
        expected = self._expert_counts()
        for index, layer in enumerate(maps):
            counts = [layer.n_experts, layer.n_elements]
            if counts != expected:
                raise ValueError(
                    f"Expected expert and element counts {expected} for map {index}, got {counts}."
                )
        weights, biases, remaining = load_task_variables(maps, variables)
        self._set_task_increments(weights, biases)
        if self.expert_router is not None:
            prefix = "expert_router."
            router_variables = {
                key[len(prefix) :]: remaining.pop(key)
                for key in list(remaining)
                if key.startswith(prefix)
            }
            restore_parameters(self.expert_router, router_variables)
            embedding = remaining.pop("adam_task_embedding", None)
            if np.shape(embedding) != (self.expert_router.dim,):
                raise ValueError(
                    f"Expected adam_task_embedding with shape {(self.expert_router.dim,)}, "
                    f"got {np.shape(embedding)}."
                )
            set_parameter(
                self,
                "adam_task_embedding",
                np.asarray(
                    embedding,
                    dtype=PRECISION_DICT[self.expert_router.precision.lower()],
                ),
                trainable=self._task_trainable,
            )
        # Active maps consume their own nested increments separately. A plain
        # component has no consumer for expert parameters at any depth.
        for key in remaining:
            name = key if self.moe is None else key.partition(".")[0]
            if is_expert_parameter(name):
                raise ValueError(f"Unexpected expert parameter {key}.")
        return remaining


def expert_parameter_roles(
    owner: ExpertComponent,
) -> Iterator[tuple[torch.Tensor, str]]:
    """Route task weights by row coverage and keep task offsets free of decay.

    A task may cover only a subset of the rows of a shared map. Adaptive
    updates leave inactive rows untouched except for decay toward the
    shared weight.
    """
    for weight in owner.task_weight:
        yield weight, "sparse"
    for bias in owner.task_bias:
        yield bias, "adam"
    if owner.adam_task_embedding is not None:
        yield owner.adam_task_embedding, "adam"
