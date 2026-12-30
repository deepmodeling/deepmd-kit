# SPDX-License-Identifier: LGPL-3.0-or-later
r"""Linear maps of a mixture of experts (MoE).

An expert map is a linear map whose weight depends on the row it acts on,

.. math::

    W + V_\mathrm{task} + U_{z} + \sum_k c_k A_k ,

with the shared weight :math:`W` of the plain map, the increment
:math:`V_\mathrm{task}` of the task of the model, the increment :math:`U_z`
of the element slot :math:`z` of the row and experts :math:`A_k` mixed by the
coefficients :math:`c` of a router (see
:mod:`deepmd.dpmodel.nn.expert_route`). A bias carries the same terms.
Each term has the layout of the plain weight and preserves its symmetry.
The increments and expert arrays start at zero, so a fresh expert map
computes the same output as the plain map.

A multi-task branch owns its task increment and supplies it to shared maps
through the route of each forward. :class:`ExpertWeights` implements the
common operations. A map declares its expert variant in ``expert_cls``.
:class:`ExpertContainer` defines the order of the maps in a unit.

Rows that share their conditions share their weights, so a forward lays the
rows out in chunks of one set of weights each (see
:class:`~deepmd.dpmodel.nn.expert_route.RowLayout`), forms the weights of
every chunk once for all maps of a unit (:func:`chunk_weights`) and contracts
the chunks of a map with their weights in one batched product.
"""

from __future__ import (
    annotations,
)

import dataclasses
import math
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.array_api import (
    NativeOP,
    to_numpy_array,
    xp_asarray_nodetach,
    xp_matmul,
)
from deepmd.dpmodel.binding import (
    set_parameter,
)
from deepmd.dpmodel.precision import (
    PRECISION_DICT,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Sequence,
    )

#: Attributes that only a map with element increments or experts holds.
MAP_EXPERT_ATTRS: tuple[str, ...] = (
    "element_weight",
    "element_bias",
    "expert_weight",
    "expert_bias",
)

#: An MoE model retains the plain model's keys and adds parameters identified
#: by these path segments. An index follows task_weight or task_bias and a
#: parameter name follows expert_router.
EXPERT_PARAMETER_NAMES: tuple[str, ...] = (
    "task_weight",
    "task_bias",
    *MAP_EXPERT_ATTRS,
    "adam_task_embedding",
    "expert_router",
)


def is_expert_parameter(name: str) -> bool:
    """Whether an expert-specific segment occurs in a parameter path."""
    return any(segment in EXPERT_PARAMETER_NAMES for segment in name.lower().split("."))


def expert_shapes(
    n_experts: int,
    n_elements: int,
    weight: tuple[int, ...],
    bias: tuple[int, ...] | None,
) -> dict[str, tuple[int, ...]]:
    """Declare each active increment in parameter order."""
    shapes = {}
    for group, count in (("element", n_elements), ("expert", n_experts)):
        if count:
            shapes[f"{group}_weight"] = (count, *weight)
            if bias is not None:
                shapes[f"{group}_bias"] = (count, *bias)
    return shapes


@dataclasses.dataclass(frozen=True)
class ChunkWeights:
    """Weight and bias of one expert map for every chunk of rows.

    Attributes
    ----------
    weight : Array
        Weight of every chunk with shape (n_chunks, *weight shape).
    bias : Array or None
        Bias of every chunk with shape (n_chunks, *bias shape); None for a map
        without bias.
    chunk : int or None
        Number of rows of a chunk; None when all rows form the single chunk.
    """

    weight: Any
    bias: Any
    chunk: int | None


def chunk_weights(
    maps: Sequence[ExpertWeights],
    task: Sequence[tuple[Any, Any]],
    chunk: int | None,
    chunk_slot: Any = None,
    chunk_coeff: Any = None,
) -> list[ChunkWeights]:
    """
    Weights of the expert maps of one unit for every chunk of rows.

    The shared weights, the task increments and the element increments of all
    maps are joined into one table with a row per element slot, so the terms
    of a slot are summed once for the unit; every map then takes the rows of
    its chunks and adds its experts at the coefficients of the chunks.

    Parameters
    ----------
    maps
        The expert maps of the unit in their order.
    task
        Task increment ``(weight, bias)`` of every map; the bias is None for
        a map without one.
    chunk
        Number of rows of a chunk; None when all rows form the single chunk.
    chunk_slot
        Element slot of every chunk with shape (n_chunks,); None without
        element increments.
    chunk_coeff
        Coefficients of the experts of every chunk with shape (n_chunks, K);
        None without a router.

    Returns
    -------
    list[ChunkWeights]
        The weights of every map.
    """
    xp = array_api_compat.array_namespace(task[0][0])
    device = array_api_compat.device(task[0][0])

    def parameter(value: Any) -> Any:
        return xp_asarray_nodetach(xp, value[...], device=device)

    def joined(values: list[Any], leading: int) -> Any:
        """Arrays flattened behind their leading axes and joined along the last."""
        return xp.concat(
            [xp.reshape(v, (*v.shape[:leading], -1)) for v in values], axis=-1
        )

    # === Step 1. Terms of every weight and bias, in the order of the maps ===
    terms = []
    for layer, (task_weight, task_bias) in zip(maps, task, strict=True):
        terms.append(
            (
                parameter(layer._plain_weight()),
                task_weight,
                layer.element_weight,
                layer.expert_weight,
            )
        )
        if layer.has_bias():
            terms.append(
                (
                    parameter(layer._plain_bias()),
                    task_bias,
                    layer.element_bias,
                    layer.expert_bias,
                )
            )

    # === Step 2. Shared, task and element terms of every element slot ===
    table = (joined([t[0] for t in terms], 0) + joined([t[1] for t in terms], 0))[
        None, :
    ]
    by_slot = chunk_slot is not None and terms[0][2] is not None
    if by_slot:
        # Slot 0 adds no increment; the other slots take their own.
        own = joined([parameter(t[2]) for t in terms], 1)
        table = table + xp.concat([xp.zeros_like(own[:1, :]), own], axis=0)

    # === Step 3. Terms of every chunk ===
    values = []
    offset = 0
    for shared, _, _, experts in terms:
        size = math.prod(shared.shape)
        value = table[:, offset : offset + size]
        offset += size
        if by_slot:
            value = xp.take(value, chunk_slot, axis=0)
        if experts is not None:
            bank = xp.reshape(parameter(experts), (experts.shape[0], size))
            value = value + xp_matmul(
                xp.astype(chunk_coeff, bank.dtype, copy=False), bank
            )
        if value.dtype != shared.dtype:
            value = xp.astype(value, shared.dtype)
        values.append(xp.reshape(value, (value.shape[0], *shared.shape)))

    remaining = iter(values)
    return [
        ChunkWeights(
            next(remaining), next(remaining) if layer.has_bias() else None, chunk
        )
        for layer in maps
    ]


class ExpertWeights:
    """
    MoE weights of a linear map; mixed into the class of the plain map.

    The map holds the element increments ``element_weight`` with shape
    (n_elements, *weight shape) and the experts ``expert_weight`` with shape
    (n_experts, *weight shape), and their biases when the plain map has one.
    The route of a forward supplies the task increment and, for every chunk
    of rows that share their weights, the element slot and the coefficients
    of the experts. Slot 0 takes no element increment; slot ``z > 0`` takes
    ``element_weight[z - 1]``.

    The weight ``W + V + U_z + sum_k c_k A_k`` of every chunk is formed
    once (:func:`chunk_weights`), and the chunks are contracted with their
    weights in one batched product. Partially filled chunks contribute
    padding rows to that product.

    A subclass names its plain class ``PLAIN``. A map whose weight does not
    act on the last axis alone overrides :meth:`_chunk_affine`, the affine
    map of chunks of rows with one weight and one bias each.

    Parameters
    ----------
    n_experts
        Number of experts ``K`` mixed by the router; ``0`` holds none.
    n_elements
        Number of element increments; ``0`` holds none.
    **kwargs
        Arguments of the plain map.
    """

    PLAIN: type
    precision: str
    trainable: bool

    def __init__(
        self, *, n_experts: int = 0, n_elements: int = 0, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self._init_experts(n_experts, n_elements, kwargs.get("_variables"))

    def _init_experts(
        self,
        n_experts: int,
        n_elements: int,
        variables: dict[str, Any] | None,
    ) -> None:
        """Bind each declared increment from a record or initialize it to zero."""
        self.n_experts = int(n_experts)
        self.n_elements = int(n_elements)
        if self.n_experts < 0 or self.n_elements < 0:
            raise ValueError(
                "`n_experts` and `n_elements` are non-negative; got "
                f"{self.n_experts} and {self.n_elements}"
            )
        shapes = expert_shapes(self.n_experts, self.n_elements, *self.task_shapes())
        dtype = PRECISION_DICT[self.precision.lower()]
        for name in MAP_EXPERT_ATTRS:
            value = None
            if name in shapes:
                if variables is not None and name in variables:
                    value = self._expert_array(name, variables[name], shapes[name])
                else:
                    value = np.zeros(shapes[name], dtype=dtype)
            self._set_expert_weight(name, value)

    def _expert_array(
        self, name: str, value: Any, shape: tuple[int, ...]
    ) -> np.ndarray:
        if np.shape(value) != shape:
            raise ValueError(
                f"Invalid shape for {type(self).__name__}.{name}: "
                f"expected {shape}, got {np.shape(value)}."
            )
        return np.asarray(value, dtype=PRECISION_DICT[self.precision.lower()])

    def _set_expert_weight(self, name: str, value: np.ndarray | None) -> None:
        set_parameter(self, name, value, trainable=self.trainable)

    # === Plain map ===

    def _plain_weight(self) -> Any:
        """Weight ``W`` of the plain map."""
        return self.weight

    def _plain_bias(self) -> Any:
        """Bias of the plain map, or None."""
        return self.bias

    def has_bias(self) -> bool:
        """Whether the map adds a bias."""
        return self._plain_bias() is not None

    def task_shapes(self) -> tuple[tuple[int, ...], tuple[int, ...] | None]:
        """Shapes of the weight and of the bias, which every increment takes."""
        bias = self._plain_bias()
        return (
            tuple(self._plain_weight().shape),
            None if bias is None else tuple(bias.shape),
        )

    # === Forward ===

    def call(self, x: Any, weights: ChunkWeights) -> Any:
        """
        Apply the map with the weight of every chunk of rows.

        Parameters
        ----------
        x
            Input of the plain map, whose rows are those of the layout that
            the unit owning the map has entered.
        weights
            Weight and bias of this map for every chunk.

        Returns
        -------
        Array
            Output of the plain map with the weight of every row.
        """
        return self._affine(x, weights)

    def _affine(self, x: Any, weights: ChunkWeights) -> Any:
        """Apply the affine map in chunks and restore the leading row axis."""
        xp = array_api_compat.array_namespace(x)
        n_chunks = weights.weight.shape[0]
        if weights.chunk is None:
            chunks = x[None, ...]
        else:
            chunks = xp.reshape(x, (n_chunks, weights.chunk, *x.shape[1:]))
        out = self._chunk_affine(chunks, weights.weight, weights.bias)
        if weights.chunk is None:
            return out[0, ...]
        return xp.reshape(out, (n_chunks * weights.chunk, *out.shape[2:]))

    def _chunk_affine(self, x: Any, weight: Any, bias: Any) -> Any:
        """
        Apply one weight and one bias to every chunk of rows.

        Parameters
        ----------
        x
            Chunks of rows with shape (n_chunks, m, ..., C).
        weight
            Weight of every chunk with shape (n_chunks, C, Cout).
        bias
            Bias of every chunk with shape (n_chunks, Cout), or None.

        Returns
        -------
        Array
            Chunks of rows with shape (n_chunks, m, ..., Cout).
        """
        xp = array_api_compat.array_namespace(x)
        # The number of chunks is data-dependent and can be zero. Flatten
        # only the axes within each chunk without dividing by the chunk count.
        rows = math.prod(x.shape[1:-1])
        out = xp_matmul(xp.reshape(x, (x.shape[0], rows, x.shape[-1])), weight)
        if bias is not None:
            out = out + bias[:, None, :]
        return xp.reshape(out, (*x.shape[:-1], weight.shape[-1]))

    # === Merge ===

    def merge(
        self,
        task: tuple[np.ndarray, np.ndarray | None],
        coeff: np.ndarray | None,
        keep: Sequence[int],
    ) -> NativeOP:
        """
        Map that this map computes for one task and fixed coefficients.

        The task increment and the experts are added to the shared weight,
        ``W' = W + V + sum_k c_k(0) A_k`` with the coefficients ``c(0)`` of
        slot 0, and a kept slot ``z`` takes the increment
        ``U_z + sum_k (c_k(z) - c_k(0)) A_k``, so that the merged map equals
        this map on the rows of slot 0 and of the kept slots. Rows of the
        other slots use the shared weight.

        Parameters
        ----------
        task
            Task increment of the weight and of the bias of this map.
        coeff
            Coefficients of the experts of every element slot with shape
            (1 + n_elements, K); None without experts.
        keep
            Element slots (``1..n_elements``) that keep an increment, in the
            order of the slots of the merged map.

        Returns
        -------
        NativeOP
            The expert map with the kept element increments and no experts,
            or the plain map when no slot is kept.
        """
        data = super().serialize()
        variables = data["@variables"]
        names = self._variable_names()
        slots = np.asarray(list(keep), dtype=np.int64)
        table = None if coeff is None else np.asarray(coeff, dtype=np.float64)

        def merged(
            plain: np.ndarray,
            increment: Any,
            element: Any,
            experts: Any,
        ) -> tuple[np.ndarray, np.ndarray]:
            """Shared term and kept element increments of a weight or a bias."""
            plain = np.asarray(plain)
            shared = plain.astype(np.float64) + to_numpy_array(increment)
            kept = np.zeros((slots.size, *plain.shape), dtype=np.float64)
            if element is not None:
                kept = kept + to_numpy_array(element)[slots - 1]
            if experts is not None:
                experts = to_numpy_array(experts).astype(np.float64)
                shared = shared + np.tensordot(table[0], experts, axes=1)
                kept = kept + np.tensordot(table[slots] - table[0], experts, axes=1)
            return shared.astype(plain.dtype), kept.astype(plain.dtype)

        task_weight, task_bias = task
        variables[names["weight"]], element_weight = merged(
            variables[names["weight"]],
            task_weight,
            self.element_weight,
            self.expert_weight,
        )
        element_bias = None
        if self.has_bias():
            variables[names["bias"]], element_bias = merged(
                variables[names["bias"]],
                task_bias,
                self.element_bias,
                self.expert_bias,
            )
        if not slots.size:
            return self.PLAIN.deserialize(data)
        self._expert_record(data, n_experts=0, n_elements=int(slots.size))
        variables["element_weight"] = element_weight
        if element_bias is not None:
            variables["element_bias"] = element_bias
        return type(self).deserialize(data)

    # === Serialization ===

    def _variable_names(self) -> dict[str, str]:
        """Names of the weight and the bias among the variables of the plain map."""
        return {"weight": "weight", "bias": "bias"}

    @staticmethod
    def _record_config(data: dict[str, Any]) -> dict[str, Any]:
        """The part of a record of the map that holds its configuration."""
        return data["config"]

    def _expert_record(
        self, data: dict[str, Any], n_experts: int, n_elements: int
    ) -> dict[str, Any]:
        """Add the expert configuration to the record of the plain map."""
        data["@class"] = type(self).__name__
        config = self._record_config(data)
        config["n_experts"] = n_experts
        config["n_elements"] = n_elements
        return data

    def _expert_variables(self) -> dict[str, np.ndarray]:
        """The expert arrays that the map holds."""
        return {
            name: to_numpy_array(getattr(self, name))
            for name in MAP_EXPERT_ATTRS
            if getattr(self, name) is not None
        }

    def serialize(self) -> dict[str, Any]:
        """Serialize the map to a dict."""
        data = self._expert_record(super().serialize(), self.n_experts, self.n_elements)
        data["@variables"].update(self._expert_variables())
        return data

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> Any:
        """Restore the plain map and declared expert increments.

        Complete records include every active increment. Missing increments
        retain their initial zeros, while a router requires all its parameters.
        Training checkpoint initialization applies its own key checks when
        transferring plain weights to an expert model.
        """
        if data["@class"] != cls.__name__:
            raise ValueError(f"Invalid class for {cls.__name__}: {data['@class']}")
        return super().deserialize({**data, "@class": cls.PLAIN.__name__})

    def _load_variables(self, variables: dict[str, Any]) -> None:
        """Load declared increments present in the record and leave others intact."""
        super()._load_variables(variables)
        for name in MAP_EXPERT_ATTRS:
            current = getattr(self, name)
            if current is not None and name in variables:
                self._set_expert_weight(
                    name, self._expert_array(name, variables[name], current.shape)
                )


class ExpertContainer:
    """
    Module that owns expert maps, directly or in member modules.

    A subclass records in ``experts`` the number of experts and of element
    increments ``[n_experts, n_elements]`` of its maps, or None for plain
    maps, and names in :meth:`_expert_members` the members that are expert
    maps, sequences of expert maps or containers of them. The order of the
    members is the order of the task increments that a route hands to the
    container.
    """

    experts: list[int] | None

    def _expert_members(self) -> list[str]:
        """Names of the members that hold expert maps, in order."""
        raise NotImplementedError

    def _map_positions(
        self, containers: list[ExpertContainer] | None = None
    ) -> Iterator[tuple[Any, str | int, ExpertWeights]]:
        """Yield owner, key and layer in task order, including nested containers."""
        if self.experts is None:
            return
        if containers is not None:
            containers.append(self)
        for name in self._expert_members():
            member = getattr(self, name)
            if isinstance(member, ExpertContainer):
                yield from member._map_positions(containers)
            elif isinstance(member, NativeOP):
                yield self, name, member
            else:
                for index, layer in enumerate(member):
                    yield member, index, layer

    def expert_maps(self) -> list[ExpertWeights]:
        """Return the layers in the order of their task increments."""
        return [layer for _, _, layer in self._map_positions()]

    def merge_experts(
        self,
        task: Sequence[tuple[np.ndarray, np.ndarray | None]],
        coeff: np.ndarray | None,
        keep: Sequence[int],
    ) -> None:
        """Merge the unit's task increments and router coefficients in place.

        The target positions include both named members and indexed layers.
        Every nested container retains the same selected element slots.
        """
        containers: list[ExpertContainer] = []
        positions = list(self._map_positions(containers))
        if len(positions) != len(task):
            raise ValueError(
                f"Expected {len(positions)} task increments, got {len(task)}."
            )
        for (owner, key, layer), increment in zip(positions, task, strict=True):
            merged = layer.merge(increment, coeff, keep)
            if isinstance(key, str):
                setattr(owner, key, merged)
            else:
                owner[key] = merged
        for container in containers:
            container.experts = [0, len(keep)] if len(keep) else None


def linear_with_experts(
    cls: type, experts: Sequence[int] | None, *args: Any, **kwargs: Any
) -> NativeOP:
    """
    Build a linear map, as its expert variant for a component with experts.

    Parameters
    ----------
    cls
        The plain map class declaring its expert variant as ``expert_cls``.
    experts
        Number of experts and of element increments ``(n_experts,
        n_elements)`` of the maps of the component; None builds the plain map.
    *args, **kwargs
        Arguments of ``cls``.

    Returns
    -------
    NativeOP
        The plain map or its expert variant.
    """
    if experts is None:
        return cls(*args, **kwargs)
    n_experts, n_elements = experts
    return cls.expert_cls(*args, n_experts=n_experts, n_elements=n_elements, **kwargs)


def map_args(route: Any, index: int) -> tuple[Any, ...]:
    """
    Positional expert arguments of one map of a container.

    Parameters
    ----------
    route
        Route of the container (a
        :class:`~deepmd.dpmodel.nn.expert_route.UnitRoute`), with the
        weights of its expert maps; None for a container of plain maps.
    index
        Position of the map among the expert maps of the container.

    Returns
    -------
    tuple
        The weights of the map, or nothing for a plain map.
    """
    return () if route is None else (route.map(index),)


@dataclasses.dataclass(frozen=True)
class _TaskVariable:
    """One serialized increment in optimizer order."""

    name: str
    shape: tuple[int, ...]
    dtype: Any


def _task_variable_specs(
    maps: Sequence[ExpertWeights],
) -> tuple[list[_TaskVariable], list[_TaskVariable]]:
    """Number weights and biases independently, omitting absent biases."""
    weights: list[_TaskVariable] = []
    biases: list[_TaskVariable] = []
    for layer in maps:
        dtype = PRECISION_DICT[layer.precision.lower()]
        weight, bias = layer.task_shapes()
        weights.append(_TaskVariable(f"task_weight.{len(weights)}", weight, dtype))
        if bias is not None:
            biases.append(_TaskVariable(f"task_bias.{len(biases)}", bias, dtype))
    return weights, biases


def init_task_increments(
    maps: Sequence[ExpertWeights],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Initialize the task weights followed by the active task biases."""
    weights, biases = _task_variable_specs(maps)
    return (
        [np.zeros(v.shape, dtype=v.dtype) for v in weights],
        [np.zeros(v.shape, dtype=v.dtype) for v in biases],
    )


def pair_task_increments(
    maps: Sequence[ExpertWeights], weights: Sequence[Any], biases: Sequence[Any]
) -> list[tuple[Any, Any]]:
    """
    Task increment ``(weight, bias)`` of every expert map of a component.

    Parameters
    ----------
    maps
        The expert maps of the component in their order.
    weights, biases
        The increments as :func:`init_task_increments` lays them out.

    Returns
    -------
    list[tuple]
        The increment of every map; the bias is None for a map without one.
    """
    remaining = iter(biases)
    pairs = []
    for layer, weight in zip(maps, weights, strict=True):
        bias = None
        if layer.has_bias():
            bias = next(remaining, None)
            if bias is None:
                raise ValueError("Missing a task bias for a biased expert map.")
        pairs.append((weight, bias))
    if next(remaining, None) is not None:
        raise ValueError("More task biases than biased expert maps.")
    return pairs


def task_variables(
    maps: Sequence[ExpertWeights], weights: Sequence[Any], biases: Sequence[Any]
) -> dict[str, Any]:
    """Serialize the task increments in optimizer order."""
    w_specs, b_specs = _task_variable_specs(maps)
    return {
        spec.name: to_numpy_array(value)
        for specs, values in ((w_specs, weights), (b_specs, biases))
        for spec, value in zip(specs, values, strict=True)
    }


def load_task_variables(
    maps: Sequence[ExpertWeights], variables: dict[str, Any]
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    """Restore the task increments and return all unconsumed variables."""
    weights, biases = _task_variable_specs(maps)
    remaining = variables.copy()

    def load(spec: _TaskVariable) -> np.ndarray:
        value = np.asarray(remaining.pop(spec.name), dtype=spec.dtype)
        if value.shape != spec.shape:
            raise ValueError(
                f"Expected {spec.name} with shape {spec.shape}, got {value.shape}."
            )
        return value

    return [load(v) for v in weights], [load(v) for v in biases], remaining
