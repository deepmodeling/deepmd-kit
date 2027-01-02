# SPDX-License-Identifier: LGPL-3.0-or-later
"""Configuration, message reductions and layer records for Repformer and RepFlow."""

from collections.abc import (
    Sequence,
)
from copy import (
    deepcopy,
)
from dataclasses import (
    asdict,
    dataclass,
    fields,
)
from typing import (
    Any,
    ClassVar,
    Self,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.definition.precision import (
    PRECISION_DICT,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.nn.layers.network import (
    WeightedLayer,
)
from deepmd.dpmodel.nn.state.module import (
    Module,
    parameter_list,
)
from deepmd.tensors.array_api import (
    Array,
    to_numpy_array,
    xp_take_along_axis,
)


@dataclass
class BlockArgs:
    """Named block settings shared by configuration and portable records."""

    def __getitem__(self, key: str) -> Any:
        if any(field.name == key for field in fields(self)):
            return getattr(self, key)
        raise KeyError(key)

    def serialize(self) -> dict[str, Any]:
        """Return the resolved settings in declaration order."""
        return asdict(self)

    @classmethod
    def deserialize(cls, data: Self | dict, *, name: str = "settings") -> Self:
        """Snapshot the settings used for both construction and serialization."""
        if isinstance(data, cls):
            return cls(**data.serialize())
        if isinstance(data, dict):
            return cls(**deepcopy(data))
        raise ValueError(
            f"{name} must be a {cls.__name__} instance or a dict, "
            f"got {type(data).__name__}."
        )


def _check_projection(expected: Any, actual: Any, path: str) -> None:
    """Check each restored affine map against the layer built from the model."""
    if not isinstance(expected, WeightedLayer):
        for name in expected._projections:
            _check_projection(
                getattr(expected, name), getattr(actual, name), f"{path}.{name}"
            )
        return
    for name in ("w", "b", "idt"):
        target, value = getattr(expected, name, None), getattr(actual, name, None)
        shape = None if target is None else tuple(target.shape)
        restored = None if value is None else tuple(value.shape)
        if restored != shape:
            raise ValueError(f"{path}.{name} requires shape {shape}, got {restored}.")


def restore_projection[T](layer: T, record: dict, path: str) -> T:
    """Restore a projection only when it matches the configured layer."""
    restored = type(layer).deserialize(record)
    _check_projection(layer, restored, path)
    return restored


class MessagePassingLayer(Module):
    """Store projections and residual weights in their declared order.

    The constructor binds each active projection to its implementation and
    establishes optimizer order. Loading replaces those entries in place.
    """

    _projections: ClassVar[tuple[str, ...]]
    _residuals: ClassVar[tuple[str, ...]]
    update_style: str

    def _serialize_variables(self) -> dict:
        data = {}
        for name in self._projections:
            layer = getattr(self, name)
            if layer is not None:
                data[name] = layer.serialize()
        if self.update_style == "res_residual":
            data["@variables"] = {
                name: [to_numpy_array(weight) for weight in getattr(self, name)]
                for name in self._residuals
            }
        return data

    def _restore_variables(self, data: dict, index: int) -> None:
        """Load parameters in the order established by the block configuration."""
        check_version_compatibility(data["@version"], 2, 1)
        for name in self._projections:
            layer = getattr(self, name)
            if layer is not None:
                path = f"{type(self).__name__}[{index}].{name}"
                setattr(self, name, restore_projection(layer, data[name], path))
        if self.update_style != "res_residual":
            return
        for name in self._residuals:
            values = data.get("@variables", {}).get(name, data.get(name, []))
            expected = [tuple(weight.shape) for weight in getattr(self, name)]
            actual = [np.shape(weight) for weight in values]
            if actual != expected:
                raise ValueError(
                    f"{type(self).__name__}.{name} requires shapes {expected}, got {actual}."
                )
            setattr(self, name, parameter_list(self, values))


def restore_block(
    block: Any, data: dict, layer_key: str, embeddings: tuple[str, ...]
) -> None:
    """Bind embeddings, layers and slot statistics to the configured block."""
    records = data[layer_key]
    variables = data["@variables"]
    for key, table in (("davg", block.mean), ("dstd", block.stddev)):
        shape = np.shape(variables[key])
        if shape != table.shape:
            raise ValueError(
                f"{type(block).__name__}.{key} requires shape {tuple(table.shape)}, got {shape}."
            )
    if len(records) != len(block.layers):
        raise ValueError(
            f"{type(block).__name__} requires {len(block.layers)} layers, got {len(records)}."
        )
    for name in embeddings:
        layer = getattr(block, name)
        setattr(block, name, restore_projection(layer, data[name], name))
    for index, (layer, record) in enumerate(zip(block.layers, records, strict=True)):
        layer._restore_variables(record, index)
    block.set_stat_mean_and_stddev(variables["davg"], variables["dstd"])


def validate_update(style: str, initialization: str) -> None:
    """Check the residual rule and initialization before constructing weights."""
    if style not in ("res_avg", "res_incr", "res_residual"):
        raise ValueError(f"Unknown update_style {style!r}.")
    if initialization not in ("norm", "const"):
        raise ValueError(
            f"update_residual_init must be 'norm' or 'const', got {initialization!r}."
        )


def get_residual(
    dim: int,
    scale: float,
    mode: str,
    trainable: bool,
    precision: str,
    seed: int | list[int] | None = None,
) -> Array:
    """Initialize one residual weight vector independently of its optimizer slot.

    Frozen projections start with zero residual weights. Trainable projections
    use a normal distribution with standard deviation ``scale`` or the constant
    value ``scale``.
    """
    dtype = PRECISION_DICT[precision]
    if trainable and mode == "norm":
        rng = np.random.default_rng(seed=seed)
        return rng.normal(scale=scale, size=dim).astype(dtype)
    return np.full(dim, scale if trainable else 0.0, dtype=dtype)


def combine_updates(
    updates: list[Array], style: str, residuals: Sequence[Array]
) -> Array:
    r"""Combine a feature with its ordered messages.

    For input :math:`u` and :math:`n` messages :math:`m_i`, ``res_avg`` returns
    :math:`(u + \sum_i m_i) / \sqrt{n+1}`, ``res_incr`` returns
    :math:`u + \sum_i m_i / \sqrt n` and ``res_residual`` returns
    :math:`u + \sum_i r_i m_i`. A feature without messages is unchanged.
    """
    value = updates[0]
    if style == "res_avg":
        for message in updates[1:]:
            value = value + message
        return value / (float(len(updates)) ** 0.5)
    if style == "res_incr":
        if len(updates) > 1:
            scale = 1.0 / (float(len(updates) - 1) ** 0.5)
            for message in updates[1:]:
                value = value + scale * message
        return value
    for weight, message in zip(residuals, updates[1:], strict=True):
        value = value + weight * message
    return value


def local_feature_mapping(
    mapping: Array | None, nloc: int, nall: int, needs_neighbors: bool
) -> Array | None:
    """Require an owner map only for layers that may address extended rows."""
    if not needs_neighbors:
        return None
    if mapping is None and nall != nloc:
        raise ValueError(
            "Provide mapping for extended neighbor indices. For inter-rank "
            "exchange, supply a row exchange to call_graph."
        )
    return mapping


def _make_nei_g1(g1_ext: Array, nlist: Array) -> Array:
    """Gather node rows with shape (nf, nall, ng) into (nf, nloc, nnei, ng)."""
    xp = array_api_compat.array_namespace(g1_ext, nlist)
    nf, nloc, nnei = nlist.shape
    ng = g1_ext.shape[-1]
    index = xp.broadcast_to(
        xp.reshape(nlist, (nf, nloc * nnei, 1)), (nf, nloc * nnei, ng)
    )
    neighbors = xp_take_along_axis(g1_ext, index, axis=1)
    return xp.reshape(neighbors, (nf, nloc, nnei, ng))


_DEGREE_EPS = 1e-4


def _neighbor_scale(
    capacity: int,
    degree: Array | None,
    use_sqrt: bool,
    epsilon: float = _DEGREE_EPS,
) -> Array | float:
    """Normalize by capacity for smooth messages or by degree for masked ones."""
    if degree is None:
        return 1.0 / (float(capacity) ** 0.5 if use_sqrt else float(capacity))
    xp = array_api_compat.array_namespace(degree)
    return 1.0 / (epsilon + (xp.sqrt(degree) if use_sqrt else degree))


def _apply_nlist_mask(features: Array, mask: Array) -> Array:
    """Zero the features of unoccupied neighbor slots."""
    xp = array_api_compat.array_namespace(features, mask)
    return xp.where(mask[..., None], features, xp.zeros_like(features))


def _cal_hg(
    g: Array,
    h: Array,
    nlist_mask: Array,
    sw: Array,
    smooth: bool = True,
    epsilon: float = _DEGREE_EPS,
    use_sqrt_nnei: bool = True,
) -> Array:
    """Contract vector and invariant channels to shape (nf, nloc, 3, ng)."""
    xp = array_api_compat.array_namespace(g, h, nlist_mask, sw)
    g = _apply_nlist_mask(g, nlist_mask)
    degree = None
    if smooth:
        g = g * sw[..., None]
    else:
        degree = xp.sum(xp.astype(nlist_mask, g.dtype), axis=-1)[..., None, None]
    scale = _neighbor_scale(g.shape[2], degree, use_sqrt_nnei, epsilon)
    return xp.matmul(xp.matrix_transpose(h), g) * scale


def _cal_grrg(hg: Array, axis_neuron: int) -> Array:
    """Project (..., 3, ng) onto its first basis vectors and flatten the Gram matrix."""
    xp = array_api_compat.array_namespace(hg)
    gram = xp.matmul(xp.matrix_transpose(hg[..., :axis_neuron]), hg) / 3.0
    return xp.reshape(gram, (*hg.shape[:-2], axis_neuron * hg.shape[-1]))


def symmetrization_op(
    g: Array,
    h: Array,
    nlist_mask: Array,
    sw: Array,
    axis_neuron: int,
    smooth: bool = True,
    epsilon: float = _DEGREE_EPS,
    use_sqrt_nnei: bool = True,
) -> Array:
    """Compute rotational invariants from fixed-width neighbor features."""
    hg = _cal_hg(g, h, nlist_mask, sw, smooth, epsilon, use_sqrt_nnei)
    return _cal_grrg(hg, axis_neuron)
