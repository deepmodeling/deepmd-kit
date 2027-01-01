# SPDX-License-Identifier: LGPL-3.0-or-later
"""Type and frame-condition tables shared by DPA4 and DPA4C."""

from __future__ import (
    annotations,
)

import math
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import numpy as np
import torch

from deepmd.dpmodel.conditions.charge_state import (
    CHARGE_OFFSET,
    CHARGE_TABLE_ROWS,
    MULTIPLICITY_TABLE_ROWS,
)
from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
    precision_name,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.descriptor.representation.features import (
    TypeEmbedding,
)
from deepmd.dpmodel.elements.prior import (
    ELEMENT_PRIOR_FEATURES,
    element_prior,
)
from deepmd.dpmodel.elements.type_map import (
    map_pair_exclude_types,
    remap_type_rows,
    source_rows_for_target_types,
)
from deepmd.dpmodel.nn.layers.type_embed import (
    remap_atype_to_padding,
)
from deepmd.dpmodel.nn.state.module import (
    Module,
    set_buffer,
    set_parameter,
)
from deepmd.dpmodel.nn.state.parameters import (
    variables_with_prefix,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
    xp_asarray_nodetach,
    xp_matmul,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
        DescrptDPA4,
    )
    from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
        DescrptDPA4C,
    )
    from deepmd.dpmodel.nn.layers.network import (
        NativeLayer,
    )
    from deepmd.tensors.array_api import (
        Array,
    )


class TypeSelection:
    """Select a subset or permutation of known elements for fine-tuning.

    Parameters
    ----------
    source
        Type symbols of the pretrained descriptor in checkpoint order.
    target
        Type symbols of the target descriptor in input order.
    """

    def __init__(self, source: list[str] | None, target: list[str]) -> None:
        if source is None:
            raise ValueError("A unique source type map is required for fine-tuning.")
        self.indices = source_rows_for_target_types(source, target)
        missing = sorted(
            name for name, i in zip(target, self.indices, strict=True) if i < 0
        )
        if missing:
            raise ValueError(f"No pretrained weights for new elements {missing}.")
        self.padded = [*self.indices, len(source)]
        self.type_map = list(target)

    def rows(self, value: Array, *, padding: bool = True) -> Array:
        """Gather a table with or without a final padding row."""
        selected = remap_type_rows(value, self.padded if padding else self.indices)
        if isinstance(value, torch.nn.Parameter):
            return torch.nn.Parameter(selected, requires_grad=value.requires_grad)
        return selected


def remap_descriptor_types(
    descriptor: DescrptDPA4 | DescrptDPA4C, selection: TypeSelection
) -> None:
    """Apply a validated element selection to shared descriptor state."""
    descriptor.type_map = selection.type_map
    descriptor.ntypes = len(selection.indices)
    descriptor.type_embedding.remap_types(selection)
    descriptor.reinit_exclude(
        map_pair_exclude_types(descriptor.exclude_types, selection.indices)
    )
    if descriptor.contact_clamp is not None:
        descriptor.contact_clamp.remap_types(selection.indices)
    if descriptor.use_spin is not None:
        descriptor.use_spin = [descriptor.use_spin[i] for i in selection.indices]


class ElementPrior(Module):
    r"""Residual prior of the standardized periodic-table descriptors of a type.

    Each embedding adds a shared projection of eight standardized
    features selected in model type order.

    .. math::

        p_t = f_t W, \qquad f_t = (d_t - \mu) / \sigma,

    where :func:`deepmd.dpmodel.elements.prior.element_descriptors` supplies
    :math:`d_t`. The column means and scales cover the full periodic table.
    The projection matrix ``W`` has shape (8, embed_dim) and starts at zero,
    preserving the initial learned embedding exactly.

    The prior is constant per type at inference.
    :meth:`SeZMTypeEmbedding.fold_element_prior` adds the projection to the
    learned table at export so each step needs only one lookup.

    Parameters
    ----------
    type_map
        Element symbols; the index in this list is the ``atype`` value.
    ntypes
        Number of atom types.
    embed_dim
        Width of the embedding the prior feeds.
    precision
        Parameter precision.
    trainable
        Whether the projection is trainable.
    padding
        Whether the embedding it feeds appends one all-zero padding row.

    Notes
    -----
    Loading a checkpoint restores the recorded standardized rows, means,
    scales and projection.
    """

    def __init__(
        self,
        *,
        type_map: list[str],
        ntypes: int,
        embed_dim: int,
        precision: str = DEFAULT_PRECISION,
        trainable: bool = True,
        padding: bool = True,
    ) -> None:
        super().__init__()
        self.ntypes = int(ntypes)
        self.embed_dim = int(embed_dim)
        self.type_map = list(type_map)
        self.precision = precision
        self.trainable = bool(trainable)
        self.padding = bool(padding)
        if self.ntypes <= 0:
            raise ValueError("`ntypes` must be positive")
        if len(self.type_map) != self.ntypes:
            raise ValueError(
                f"`type_map` holds {len(self.type_map)} elements, expected {self.ntypes}"
            )
        if self.embed_dim <= 0:
            raise ValueError("`embed_dim` must be positive")
        prec = PRECISION_DICT[self.precision.lower()]

        # === Step 1. Select standardized rows in model type order ===
        standardized, mean, scale = element_prior(self.type_map)
        set_buffer(self, "prior_features", standardized.astype(prec))
        set_buffer(self, "prior_mean", mean.astype(prec))
        set_buffer(self, "prior_scale", scale.astype(prec))

        # === Step 2. Register the projection at zero ===
        set_parameter(
            self,
            "adamw_element_prior",
            np.zeros((len(ELEMENT_PRIOR_FEATURES), self.embed_dim), dtype=prec),
            trainable=self.trainable,
        )

    def remap_types(self, selection: TypeSelection) -> None:
        """Reorder standardized features while preserving their mean and scale."""
        self.ntypes = len(selection.indices)
        self.type_map = selection.type_map
        features = selection.rows(self.prior_features, padding=False)
        set_buffer(self, "prior_features", features)

    def call(self) -> Any:
        """Return the prior of every type.

        Returns
        -------
        Array
            Prior with shape ``(ntypes + int(padding), embed_dim)``, whose
            padding row is zero.
        """
        xp = array_api_compat.array_namespace(self.adamw_element_prior)
        device = array_api_compat.device(self.adamw_element_prior)
        features = xp_asarray_nodetach(xp, self.prior_features, device=device)
        weight = xp_asarray_nodetach(xp, self.adamw_element_prior, device=device)
        prior = xp_matmul(features, weight)  # (ntypes, embed_dim)
        # Materialize a dense table so constant folding and the compiled
        # gather use the same strides.
        indices = xp.arange(self.ntypes, dtype=xp.int64, device=device)
        prior = xp.take(prior, indices, axis=0)
        if not self.padding:
            return prior
        zeros = xp.zeros((1, self.embed_dim), dtype=prior.dtype, device=device)
        return xp.concat((prior, zeros), axis=0)

    _VARIABLES = ("prior_features", "prior_mean", "prior_scale", "adamw_element_prior")

    def variables(self) -> dict[str, np.ndarray]:
        """Return the stored arrays keyed by their state-dict names."""
        return {name: to_numpy_array(getattr(self, name)) for name in self._VARIABLES}

    def load_variables(self, variables: dict[str, Any]) -> None:
        """Restore every prior array with its configured shape."""
        prec = PRECISION_DICT[self.precision.lower()]
        for name in self._VARIABLES:
            value = variables.get(name)
            shape = getattr(self, name).shape
            if value is None or np.shape(value) != shape:
                raise ValueError(
                    f"Element prior requires {name} with shape {shape}, "
                    f"got {None if value is None else np.shape(value)}."
                )
            array = np.asarray(value, dtype=prec)
            if name == "adamw_element_prior":
                set_parameter(self, name, array, trainable=self.trainable)
            else:
                set_buffer(self, name, array)

    def _config(self) -> dict[str, Any]:
        return {
            "type_map": self.type_map,
            "ntypes": self.ntypes,
            "embed_dim": self.embed_dim,
            "precision": precision_name(self.precision),
            "trainable": self.trainable,
            "padding": self.padding,
        }

    def serialize(self) -> dict[str, Any]:
        """Serialize the element prior and its training-time standardization."""
        return {
            "@class": "ElementPrior",
            "@version": 1,
            "config": self._config(),
            "@variables": self.variables(),
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> ElementPrior:
        """Deserialize an ElementPrior from a dict."""
        data = data.copy()
        data_cls = data.pop("@class")
        if data_cls != "ElementPrior":
            raise ValueError(f"Invalid class for ElementPrior: {data_cls}")
        version = int(data.pop("@version"))
        check_version_compatibility(version, 1, 1)
        obj = cls(**data.pop("config"))
        obj.load_variables(data.pop("@variables"))
        return obj

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        yield self.adamw_element_prior, "adamw"


class SeZMTypeEmbedding(Module):
    """
    Learned SeZM type table with an optional residual element prior.

    Parameters
    ----------
    ntypes
        Number of atom types.
    embed_dim
        Embedding dimension.
    precision
        Parameter precision.
    seed
        Random seed for initialization.
    trainable
        Whether parameters are trainable.
    padding
        Whether to append one all-zero padding row.
    element_prior
        Residual prior added to every gathered row (see :class:`ElementPrior`),
        or None for a plain learned table.
    """

    def __init__(
        self,
        *,
        ntypes: int,
        embed_dim: int,
        precision: str = DEFAULT_PRECISION,
        seed: int | list[int] | None = None,
        trainable: bool = True,
        padding: bool = True,
        element_prior: ElementPrior | None = None,
    ) -> None:
        super().__init__()
        self.ntypes = int(ntypes)
        self.embed_dim = int(embed_dim)
        self.precision = precision
        self.seed = seed
        self.trainable = bool(trainable)
        self.padding = bool(padding)
        self.element_prior = element_prior
        set_buffer(self, "_folded_table", None, persistent=False)
        if self.ntypes <= 0:
            raise ValueError("`ntypes` must be positive")
        if self.embed_dim <= 0:
            raise ValueError("`embed_dim` must be positive")
        prec = PRECISION_DICT[self.precision.lower()]

        n_rows = self.ntypes + int(self.padding)
        init_std = 1.0 / math.sqrt(float(self.ntypes + self.embed_dim))
        rng = np.random.default_rng(child_seed(seed, 0))
        table = np.empty((n_rows, self.embed_dim), dtype=prec)
        table[: self.ntypes] = rng.normal(
            0.0, init_std, size=(self.ntypes, self.embed_dim)
        )
        if self.padding:
            table[self.ntypes] = 0.0
        set_parameter(self, "adam_type_embedding", table, trainable=self.trainable)

    def remap_types(self, selection: TypeSelection) -> None:
        """Keep the learned rows and the exact prior stored in the checkpoint."""
        self._folded_table = None
        self.ntypes = len(selection.indices)
        table = selection.rows(self.adam_type_embedding, padding=self.padding)
        set_parameter(self, "adam_type_embedding", table, trainable=self.trainable)
        if self.element_prior is not None:
            self.element_prior.remap_types(selection)

    def element_features(self, type_map: tuple[str, ...]) -> TypeEmbedding:
        """Expose the table used for inference and its fixed input rows separately."""
        prior = self.element_prior
        return TypeEmbedding(
            self(),
            type_map,
            padding_row=len(type_map) if self.padding else None,
            prior=None if prior is None else prior.prior_features,
        )

    def _composed_table(self) -> Array:
        """Add the projected prior after appending its zero padding row."""
        table = self.adam_type_embedding[...]
        return table if self.element_prior is None else table + self.element_prior()

    def call(self, atype: Any | None = None) -> Any:
        """
        Gather type embeddings.

        Parameters
        ----------
        atype
            Atom types with shape (...). Valid type range is [0, ntypes-1].
            Negative types select the final row when padding is enabled.
            Omit the indices to return the complete table, including any
            padding row.

        Returns
        -------
        Array
            Gathered type embeddings with shape ``(..., embed_dim)`` when
            ``atype`` is provided. Otherwise, the complete table with shape
            ``(ntypes + int(padding), embed_dim)``.
        """
        use_folded = self._folded_table is not None and not self.training
        if atype is None:
            return self._folded_table if use_folded else self._composed_table()

        # Gather each live table separately to preserve the accumulation
        # order of the projection gradients for repeated type indices.
        source = self._folded_table if use_folded else self.adam_type_embedding
        xp = array_api_compat.array_namespace(atype)
        weight = xp_asarray_nodetach(
            xp, source[...], device=array_api_compat.device(atype)
        )
        # Flattening provides one backend-neutral gather while preserving every
        # leading batch or graph dimension on restoration.
        index = xp.astype(xp.reshape(atype, (-1,)), xp.int64)
        if self.padding:
            index = remap_atype_to_padding(index, self.ntypes + 1)
        out = xp.take(weight, index, axis=0)
        if not use_folded and self.element_prior is not None:
            prior = xp_asarray_nodetach(
                xp, self.element_prior(), device=array_api_compat.device(atype)
            )
            out = out + xp.take(prior, index, axis=0)
        return xp.reshape(out, (*atype.shape, self.embed_dim))

    @torch.no_grad()
    def fold_element_prior(self) -> None:
        """Compose the element prior into the type table for export.

        The prior is a constant per type, so one addition is exact: every
        gathered row is the sum the unfolded call forms, in the same precision
        and the same order. Stored as a non-persistent buffer so device moves
        follow the module while training always differentiates the live tables.

        Raises
        ------
        RuntimeError
            In training mode, where a frozen table would diverge from the
            projection the optimizer keeps updating.
        """
        if self.training:
            raise RuntimeError("the element prior folds only in evaluation mode")
        if self.element_prior is None:
            return
        self._folded_table = self._composed_table()

    def _variables(self) -> dict[str, np.ndarray]:
        variables = {"adam_type_embedding": to_numpy_array(self.adam_type_embedding)}
        if self.element_prior is not None:
            variables.update(
                {
                    f"element_prior.{key}": value
                    for key, value in self.element_prior.variables().items()
                }
            )
        return variables

    def _load_variables(self, variables: dict[str, Any]) -> None:
        prec = PRECISION_DICT[self.precision.lower()]
        self._folded_table = None
        table = np.asarray(variables["adam_type_embedding"], dtype=prec)
        shape = self.adam_type_embedding.shape
        if table.shape != shape:
            raise ValueError(
                f"Expected adam_type_embedding with shape {shape}, got {table.shape}."
            )
        set_parameter(self, "adam_type_embedding", table, trainable=self.trainable)
        prior = variables_with_prefix(variables, "element_prior.")
        if self.element_prior is not None:
            self.element_prior.load_variables(prior)
        elif prior:
            raise ValueError("Unexpected element_prior variables in a plain embedding.")

    def serialize(self) -> dict[str, Any]:
        """Serialize the learned type table and its optional element prior."""
        config = {
            "ntypes": self.ntypes,
            "embed_dim": self.embed_dim,
            "precision": precision_name(self.precision),
            "trainable": self.trainable,
            "padding": self.padding,
            "seed": None,
        }
        if self.element_prior is not None:
            config["element_prior"] = self.element_prior._config()
        return {
            "@class": "SeZMTypeEmbedding",
            "@version": 1,
            "config": config,
            "@variables": self._variables(),
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> SeZMTypeEmbedding:
        """Deserialize a SeZMTypeEmbedding from a dict."""
        data = data.copy()
        data_cls = data.pop("@class")
        if data_cls != "SeZMTypeEmbedding":
            raise ValueError(f"Invalid class for SeZMTypeEmbedding: {data_cls}")
        version = int(data.pop("@version"))
        check_version_compatibility(version, 1, 1)
        config = dict(data.pop("config"))
        if config.get("element_prior") is not None:
            config["element_prior"] = ElementPrior(**config["element_prior"])
        obj = cls(**config)
        obj._load_variables(data.pop("@variables"))
        return obj

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        yield self.adam_type_embedding, "adam"

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> SeZMTypeEmbedding:
        """Recompose a prepared table in the destination precision."""
        folded = self._folded_table is not None
        super()._apply(fn, recurse=recurse)
        if folded and recurse:
            self.fold_element_prior()
        return self

    def _clear_inference_weights(self) -> None:
        """Discard the table composed from the embedding and prior weights."""
        super()._clear_inference_weights()
        self._folded_table = None


def frame_embedding_tables(
    channels: int,
    *,
    precision: str,
    trainable: bool,
    seed: int | list[int] | None,
) -> tuple[SeZMTypeEmbedding, SeZMTypeEmbedding]:
    """Construct the unpadded charge and multiplicity tables in checkpoint order."""

    def table(rows: int, index: int) -> SeZMTypeEmbedding:
        return SeZMTypeEmbedding(
            ntypes=rows,
            embed_dim=channels,
            precision=precision,
            seed=child_seed(seed, index),
            trainable=trainable,
            padding=False,
        )

    return table(CHARGE_TABLE_ROWS, 0), table(MULTIPLICITY_TABLE_ROWS, 1)


def frame_embedding_features(
    charge_spin: Array,
    charge_embedding: SeZMTypeEmbedding,
    spin_embedding: SeZMTypeEmbedding,
) -> Array:
    """Concatenate the embeddings of each frame's total charge and multiplicity."""
    xp = array_api_compat.array_namespace(charge_spin)
    charge = xp.astype(charge_spin[:, 0], xp.int64) + CHARGE_OFFSET
    multiplicity = xp.astype(charge_spin[:, 1], xp.int64)
    return xp.concat((charge_embedding(charge), spin_embedding(multiplicity)), axis=-1)


def zero_projection(layer: NativeLayer) -> None:
    """Initialize a conditioning projection without changing its bias."""
    xp = array_api_compat.array_namespace(layer.w)
    layer.set_weight("w", xp.zeros_like(layer.w))
