# SPDX-License-Identifier: LGPL-3.0-or-later
"""Type embeddings and one-hot input remapping."""

import array_api_compat
import numpy as np

from deepmd.components import (
    check_version_compatibility,
)
from deepmd.dpmodel.array_api import (
    Array,
    NativeOP,
    xp_asarray_nodetach,
    xp_take_rows,
)
from deepmd.dpmodel.binding import (
    set_buffer,
)
from deepmd.dpmodel.elements.configuration import (
    ECONF_DIM,
    normalized_electronic_configuration_embedding,
)
from deepmd.dpmodel.elements.type_map import (
    remap_type_rows,
    transfer_rows_and_has_new_types,
)
from deepmd.dpmodel.nn.network import (
    EmbeddingNet,
    NativeLayer,
    canonical_activation,
    residual_copies,
)
from deepmd.dpmodel.nn.seed import (
    child_seed,
)
from deepmd.dpmodel.precision import (
    PRECISION_DICT,
)


def remap_atype_to_padding(atype: Array, ntypes_with_padding: int) -> Array:
    """Map negative placeholder types to a padded table's final row.

    Parameters
    ----------
    atype : Array
        Atom-type indices. Negative entries denote virtual or padding atoms.
    ntypes_with_padding : int
        Number of rows in a table that reserves its final row for padding.

    Returns
    -------
    Array
        Atom-type indices with every negative entry replaced by
        ``ntypes_with_padding - 1``.

    Notes
    -----
    Use this mapping only for tables with a dedicated final padding row.
    Mask invalid types before indexing unpadded tables such as ``davg`` and
    ``dstd``.
    """
    xp = array_api_compat.array_namespace(atype)
    return xp.where(
        atype >= 0,
        atype,
        xp.full_like(atype, ntypes_with_padding - 1),
    )


def take_type_embedding(type_embedding: Array, atype: Array) -> Array:
    """Gather type embeddings, mapping virtual atom types to the padding row.

    Parameters
    ----------
    type_embedding : Array
        Type-embedding table whose final row is reserved for virtual or
        padding atoms.
    atype : Array
        Atom-type indices with arbitrary shape. Negative entries denote
        virtual or padding atoms.

    Returns
    -------
    Array
        Gathered embeddings with shape ``(*atype.shape,
        type_embedding.shape[-1])``.

    Notes
    -----
    ``TypeEmbedNet`` reconstructs a literal zero padding row on every call.
    ``SeZMTypeEmbedding`` stores its reserved row in the trainable embedding
    array and initializes it to zero. This helper guarantees selection of the
    reserved row; the table implementation remains responsible for keeping
    that row neutral.

    Negative placeholder types must be remapped explicitly because negative
    gather indices either wrap or fail depending on the array backend.
    """
    xp = array_api_compat.array_namespace(atype)
    indices = remap_atype_to_padding(atype, type_embedding.shape[0])
    indices = xp.astype(indices, xp.int64, copy=False)
    if atype.ndim == 1:
        return xp_take_rows(type_embedding, indices)
    values = xp_take_rows(type_embedding, xp.reshape(indices, (-1,)))
    return xp.reshape(values, (*atype.shape, type_embedding.shape[-1]))


def _remap_one_hot(
    layer: NativeLayer,
    indices: list[int],
    has_new_type: bool,
    seed: list[int] | None,
    resnet_dt: bool,
) -> None:
    r"""Preserve the first layer's output for retained one-hot rows.

    For a linear activation the row-dependent contribution is
    :math:`W_t d + R_t`, where :math:`d` is the optional timestep and
    :math:`R_t` is the residual row. After remapping, the weight absorbs
    the difference between the original and target residuals.
    """
    matrix = layer.w
    xp = array_api_compat.array_namespace(matrix)
    device = array_api_compat.device(matrix)
    old_width, features = matrix.shape
    new_width = len(indices)
    old_skip = residual_copies(old_width, features) if layer.resnet else 0
    new_skip = residual_copies(new_width, features) if layer.resnet else 0
    activation = canonical_activation(layer.activation_function)
    if (old_skip or new_skip) and activation != "linear":
        raise ValueError(
            "Remapping a residual type embedding requires a linear activation."
        )

    if has_new_type:
        fresh = np.random.default_rng(seed).random((new_width, features))
        extension = xp.asarray(fresh, dtype=matrix.dtype, device=device)
        matrix = xp.concat([matrix, extension], axis=0)
    weights = remap_type_rows(matrix, indices)
    if not old_skip and not new_skip:
        layer.set_weight("w", weights)
        return

    def residual(width: int, copies: int) -> Array:
        eye = xp.eye(width, dtype=matrix.dtype, device=device)
        return eye if copies == 1 else xp.concat([eye, eye], axis=-1)

    # A fresh row has no source residual. Its sampled contribution is
    # independent of whether the target width activates a skip connection.
    delta = xp.zeros_like(weights)
    if old_skip:
        old = residual(old_width, old_skip)
        if has_new_type:
            old = xp.concat([old, delta], axis=0)
        delta = remap_type_rows(old, indices)
    if new_skip:
        delta = delta - residual(new_width, new_skip)
    if layer.idt is not None and not new_skip:
        # A non-residual target stores the timestep in its affine parameters.
        weights = weights * layer.idt
        if layer.b is not None:
            layer.set_weight("b", layer.b * layer.idt)
        layer.set_weight("idt", None)
    elif layer.idt is not None:
        zero = layer.idt == 0
        if xp.any(zero & (delta != 0)):
            raise ValueError(
                "A zero timestep prevents compensating a changed type residual."
            )
        delta = delta / xp.where(zero, xp.ones_like(layer.idt), layer.idt)
    elif new_skip and resnet_dt:
        layer.set_weight("idt", xp.ones(features, dtype=matrix.dtype, device=device))
    layer.set_weight("w", weights + delta)


class TypeEmbedNet(NativeOP):
    r"""Type embedding network.

    Each atom type :math:`t` is represented by a one-hot vector
    :math:`\mathbf e_t` (or an electronic-configuration vector), then mapped
    by an embedding network :math:`\mathcal N`:

    .. math::

       \mathbf T_t=\mathcal N(\mathbf e_t).

    If ``padding`` is enabled, an additional all-zero row represents padded
    neighbor-list entries.

    Parameters
    ----------
    ntypes : int
        Number of atom types.
    neuron : list[int]
        Widths of the embedding layers.
    resnet_dt : bool
        Scale the activated branch of a residual layer by a learned timestep.
    activation_function : str
        Activation of the embedding layers.
    precision : str
        Floating point precision of the parameters.
    trainable : bool
        Whether to optimize the embedding parameters.
    seed : int or list[int] or None
        Entropy for parameter initialization.
    padding : bool
        Append an all-zero row for padding atoms.
    use_econf_tebd : bool
        Use electronic configurations as input in place of one-hot vectors.
    use_tebd_bias : bool
        Add a bias in each layer.
    type_map : list[str] or None
        Element names in atom type order.
    """

    embedding_cls = EmbeddingNet

    def __init__(
        self,
        *,
        ntypes: int,
        neuron: list[int],
        resnet_dt: bool = False,
        activation_function: str = "tanh",
        precision: str = "default",
        trainable: bool = True,
        seed: int | list[int] | None = None,
        padding: bool = False,
        use_econf_tebd: bool = False,
        use_tebd_bias: bool = False,
        type_map: list[str] | None = None,
        _embedding: EmbeddingNet | None = None,
    ) -> None:
        self.ntypes = ntypes
        self.neuron = neuron
        self.seed = seed
        self.resnet_dt = resnet_dt
        self.precision = precision
        self.activation_function = str(activation_function)
        self.trainable = trainable
        self.padding = padding
        self.use_econf_tebd = use_econf_tebd
        self.use_tebd_bias = use_tebd_bias
        self.type_map = type_map
        embed_input_dim = ntypes
        if self.use_econf_tebd:
            econf, embed_input_dim = get_econf_tebd(
                self.type_map, precision=self.precision
            )
            set_buffer(self, "econf_tebd", econf)
        if _embedding is not None:
            self.embedding_net = _embedding
            return
        self.embedding_net = self.embedding_cls(
            embed_input_dim,
            self.neuron,
            self.activation_function,
            self.resnet_dt,
            self.precision,
            seed=self.seed,
            bias=self.use_tebd_bias,
            trainable=trainable,
        )

    def call(self) -> Array:
        r"""Return all type embeddings :math:`\mathbf T_t=\mathcal N(\mathbf e_t)`."""
        sample_array = self.embedding_net[0].w
        xp = array_api_compat.array_namespace(sample_array)
        if not self.use_econf_tebd:
            embed = self.embedding_net(
                xp.eye(
                    self.ntypes,
                    dtype=sample_array.dtype,
                    device=array_api_compat.device(sample_array),
                )
            )
        else:
            backend_econf_tebd = xp_asarray_nodetach(
                xp,
                self.econf_tebd,
                dtype=sample_array.dtype,
                device=array_api_compat.device(sample_array),
            )
            embed = self.embedding_net(backend_econf_tebd)
        if self.padding:
            embed_pad = xp.zeros(
                (1, embed.shape[-1]),
                dtype=embed.dtype,
                device=array_api_compat.device(embed),
            )
            embed = xp.concat([embed, embed_pad], axis=0)
        return embed

    @classmethod
    def deserialize(cls, data: dict) -> "TypeEmbedNet":
        """Restore the recorded network and rebuild electronic inputs."""
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), 2, 1)
        data_cls = data.pop("@class")
        if data_cls != "TypeEmbedNet":
            raise ValueError(f"Expected a TypeEmbedNet record, got {data_cls}.")

        embedding_net = cls.embedding_cls.deserialize(data.pop("embedding"))
        # Version 1 always includes bias vectors.
        data.setdefault("use_tebd_bias", True)
        return cls(_embedding=embedding_net, **data)

    def serialize(self) -> dict:
        """Store the type order and learned network without derived inputs."""
        return {
            "@class": "TypeEmbedNet",
            "@version": 2,
            "ntypes": self.ntypes,
            "seed": self.seed,
            "neuron": self.neuron,
            "resnet_dt": self.resnet_dt,
            "precision": self.precision,
            "activation_function": self.activation_function,
            "trainable": self.trainable,
            "padding": self.padding,
            "use_econf_tebd": self.use_econf_tebd,
            "use_tebd_bias": self.use_tebd_bias,
            "type_map": self.type_map,
            "embedding": self.embedding_net.serialize(),
        }

    def change_type_map(self, type_map: list[str]) -> None:
        """Remap learned one-hot rows or rebuild electronic inputs in target order.

        A residual on either the original or target one-hot input requires
        a linear first layer so its contribution can be absorbed into the
        learned matrix.
        """
        if self.type_map is None:
            raise ValueError("Remapping types requires the source type_map.")
        indices, has_new_type = transfer_rows_and_has_new_types(self.type_map, type_map)
        if self.use_econf_tebd:
            econf, _ = get_econf_tebd(type_map, precision=self.precision)
            set_buffer(self, "econf_tebd", econf)
        else:
            first = self.embedding_net[0]
            # Reserve the child stream after the last initialized layer.
            seed = child_seed(self.seed, len(self.neuron))
            _remap_one_hot(first, indices, has_new_type, seed, self.resnet_dt)
            self.embedding_net.in_dim = first.dim_in()
        self.type_map = type_map
        self.ntypes = len(type_map)


def validate_econf_types(type_map: list[str]) -> None:
    """Check that every type has a tabulated electronic configuration."""
    missing = [
        name
        for name in type_map
        if name not in normalized_electronic_configuration_embedding
    ]
    if missing:
        raise ValueError(f"Unknown elements in type_map: {missing}.")


def get_econf_tebd(
    type_map: list[str] | None, precision: str = "default"
) -> tuple[Array, int]:
    """Read the normalized spin occupations in model type order."""
    if type_map is None:
        raise ValueError("Electronic configuration embeddings require type_map.")
    validate_econf_types(type_map)
    table = normalized_electronic_configuration_embedding
    embeddings = np.array([table[t] for t in type_map], dtype=PRECISION_DICT[precision])
    return embeddings, ECONF_DIM
