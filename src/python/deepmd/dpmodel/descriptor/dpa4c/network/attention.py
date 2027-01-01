# SPDX-License-Identifier: LGPL-3.0-or-later
"""Attention of the further DPA4C message-passing blocks."""

from __future__ import (
    annotations,
)

import itertools
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import numpy as np
from torch.nn import (
    ModuleList,
)

from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
    is_half_precision,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.descriptor.dpa4c.embedding.mlp import (
    SwiGLUMLP,
    deserialize_projection,
)
from deepmd.dpmodel.descriptor.dpa4c.moments.aggregation import (
    degree_offsets,
)
from deepmd.dpmodel.descriptor.dpa4c.moments.gram import (
    orthonormal_columns,
)
from deepmd.dpmodel.descriptor.embedding.type_tables import (
    zero_projection,
)
from deepmd.dpmodel.nn.layers.activation import (
    softplus_t,
)
from deepmd.dpmodel.nn.layers.network import (
    NativeLayer,
)
from deepmd.dpmodel.nn.state.module import (
    Module,
    set_buffer,
    set_parameter,
)
from deepmd.dpmodel.nn.state.parameters import (
    restore_parameters,
    serialize_parameters,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.tensors.array_api import (
    xp_asarray_nodetach,
    xp_sigmoid,
)
from deepmd.tensors.segments import (
    segment_sum,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    import torch

    from deepmd.tensors.array_api import (
        Array,
    )


def soft_saturate(value: Any, knee: float | Array) -> Any:
    r"""Map every entry through :math:`x/\sqrt{1+(x/x_0)^2}`.

    The map is the identity to first order and bounds its output by the knee
    :math:`x_0`; its slope decays as :math:`|x|^{-3}` far beyond it.

    Parameters
    ----------
    value
        Input tensor in any Array API namespace.
    knee
        Positive saturation ceiling as a number or a zero-dimensional array.

    Returns
    -------
    Any
        Bounded tensor with the shape and dtype of ``value``.
    """
    xp = array_api_compat.array_namespace(value)
    device = array_api_compat.device(value)
    knee_scalar = (
        xp.full((), knee, dtype=value.dtype, device=device)
        if isinstance(knee, (float, int))
        else xp_asarray_nodetach(xp, knee, dtype=value.dtype, device=device)
    )
    # Rescale by max(|x|, x_0) so squaring stays finite in half precision.
    # Selecting the sign branches directly with ``where`` avoids ``abs`` and
    # ``maximum``, whose symbolic first derivative in PyTorch (``aten.sgn``)
    # queries concrete tensor sizes during second-order backward and
    # specializes dynamic node and edge axes.
    scale = xp.where(
        value >= knee_scalar,
        value,
        xp.where(value <= -knee_scalar, -value, knee_scalar),
    )
    scaled_value = value / scale
    scaled_knee = knee_scalar / scale
    return (
        knee_scalar
        * scaled_value
        / xp.sqrt(scaled_value * scaled_value + scaled_knee * scaled_knee)
    )


class BlockAttention(Module):
    r"""Attention of one further message-passing block.

    Block :math:`k` reads the moments :math:`X^{(k-1)}` and the calibrated
    invariants :math:`D^{(k-1)}` of the previous block. Every node carries
    saturated equivariant keys, one per head :math:`h` and non-scalar degree,

    .. math::

       K_{jh}^{(\ell)}=X_j^{(\ell)}A_h^{(\ell)}\Big/
       \sqrt{1+|X_j^{(\ell)}A_h^{(\ell)}|^2/\kappa^2},

    and every edge :math:`j\to i` reads the fields of its source along the
    bond towards the center, :math:`F_{ij\ell h}=B^{(\ell)}(\hat u_{ji})\cdot
    K_{jh}^{(\ell)}`, which measure how the environment of the neighbor is
    oriented relative to the bond. The logit of amplitude channel :math:`c`
    sums three terms of the neighbor,

    .. math::

       a_{ijc}=\sum_\ell g_{\ell h}F_{ij\ell h}+s_{jc}
       +\bigl[\mathrm{SiLU}\bigl(\tilde D_jW_D+F_{ij}W_F
       +\tilde\phi_{ij}W_\phi\bigr)W_O\bigr]_c,\qquad h=c\bmod H:

    a field per head, the encoded state :math:`s_j` of its saturated
    invariants :math:`\tilde D_j`, and a hidden layer that reads the state,
    every field and the saturated first-block amplitude
    :math:`\tilde\phi_{ij}` together. The hidden layer lets the effect of the
    neighbor on a channel depend on the distance and the type pair of the
    edge, which a factor of the neighbor alone cannot express. Every
    first-block amplitude is rescaled by
    :math:`m_{ijc}=1+\chi_k(r_{ij})\tanh a_{ijc}`, which lies in
    :math:`[0,2]` allowing for rounding, so a neighbor cannot invert its message.

    The keys of the neighbors also enter the non-scalar moments of the
    center, which receive the directions of the second shell through an
    envelope-weighted softmax of the capped logits of the leading :math:`H`
    channels with a null mass :math:`\zeta_{ih}` that the center sets:

    .. math::

       \Delta X_i^{(\ell)}=\sum_h\frac{\sum_j\mu_{ijh}\rho_{ijh}K_{jh}^{(\ell)}}
       {\zeta_{ih}+\sum_j\mu_{ijh}}O_h^{(\ell)},\qquad
       \mu_{ijh}=\chi_k^2\chi_{ij}^2e^{a_{\max}\tanh(a_{ijh}/a_{\max})},
       \qquad a_{\max}=2,

    with a radial weight :math:`\rho_{ijh}` of the saturated amplitude.
    Saturation bounds the invariant features and amplitudes supplied to the
    learned maps, as well as the norms of the projected keys.

    At initialization the amplitude multiplier is one and transport vanishes,
    so each block reproduces the first block's moments. Both corrections
    vanish at the block cutoff through the C³ envelope :math:`\chi_k`.
    A distributed caller refreshes only the source rows returned by
    :meth:`node_features` before evaluating the edges.

    Parameters
    ----------
    degree_channels
        Channel widths of degrees zero through ``lmax``.
    descriptor_dim
        Width of the calibrated invariants that the encoders read.
    precision
        Parameter precision.
    trainable
        Whether the parameters are trainable.
    seed
        Random seed reserved for the block.
    """

    #: Number :math:`H` of heads, each with its own keys, field gains and
    #: softmax; amplitude channel :math:`c` follows head :math:`c \bmod H`.
    HEADS = 2
    #: Hidden width of the state encoder.
    STATE_WIDTH = 16
    #: Knee of the saturation of the calibrated invariants.
    STATE_KNEE = 2.0
    #: Knee :math:`\kappa` of the saturation of the keys.
    KEY_KNEE = 1.5
    #: Knee of the saturation of the amplitude that the learned maps read.
    AMPLITUDE_KNEE = 1.5
    #: Cap :math:`c` of the softmax logit.
    LOGIT_CAP = 2.0
    #: Floor of the null mass of the softmax.
    NULL_FLOOR = 1.0e-6

    parameter_names = ("adam_field_gain",)
    #: Serialized sub-modules in checkpoint registration order.
    _MODULES = (
        "state_encoder",
        "hidden_state",
        "hidden_field",
        "hidden_amplitude",
        "hidden_output",
        "transport_radial",
        "transport_outputs",
        "null_mass",
        "key_projections",
    )

    def __init__(
        self,
        degree_channels: list[int],
        descriptor_dim: int,
        *,
        precision: str = DEFAULT_PRECISION,
        trainable: bool = True,
        seed: int | list[int] | None = None,
    ) -> None:
        super().__init__()
        self.degree_channels = [int(width) for width in degree_channels]
        self.descriptor_dim = int(descriptor_dim)
        self.precision = str(precision)
        self.trainable = bool(trainable)
        self.degree_offsets = degree_offsets(self.degree_channels)
        dtype = PRECISION_DICT[self.precision]
        channels = self.degree_channels[0]
        n_degree = len(self.degree_channels) - 1
        heads = self.HEADS
        seeds = itertools.count()

        def layer(n_in: int, n_out: int, zero: bool) -> NativeLayer:
            built = NativeLayer(
                n_in,
                n_out,
                bias=False,
                precision=self.precision,
                trainable=self.trainable,
                seed=child_seed(seed, next(seeds)),
            )
            if zero:
                zero_projection(built)
            return built

        # === Step 1. Keys with orthonormal columns where the width allows ===
        key_projections = []
        for degree in range(1, n_degree + 1):
            width = self.degree_channels[degree]
            projection = layer(width, heads, zero=False)
            weight = orthonormal_columns(
                width,
                heads,
                np.random.default_rng(child_seed(seed, next(seeds))),
                dtype,
                positive_diagonal=False,
            )
            projection.set_weight("w", weight)
            key_projections.append(projection)

        # === Step 2. Logit terms of the neighbor ===
        set_parameter(
            self,
            "adam_field_gain",
            np.zeros((n_degree, heads), dtype=dtype),
            trainable=self.trainable,
        )
        self.state_encoder = SwiGLUMLP(
            [self.descriptor_dim, self.STATE_WIDTH, channels],
            precision=self.precision,
            trainable=self.trainable,
            seed=child_seed(seed, next(seeds)),
        )
        zero_projection(self.state_encoder.layers[-1])
        self.hidden_state = layer(self.descriptor_dim, channels, zero=False)
        self.hidden_field = layer(n_degree * heads, channels, zero=False)
        self.hidden_amplitude = layer(channels, channels, zero=False)
        self.hidden_output = layer(channels, channels, zero=True)

        # === Step 3. Transport of the neighbor keys ===
        self.transport_radial = layer(channels, heads, zero=False)
        self.transport_outputs = ModuleList(
            [
                layer(heads, self.degree_channels[degree], zero=True)
                for degree in range(1, n_degree + 1)
            ],
        )
        self.null_mass = NativeLayer(
            self.descriptor_dim,
            heads,
            bias=True,
            precision=self.precision,
            trainable=self.trainable,
            seed=child_seed(seed, next(seeds)),
        )
        zero_projection(self.null_mass)
        # softplus(0.5413) = 1 gives the null the mass of one full edge.
        self.null_mass.set_weight("b", np.full(heads, 0.5413, dtype=dtype))
        # The checkpoint places the per-degree keys after the null-mass head.
        self.key_projections = ModuleList(key_projections)

        # === Step 4. Head assignment and reflection signs ===
        # Amplitude channel c follows head c mod H. The fields read the bond
        # towards the center, and B_l(-u) = (-1)^l B_l(u).
        set_buffer(
            self,
            "head_index",
            np.arange(channels, dtype=np.int64) % heads,
            persistent=False,
        )
        set_buffer(
            self,
            "reflection_sign",
            np.concatenate(
                [
                    np.full(2 * degree + 1, (-1.0) ** degree, dtype=dtype)
                    for degree in range(1, n_degree + 1)
                ]
            ),
            persistent=False,
        )

    @property
    def harmonic_width(self) -> int:
        """Return the number of non-scalar harmonic components ``(L + 1)^2 - 1``."""
        return len(self.degree_channels) ** 2 - 1

    @property
    def key_width(self) -> int:
        """Return the width of the keys in the source features."""
        return self.harmonic_width * self.HEADS

    # === Node features ===

    def node_features(
        self,
        moments: Any,
        invariants: Any,
    ) -> tuple[Any, Any]:
        """Project the source and center features from a shared node state.

        Parameters
        ----------
        moments
            Normalized moments of the previous block with shape ``(N, S)``;
            columns past the geometric degrees are not read.
        invariants
            Calibrated invariants of the previous block with shape
            ``(N, descriptor_dim)``.

        Returns
        -------
        sources
            Source features with shape ``(N, key_width + 2 * C_0)``. The keys
            are harmonic-major with the heads innermost, followed by the
            state and the neighbor term of the hidden layer.
        centers
            Center null-mass logits with shape ``(N, H)``.
        """
        xp = array_api_compat.array_namespace(moments)
        n_node = moments.shape[0]
        blocks = []
        for degree, projection in enumerate(self.key_projections, start=1):
            start, end = self.degree_offsets[degree : degree + 2]
            block = projection(
                xp.reshape(
                    moments[:, start:end],
                    (n_node, 2 * degree + 1, self.degree_channels[degree]),
                )
            )
            # The saturation acts on the norm of every head, which keeps its
            # direction and therefore its transformation law.
            dtype = block.dtype
            if is_half_precision(dtype):
                block = xp.astype(block, xp.float32)
            norm_squared = xp.sum(block * block, axis=1, keepdims=True)
            key = block / xp.sqrt(1.0 + norm_squared / (self.KEY_KNEE * self.KEY_KNEE))
            blocks.append(xp.astype(key, dtype, copy=False))
        keys = xp.reshape(xp.concat(blocks, axis=1), (n_node, self.key_width))
        saturated = soft_saturate(invariants, self.STATE_KNEE)
        sources = xp.concat(
            [
                keys,
                self.state_encoder(saturated),
                self.hidden_state(saturated),
            ],
            axis=1,
        )
        return sources, self.null_mass(saturated)

    # === Edge evaluation ===

    def call(
        self,
        sources: Any,
        centers: Any,
        amplitude: Any,
        basis: Any,
        envelope: Any,
        block_envelope: Any,
        src: Any,
        dst: Any,
    ) -> tuple[Any, Any]:
        """Evaluate the rescaled amplitudes and the transported moments.

        Parameters
        ----------
        sources
            Source features of every node with shape ``(N, key_width + 2 * C_0)``.
        centers
            Null-mass logits for the attention denominator with shape ``(N, H)``.
        amplitude
            Enveloped first-block edge amplitudes with shape ``(E, C_0)``.
        basis
            Cartesian harmonics of the edge directions with shape
            ``(E, (lmax + 1) ** 2)``.
        envelope
            Masked C³ envelope of the first block with shape ``(E,)``.
        block_envelope
            C³ envelope at the cutoff of this block with shape ``(E,)``.
        src, dst
            Source and destination node of every edge with shape ``(E,)``.

        Returns
        -------
        amplitude
            Edge amplitudes of this block with shape ``(E, C_0)``.
        transport
            Transported non-scalar moments with shape ``(N, S_geo - C_0)``.
        """
        xp = array_api_compat.array_namespace(sources)
        device = array_api_compat.device(sources)
        heads = self.HEADS
        channels = self.degree_channels[0]
        # Each part of the source features is gathered on its own, so every
        # backward scatters narrow cotangents instead of one zero-padded row
        # of the full width.
        n_edge = src.shape[0]
        key_end = self.key_width
        state_end = key_end + channels
        keys = xp.reshape(
            xp.take(sources[:, :key_end], src, axis=0),
            (n_edge, self.harmonic_width, heads),
        )
        state = xp.take(sources[:, key_end:state_end], src, axis=0)
        hidden = xp.take(sources[:, state_end:], src, axis=0)
        saturated = soft_saturate(amplitude, self.AMPLITUDE_KNEE)

        # === Step 1. Fields of the neighbor along the reversed bond ===
        sign = xp_asarray_nodetach(xp, self.reflection_sign, device=device)
        signed = (basis[:, 1:] * sign)[:, :, None] * keys
        fields = []
        start = 0
        for degree in range(1, len(self.degree_channels)):
            size = 2 * degree + 1
            fields.append(xp.sum(signed[:, start : start + size, :], axis=1))
            start += size
        fields = xp.stack(fields, axis=1)  # (E, L, H)

        # === Step 2. Logit of every amplitude channel ===
        gain = xp_asarray_nodetach(xp, self.adam_field_gain, device=device)
        head_index = xp_asarray_nodetach(xp, self.head_index, device=device)
        flat_fields = xp.reshape(
            fields, (n_edge, (len(self.degree_channels) - 1) * heads)
        )
        hidden = (
            hidden + self.hidden_field(flat_fields) + self.hidden_amplitude(saturated)
        )
        logit = (
            xp.take(xp.sum(fields * gain[None], axis=1), head_index, axis=1)
            + state
            + self.hidden_output(hidden * xp_sigmoid(hidden))
        )
        rescaled = amplitude * (1.0 + block_envelope[:, None] * xp.tanh(logit))

        # === Step 3. Softmax transport of the neighbor keys ===
        # Promote half-precision operands so fourth-power envelope masses do
        # not underflow early and small null denominators stay invertible.
        n_node = sources.shape[0]
        source_dtype = sources.dtype
        promote = is_half_precision(source_dtype)
        radial_weight = self.transport_radial(saturated)
        head_logits = logit[:, :heads]
        if promote:
            envelope = xp.astype(envelope, xp.float32)
            block_envelope = xp.astype(block_envelope, xp.float32)
            head_logits = xp.astype(head_logits, xp.float32)
            centers = xp.astype(centers, xp.float32)
            radial_weight = xp.astype(radial_weight, xp.float32)
            keys = xp.astype(keys, xp.float32)
        weight = envelope * block_envelope
        capped = self.LOGIT_CAP * xp.tanh(head_logits / self.LOGIT_CAP)
        mass = (weight * weight)[:, None] * xp.exp(capped)  # (E, H)
        denominator = (
            segment_sum(mass, dst, n_node) + softplus_t(centers) + self.NULL_FLOOR
        )
        weighted = (mass * radial_weight)[:, None, :] * keys
        reduced = segment_sum(
            xp.reshape(weighted, (n_edge, self.key_width)), dst, n_node
        )
        reduced = (
            xp.reshape(reduced, (n_node, self.harmonic_width, heads))
            / denominator[:, None, :]
        )
        if promote:
            reduced = xp.astype(reduced, source_dtype)
        transported = []
        start = 0
        for degree, output in enumerate(self.transport_outputs, start=1):
            size = 2 * degree + 1
            transported.append(
                xp.reshape(
                    output(reduced[:, start : start + size, :]),
                    (n_node, size * self.degree_channels[degree]),
                )
            )
            start += size
        return rescaled, xp.concat(transported, axis=1)

    def serialize(self) -> dict[str, Any]:
        """Serialize the block attention.

        Returns
        -------
        dict[str, Any]
            Versioned configuration and parameters.
        """
        layer_data: dict[str, Any] = {}
        for name in self._MODULES:
            child = getattr(self, name)
            layer_data[name] = (
                child.serialize()
                if hasattr(child, "serialize")
                else [layer.serialize() for layer in child]
            )
        return {
            "@class": "BlockAttention",
            "@version": 1,
            "degree_channels": list(self.degree_channels),
            "descriptor_dim": self.descriptor_dim,
            "precision": self.precision,
            "trainable": self.trainable,
            "layers": layer_data,
            "@variables": serialize_parameters(self),
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> BlockAttention:
        """Deserialize a :class:`BlockAttention`.

        Parameters
        ----------
        data
            Versioned dictionary produced by :meth:`serialize`.

        Returns
        -------
        BlockAttention
            Reconstructed block with restored parameters.

        Raises
        ------
        ValueError
            If the payload does not match the structure of a
            :class:`BlockAttention`.
        """
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        if data.pop("@class") != "BlockAttention":
            raise ValueError("Invalid serialized class for BlockAttention")
        layer_data = data.pop("layers")
        variables = data.pop("@variables")
        obj = cls(**data)
        if not isinstance(layer_data, dict):
            raise ValueError("Serialized `layers` of BlockAttention must be a dict.")
        expected = set(cls._MODULES)
        if set(layer_data) != expected:
            raise ValueError(
                "Invalid layers for BlockAttention: "
                f"missing {sorted(expected - layer_data.keys())}, "
                f"unexpected {sorted(layer_data.keys() - expected)}."
            )
        for name in cls._MODULES:
            target = getattr(obj, name)
            record = layer_data[name]
            if hasattr(target, "serialize"):
                setattr(
                    obj,
                    name,
                    deserialize_projection(target, record, f"BlockAttention.{name}"),
                )
                continue
            if not isinstance(record, (list, tuple)) or len(record) != len(target):
                actual = (
                    len(record)
                    if isinstance(record, (list, tuple))
                    else type(record).__name__
                )
                raise ValueError(
                    f"Serialized `{name}` holds {actual} layers, expected "
                    f"{len(target)}."
                )
            loaded = [
                deserialize_projection(layer, item, f"BlockAttention.{name}.{index}")
                for index, (layer, item) in enumerate(zip(target, record, strict=True))
            ]
            setattr(obj, name, ModuleList(loaded))
        restore_parameters(obj, variables)
        return obj

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        yield self.adam_field_gain, "adam"
