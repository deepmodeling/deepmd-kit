# SPDX-License-Identifier: LGPL-3.0-or-later
"""Ordered type-pair FiLM cache for DPA4C."""

from __future__ import (
    annotations,
)

import math
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.array_api import (
    NativeOP,
    to_numpy_array,
    xp_asarray_nodetach,
)
from deepmd.dpmodel.binding import (
    set_buffer,
    set_parameter,
)
from deepmd.dpmodel.nn.network import (
    resolve_swiglu_hidden_width,
)
from deepmd.dpmodel.nn.parameters import (
    restore_parameters,
    serialize_parameters,
)
from deepmd.dpmodel.nn.seed import (
    child_seed,
)
from deepmd.dpmodel.precision import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
)
from deepmd.dpmodel.serialization import (
    check_version_compatibility,
)

from ..dpa4_nn.mlp import (
    SwiGLUMLP,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.descriptor.type_tables import (
        TypeSelection,
    )


class PairHeads(NamedTuple):
    """Ordered conditioning tables for scalar and spin channels."""

    scale: Any
    shift: Any
    mixing: Any | None
    spin_scale: Any | None
    spin_shift: Any | None


class PairConditioning(NamedTuple):
    """Shared pair heads and the independent magnetic projections."""

    heads: PairHeads
    spin_mixing: Any | None
    soc: Any | None


class OrderedPairFiLM(NativeOP):
    r"""Map type embeddings to the ordered finite type-pair cache.

    For center type :math:`a` and neighbor type :math:`b`, the network
    evaluates

    .. math::

       z_{ab}&=[T_a\Vert T_b],\\
       h_{ab}&=\operatorname{SwiGLU}(z_{ab}W_{\rm in}),\\
       [s_{ab},d_{ab},u_{ab},p_{ab},q_{ab}]&=0.1\,h_{ab}W_{\rm out},\\
       \gamma_{ab}&=1+\tanh(s_{ab}),\\
       \beta_{ab}&=T_a+T_b+\tanh(d_{ab}),\\
       U_{ab}&=\tanh(u_{ab}),\\
       \gamma^{s}_{ab}&=\tanh(a^{\gamma}+p_{ab}),\qquad
       \beta^{s}_{ab}=\tanh(a^{\beta}+q_{ab}).

    A recorded prior extends each embedding in :math:`z_{ab}` with its
    fixed type attributes. The shift anchor uses only :math:`T_a+T_b`.
    For a fixed frame condition the network evaluates the finite pair table
    once, and compressed inference stores its outputs. Bounding the residuals
    keeps the cache well conditioned in ``float32``:
    :math:`\gamma` stays in :math:`(0,2)`, and the residual parts of
    :math:`\beta`, :math:`U`, :math:`\gamma^{s}` and :math:`\beta^{s}` stay in
    :math:`(-1,1)`.

    The spin scale :math:`\gamma^{s}` is signed, unlike its geometric
    counterpart. The exchange interaction of an ordered pair may be either
    ferromagnetic or antiferromagnetic, and the radial map is shared across
    pairs, so the sign has to be available in the pair cache.

    That sign freedom rules out the structural anchor the geometric heads use
    -- the constant one for :math:`\gamma`, the type embedding for
    :math:`\beta` -- and the SwiGLU trunk is bias free, so without an anchor
    of their own the two spin heads would emerge from a small centred product
    and start several orders of magnitude below the geometric tables. The
    descriptor calibration would then freeze a preconditioner at a scale the
    first optimizer steps immediately leave. Both heads are therefore anchored
    on a learned per-channel offset :math:`a`, initialized to
    :math:`\pm\operatorname{artanh}` of :attr:`_SPIN_ANCHOR_MAGNITUDE` with an
    independent random sign per channel. Each anchor gives a magnitude of
    0.5 at zero pair logit.

    Parameters
    ----------
    channels
        Type-embedding and FiLM channel width :math:`C`.
    radial_modes
        Number :math:`R` of shared radial mode profiles each ordered pair
        mixes. Zero omits the mixing table.
    spin_channels
        Number :math:`C_s` of ordered spin scale and shift channels. Zero
        omits the spin tables.
    decoupled_spin_head
        Whether to project the spin tables independently of the scalar tables.
    soc_channels
        Number of ordered scale and shift pairs for spin-orbit profiles.
        Zero omits the projection.
    swiglu_width_multiple
        Alignment of each hidden layer in the shared encoder.
    n_layers
        Number of hidden layers in the shared encoder.
    periodic_prior
        Optional fixed attributes for each type, including the zero padding row.
    precision
        Parameter precision.
    trainable
        Whether the pair-encoder weights are trainable.
    seed
        Random seed.

    Raises
    ------
    ValueError
        If ``channels`` is not positive or a projection width is negative.
    """

    _OUTPUT_SCALE = 0.1

    #: Magnitude of the spin anchors at zero pair logit. It is the same order as
    #: the geometric scale and shift and stays well clear of the saturated
    #: region of the bounding nonlinearity, whose derivative there is 0.75.
    _SPIN_ANCHOR_MAGNITUDE = 0.5

    parameter_names = (
        "adamw_spin_head",
        "adamw_soc_pair_film",
        "adam_spin_scale_anchor",
        "adam_spin_shift_anchor",
    )

    _mlp_cls = SwiGLUMLP

    def __init__(
        self,
        channels: int,
        radial_modes: int = 0,
        spin_channels: int = 0,
        *,
        decoupled_spin_head: bool = False,
        soc_channels: int = 0,
        swiglu_width_multiple: int = 8,
        n_layers: int = 1,
        periodic_prior: np.ndarray | None = None,
        precision: str = DEFAULT_PRECISION,
        trainable: bool = True,
        seed: int | list[int] | None = None,
    ) -> None:
        if channels <= 0:
            raise ValueError(f"`channels` must be positive, got {channels}")
        if radial_modes < 0:
            raise ValueError(f"`radial_modes` must be non-negative, got {radial_modes}")
        if spin_channels < 0:
            raise ValueError(
                f"`spin_channels` must be non-negative, got {spin_channels}"
            )
        if soc_channels < 0:
            raise ValueError(f"`soc_channels` must be non-negative, got {soc_channels}")
        if not isinstance(n_layers, int) or isinstance(n_layers, bool) or n_layers < 1:
            raise ValueError(f"`n_layers` must be a positive integer, got {n_layers}")
        self.channels = int(channels)
        self.radial_modes = int(radial_modes)
        self.spin_channels = int(spin_channels)
        self.decoupled_spin_head = bool(decoupled_spin_head)
        self.soc_channels = int(soc_channels)
        self.swiglu_width_multiple = int(swiglu_width_multiple)
        self.n_layers = int(n_layers)
        self.precision = str(precision)
        self.trainable = bool(trainable)
        precision_dtype = PRECISION_DICT[self.precision.lower()]
        if periodic_prior is None:
            self.periodic_prior = None
        else:
            prior_arr = np.asarray(periodic_prior, dtype=precision_dtype)
            if prior_arr.ndim != 2 or prior_arr.shape[1] <= 0:
                raise ValueError(
                    f"`periodic_prior` must have shape (T+1, P), got {prior_arr.shape}"
                )
            set_buffer(self, "periodic_prior", prior_arr)
        # Only the input projection reads the optional table. All hidden
        # widths depend on the embedding width alone.
        input_dim = 2 * (self.channels + self.prior_dim)
        self.hidden_dim = resolve_swiglu_hidden_width(
            2 * self.channels, multiple=self.swiglu_width_multiple
        )
        geo_output_dim = self.channels * (2 + self.radial_modes)
        output_dim = (
            geo_output_dim
            if self.decoupled_spin_head
            else geo_output_dim + 2 * self.spin_channels
        )
        self.network = self._mlp_cls(
            [input_dim, *([self.hidden_dim] * self.n_layers), output_dim],
            output_scale=self._OUTPUT_SCALE,
            precision=self.precision,
            trainable=self.trainable,
            seed=child_seed(seed, 0),
        )

        def projection(width: int, index: int) -> np.ndarray:
            rng = np.random.default_rng(child_seed(seed, index))
            return rng.normal(
                0.0, self.hidden_dim**-0.5, (self.hidden_dim, width)
            ).astype(precision_dtype)

        set_parameter(
            self,
            "adamw_spin_head",
            projection(self.spin_channels * (2 + self.radial_modes), 2)
            if self.decoupled_spin_head and self.spin_channels
            else None,
            trainable=self.trainable,
        )
        set_parameter(
            self,
            "adamw_soc_pair_film",
            projection(2 * self.soc_channels, 4) if self.soc_channels else None,
            trainable=self.trainable,
        )
        if self.spin_channels == 0:
            # The anchors exist only alongside the spin head they bias.
            self.adam_spin_scale_anchor = None
            self.adam_spin_shift_anchor = None
        else:
            rng = np.random.default_rng(child_seed(seed, 1))
            offset = math.atanh(self._SPIN_ANCHOR_MAGNITUDE)
            signs = rng.integers(0, 2, size=(2, self.spin_channels)) * 2.0 - 1.0
            set_parameter(
                self,
                "adam_spin_scale_anchor",
                (offset * signs[0]).astype(precision_dtype),
                trainable=self.trainable,
            )
            set_parameter(
                self,
                "adam_spin_shift_anchor",
                (offset * signs[1]).astype(precision_dtype),
                trainable=self.trainable,
            )

    @property
    def prior_dim(self) -> int:
        """Number of fixed attributes per type in the recorded pair table."""
        return 0 if self.periodic_prior is None else self.periodic_prior.shape[1]

    def check_type_count(self, ntypes: int) -> None:
        """Require one prior row per real type and one padding row."""
        if (
            self.periodic_prior is not None
            and self.periodic_prior.shape[0] != ntypes + 1
        ):
            raise ValueError(
                f"`periodic_prior` must have {ntypes + 1} rows including padding, "
                f"got {self.periodic_prior.shape[0]}"
            )

    def remap_types(self, selection: TypeSelection) -> None:
        """Keep the recorded prior in embedding order, including the padding row."""
        if self.periodic_prior is not None:
            set_buffer(self, "periodic_prior", selection.rows(self.periodic_prior))

    @property
    def pair_hidden_width(self) -> int:
        """Return the width of the encoder's hidden pre-activation."""
        return 2 * self.hidden_dim

    def pair_latent(self, type_embedding: Any) -> tuple[Any, Any]:
        """Build the condition-independent ordered-pair state.

        Both returned tables are functions of the ordered type pair alone.
        Splitting them off lets a frame-level condition enter as an additive
        pre-activation bias, which one shared projection over the finite type
        table then serves for every frame.

        Parameters
        ----------
        type_embedding
            Complete type table with shape ``(T + 1, channels)``, where the
            trailing row is the zero padding type.

        Returns
        -------
        pre_activation
            Hidden affine pre-activation with shape
            ``((T + 1) ** 2, pair_hidden_width)``.
        base_shift
            Structural shift anchor :math:`T_a + T_b` with shape
            ``((T + 1) ** 2, channels)``.
        """
        xp = array_api_compat.array_namespace(type_embedding)
        ntypes = type_embedding.shape[0]
        if self.periodic_prior is None:
            node_feat = type_embedding
        else:
            prior = xp_asarray_nodetach(
                xp,
                self.periodic_prior,
                dtype=type_embedding.dtype,
                device=array_api_compat.device(type_embedding),
            )
            node_feat = xp.concat([type_embedding, prior], axis=-1)
        feat_dim = node_feat.shape[-1]
        pair_shape = (ntypes, ntypes, feat_dim)
        pair_input = xp.reshape(
            xp.concat(
                [
                    xp.broadcast_to(node_feat[:, None, :], pair_shape),
                    xp.broadcast_to(node_feat[None, :, :], pair_shape),
                ],
                axis=-1,
            ),
            (-1, 2 * feat_dim),
        )
        return (
            self.network.call_hidden_affine(pair_input),
            xp.reshape(
                type_embedding[:, None, :] + type_embedding[None, :, :],
                (-1, self.channels),
            ),
        )

    def _project_heads(self, hidden: Any, base_shift: Any) -> PairHeads:
        """Project radial tables and the two anchored spin tables."""
        xp = array_api_compat.array_namespace(hidden)
        device = array_api_compat.device(hidden)

        def anchored(anchor: Any, block: Any) -> Any:
            """Bound one spin head around its learned per-channel offset."""
            return xp.tanh(
                block
                + xp_asarray_nodetach(
                    xp,
                    anchor,
                    dtype=block.dtype,
                    device=device,
                )
            )

        c_out = self.channels
        shift_end = 2 * c_out
        mixing_end = shift_end + c_out * self.radial_modes
        logits = self.network.call_output(hidden)
        spin_scale = spin_shift = None
        if self.spin_channels:
            width = self.spin_channels
            if self.adamw_spin_head is None:
                spin_logits = logits[..., mixing_end:]
            else:
                projection = self.adamw_spin_head[:, : 2 * width]
                spin_logits = (hidden @ projection) * self._OUTPUT_SCALE
            spin_scale = anchored(self.adam_spin_scale_anchor, spin_logits[..., :width])
            spin_shift = anchored(self.adam_spin_shift_anchor, spin_logits[..., width:])

        return PairHeads(
            1.0 + xp.tanh(logits[..., :c_out]),
            base_shift + xp.tanh(logits[..., c_out:shift_end]),
            None
            if self.radial_modes == 0
            else xp.reshape(
                xp.tanh(logits[..., shift_end:mixing_end]),
                (*logits.shape[:-1], c_out, self.radial_modes),
            ),
            spin_scale,
            spin_shift,
        )

    def conditioning(
        self,
        pre_activation: Any,
        base_shift: Any,
        *,
        include_soc: bool = False,
    ) -> PairConditioning:
        """Project the pair heads and independent magnetic terms from one state."""
        hidden = self.network.call_hidden_from_affine(pre_activation)
        heads = self._project_heads(hidden, base_shift)
        spin_mixing = None
        if self.adamw_spin_head is not None and self.radial_modes:
            xp = array_api_compat.array_namespace(hidden)
            projection = self.adamw_spin_head[:, 2 * self.spin_channels :]
            logits = (hidden @ projection) * self._OUTPUT_SCALE
            spin_mixing = xp.reshape(
                xp.tanh(logits),
                (*logits.shape[:-1], self.spin_channels, self.radial_modes),
            )
        soc = (
            hidden @ self.adamw_soc_pair_film
            if include_soc and self.adamw_soc_pair_film is not None
            else None
        )
        return PairConditioning(heads, spin_mixing, soc)

    def heads(self, pre_activation: Any, base_shift: Any) -> PairHeads:
        """Finish the conditioning tables from a hidden pre-activation.

        Every operation acts on the trailing axis, so the same head applies
        to the finite ordered-pair table and to a per-edge expansion of it.

        Parameters
        ----------
        pre_activation
            Hidden affine pre-activation with shape
            ``(..., pair_hidden_width)``.
        base_shift
            Structural shift anchor with shape ``(..., channels)``.

        Returns
        -------
        scale
            Radial scales with shape ``(..., channels)``.
        shift
            Radial shifts with shape ``(..., channels)``.
        mixing
            Mode-mixing matrices with shape
            ``(..., channels, radial_modes)``, or ``None`` when
            ``radial_modes`` is zero.
        spin_scale
            Spin scales with shape ``(..., spin_channels)``, or ``None`` when
            ``spin_channels`` is zero.
        spin_shift
            Spin shifts with the same shape as ``spin_scale``.
        """
        hidden = self.network.call_hidden_from_affine(pre_activation)
        return self._project_heads(hidden, base_shift)

    def call(self, type_embedding: Any, hidden_bias: Any = None) -> PairHeads:
        """Build the ordered scale, shift, mixing, and spin tables.

        Parameters
        ----------
        type_embedding
            Complete type table with shape ``(T + 1, channels)``, where the
            trailing row is the zero padding type.
        hidden_bias
            Optional frame-condition bias with shape
            ``(pair_hidden_width,)``, added to the hidden pre-activation of
            every ordered pair. ``None`` leaves the cache unconditioned.

        Returns
        -------
        scale
            Ordered radial scales with shape ``((T + 1) ** 2, channels)``.
        shift
            Ordered radial shifts with shape ``((T + 1) ** 2, channels)``.
        mixing
            Ordered mode-mixing matrices with shape
            ``((T + 1) ** 2, channels, radial_modes)``, or ``None`` when
            ``radial_modes`` is zero.
        spin_scale
            Ordered spin scales with shape
            ``((T + 1) ** 2, spin_channels)``, or ``None`` when
            ``spin_channels`` is zero.
        spin_shift
            Ordered spin shifts with the same shape as ``spin_scale``.
        """
        pre_activation, base_shift = self.pair_latent(type_embedding)
        if hidden_bias is not None:
            pre_activation = pre_activation + hidden_bias
        return self.heads(pre_activation, base_shift)

    def serialize(self) -> dict[str, Any]:
        """Serialize the ordered pair encoder.

        Returns
        -------
        dict[str, Any]
            Versioned configuration, pair-encoder parameters and optional
            spin projections and anchors.
        """
        variables = serialize_parameters(self)
        if self.periodic_prior is not None:
            variables["periodic_prior"] = to_numpy_array(self.periodic_prior)
        version = 1
        if self.decoupled_spin_head or self.swiglu_width_multiple != 8:
            version = 2
        if (
            self.n_layers != 1
            or self.periodic_prior is not None
            or self.adamw_soc_pair_film is not None
        ):
            version = 3
        data: dict[str, Any] = {
            "@class": "OrderedPairFiLM",
            "@version": version,
            "channels": self.channels,
            "radial_modes": self.radial_modes,
            "spin_channels": self.spin_channels,
            "precision": self.precision,
            "trainable": self.trainable,
            "network": self.network.serialize(),
            "@variables": variables,
        }
        if self.decoupled_spin_head:
            data["decoupled_spin_head"] = True
        if self.swiglu_width_multiple != 8:
            data["swiglu_width_multiple"] = self.swiglu_width_multiple
        if self.n_layers != 1:
            data["n_layers"] = self.n_layers
        if self.soc_channels:
            data["soc_channels"] = self.soc_channels
        return data

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> OrderedPairFiLM:
        """Deserialize an :class:`OrderedPairFiLM`.

        Parameters
        ----------
        data
            Versioned dictionary produced by :meth:`serialize`.

        Returns
        -------
        OrderedPairFiLM
            Reconstructed ordered type-pair module.

        Raises
        ------
        ValueError
            If the payload does not describe an :class:`OrderedPairFiLM`.
        """
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 3, 1)
        if data.pop("@class") != "OrderedPairFiLM":
            raise ValueError("Invalid serialized class for OrderedPairFiLM")
        network = data.pop("network")
        variables = data.pop("@variables").copy()
        periodic_prior = variables.pop("periodic_prior", None)
        obj = cls(**data, periodic_prior=periodic_prior)
        expected = obj.network.mlp_layers[0]
        if network["mlp_layers"][0] != expected:
            raise ValueError(
                f"OrderedPairFiLM expects {expected} inputs for {obj.channels} "
                f"channels and {obj.prior_dim} prior columns per type, "
                f"got {network['mlp_layers'][0]}."
            )
        restore_parameters(obj, variables)
        obj.network = cls._mlp_cls.deserialize(network)
        return obj
