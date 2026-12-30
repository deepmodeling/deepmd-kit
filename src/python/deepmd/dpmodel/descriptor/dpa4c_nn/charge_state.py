# SPDX-License-Identifier: LGPL-3.0-or-later
r"""Frame-level charge and spin-multiplicity conditioning for DPA4C.

The same nuclear geometry can be a cation, a neutral or an anion, and can be
a singlet or a triplet, with genuinely different energies and forces. The
descriptor therefore accepts one integer pair per frame, the total charge
:math:`Q_f` in units of the elementary charge and the spin multiplicity
:math:`M_f`, and turns it into two vectors that reach the two places where
the type embedding enters DPA4C:

- :math:`\mathbf w_f`, added to the centre type embedding, which the
  descriptor emits as its trailing output block;
- :math:`\mathbf y_f`, added to the hidden pre-activation of the ordered
  type-pair encoder, which conditions the scale, shift, mode-mixing and spin
  tables of every ordered pair.

Each frame adds a learned bias to the first pair preactivation. The
linear projection of the ordered type pairs is shared across frames.
For a fixed charge and multiplicity, the type shift and pair bias can be
folded into their corresponding tables.

This module is unrelated to :mod:`~deepmd.dpmodel.descriptor.dpa4c_nn.spin`,
which carries a per-atom magnetic moment. The two are independent inputs and
may be used together.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.array_api import (
    NativeOP,
)
from deepmd.dpmodel.nn.network import (
    resolve_swiglu_hidden_width,
)
from deepmd.dpmodel.nn.seed import (
    child_seed,
)
from deepmd.dpmodel.precision import (
    DEFAULT_PRECISION,
)
from deepmd.dpmodel.serialization import (
    check_version_compatibility,
)

from ..dpa4_nn.mlp import (
    SwiGLUMLP,
)
from ..type_tables import (
    SeZMTypeEmbedding,
    frame_embedding_features,
    frame_embedding_tables,
    zero_projection,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.array_api import (
        Array,
    )


class ChargeStateEmbedding(NativeOP):
    r"""Embed the frame charge and spin multiplicity into two condition vectors.

    The two integers are embedded independently and mixed by one bias-free
    SwiGLU trunk whose single output head is split into the two routes:

    .. math::

       [\mathbf w_f \Vert \mathbf y_f]
       = \operatorname{SwiGLU}\bigl(
           [\,E^{Q}_{Q_f}\Vert E^{M}_{M_f}\,]W_{\rm in}
         \bigr)W_{\rm out}.

    Charge and multiplicity share one nonlinear pathway rather than
    contributing two additive embeddings. They are not independent degrees of
    freedom: the number of unpaired electrons has the parity of the electron
    count, so changing the charge by one flips it, and the structural
    response to a spin-state change depends on the oxidation state it happens
    in. An additive decomposition can represent neither coupling.

    The output projection is zero initialized, so an untrained descriptor is
    independent of the condition for every value of it. This keeps the fixed
    output calibration, which is measured once before training, free of a
    random condition offset.

    Parameters
    ----------
    channels
        Width :math:`C_0` of the centre type embedding, and of each of the
        two integer embedding tables.
    pair_hidden_width
        Width :math:`2H_{\rm pair}` of the ordered pair encoder's hidden
        pre-activation.
    swiglu_width_multiple
        Alignment of the hidden width of the condition encoder.
    precision
        Parameter precision.
    trainable
        Whether the condition parameters receive optimizer updates.
    seed
        Random seed.

    Raises
    ------
    ValueError
        If ``channels`` or ``pair_hidden_width`` is not positive.
    """

    _type_embedding_cls = SeZMTypeEmbedding
    _mlp_cls = SwiGLUMLP

    def __init__(
        self,
        channels: int,
        pair_hidden_width: int,
        *,
        swiglu_width_multiple: int = 8,
        precision: str = DEFAULT_PRECISION,
        trainable: bool = True,
        seed: int | list[int] | None = None,
    ) -> None:
        if channels <= 0:
            raise ValueError(f"`channels` must be positive, got {channels}")
        if pair_hidden_width <= 0:
            raise ValueError(
                f"`pair_hidden_width` must be positive, got {pair_hidden_width}"
            )
        self.channels = int(channels)
        self.pair_hidden_width = int(pair_hidden_width)
        self.swiglu_width_multiple = int(swiglu_width_multiple)
        self.precision = str(precision)
        self.trainable = bool(trainable)

        self.charge_embedding, self.spin_embedding = frame_embedding_tables(
            self._type_embedding_cls,
            self.channels,
            precision=self.precision,
            trainable=self.trainable,
            seed=seed,
        )
        hidden_width = resolve_swiglu_hidden_width(
            self.channels, multiple=self.swiglu_width_multiple
        )
        output_width = self.channels + self.pair_hidden_width
        self.network = self._mlp_cls(
            [2 * self.channels, hidden_width, output_width],
            precision=self.precision,
            trainable=self.trainable,
            seed=child_seed(seed, 2),
        )
        zero_projection(self.network.layers[-1])

    def call(self, charge_spin: Array) -> tuple[Array, Array]:
        """Embed the frame conditions into the two condition vectors.

        Parameters
        ----------
        charge_spin
            Frame conditions with shape ``(nf, 2)``, holding the total charge
            and the spin multiplicity as exactly representable integers.

        Returns
        -------
        type_shift
            Centre type-embedding shift with shape ``(nf, channels)``.
        pair_hidden_bias
            Ordered pair encoder pre-activation bias with shape
            ``(nf, pair_hidden_width)``.
        """
        features = frame_embedding_features(
            charge_spin, self.charge_embedding, self.spin_embedding
        )
        logits = self.network(features)
        return logits[:, : self.channels], logits[:, self.channels :]

    def serialize(self) -> dict[str, Any]:
        """Serialize the condition embedding.

        Returns
        -------
        dict[str, Any]
            Versioned configuration and the nested embedding tables and trunk.
        """
        data = {
            "@class": "ChargeStateEmbedding",
            "@version": 2 if self.swiglu_width_multiple != 8 else 1,
            "channels": self.channels,
            "pair_hidden_width": self.pair_hidden_width,
            "precision": self.precision,
            "trainable": self.trainable,
            "charge_embedding": self.charge_embedding.serialize(),
            "spin_embedding": self.spin_embedding.serialize(),
            "network": self.network.serialize(),
        }
        if self.swiglu_width_multiple != 8:
            data["swiglu_width_multiple"] = self.swiglu_width_multiple
        return data

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> ChargeStateEmbedding:
        """Deserialize a :class:`ChargeStateEmbedding`.

        Parameters
        ----------
        data
            Versioned dictionary produced by :meth:`serialize`.

        Returns
        -------
        ChargeStateEmbedding
            Reconstructed condition embedding.

        Raises
        ------
        ValueError
            If the payload does not describe a :class:`ChargeStateEmbedding`.
        """
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 2, 1)
        if data.pop("@class") != "ChargeStateEmbedding":
            raise ValueError("Invalid serialized class for ChargeStateEmbedding")
        charge_embedding = data.pop("charge_embedding")
        spin_embedding = data.pop("spin_embedding")
        network = data.pop("network")
        obj = cls(**data)
        obj.charge_embedding = cls._type_embedding_cls.deserialize(charge_embedding)
        obj.spin_embedding = cls._type_embedding_cls.deserialize(spin_embedding)
        obj.network = cls._mlp_cls.deserialize(network)
        return obj
