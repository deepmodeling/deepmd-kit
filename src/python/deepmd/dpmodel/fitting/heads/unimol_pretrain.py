# SPDX-License-Identifier: LGPL-3.0-or-later
"""Uni-Mol v1 pretraining heads.

Ported from Uni-Mol (https://github.com/deepmodeling/Uni-Mol) at commit 90f52c4,
MIT licensed:

    Copyright (c) DP Technology
    This source code is licensed under the MIT license found in the LICENSE
    file in the root directory of that source tree.

The element head reads node features, the coordinate head reads the pair
update and the distance head reads the accumulated pair representation.
Each distance row includes columns for both virtual tokens. The loss masks
unused columns in the fixed output width of ``max_atoms + 2``.
"""

from collections.abc import (
    Callable,
)
from typing import (
    ClassVar,
)

import array_api_compat

from deepmd.dpmodel.assembly.sharing import (
    FITTING_SHARING,
)
from deepmd.dpmodel.definition.precision import (
    safe_cast_array,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.descriptor.unimol.encoder import (
    _LayerGroup,
)
from deepmd.dpmodel.fitting.projection.readout import (
    BaseFitting,
)
from deepmd.dpmodel.fitting.projection.site_outputs import (
    FittingOutputDef,
    OutputVariableDef,
)
from deepmd.dpmodel.nn.layers.network import (
    LayerNorm,
    NativeLayer,
    TwoLayerProjection,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.tensors.array_api import (
    Array,
    xp_check_all,
)


class _ProjectionHead(_LayerGroup):
    """Project node or pair features through a normalized hidden layer."""

    _layer_names = ("dense", "layer_norm", "out_proj")

    def __init__(
        self,
        width: int,
        output_dim: int,
        activation_function: str,
        precision: str,
        seed: int | list[int] | None,
        layer_records: dict | None,
    ) -> None:
        super().__init__()
        self.activation_function = activation_function
        self.precision = precision
        if layer_records is not None:
            self._restore_layers(layer_records, layer_norm=LayerNorm)
            return
        self.dense = NativeLayer(
            width,
            width,
            activation_function=activation_function,
            precision=precision,
            seed=child_seed(seed, 0),
        )
        self.layer_norm = LayerNorm(
            width, precision=precision, seed=child_seed(seed, 1)
        )
        self.out_proj = NativeLayer(
            width, output_dim, bias=True, precision=precision, seed=child_seed(seed, 2)
        )

    def _project(self, features: Array) -> Array:
        return self.out_proj(self.layer_norm(self.dense(features)))

    def _serialize_projection(self) -> dict:
        return {
            "activation_function": self.activation_function,
            "precision": self.precision,
            **self._serialize_layers(),
        }


class MaskLMHead(_ProjectionHead):
    """Predict elements with an output projection untied from token embeddings."""

    def __init__(
        self,
        embed_dim: int,
        output_dim: int,
        activation_function: str = "gelu_erf",
        precision: str = "float64",
        seed: int | list[int] | None = None,
        *,
        _layer_records: dict | None = None,
    ) -> None:
        self.embed_dim = embed_dim
        self.output_dim = output_dim
        super().__init__(
            embed_dim, output_dim, activation_function, precision, seed, _layer_records
        )

    def forward(self, features: Array, masked_tokens: Array | None = None) -> Array:
        """Project the selected positions onto the vocabulary.

        Parameters
        ----------
        features
            Node representation with shape (nf, nt, embed_dim).
        masked_tokens
            Optional boolean mask with shape (nf, nt).

        Returns
        -------
        Array
            Logits with shape (n_masked, output_dim) for a mask or
            (nf, nt, output_dim) for the full sequence.
        """
        if masked_tokens is not None:
            xp = array_api_compat.array_namespace(features)
            features = features[xp.astype(masked_tokens, xp.bool)]
        return self._project(features)

    def serialize(self) -> dict:
        return {
            "embed_dim": self.embed_dim,
            "output_dim": self.output_dim,
            **self._serialize_projection(),
        }


class DistanceHead(_ProjectionHead):
    """Predict symmetric distances from the final pair logits."""

    def __init__(
        self,
        heads: int,
        activation_function: str = "gelu_erf",
        precision: str = "float64",
        seed: int | list[int] | None = None,
        *,
        _layer_records: dict | None = None,
    ) -> None:
        self.heads = heads
        super().__init__(heads, 1, activation_function, precision, seed, _layer_records)

    def forward(self, pair_rep: Array) -> Array:
        """Map nf x nt x nt x heads onto a symmetric nf x nt x nt matrix."""
        xp = array_api_compat.array_namespace(pair_rep)
        x = self._project(pair_rep)
        x = xp.reshape(x, x.shape[:3])
        return (x + xp.matrix_transpose(x)) * 0.5

    def serialize(self) -> dict:
        return {"heads": self.heads, **self._serialize_projection()}


def coord_update(
    coord: Array,
    delta_pair_rep: Array,
    padding_mask: Array,
    pair2coord_proj: Callable[[Array], Array],
) -> Array:
    r"""Denoise coordinates through the pair channel.

    The normalization count includes all non-padding tokens, including BOS
    and EOS. Pairs touching padding contribute zero to the sum.

    .. math::

        \hat{x}_i = x_i + \sum_j \frac{x_j - x_i}{N} c_{ij}

    Parameters
    ----------
    coord
        nf x nt x 3 input (noisy) coordinates.
    delta_pair_rep
        nf x nt x nt x heads pair delta from the encoder.
    padding_mask
        nf x nt, 1 on padded positions.
    pair2coord_proj
        Head mapping heads -> 1.

    Returns
    -------
    Array
        nf x nt x 3 updated coordinates.
    """
    xp = array_api_compat.array_namespace(coord)
    pad = xp.astype(padding_mask, coord.dtype)
    atom_num = xp.reshape(xp.sum(1 - pad, axis=1), (-1, 1, 1, 1))
    delta_pos = coord[:, None, :, :] - coord[:, :, None, :]
    attn_probs = pair2coord_proj(delta_pair_rep)
    update = delta_pos / atom_num * attn_probs
    pair_coords_mask = (1 - pad)[..., None] * (1 - pad)[:, None, :]
    update = update * pair_coords_mask[..., None]
    return coord + xp.sum(update, axis=2)


@BaseFitting._register_builtin("unimol_pretrain")
class UniMolPretrainFitting(BaseFitting):
    r"""The three self-supervised heads of Uni-Mol v1.

    Parameters
    ----------
    ntypes : int
        Number of element types of the model.
    dim_descrpt : int
        Width of the node representation produced by the backbone.
    n_token : int
        Size of the Uni-Mol vocabulary, which is the width of the element head.
    attention_heads : int
        Width of the pair channel, which both pair-reading heads consume.
    max_atoms : int
        Maximum frame width in atoms. Applies only when ``dist_head`` is
        enabled. The distance head predicts ``max_atoms + 2`` columns.
    activation_function : str
        Activation of the heads. Uni-Mol uses the exact GELU.
    mask_token_head : bool
        Build the element head.
    coord_head : bool
        Build the coordinate head.
    dist_head : bool
        Build the distance head.
    precision : str
        Floating-point precision of the parameters.
    seed : int or list[int], optional
        Random seed for initialization.
    type_map : list[str], optional
        Element names in model order.
    mixed_types : bool, optional
        Neighbor layout supplied by the model builder. All heads operate on
        tokens independently of the neighbor layout.
    layer_records : dict, optional
        Serialized prediction heads supplied by :meth:`deserialize`.
    """

    output_kind: ClassVar[str] = "unimol_pretrain"
    shared_levels = FITTING_SHARING["unimol_pretrain"]
    _norm_fields = ("x_norm", "delta_pair_norm")
    # Token logits and geometry predictions have no per-element offset.
    calibrate_output = None

    def __init__(
        self,
        ntypes: int,
        dim_descrpt: int,
        n_token: int = 31,
        attention_heads: int = 64,
        max_atoms: int = 256,
        activation_function: str = "gelu_erf",
        mask_token_head: bool = True,
        coord_head: bool = True,
        dist_head: bool = True,
        precision: str = "float64",
        seed: int | list[int] | None = None,
        type_map: list[str] | None = None,
        *,
        mixed_types: bool = True,
        layer_records: dict | None = None,
    ) -> None:
        super().__init__()
        del mixed_types
        self.type_map = list(type_map) if type_map is not None else None
        self.ntypes = ntypes
        self.dim_descrpt = dim_descrpt
        self.n_token = n_token
        self.attention_heads = attention_heads
        self.max_atoms = max_atoms
        self.activation_function = activation_function
        self.precision = precision
        if layer_records is not None:
            logits = layer_records["lm_head"]
            coord = layer_records["pair2coord_proj"]
            dist = layer_records["dist_head_net"]
            self.lm_head = None if logits is None else MaskLMHead.deserialize(logits)
            self.pair2coord_proj = (
                None if coord is None else TwoLayerProjection.deserialize(coord)
            )
            self.dist_head = None if dist is None else DistanceHead.deserialize(dist)
            return

        self.lm_head = (
            MaskLMHead(
                dim_descrpt,
                n_token,
                activation_function,
                precision,
                child_seed(seed, 0),
            )
            if mask_token_head
            else None
        )
        self.pair2coord_proj = (
            TwoLayerProjection(
                attention_heads,
                1,
                activation_function,
                hidden=attention_heads,
                precision=precision,
                seed=child_seed(seed, 1),
            )
            if coord_head
            else None
        )
        self.dist_head = (
            DistanceHead(
                attention_heads, activation_function, precision, child_seed(seed, 2)
            )
            if dist_head
            else None
        )

    def get_type_map(self) -> list[str]:
        """Element names, as configured on the model."""
        return self.type_map if self.type_map is not None else []

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: object = None
    ) -> None:
        """Update the model type names while preserving token-indexed weights."""
        del model_with_new_type_stat
        self.type_map = list(type_map)
        self.ntypes = len(type_map)

    def set_case_embd(self, case_idx: int) -> None:
        """Case embeddings are a multi-task feature this fitting does not use."""
        raise NotImplementedError("unimol_pretrain does not support case embeddings")

    def output_def(self) -> FittingOutputDef:
        """Declare the enabled atomic predictions and both norm regularizers."""
        variables = []
        if self.lm_head is not None:
            variables.append(OutputVariableDef("token_logits", [self.n_token]))
        if self.pair2coord_proj is not None:
            variables.append(OutputVariableDef("coord_update", [3]))
        if self.dist_head is not None:
            variables.append(OutputVariableDef("pair_dist", [self.max_atoms + 2]))
        for name in self._norm_fields:
            variables.append(OutputVariableDef(name, [1], atomic=False))
        return FittingOutputDef(variables)

    def forward(
        self, backbone: dict[str, Array], *, outputs: tuple[str, ...] | None = None
    ) -> dict[str, Array]:
        """Run the heads on the token-resolution backbone output.

        Parameters
        ----------
        backbone
            The dictionary returned by
            :meth:`deepmd.dpmodel.descriptor.unimol.descriptor.DescrptUniMol.forward_tokens`.
        outputs
            Requested predictions and penalties. By default, return all
            enabled heads and both penalties.

        Returns
        -------
        dict
            Each enabled head returns packed atom rows. ``pair_dist`` retains
            both virtual columns and pads its last axis to ``max_atoms + 2``.
            Each norm penalty has shape (nf, 1). A molecule contributes
            one value regardless of the number of its atoms.
        """
        node = backbone["node_ebd"]
        xp = array_api_compat.array_namespace(node)
        nf, nt = node.shape[:2]
        nloc = nt - 2

        def feature(name: str) -> Array:
            return safe_cast_array(backbone[name], "global", self.precision)

        out = {}
        for name in self._norm_fields:
            if outputs is None or name in outputs:
                # Norm penalties are accumulated in single precision, even
                # when the readout parameters use a narrower representation.
                out[name] = xp.astype(xp.reshape(backbone[name], (nf, 1)), node.dtype)
        if self.lm_head is not None and (outputs is None or "token_logits" in outputs):
            logits = self.lm_head(feature("node_ebd"))
            out["token_logits"] = logits[:, 1 : nloc + 1, :]
        if self.pair2coord_proj is not None and (
            outputs is None or "coord_update" in outputs
        ):
            updated = coord_update(
                feature("coord"),
                feature("delta_pair_rep"),
                feature("padding_mask"),
                self.pair2coord_proj,
            )
            out["coord_update"] = updated[:, 1 : nloc + 1, :]
        if self.dist_head is not None and (outputs is None or "pair_dist" in outputs):
            dist = self.dist_head(feature("pair_rep"))[:, 1 : nloc + 1, :]
            width = self.max_atoms + 2
            # The head limits the real tokens before EOS. Vacancies after
            # EOS can extend the input axis beyond the fixed output width.
            if not isinstance(nt, int) or nt > width:
                xp_check_all(
                    backbone["n_real"] <= self.max_atoms,
                    f"Distance prediction requires at most {self.max_atoms} real atoms.",
                )
            columns = xp.arange(
                width, dtype=xp.int64, device=array_api_compat.device(dist)
            )
            keep = columns < nt
            selected = xp.take(dist, xp.where(keep, columns, 0), axis=-1)
            dist = xp.where(keep, selected, 0.0)
            out["pair_dist"] = dist
        return {
            kk: safe_cast_array(vv, self.precision, "global") for kk, vv in out.items()
        }

    def serialize(self) -> dict:
        """Serialize the fitting."""
        return {
            "@class": "Fitting",
            "type": "unimol_pretrain",
            "@version": 1,
            "ntypes": self.ntypes,
            "type_map": self.type_map,
            "dim_descrpt": self.dim_descrpt,
            "n_token": self.n_token,
            "attention_heads": self.attention_heads,
            "max_atoms": self.max_atoms,
            "activation_function": self.activation_function,
            "precision": self.precision,
            "mask_token_head": self.lm_head is not None,
            "coord_head": self.pair2coord_proj is not None,
            "dist_head": self.dist_head is not None,
            "lm_head": None if self.lm_head is None else self.lm_head.serialize(),
            "pair2coord_proj": None
            if self.pair2coord_proj is None
            else self.pair2coord_proj.serialize(),
            "dist_head_net": None
            if self.dist_head is None
            else self.dist_head.serialize(),
        }

    @classmethod
    def deserialize(cls, data: dict) -> "UniMolPretrainFitting":
        """Deserialize the fitting."""
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class", None)
        data.pop("type", None)
        names = ("lm_head", "pair2coord_proj", "dist_head_net")
        records = {name: data.pop(name) for name in names}
        return cls(**data, layer_records=records)
