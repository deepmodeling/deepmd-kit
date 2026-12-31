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

from deepmd.data.paths import (
    DPPath,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.fitting.base_fitting import (
    BaseFitting,
)
from deepmd.dpmodel.nn.seed import (
    child_seed,
)
from deepmd.dpmodel.nn.unimol import (
    DistanceHead,
    MaskLMHead,
    NonLinearHead,
    coord_update,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    OutputVariableDef,
)
from deepmd.dpmodel.precision import (
    safe_cast_array,
)
from deepmd.dpmodel.serialization import (
    check_version_compatibility,
)
from deepmd.dpmodel.stats import (
    DEFAULT_STAT_PROTECT,
)


@BaseFitting.register("unimol_pretrain")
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
        Neighbor layout supplied by the model factory. All heads operate on
        tokens independently of the neighbor layout.
    layer_records : dict, optional
        Serialized prediction heads supplied by :meth:`deserialize`.
    """

    output_kind: ClassVar[str] = "unimol_pretrain"
    shared_levels = ()
    # Token logits and geometry predictions have no per-element offset.
    calibrate_output = None

    _lm_head_cls = MaskLMHead
    _coord_head_cls = NonLinearHead
    _distance_head_cls = DistanceHead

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
            self.lm_head = (
                None if logits is None else self._lm_head_cls.deserialize(logits)
            )
            self.pair2coord_proj = (
                None if coord is None else self._coord_head_cls.deserialize(coord)
            )
            self.dist_head = (
                None if dist is None else self._distance_head_cls.deserialize(dist)
            )
            return

        self.lm_head = (
            self._lm_head_cls(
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
            self._coord_head_cls(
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
            self._distance_head_cls(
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

    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        stat_file_path: DPPath | None = None,
        *,
        protection: float = DEFAULT_STAT_PROTECT,
    ) -> None:
        """The heads read learned features without dataset normalization."""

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
        # The atomic output interface carries each batch mean on every real
        # atom row. The loss recovers it by averaging over those rows.
        for name in ("x_norm", "delta_pair_norm"):
            variables.append(OutputVariableDef(name, [1]))
        return FittingOutputDef(variables)

    def call(self, backbone: dict[str, Array]) -> dict[str, Array]:
        """Run the heads on the token-resolution backbone output.

        Parameters
        ----------
        backbone
            The dictionary returned by
            :meth:`deepmd.dpmodel.descriptor.unimol.DescrptUniMol.forward_tokens`.

        Returns
        -------
        dict
            Each enabled head returns packed atom rows. ``pair_dist`` retains
            both virtual columns and pads its last axis to ``max_atoms + 2``.
            Both norm regularizers are broadcast over the atom rows.
        """
        # cast_precision handles direct array arguments. The token features
        # arrive in a dictionary and may use a different precision from the heads.
        backbone = {
            kk: safe_cast_array(vv, "global", self.precision)
            for kk, vv in backbone.items()
        }
        xp = array_api_compat.array_namespace(backbone["node_ebd"])
        node = backbone["node_ebd"]
        nf, nt = node.shape[0], node.shape[1]
        nloc = nt - 2
        out = {}
        for name in ("x_norm", "delta_pair_norm"):
            value = xp.astype(xp.reshape(backbone[name], (1, 1, 1)), node.dtype)
            out[name] = (
                xp.zeros(
                    (nf, nloc, 1),
                    dtype=node.dtype,
                    device=array_api_compat.device(node),
                )
                + value
            )
        if self.lm_head is not None:
            logits = self.lm_head(node)
            out["token_logits"] = logits[:, 1 : nloc + 1, :]
        if self.pair2coord_proj is not None:
            updated = coord_update(
                backbone["coord"],
                backbone["delta_pair_rep"],
                backbone["padding_mask"],
                self.pair2coord_proj,
            )
            out["coord_update"] = updated[:, 1 : nloc + 1, :]
        if self.dist_head is not None:
            dist = self.dist_head(backbone["pair_rep"])[:, 1 : nloc + 1, :]
            width = self.max_atoms + 2
            if dist.shape[-1] > width:
                raise ValueError(
                    f"Frame has {nloc} atom slots, exceeding "
                    f"fitting_net.max_atoms={self.max_atoms}. "
                    "Increase fitting_net.max_atoms or use smaller frames."
                )
            pad = xp.zeros(
                (nf, nloc, width - dist.shape[-1]),
                dtype=dist.dtype,
                device=array_api_compat.device(dist),
            )
            out["pair_dist"] = xp.concat([dist, pad], axis=-1)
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
