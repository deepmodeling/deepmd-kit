# SPDX-License-Identifier: LGPL-3.0-or-later
"""Element-only residual experts shared by DPA4C and its energy fitting."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel import (
    PRECISION_DICT,
    NativeOP,
)
from deepmd.dpmodel.array_api import (
    xp_matmul,
    xp_sigmoid,
    xp_softmax,
)
from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.descriptor.dpa4_nn.embedding import (
    SeZMTypeEmbedding,
)
from deepmd.dpmodel.utils.expert_route import (
    ALL_ELEMENTS,
    ExpertScenario,
    layout_rows,
)
from deepmd.dpmodel.utils.network import (
    NativeLayer,
)
from deepmd.dpmodel.utils.seed import (
    child_seed,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )


def expert_options(options: dict, key: str, sites: Sequence) -> dict:
    """Validate the requested descriptor modules or one-based hidden layers."""
    cfg = options.copy()
    selected = cfg.get(key, sites)
    if (
        not sites
        or not selected
        or len(set(selected)) != len(selected)
        or any(type(s) is not type(sites[0]) or s not in sites for s in selected)
    ):
        raise ValueError(
            f"element_experts.{key} must select distinct entries from {sites}"
        )
    cfg[key] = list(selected)
    if not 0 <= cfg.get("mat_prob", 0.0) < 1:
        raise ValueError("element_experts.mat_prob must be in [0, 1)")
    return cfg


def merged_options(options: dict, scenario: ExpertScenario) -> dict | None:
    """Keep all element maps exactly, or export the branch trained by MAT."""
    if scenario.elements == ALL_ELEMENTS:
        return {**options, "merged": True, "mat_prob": 0.0}
    if scenario.elements:
        raise ValueError("element_experts supports --elements all or a plain MAT merge")
    if not options.get("mat_prob"):
        raise ValueError(
            "Use --elements all for an exact merge. A plain merge requires mat_prob > 0."
        )
    return None


class ElementExpertUpdate(NativeOP):
    """Compute a residual with packed experts and one logit row per routing group."""

    def __init__(
        self,
        width: int,
        out: int,
        groups: int,
        options: dict,
        *,
        precision: str,
        trainable: bool,
        seed: int | list[int] | None,
        table: bool = False,
    ) -> None:
        mode = options["mode"]
        if mode not in ("moe", "mole"):
            raise ValueError("element_experts.mode must be 'moe' or 'mole'")
        self.n_experts = options.get("n_experts", 4)
        self.rank = options.get("rank", 8)
        self.top_k = options.get("top_k")
        for name, value in (("rank", self.rank), ("n_experts", self.n_experts)):
            if type(value) is not int or value < 1:
                raise ValueError(f"element_experts.{name} must be a positive integer")
        if self.top_k is not None and (
            type(self.top_k) is not int or not 1 <= self.top_k <= self.n_experts
        ):
            raise ValueError("element_experts.top_k must be between 1 and n_experts")
        self.config = {
            "width": width,
            "out": out,
            "groups": groups,
            "options": options,
            "precision": precision,
            "trainable": trainable,
            "table": table,
        }
        self.merged = options.get("merged", False)
        self.table = table
        self.groups = groups
        self.out = out
        self.trainable = trainable
        if self.merged:
            # A finite pair table needs just its precomputed residual. Dynamic
            # inputs use one matrix (MoLE) or one compact SiLU network per group.
            dtype = PRECISION_DICT[precision.lower()]
            hidden = (self.top_k or self.n_experts) * self.rank
            self.second = None
            if table:
                self.first = np.zeros((groups, out), dtype=dtype)
            elif mode == "mole":
                self.first = np.zeros((groups, width, out), dtype=dtype)
            else:
                self.first = np.zeros((groups, width, hidden), dtype=dtype)
                self.second = np.zeros((groups, hidden, out), dtype=dtype)
            return

        self.router = SeZMTypeEmbedding(
            ntypes=groups,
            embed_dim=self.n_experts,
            padding=False,
            precision=precision,
            trainable=trainable,
            seed=child_seed(seed, 0),
        )
        self.down = NativeLayer(
            width,
            self.n_experts * self.rank,
            bias=False,
            activation_function="silu" if mode == "moe" else None,
            precision=precision,
            trainable=trainable,
            seed=child_seed(seed, 1),
        )
        up = NativeLayer(
            self.n_experts * self.rank,
            out,
            bias=False,
            precision=precision,
            trainable=trainable,
            seed=child_seed(seed, 2),
        )
        up.w.fill(0)
        self.up = up

    def weights(self) -> Any:
        """Normalize the selected logits, keeping a trainable magnitude for top-1."""
        logits = self.router.call()
        if self.top_k is None or self.top_k == self.n_experts:
            return xp_softmax(logits)
        xp = array_api_compat.array_namespace(logits)
        order = xp.argsort(logits, axis=-1, descending=True, stable=True)
        keep = xp.argsort(order, axis=-1) < self.top_k
        if self.top_k == 1 or self.config["options"].get("legacy_mask"):
            return xp.where(keep, xp_softmax(logits), 0.0)
        return xp_softmax(xp.where(keep, logits, -xp.inf))

    def call(self, x: Any, group: Any = None, keep: Any = None) -> Any:
        """Route by type or ordered type pair. The optional MAT mask is per row."""
        xp = array_api_compat.array_namespace(x)
        if self.merged:
            return self.first if self.table else self._apply_merged(x, group)
        weights = self.weights()
        if group is not None:
            weights = xp.take(weights, group, axis=0)
        h = xp.reshape(self.down.call(x), (x.shape[0], self.n_experts, self.rank))
        residual = self.up.call(
            xp.reshape(h * weights[..., None], (x.shape[0], self.n_experts * self.rank))
        )
        if keep is not None:
            residual = residual * xp.astype(keep[:, None], residual.dtype)
        return residual

    def _apply_merged(self, x: Any, group: Any) -> Any:
        """Reuse DPA4.5's grouped matrix products, including an empty edge list."""
        xp = array_api_compat.array_namespace(x)
        device = array_api_compat.device(x)
        # The layout needs one row even for an isolated atom with no edges.
        ids = xp.concat((group, xp.zeros((1,), dtype=group.dtype, device=device)))
        rows = xp.concat((x, xp.zeros((1, x.shape[-1]), dtype=x.dtype, device=device)))
        layout, slots, _ = layout_rows(ids, self.groups)
        h = xp.reshape(layout.to_chunks(rows), (-1, layout.chunk, x.shape[-1]))
        h = xp_matmul(h, xp.take(self.first, slots, axis=0))
        if self.second is not None:
            h = xp_matmul(h * xp_sigmoid(h), xp.take(self.second, slots, axis=0))
        return layout.from_chunks(xp.reshape(h, (-1, self.out)))[:-1]

    def merge(self, table: Any = None) -> dict:
        """Absorb each selected probability into its output projection offline."""
        if self.merged:
            return self.serialize()
        config = {
            **self.config,
            "options": {**self.config["options"], "merged": True, "mat_prob": 0.0},
        }
        if self.table:
            return {
                "config": config,
                "@variables": {
                    "first": to_numpy_array(self.call(table)),
                    "second": None,
                },
            }
        weights = to_numpy_array(self.weights())
        k = self.top_k or self.n_experts
        active = np.argsort(-weights, axis=1, kind="stable")[:, :k]
        down = to_numpy_array(self.down.w).T.reshape(self.n_experts, self.rank, -1)
        up = to_numpy_array(self.up.w).reshape(self.n_experts, self.rank, self.out)
        scale = np.take_along_axis(weights, active, axis=1)
        first = down[active].reshape(self.groups, k * self.rank, -1).transpose(0, 2, 1)
        second = (up[active] * scale[:, :, None, None]).reshape(
            self.groups, k * self.rank, self.out
        )
        if self.config["options"]["mode"] == "mole":
            first, second = first @ second, None
        return {"config": config, "@variables": {"first": first, "second": second}}

    def serialize(self) -> dict:
        """Store either trainable experts or the router-free element maps."""
        if self.merged:
            return {
                "config": self.config,
                "@variables": {
                    "first": to_numpy_array(self.first),
                    "second": to_numpy_array(self.second),
                },
            }
        return {
            "config": self.config,
            "router": self.router.serialize(),
            "down": self.down.serialize(),
            "up": self.up.serialize(),
        }

    @classmethod
    def deserialize(cls, data: dict) -> ElementExpertUpdate:
        """Restore an update including the original embedding-only format."""
        if "config" not in data:
            cfg = data["router"]["config"]
            width = data["down"]["@variables"]["w"].shape[0]
            config = {
                "width": width,
                "out": width,
                "groups": cfg["ntypes"],
                "precision": cfg["precision"],
                "trainable": cfg["trainable"],
                "options": {**data["options"], "legacy_mask": True},
            }
        else:
            config = data["config"]
        obj = cls(**config, seed=0)
        if obj.merged:
            variables = data["@variables"]
            obj.first, obj.second = variables["first"], variables["second"]
        else:
            obj.router = SeZMTypeEmbedding.deserialize(data["router"])
            obj.down = NativeLayer.deserialize(data["down"])
            obj.up = NativeLayer.deserialize(data["up"])
        return obj
