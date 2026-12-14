# SPDX-License-Identifier: LGPL-3.0-or-later
"""A trainable reparameterization of the finite DPA4C element table."""

from typing import (
    Any,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    xp_softmax,
)
from deepmd.dpmodel.common import (
    NativeOP,
)
from deepmd.dpmodel.descriptor.dpa4_nn.embedding import (
    SeZMTypeEmbedding,
)
from deepmd.dpmodel.utils.network import (
    NativeLayer,
)
from deepmd.dpmodel.utils.seed import (
    child_seed,
)


class ElementExpertUpdate(NativeOP):
    """Return T[z] + sum_e p[z,e] B[e] act(A[e] T[z]) for every real element."""

    def __init__(
        self,
        width: int,
        ntypes: int,
        *,
        mode: str,
        n_experts: int = 4,
        rank: int = 8,
        top_k: int | None = None,
        precision: str,
        trainable: bool,
        seed: int | list[int] | None,
    ) -> None:
        if mode not in ("moe", "mole"):
            raise ValueError("element_experts.mode must be 'moe' or 'mole'")
        for name, value in (("rank", rank), ("n_experts", n_experts)):
            if type(value) is not int or value < 1:
                raise ValueError(f"element_experts.{name} must be a positive integer")
        if top_k is not None and (
            type(top_k) is not int or not 1 <= top_k <= n_experts
        ):
            raise ValueError("element_experts.top_k must be between 1 and n_experts")
        self.options = {
            "mode": mode,
            "n_experts": n_experts,
            "rank": rank,
            "top_k": top_k,
        }
        self.n_experts, self.rank, self.top_k = n_experts, rank, top_k
        self.router = SeZMTypeEmbedding(
            ntypes=ntypes,
            embed_dim=n_experts,
            padding=False,
            precision=precision,
            trainable=trainable,
            seed=child_seed(seed, 0),
        )
        self.down = NativeLayer(
            width,
            n_experts * rank,
            bias=False,
            activation_function="silu" if mode == "moe" else None,
            precision=precision,
            trainable=trainable,
            seed=child_seed(seed, 1),
        )
        up = NativeLayer(
            n_experts * rank,
            width,
            bias=False,
            precision=precision,
            trainable=trainable,
            seed=child_seed(seed, 2),
        )
        up.w.fill(0)  # Begin at the ordinary DPA4C model for the same seed.
        self.up = up

    def call(self, table: Any) -> Any:
        """Evaluate all types once; preserve the descriptor's padding row."""
        xp = array_api_compat.array_namespace(table)
        logits = self.router.call()
        weights = xp_softmax(logits)
        if self.top_k is not None and self.top_k < self.n_experts:
            # Mask after softmax: even top-1 trains the selected gate's magnitude.
            order = xp.argsort(logits, axis=-1, descending=True, stable=True)
            weights = xp.where(xp.argsort(order, axis=-1) < self.top_k, weights, 0.0)
        h = xp.reshape(self.down.call(table[:-1]), (-1, self.n_experts, self.rank))
        residual = self.up.call(xp.reshape(h * weights[..., None], (h.shape[0], -1)))
        return xp.concat((table[:-1] + residual, table[-1:]), axis=0)

    def serialize(self) -> dict[str, Any]:
        """Store the trainable maps separately from the plain element table."""
        return {
            "options": self.options.copy(),
            "router": self.router.serialize(),
            "down": self.down.serialize(),
            "up": self.up.serialize(),
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> "ElementExpertUpdate":
        """Restore the element logits and both packed projections."""
        cfg = data["router"]["config"]
        obj = cls(
            data["down"]["@variables"]["w"].shape[0],
            cfg["ntypes"],
            precision=cfg["precision"],
            trainable=cfg["trainable"],
            seed=0,
            **data["options"],
        )
        obj.router = SeZMTypeEmbedding.deserialize(data["router"])
        obj.down = NativeLayer.deserialize(data["down"])
        obj.up = NativeLayer.deserialize(data["up"])
        return obj
