# SPDX-License-Identifier: LGPL-3.0-or-later
"""Per-frame Rademacher projections of Cartesian Hessian labels."""

from dataclasses import (
    dataclass,
    field,
    replace,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.data.reading.columns import (
    compact_hessian,
)
from deepmd.data.reading.fields import (
    SampledFrameTransform,
)
from deepmd.dpmodel.nn.state.seed import (
    stream_entropy,
)


@dataclass(frozen=True)
class HVPFrameTransform(SampledFrameTransform):
    """Project each Hessian before collation, preserving source atom order.

    A training draw identifies the occurrence of a frame, including repeated
    draws within one batch. The task, split and logical source index identify
    the stream independently of storage paths. Validation uses only the
    original frame key within that stream.
    """

    source_fields = frozenset({"hessian"})
    num_probes: int
    stream: str
    source_index: int = 0
    validation: bool = field(default=False, kw_only=True)
    _seed: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        seed = stream_entropy(f"{self.source_index}/{self.stream}")
        object.__setattr__(self, "_seed", seed)

    def for_source(self, index: int) -> "HVPFrameTransform":
        """Bind the transform to a native reader in configuration order."""
        return replace(self, source_index=index)

    def __call__(
        self,
        frame: dict[str, Any],
        frame_index: int,
        *,
        dataset: str = "",
        draw: tuple[int, ...] = (),
    ) -> dict[str, Any]:
        """Replace the Hessian by probes and products with shape (N, 3, K)."""
        hessian = frame.pop("hessian", None)
        if hessian is None or not frame.pop("find_hessian", True):
            raise ValueError(
                f"HVP supervision requires a Hessian in frame {frame_index} of {dataset}"
            )

        present = frame["atype"] >= 0
        n = len(present)
        h = compact_hessian(hessian, present, frame_index, dataset)
        d = h.shape[0]
        if self.validation:
            draw = ()
        rng = np.random.default_rng([self._seed, frame_index, *draw])
        z = rng.integers(0, 2, size=(d, self.num_probes), dtype=np.int8)
        z = (2 * z - 1).astype(np.result_type(h.dtype, np.float32))
        for key, value in (("hvp_probe", z), ("hvp", h @ z)):
            values = value.reshape(-1, 3, self.num_probes)
            if d == 3 * n:
                frame[key] = values
            else:
                padded = np.zeros((n, 3, self.num_probes), dtype=value.dtype)
                padded[present] = values
                frame[key] = padded
        return frame
