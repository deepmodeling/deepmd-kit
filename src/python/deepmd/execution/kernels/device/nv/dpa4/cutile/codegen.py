# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate and specialize cuTile kernels for DPA4.

The reduced harmonic layout has a non-power-of-two number of degrees.
The generator emits a separate named tile per degree and pads the output
axis. Contractions use three fp16 tensor products with split compensation
to retain the precision of fp32 operands. Edge-scaled element offsets
require 64-bit indexing even for graphs with 32-bit CSR offsets.
"""

from __future__ import (
    annotations,
)

import hashlib
import importlib.util
import os
import sys
import tempfile
import threading
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.execution.runtime.cache import (
    BoundedCache,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )

    import torch

__all__ = [
    "TAIL_SCALE",
    "Emitter",
    "generated_module",
    "kernel_variant",
    "next_pow2",
    "split_fp16",
]

#: Power-of-two scale carried by the tail of a split fp32 operand. An unscaled
#: tail is ``x * 2^-11``, which is subnormal in fp16 for any element below 0.125
#: and flushes to zero below 1.2e-4; the element then silently degrades to plain
#: fp16 accuracy. Only the tail is scaled, so the head represents the operand
#: unmodified and the representation stays valid up to the fp16 maximum.
TAIL_SCALE = 2048.0


def next_pow2(value: int) -> int:
    """Return the smallest power of two greater than or equal to ``value``."""
    return 1 << (value - 1).bit_length()


def split_fp16(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split an fp32 tensor into an fp16 head and its ``TAIL_SCALE``-scaled tail.

    Parameters
    ----------
    tensor : torch.Tensor
        Operand in fp32.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The fp16 head ``fp16(x)`` and the fp16 tail ``(x - fp16(x)) * TAIL_SCALE``,
        both contiguous. Reconstructing ``head + tail / TAIL_SCALE`` recovers the
        operand to about 2^-22 relative.

    Notes
    -----
    The narrowing round trip must happen where a compiler cannot see through it.
    Expressed as tracer-visible tensor operations, Inductor is free to keep the
    head in fp32 and elide the rounding, which makes the tail identically zero
    and silently degrades the contraction to plain fp16. Callers therefore invoke
    this from inside an opaque operator body, never from the traced graph.
    """
    head = tensor.half()
    tail = ((tensor - head.float()) * TAIL_SCALE).half()
    return head.contiguous(), tail.contiguous()


_VARIANTS: BoundedCache[tuple[int, tuple[tuple[str, int], ...]], Any] = BoundedCache()


def kernel_variant(kernel: Any, **hints: int) -> Any:
    """Return the cached variant of ``kernel`` carrying the given compiler hints.

    Parameters
    ----------
    kernel
        A ``cuda.tile`` kernel object.
    **hints
        Compiler hints accepted by ``cuda.tile.kernel``, typically ``occupancy``.

    Returns
    -------
    Any
        The hinted kernel, or ``kernel`` itself when no hint is given.

    Notes
    -----
    ``replace_hints`` produces an object with its own JIT cache, so a variant
    built per launch misses that cache on every call.
    """
    if not hints:
        return kernel
    key = (id(kernel), tuple(sorted(hints.items())))
    variant = _VARIANTS.get(key)
    if variant is None:
        variant = kernel.replace_hints(**hints)
        _VARIANTS[key] = variant
    return variant


def _cache_dir() -> str:
    """Return the directory holding generated kernel modules."""
    override = os.environ.get("DP_CUTILE_CACHE_DIR")
    if override:
        return override
    return os.path.join(tempfile.gettempdir(), f"deepmd_cutile_{os.getuid()}")


_MODULES: dict[str, Any] = {}
_IMPORT_LOCK = threading.Lock()


def generated_module(stem: str, source: str) -> Any:
    """Write generated kernel source to the cache directory and import it.

    Parameters
    ----------
    stem : str
        Configuration-identifying prefix of the module file name.
    source : str
        Complete module source.

    Returns
    -------
    Any
        The imported module.

    Notes
    -----
    The tile compiler reads a kernel from its Python source, so generated
    kernels must exist as importable files rather than as objects built by
    ``exec``. The file name carries a digest of the source, which makes the cache
    self-invalidating when a generator changes and lets concurrent processes
    share compiled artifacts. ``DP_CUTILE_CACHE_DIR`` overrides the location.
    """
    digest = hashlib.sha1(source.encode()).hexdigest()[:12]
    name = f"{stem}_{digest}"
    # Specialization happens once per configuration. A thread must see a
    # complete module with the same identity as all other callers.
    with _IMPORT_LOCK:
        module = _MODULES.get(name)
        if module is not None:
            return module
        directory = _cache_dir()
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"{name}.py")
        if not os.path.exists(path):
            with tempfile.TemporaryDirectory(dir=directory) as staging:
                temporary = os.path.join(staging, f"{name}.py")
                with open(temporary, "w", encoding="utf-8") as handle:
                    handle.write(source)
                os.replace(temporary, path)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
        _MODULES[name] = module
        return module


class Emitter:
    """Collect generated kernel statements at a fixed indentation.

    The tile model has no list type and requires every tile extent to be a power
    of two, so a kernel that keeps one tile per spherical-harmonic degree cannot
    be written generically: the degrees can neither live in an indexable
    container nor become a tile axis. Emitting one named tile per degree removes
    both limits and leaves the arithmetic exact.
    """

    def __init__(self, parent: Emitter | None = None) -> None:
        self._lines: list[str] = [] if parent is None else parent._lines
        self._indent = "    " if parent is None else parent._indent + "    "

    def __call__(self, statement: str = "") -> None:
        self._lines.append(self._indent + statement if statement else "")

    def concat(self, blocks: Sequence[str], width: int, target: str, tag: str) -> None:
        """Emit a balanced concatenation of ``blocks`` into a ``width``-block tile.

        ``ct.cat`` takes exactly two operands of equal shape, so a wide tile is
        assembled as a binary tree over power-of-two widths. Positions past the
        real block count are filled with exact zeros, which is what allows the
        padded contraction to equal the unpadded one.
        """
        items = list(blocks)
        for index in range(width - len(blocks)):
            self(f"_pad_{tag}{index} = ct.zeros((BE, CF), dtype=ct.float32)")
            items.append(f"_pad_{tag}{index}")
        level = 0
        while len(items) > 1:
            merged = []
            for position in range(0, len(items), 2):
                name = f"_cat_{tag}{level}_{position // 2}"
                self(f"{name} = ct.cat(({items[position]}, {items[position + 1]}), 1)")
                merged.append(name)
            items, level = merged, level + 1
        self(f"{target} = {items[0]}")

    def render(self, header: str, signature: Sequence[str]) -> str:
        """Return the complete module source."""
        return "\n".join([header, *signature, *self._lines]) + "\n"
