# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Iterator,
    Sequence,
)

import array_api_compat

from deepmd.dpmodel.nn.experts.routing import (
    SLOT_ROW_CHUNK,
    RowLayout,
)
from deepmd.dpmodel.nn.layers.network import (
    NativeLayer,
)
from deepmd.tensors.array_api import (
    Array,
    xp_asarray_nodetach,
    xp_take_rows,
)


def network_types(
    selected: list[int], mixed_types: bool, ntypes: int
) -> Iterator[tuple[int, set[int]]]:
    """Yield each projection index and the selected elements that read it."""
    included = set(selected)
    for index in range(1 if mixed_types else ntypes):
        yield index, included if mixed_types else included & {index}


class ElementRows:
    """Align atomic rows, references and affine maps by chemical element."""

    def __init__(self, atype: Array, ntypes: int, *, expand: bool = False) -> None:
        xp = array_api_compat.array_namespace(atype)
        self.shape = atype.shape
        types = xp.reshape(atype, (-1,))
        self.layout: RowLayout | None = None
        if expand:
            self.group = types
            self.chunk = 1
            elements = xp.arange(
                ntypes, dtype=types.dtype, device=array_api_compat.device(atype)
            )
            self.mask = (types[:, None] == elements)[:, None, :, None]
        else:
            self.layout = RowLayout.build(
                types, ntypes, chunk=SLOT_ROW_CHUNK, static=True
            )
            self.group = self.layout.chunk_group
            self.chunk = self.layout.chunk

    def gather(self, x: Array) -> Array:
        """Gather one row per atom or one shared reference per element."""
        if x.ndim == 2:
            return xp_take_rows(x, self.group)[:, None, :]
        xp = array_api_compat.array_namespace(x)
        if self.layout is None:
            return xp.reshape(x, (self.group.shape[0], 1, x.shape[-1]))
        rows = self.layout.to_chunks(xp.reshape(x, (-1, x.shape[-1])))
        return xp.reshape(rows, (self.group.shape[0], self.chunk, x.shape[-1]))

    def restore(self, x: Array) -> Array:
        """Discard padding and restore frame and atom axes."""
        xp = array_api_compat.array_namespace(x)
        if self.layout is not None:
            x = self.layout.from_chunks(xp.reshape(x, (-1, x.shape[-1])))
        return xp.reshape(x, (*self.shape, x.shape[-1]))

    def select(self, values: Sequence[Array]) -> Array:
        """Select the weights of each chunk without detaching trainable arrays."""
        xp = array_api_compat.array_namespace(self.group)
        table = array_api_compat.array_namespace(values[0]).stack(values)
        table = xp_asarray_nodetach(
            xp, table, device=array_api_compat.device(self.group)
        )
        return xp_take_rows(table, self.group)

    def project(self, x: Array, layers: list[NativeLayer]) -> Array:
        """Apply each element's weights before the common layer operation."""
        xp = array_api_compat.array_namespace(x)
        first = layers[0]
        weights = [layer.w for layer in layers]
        if self.layout is None:
            # Each row fills only its element's columns. Masking before the
            # product avoids overflow in unrelated low-precision networks.
            columns = xp.where(self.mask, x[:, :, None, :], 0.0)
            inputs = xp.reshape(columns, (*x.shape[:2], len(layers) * x.shape[2]))
            y = xp.matmul(inputs, xp.concat(weights, axis=0))
        else:
            y = xp.matmul(x, self.select(weights))
        if first.b is not None:
            y = y + self.select([layer.b for layer in layers])[:, None, :]
        timestep = None
        if first.idt is not None:
            timestep = self.select([layer.idt for layer in layers])[:, None, :]
        return first._activate(x, y, timestep)
