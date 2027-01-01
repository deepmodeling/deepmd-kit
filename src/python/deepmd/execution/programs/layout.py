# SPDX-License-Identifier: LGPL-3.0-or-later
"""Positional tensor contracts for graph programs."""

from __future__ import (
    annotations,
)

from dataclasses import (
    fields,
)
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    Self,
)

from deepmd.dpmodel.neighbor.graph.topology import (
    TOPOLOGY_TYPES,
)
from deepmd.dpmodel.serialization import (
    CANONICAL_LOWER_KIND,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Mapping,
    )

    import torch

    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
    )
    from deepmd.execution.neighbor.canonical_graph import (
        CanonicalGraph,
    )


_PREFIX = ("atype", "n_node", "n_local")
_CSR = ("destination_order", "destination_row_ptr", "source_order", "source_row_ptr")
_GEOMETRY = (*_PREFIX, "edge_index", "edge_vec", "edge_mask", *_CSR)
_CONDITIONS = ("fparam", "aparam", "charge_spin")
SELECTION_FIELDS = ("centers", "displacements", "sources")


class CanonicalInputs(NamedTuple):
    """Compact graph inputs in program order.

    Source indices retain their integer dtype until deployment. Optional
    inputs occupy no slot when absent. Long-range evaluation and
    halo exchange share one communicator even when both are active.
    """

    atype: torch.Tensor
    n_node: torch.Tensor
    n_local: torch.Tensor
    source: torch.Tensor
    edge_vec: torch.Tensor
    destination_row_ptr: torch.Tensor
    source_row_ptr: torch.Tensor
    source_order: torch.Tensor
    spin: torch.Tensor | None = None
    charge_spin: torch.Tensor | None = None
    coord: torch.Tensor | None = None
    communicator: torch.Tensor | None = None
    box: torch.Tensor | None = None
    halo_send: torch.Tensor | None = None
    halo_swaps: torch.Tensor | None = None
    n_global: torch.Tensor | None = None

    @classmethod
    def from_graph(
        cls,
        graph: CanonicalGraph | NeighborGraph,
        *,
        atype: torch.Tensor,
        **conditions: torch.Tensor | None,
    ) -> Self:
        """Bind a compact graph or a destination-major trace sample."""
        from deepmd.execution.neighbor.canonical_graph import (
            CanonicalGraph,
            canonical_index_dtype,
        )

        conditions.setdefault("n_global", graph.n_global)
        if isinstance(graph, CanonicalGraph):
            source = graph.source
        else:
            if (
                graph.n_local is None
                or graph.destination_row_ptr is None
                or graph.source_row_ptr is None
                or graph.source_order is None
            ):
                raise ValueError(
                    "A compact graph sample requires n_local and both CSR views."
                )
            if not graph.destination_sorted:
                raise ValueError(
                    "A compact graph sample requires destination-major edges."
                )
            source = graph.edge_index[0].to(canonical_index_dtype(atype.numel()))
        return cls(
            atype=atype,
            n_node=graph.n_node,
            n_local=graph.n_local,
            source=source,
            edge_vec=graph.edge_vec,
            destination_row_ptr=graph.destination_row_ptr,
            source_row_ptr=graph.source_row_ptr,
            source_order=graph.source_order,
            **conditions,
        )

    def graph(self) -> CanonicalGraph:
        """View the physical graph without packing or decoding its indices."""
        from deepmd.execution.neighbor.canonical_graph import (
            CanonicalGraph,
        )

        return CanonicalGraph(
            self.n_node,
            self.n_local,
            self.source,
            self.edge_vec,
            self.destination_row_ptr,
            self.source_row_ptr,
            self.source_order,
            self.n_global,
        )

    def deployment_slots(self) -> Self:
        """Expose a dynamic word width only at the exported program boundary."""
        import torch

        from deepmd.execution.neighbor.canonical_graph import (
            canonical_index_bytes,
        )

        if self.source.dtype == torch.uint8:
            return self
        return self._replace(source=canonical_index_bytes(self.source.contiguous()))

    def named_tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Yield the active inputs and their names for export."""
        for name, value in zip(self._fields, self.deployment_slots(), strict=True):
            if value is not None:
                yield name, value

    def tensor_args(self) -> tuple[torch.Tensor, ...]:
        """Bind the positional arguments of a deployed program."""
        return tuple(value for value in self.deployment_slots() if value is not None)


def graph_fields(
    *, magnetic: bool, ranked: bool = False, molecular: bool = False
) -> tuple[str, ...]:
    """Name the slots of an ordinary graph, including absent optional tensors."""
    names = _GEOMETRY
    if magnetic:
        names += ("spin",)
    names += _CONDITIONS
    if ranked:
        names += SELECTION_FIELDS
    if molecular:
        names += ("coord", "token_mask")
    return names


_EXCHANGE = {
    "send_list": "int64",
    "send_proc": "int32",
    "recv_proc": "int32",
    "send_num": "int32",
    "recv_num": "int32",
    "communicator": "int64",
    "nlocal": "int32",
    "nghost": "int32",
}
HOST_INPUTS = frozenset((*_EXCHANGE, "box", "halo_swaps"))


def graph_tail[T](
    *,
    owner_index: T | None,
    communicator: T | None,
    topologies: tuple[T, ...],
    halo: tuple[T, ...],
    n_global: T | None,
    exchange: tuple[T, ...] = (),
) -> tuple[T, ...]:
    """Order graph arguments and their declarations without inspecting tensor values."""
    tail = topologies
    if communicator is not None:
        tail = (communicator, *tail, *halo)
    if owner_index is not None:
        tail = (owner_index, *tail)
    if exchange:
        tail += exchange
    if n_global is not None:
        tail += (n_global,)
    return tail


def _graph_slots(meta: Mapping[str, Any], *, exchange: bool) -> dict[str, str | None]:
    """Bind the tensor types of one program, retaining explicit absent slots."""
    compact = meta["lower_input_kind"] == CANONICAL_LOWER_KIND
    bounded = meta["bounded_neighbors"]
    edge = meta["graph_edge_dtype"]
    coord = meta["graph_coord_dtype"] if bounded else "float64"
    halo = meta["graph_main_halo"]
    charge = meta["dim_chg_spin"]
    if compact:
        # The bound inputs define both the live and serialized slot order.
        long_range = meta["canonical_has_long_range"]
        dtypes = {
            "source": "uint8",
            "edge_vec": edge,
            "spin": "float32" if meta["is_spin"] else None,
            "charge_spin": "float64" if charge else None,
            "coord": "float64" if long_range else None,
            "communicator": "int64" if halo or long_range else None,
            "box": "float64" if long_range else None,
            "halo_send": "int32" if halo else None,
            "halo_swaps": "int32" if halo else None,
            "n_global": "int64" if meta.get("graph_reads_n_global") else None,
        }
        return {
            name: dtype
            for name in CanonicalInputs._fields
            if (dtype := dtypes.get(name, "int64")) is not None
        }

    ranked = "graph_selection_limit" in meta
    molecular = meta.get("graph_reads_coord", False)
    names = graph_fields(magnetic=meta["is_spin"], ranked=ranked, molecular=molecular)
    slots = dict.fromkeys(names, coord)
    slots.update(dict.fromkeys(_PREFIX, "int64"))
    slots.update(edge_index="int64", edge_vec=edge, edge_mask="bool")
    slots.update(dict.fromkeys(_CSR, None if bounded else "int64"))
    slots.update(
        fparam=coord if meta["dim_fparam"] else None,
        aparam=coord if meta["dim_aparam"] else None,
        charge_spin=coord if charge else None,
    )
    if ranked:
        slots["displacements"] = coord if meta["graph_reads_displacements"] else None
        slots["sources"] = coord if meta["graph_reads_sources"] else None
    if molecular:
        slots["token_mask"] = "bool"

    topologies = {}
    if not exchange:
        for name in meta.get("topologies", ()):
            topology = TOPOLOGY_TYPES[name]
            for field in fields(topology):
                dtype = (
                    edge
                    if field.name in topology.GEOMETRY
                    else ("bool" if field.name == "mask" else "int64")
                )
                topologies[f"{name}_{field.name}"] = dtype
    slots.update(
        graph_tail(
            owner_index=("owner_index", "int64")
            if meta["graph_reads_owner"] and not exchange
            else None,
            communicator=("communicator", "int64") if halo else None,
            topologies=tuple(topologies.items()),
            halo=(("halo_send", "int32"), ("halo_swaps", "int32")) if halo else (),
            exchange=tuple(_EXCHANGE.items()) if exchange else (),
            n_global=("n_global", "int64")
            if meta.get("graph_reads_n_global")
            else None,
        )
    )
    return slots


def check_layout(
    meta: Mapping[str, Any], name: str, label: str, *, exchange: bool = False
) -> None:
    """Validate graph and auxiliary programs against the model's actual inputs."""
    device = meta["program_layout"]["device"]
    layout = meta.get(name)
    if not isinstance(layout, dict) or layout.get("device") != device:
        raise ValueError(f"Expected {name}.device={device!r} in {label!r}.")
    members = layout.get("inputs")
    rebuild = name == "charge_state_layout"
    expected = (
        {"charge_spin": "float32"} if rebuild else _graph_slots(meta, exchange=exchange)
    )
    if not isinstance(members, list) or len(members) != len(expected):
        raise ValueError(f"Expected {len(expected)} {name}.inputs in {label!r}.")
    # The compiled row stride follows the traced width, independent of
    # the dimensions the caller uses to allocate the frame and atom arrays.
    widths = {
        "edge_vec": 3,
        "spin": 3,
        "aparam": meta["dim_aparam"],
        "fparam": meta["dim_fparam"],
        "charge_spin": len(meta["default_chg_spin"])
        if rebuild
        else meta["dim_chg_spin"],
    }
    for (key, dtype), slot in zip(expected.items(), members, strict=True):
        target = "cpu" if key in HOST_INPUTS else device
        if (
            not isinstance(slot, dict)
            or slot.get("name") != key
            or "tensor" not in slot
        ):
            raise ValueError(f"Expected input {key} in {name} in {label!r}.")
        tensor = slot["tensor"]
        if dtype is None and tensor is None:
            continue
        if (
            not isinstance(tensor, dict)
            or dtype is None
            or tensor.get("dtype") != dtype
            or tensor.get("device") != target
        ):
            raise ValueError(
                f"Invalid {name}.inputs in {label!r}: expected {key} "
                f"with dtype {dtype} on {target}."
            )
        if key in widths:
            shape = tensor.get("shape")
            if (
                not isinstance(shape, list)
                or len(shape) != 2
                or type(shape[1]) is not int
                or shape[1] != widths[key]
            ):
                raise ValueError(
                    f"Expected {key} with width {widths[key]} in {name} in {label!r}."
                )
    outputs = layout.get("outputs")
    keys = meta["charge_state_constants" if rebuild else "output_keys"]
    if (
        not isinstance(outputs, list)
        or len(outputs) != len(keys)
        or not all(
            isinstance(output, dict)
            and output.get("device") == device
            and isinstance(output.get("dtype"), str)
            for output in outputs
        )
    ):
        raise ValueError(
            f"Expected {len(keys)} {name}.outputs on {device} in {label!r}."
        )
    if rebuild:
        # Only an empty placeholder from a disabled table may lack a name.
        named = [k for k in keys if k]
        if (
            not named
            or len(set(named)) != len(named)
            or any(
                not isinstance(slot.get("shape"), list)
                or (not key) != (0 in slot["shape"])
                for key, slot in zip(keys, outputs, strict=True)
            )
        ):
            raise ValueError(f"Invalid charge_state_constants in {label!r}.")
