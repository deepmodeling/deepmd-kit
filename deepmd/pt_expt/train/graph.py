# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared graph inputs and energy predictions for eager and compiled training."""

from typing import (
    Any,
    NamedTuple,
)

import torch

from deepmd.dpmodel.utils.neighbor_graph import (
    expand_node_values,
)
from deepmd.pt_expt.model.batch_graph import (
    build_batch_graph,
    forward_batch_graph,
)
from deepmd.pt_expt.model.make_model import (
    _translate_energy_keys,
)
from deepmd.utils.loss import (
    HVPConfig,
)


def frame_parameters(
    model: torch.nn.Module,
    coord: torch.Tensor,
    nframes: int,
    fparam: torch.Tensor | None,
    charge_spin: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Supply per-frame defaults before tracing and every compiled call.

    FX specializes on the presence of each optional tensor. Dynamo also
    guards its strides, so the rows broadcast from a default must have
    the same contiguous layout as the rows supplied by a dataset.
    """

    def broadcast(
        default: torch.Tensor | list[float] | None, dim: int
    ) -> torch.Tensor | None:
        if default is None:
            return None
        row = torch.as_tensor(default, dtype=coord.dtype, device=coord.device)
        return row.reshape(1, dim).expand(nframes, -1).contiguous()

    if fparam is None and hasattr(model, "get_dim_fparam"):
        dim = model.get_dim_fparam()
        if dim > 0:
            fparam = broadcast(model.get_default_fparam(), dim)
    if charge_spin is None:
        dim = model.get_dim_chg_spin()
        if dim > 0:
            charge_spin = broadcast(model.get_default_chg_spin(), dim)
    return fparam, charge_spin


class GraphInputs(NamedTuple):
    """Flat input order shared by the graph trace and each real batch."""

    atype: torch.Tensor
    n_node: torch.Tensor
    n_local: torch.Tensor
    edge_index: torch.Tensor
    edge_vec: torch.Tensor
    edge_mask: torch.Tensor
    destination_order: torch.Tensor | None
    destination_row_ptr: torch.Tensor | None
    source_order: torch.Tensor | None
    source_row_ptr: torch.Tensor | None
    fparam: torch.Tensor | None
    aparam: torch.Tensor | None
    charge_spin: torch.Tensor | None
    spin: torch.Tensor | None

    def evaluate(
        self,
        model: torch.nn.Module,
        topologies: dict[str, Any],
        probes: torch.Tensor | None,
        *,
        force_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Evaluate all requested coordinate derivatives inside one trace."""
        result = model.forward_common_lower_graph(
            self.atype,
            self.n_node,
            self.n_local,
            self.edge_index,
            self.edge_vec,
            self.edge_mask,
            self.destination_order,
            self.destination_row_ptr,
            self.source_order,
            self.source_row_ptr,
            fparam=self.fparam,
            aparam=self.aparam,
            charge_spin=self.charge_spin,
            spin=self.spin,
            topologies=topologies,
            hvp_probes=probes,
            compute_virial=not force_only,
        )
        if force_only:
            return {"force": result["energy_derv_r"].squeeze(-2)}
        if self.spin is not None:
            return model._translate_eager_call(
                result, self.atype, do_atomic_virial=False
            )
        out = _translate_energy_keys(
            result,
            do_grad_r=model.do_grad_r("energy"),
            do_grad_c=model.do_grad_c("energy"),
            do_atomic_virial=False,
            local=True,
        )
        if probes is not None:
            out["hvp"] = result["hvp"]
        return out


def forward_graph(
    module: torch.nn.Module,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None = None,
    fparam: torch.Tensor | None = None,
    aparam: torch.Tensor | None = None,
    charge_spin: torch.Tensor | None = None,
    spin: torch.Tensor | None = None,
    n_node: torch.Tensor | None = None,
    *,
    probes: torch.Tensor | None = None,
    displaced: bool = False,
) -> dict[str, torch.Tensor]:
    """Prepare compact geometry outside the trace and restore the input layout."""
    model = getattr(module, "original_model", module)
    nframes, nloc = atype.shape if n_node is None else (n_node.shape[0], 0)
    # A ragged batch already holds the node axis the lower works on; a
    # rectangular one is unravelled to it, and its per-atom outputs are
    # folded back at the end.
    ragged = n_node is not None
    n_padded = nframes * nloc
    # The builders take the shape the layout hands over: a flat node axis,
    # or the rectangular one a padded batch carries.
    coord_3d = (
        coord.detach().reshape(-1, 3)
        if ragged
        else coord.detach().reshape(nframes, nloc, 3)
    )
    box_flat = box.detach().reshape(nframes, 9) if box is not None else None
    # Graph-lower per-node inputs are flat: aparam is ``(N, nda)`` and
    # spin is ``(N, 3)``, matching the synthetic trace schema. A ragged
    # batch already carries that layout; only rectangular inputs need to
    # be unfolded from their frame axis.
    if not ragged:
        if aparam is not None:
            aparam = aparam.reshape(n_padded, -1)
        if spin is not None:
            spin = spin.reshape(n_padded, 3)

    fparam, charge_spin = frame_parameters(
        model, coord_3d, nframes, fparam, charge_spin
    )
    pair_excl = model.atomic_model.pair_excl
    method = getattr(model, "neighbor_graph_method", "dense")
    # Only the measured geometry updates contact statistics. A displaced
    # frame needs its own neighbors, including pairs crossing the cutoff.
    build = build_batch_graph if displaced else forward_batch_graph
    ng, atype_flat, node_index = build(model, method, coord_3d, atype, box_flat, n_node)
    if probes is not None:
        probes = probes.reshape(atype.numel(), 3, probes.shape[-1])
    if node_index is not None:
        if probes is not None:
            probes = probes[node_index]
        if aparam is not None:
            aparam = aparam[node_index]
        if spin is not None:
            spin = spin[node_index]
    # The topologies the atomic model declares are built here as well,
    # outside the compiled region, on the node axis of the graph.
    topologies = model.atomic_model.build_topologies(
        coord_3d if ragged else coord_3d.reshape(n_padded, 3)[node_index],
        ng.n_node,
        box_flat,
        atype=atype_flat,
        pair_excl=pair_excl,
    )

    # make_fx traces the geometry derivatives. Only parameter gradients
    # traverse the compiled graph from the outer optimization step.
    inputs = GraphInputs(
        atype_flat,
        ng.n_node,
        ng.n_node,
        ng.edge_index,
        ng.edge_vec.detach(),
        ng.edge_mask,
        ng.destination_order,
        ng.destination_row_ptr,
        ng.source_order,
        ng.source_row_ptr,
        fparam,
        aparam,
        charge_spin,
        spin.detach() if spin is not None else None,
    )
    lower = getattr(module, "compiled_graph_lower", None)
    result = (
        inputs.evaluate(model, topologies, probes, force_only=displaced)
        if lower is None
        else lower(inputs, topologies, probes, force_only=displaced)
    )

    if ragged:
        result["n_node"] = ng.n_node
        return result
    # Node and frame counts coincide in single-atom systems. Only node
    # fields return to the rectangular layout, with zeros at phantom slots.
    node_level_keys = {
        "atom_energy",
        "hvp",
        "force",
        "force_mag",
        "atom_virial",
        "mask",
        "mask_mag",
    }
    out: dict[str, torch.Tensor] = {}
    for key, val in result.items():
        if key in node_level_keys and val is not None:
            out[key] = expand_node_values(val, node_index, n_padded).reshape(
                nframes, nloc, *val.shape[1:]
            )
        else:
            out[key] = val
    return out


def forward_hvp(
    model: torch.nn.Module,
    inputs: dict[str, Any],
    probes: torch.Tensor,
    config: HVPConfig,
) -> dict[str, torch.Tensor]:
    """Evaluate the center targets and all force projections in one training step."""
    if inputs["do_atomic_virial"]:
        raise ValueError("HVP training supports frame virials only")
    tensors = {key: val for key, val in inputs.items() if key != "do_atomic_virial"}
    coord = tensors.pop("coord").detach()
    if probes.shape != (*inputs["atype"].shape, 3, config.num_probes):
        raise ValueError("loss.hvp expects one (3, num_probes) tensor per atom")
    if config.method == "exact":
        return forward_graph(model, coord, probes=probes, **tensors)

    result = forward_graph(model, coord, **tensors)
    h = config.displacement
    assert h is not None
    products = []
    for direction in probes.unbind(-1):
        delta = h * direction.reshape_as(coord)
        minus = forward_graph(model, coord - delta, displaced=True, **tensors)["force"]
        plus = forward_graph(model, coord + delta, displaced=True, **tensors)["force"]
        products.append((minus - plus) / (2 * h))
    result["hvp"] = torch.stack(products, dim=-1)
    return result
