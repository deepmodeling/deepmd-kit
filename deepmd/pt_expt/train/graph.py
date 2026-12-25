# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph inputs and physical predictions for eager and compiled training."""

from typing import (
    Any,
    NamedTuple,
)

import torch

from deepmd.dpmodel.utils.neighbor_graph import (
    expand_node_values,
)
from deepmd.pt_expt.kernels.utils import (
    hvp_method,
)
from deepmd.pt_expt.model.batch_graph import (
    build_batch_graph,
    forward_batch_graph,
)
from deepmd.pt_expt.model.graph_lower import (
    CompileScope,
    requested_outputs,
    resolve_training_engine,
    select_outputs,
    training_outputs,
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
        value: torch.Tensor | list[float] | None, dim: int
    ) -> torch.Tensor | None:
        if value is None:
            return None
        rows = torch.as_tensor(value, dtype=coord.dtype, device=coord.device)
        return rows.reshape(-1, dim).expand(nframes, -1).contiguous()

    if hasattr(model, "get_dim_fparam") and (dim := model.get_dim_fparam()) > 0:
        fparam = broadcast(
            fparam if fparam is not None else model.get_default_fparam(), dim
        )
    if (dim := model.get_dim_chg_spin()) > 0:
        charge_spin = broadcast(
            charge_spin if charge_spin is not None else model.get_default_chg_spin(),
            dim,
        )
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
        out = self.translate(model, result, force_only=force_only)
        if probes is not None:
            out["hvp"] = result["hvp"]
        return out

    def translate(
        self,
        model: torch.nn.Module,
        result: dict[str, torch.Tensor],
        *,
        force_only: bool,
    ) -> dict[str, torch.Tensor]:
        """Translate physical outputs from either execution path to the trainer ABI."""
        if force_only:
            return {"force": result["energy_derv_r"].squeeze(-2)}
        out = model._translate_eager_call(result, self.atype, do_atomic_virial=False)
        return select_outputs(out, requested_outputs() if model.training else None)


def compile_scope(model: torch.nn.Module, device: torch.device) -> CompileScope:
    """Plan compilation before the trainer has sampled a batch."""
    route = resolve_training_engine(model, device=device)
    return CompileScope.MODEL if route is None else route.scope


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
    method = getattr(model, "neighbor_graph_method", "dense")
    # Only the measured geometry updates contact statistics. A displaced
    # frame needs its own neighbors, including pairs crossing the cutoff.
    build = build_batch_graph if displaced else forward_batch_graph
    batch = build(model, method, coord_3d, atype, box_flat, n_node)
    ng, atype_flat, node_index = batch
    # A finite-difference objective without center labels uses only the
    # measured contacts and the mask that defines the Hessian normalization.
    if (
        not displaced
        and model.training
        and hvp_method() == "finite_difference"
        and requested_outputs() == {"hvp"}
    ):
        _, live = model.atomic_model._prepare_graph_nodes(
            ng.n_node, ng.n_local, atype_flat, ng.edge_vec
        )
        mask = live.int()
        if ragged:
            return {"mask": mask, "n_node": ng.n_node}
        return {
            "mask": expand_node_values(mask, node_index, n_padded).reshape(
                nframes, nloc
            )
        }
    if probes is not None:
        probes = probes.reshape(atype.numel(), 3, probes.shape[-1])
    if node_index is not None:
        if probes is not None:
            probes = probes[node_index]
        if aparam is not None:
            aparam = aparam[node_index]
        if spin is not None:
            spin = spin[node_index]
    topologies = batch.topologies(model.atomic_model, coord_3d, box_flat)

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
        else lower(ng, inputs, topologies, probes, force_only=displaced)
    )

    if ragged:
        result["n_node"] = ng.n_node
        return result
    # Node and frame counts coincide in single-atom systems. Only node
    # fields return to the rectangular layout, with zeros at phantom slots.
    node_level_keys = {
        key for key, field in model.translated_output_def().items() if field.atomic
    }
    if probes is not None:
        node_level_keys.add("hvp")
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
    with training_outputs(frozenset({"force"})):
        for direction in probes.unbind(-1):
            delta = h * direction.reshape_as(coord)
            minus = forward_graph(model, coord - delta, displaced=True, **tensors)[
                "force"
            ]
            plus = forward_graph(model, coord + delta, displaced=True, **tensors)[
                "force"
            ]
            products.append((minus - plus) / (2 * h))
    result["hvp"] = torch.stack(products, dim=-1)
    return result
