# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical inputs and predictions for live graph and neighbor-list models."""

from typing import (
    Any,
    NamedTuple,
)

import torch

from deepmd.dpmodel.output_def import (
    OutputVariableCategory,
)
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
    model_uses_graph_lower,
    requested_outputs,
    select_outputs,
    training_outputs,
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
        hessian_layout: tuple[torch.Tensor, int] | None = None,
        do_atomic_virial: bool = False,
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
            hessian_layout=hessian_layout,
            do_atomic_virial=do_atomic_virial,
            compute_virial=not force_only,
        )
        out = self.translate(
            model, result, force_only=force_only, do_atomic_virial=do_atomic_virial
        )
        if probes is not None:
            out["hvp"] = result["hvp"]
        return out

    def translate(
        self,
        model: torch.nn.Module,
        result: dict[str, torch.Tensor],
        *,
        force_only: bool,
        do_atomic_virial: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Translate physical outputs from either execution path to the public output names."""
        if force_only:
            return {"force": result["energy_derv_r"].squeeze(-2)}
        out = model._translate_eager_call(
            result, self.atype, do_atomic_virial=do_atomic_virial
        )
        return select_outputs(out, requested_outputs() if model.training else None)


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
    compute_hessian: bool = False,
    do_atomic_virial: bool = False,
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

    def evaluate(
        layout: tuple[torch.Tensor, int] | None,
    ) -> dict[str, torch.Tensor]:
        lower = getattr(module, "compiled_graph_lower", None)
        if lower is None:
            return inputs.evaluate(
                model,
                topologies,
                probes,
                force_only=displaced,
                hessian_layout=layout,
                do_atomic_virial=do_atomic_virial,
            )
        return lower(
            ng,
            inputs,
            topologies,
            probes,
            force_only=displaced,
            hessian_layout=layout,
            do_atomic_virial=do_atomic_virial,
        )

    if not compute_hessian:
        result = evaluate(None)
    elif node_index is None:
        raise ValueError("A full Hessian requires a rectangular atom axis")
    elif node_index.numel():
        result = evaluate((node_index, nloc))
    else:
        # With no physical atoms, every matrix entry is the empty sum.
        # Reducing the empty atomic output retains its zero parameter pullback.
        with training_outputs(None):
            result = evaluate(None)
        result["hessian"] = (
            result["atom_energy"].sum().expand(nframes, 3 * nloc, 3 * nloc)
        )
    if ragged:
        result["n_node"] = ng.n_node
        return result
    # Node and frame counts coincide in single-atom systems. Only node
    # fields return to the rectangular layout, with zeros at phantom slots.
    node_level_keys = {
        key
        for key, field in model.translated_output_def().items()
        if field.atomic and field.category != OutputVariableCategory.DERV_R_DERV_R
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


def evaluate_nlist(
    model: torch.nn.Module,
    extended_coord: torch.Tensor,
    extended_atype: torch.Tensor,
    nlist: torch.Tensor,
    mapping: torch.Tensor,
    fparam: torch.Tensor | None,
    aparam: torch.Tensor | None,
    charge_spin: torch.Tensor | None,
    *,
    ext_spin: torch.Tensor | None = None,
    hessian_width: int | None = None,
    do_atomic_virial: bool = False,
) -> dict[str, torch.Tensor]:
    """Evaluate an extended neighbor list with fixed periodic image ownership."""
    moments = () if ext_spin is None else (ext_spin,)
    result = model.forward_lower(
        extended_coord,
        extended_atype,
        *moments,
        nlist,
        mapping,
        fparam=fparam,
        aparam=aparam,
        charge_spin=charge_spin,
        do_atomic_virial=do_atomic_virial,
    )
    if hessian_width is not None:
        from deepmd.pt_expt.model.edge_transform_output import (
            cartesian_hessian,
        )

        result["hessian"] = cartesian_hessian(
            result["extended_force"],
            extended_coord,
            mapping=mapping,
            nloc=hessian_width,
            create_graph=model.training,
        )
    return result


def fold_extended_outputs(
    result: dict[str, torch.Tensor], mapping: torch.Tensor, nloc: int
) -> dict[str, torch.Tensor]:
    """Add periodic image derivatives to their owners and keep local masks."""
    nframes = mapping.shape[0]
    out: dict[str, torch.Tensor] = {}
    folded_keys = {
        "extended_force": "force",
        "extended_force_mag": "force_mag",
        "extended_virial": "atom_virial",
    }
    for extended_key, local_key in folded_keys.items():
        if extended_key not in result:
            continue
        value = result[extended_key]
        index = mapping.unsqueeze(-1).expand_as(value)
        local = torch.zeros(
            nframes,
            nloc,
            value.shape[-1],
            dtype=value.dtype,
            device=value.device,
        )
        out[local_key] = local.scatter_add(1, index, value)
    if "extended_mask_mag" in result:
        out["mask_mag"] = result["extended_mask_mag"][:, :nloc]
    translated_extended_keys = {*folded_keys, "extended_mask_mag"}
    for key, val in result.items():
        if key not in translated_extended_keys:
            out[key] = val
    return out


def forward_hessian(
    module: torch.nn.Module,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None = None,
    fparam: torch.Tensor | None = None,
    aparam: torch.Tensor | None = None,
    charge_spin: torch.Tensor | None = None,
    spin: torch.Tensor | None = None,
    *,
    do_atomic_virial: bool = False,
) -> dict[str, torch.Tensor]:
    """Evaluate a rectangular energy batch with its full Cartesian Hessian."""
    model = getattr(module, "original_model", module)
    if model_uses_graph_lower(model):
        return forward_graph(
            module,
            coord,
            atype,
            box,
            fparam,
            aparam,
            charge_spin,
            spin,
            compute_hessian=True,
            do_atomic_virial=do_atomic_virial,
        )
    from deepmd.pt_expt.model.edge_transform_output import (
        cartesian_hessian,
    )

    moments = {} if spin is None else {"spin": spin.detach()}
    coord = coord.detach().requires_grad_(True)
    if module is not model and (model.training or module._compile_eval):
        return module(
            coord,
            atype,
            box=box,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            do_atomic_virial=do_atomic_virial,
            compute_hessian=True,
            **moments,
        )
    result = model(
        coord,
        atype,
        box=box,
        fparam=fparam,
        aparam=aparam,
        charge_spin=charge_spin,
        do_atomic_virial=do_atomic_virial,
        **moments,
    )
    result["hessian"] = cartesian_hessian(
        result["force"], coord, create_graph=model.training
    )
    return result
