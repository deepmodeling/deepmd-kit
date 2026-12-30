# SPDX-License-Identifier: LGPL-3.0-or-later
"""Helpers for enhanced per-module export tests.

Provides symbolic tracing, torch.export with dynamic shapes, and .pte
save/load round-trip verification used by descriptor, fitting, and model
tests.
"""

from __future__ import (
    annotations,
)

import tempfile
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

if TYPE_CHECKING:
    from deepmd.pt_expt.export.inputs import (
        TraceInputs,
    )
    from deepmd.pt_expt.export.tracing import (
        TracedLower,
    )


def trace_model(
    data: dict,
    *,
    lower_kind: str = "nlist",
    do_atomic_virial: bool = False,
    with_comm: bool = False,
    aoti: bool = False,
    device: torch.device | None = None,
    fitting_precision: str = "auto",
) -> TracedLower:
    """Trace a model through the exporter's model preparation without compiling a package."""
    from deepmd.pt_expt.export.snapshot import (
        prepare_model,
        resolve_export,
    )
    from deepmd.pt_expt.export.tracing import (
        trace_lower,
    )

    path = "model.pt2" if aoti or with_comm else "model.pte"
    snapshot = resolve_export(path, data, lower_kind, device=device)
    with snapshot.kernel_policy():
        prepared = prepare_model(
            snapshot,
            do_atomic_virial=do_atomic_virial,
            with_comm=with_comm,
            fitting_precision=fitting_precision,
        )
        return trace_lower(prepared, with_comm=with_comm)


def graph_example(
    model: torch.nn.Module,
    *,
    nframes: int,
    nloc: int,
    dtype: torch.dtype,
    device: torch.device,
    capacity: int | None = None,
    canonical: bool = False,
    spin: torch.Tensor | None = None,
) -> TraceInputs:
    """Supply a fixed runtime shape distinct from the symbolic export sample."""
    from deepmd.dpmodel.neighbor.graph import (
        GraphLayout,
        build_neighbor_graph,
    )
    from deepmd.pt_expt.execution.graph import (
        GraphInputs,
    )
    from deepmd.pt_expt.execution.samples import (
        sample_geometry,
    )
    from deepmd.pt_expt.export.inputs import (
        graph_inputs,
    )

    coord, atype, cell = sample_geometry(
        model, nframes=nframes, nloc=nloc, dtype=dtype, device=device
    )
    graph = build_neighbor_graph(
        coord,
        atype,
        cell,
        model.get_rcut(),
        layout=GraphLayout(edge_capacity=capacity),
        canonicalize=True,
    )

    def zeros(n: int, width: int) -> torch.Tensor | None:
        return coord.new_zeros((n, width)) if width else None

    inputs = GraphInputs.from_graph(
        graph,
        atype.reshape(-1),
        n_local=(graph.n_node - 1).clamp(min=1),
        fparam=zeros(nframes, model.get_dim_fparam()),
        aparam=zeros(atype.numel(), model.get_dim_aparam()),
        charge_spin=zeros(nframes, model.get_dim_chg_spin()),
        spin=spin,
    )
    return graph_inputs(inputs, canonical=canonical)


def export_save_load_and_compare(
    fn,
    inputs: tuple,
    eager_outputs: tuple,
    dynamic_shapes: tuple,
    rtol: float = 0.0,
    atol: float = 1e-12,
):
    """Symbolic trace -> export with dynamic shapes -> .pte save/load -> compare.

    Parameters
    ----------
    fn : callable
        The function to trace (same one used for eager and concrete make_fx).
    inputs : tuple of torch.Tensor
        Input tensors for the function.
    eager_outputs : tuple of torch.Tensor
        Reference outputs from eager execution.
    dynamic_shapes : tuple
        Dynamic shape specs for torch.export.export.
    rtol, atol : float
        Tolerances for np.testing.assert_allclose.

    Returns
    -------
    loaded_module : torch.nn.Module
        The module loaded from the .pte round-trip, for further testing.
    """
    # 1. Symbolic make_fx trace
    traced_sym = make_fx(fn, tracing_mode="symbolic", _allow_non_fake_inputs=True)(
        *inputs
    )

    # 2. Compare symbolic-traced output vs eager
    sym_outputs = traced_sym(*inputs)
    if not isinstance(sym_outputs, tuple):
        sym_outputs = (sym_outputs,)
    if not isinstance(eager_outputs, tuple):
        eager_outputs = (eager_outputs,)
    for sym_out, eager_out in zip(sym_outputs, eager_outputs, strict=True):
        np.testing.assert_allclose(
            sym_out.detach().cpu().numpy(),
            eager_out.detach().cpu().numpy(),
            rtol=rtol,
            atol=atol,
        )

    # 3. torch.export.export with dynamic shapes
    exported = torch.export.export(
        traced_sym,
        inputs,
        dynamic_shapes=dynamic_shapes,
        strict=False,
        prefer_deferred_runtime_asserts_over_guards=True,
    )

    # 4. .pte save -> load round-trip
    with tempfile.NamedTemporaryFile(suffix=".pte") as f:
        torch.export.save(exported, f.name)
        loaded = torch.export.load(f.name)

    loaded_module = loaded.module()

    # 5. Compare loaded output vs eager (same shapes)
    loaded_outputs = loaded_module(*inputs)
    if not isinstance(loaded_outputs, tuple):
        loaded_outputs = (loaded_outputs,)
    for loaded_out, eager_out in zip(loaded_outputs, eager_outputs, strict=True):
        np.testing.assert_allclose(
            loaded_out.detach().cpu().numpy(),
            eager_out.detach().cpu().numpy(),
            rtol=rtol,
            atol=atol,
        )

    # 6. Compare loaded output vs eager (different nframes via nf=1 slice)
    inputs_1f = tuple(t[0:1] if t is not None else None for t in inputs)
    eager_1f = fn(*inputs_1f)
    loaded_1f = loaded_module(*inputs_1f)
    if not isinstance(eager_1f, tuple):
        eager_1f = (eager_1f,)
    if not isinstance(loaded_1f, tuple):
        loaded_1f = (loaded_1f,)
    for eager_out, loaded_out in zip(eager_1f, loaded_1f, strict=True):
        np.testing.assert_allclose(
            eager_out.detach().cpu().numpy(),
            loaded_out.detach().cpu().numpy(),
            rtol=rtol,
            atol=atol,
        )

    return loaded_module


def check_nlist_export(
    model: torch.nn.Module,
    extended_coord: torch.Tensor,
    extended_atype: torch.Tensor,
    nlist: torch.Tensor,
    mapping: torch.Tensor,
    *,
    output_keys: tuple[str, ...],
    extended_spin: torch.Tensor | None = None,
    fparam: torch.Tensor | None = None,
    aparam: torch.Tensor | None = None,
    charge_spin: torch.Tensor | None = None,
    do_atomic_virial: bool = False,
) -> tuple[torch.nn.Module, ...]:
    """Compare the traced, static and dynamic dense programs with the eager lower.

    The deployment ABI exposes the unreduced derivatives on extended atoms.
    Return all three modules for checks with additional runtime inputs.
    """
    from deepmd.pt_expt.execution.compat import (
        next_safe_prime,
        trace_pad_dim,
    )
    from deepmd.pt_expt.export.inputs import (
        nlist_inputs,
    )

    inputs = nlist_inputs(
        extended_coord.detach().requires_grad_(),
        extended_atype,
        nlist,
        mapping,
        fparam,
        aparam,
        charge_spin,
        model_nnei=model.get_nnei(),
        extended_spin=extended_spin,
    )
    eager = model.forward_common_lower(
        **inputs.named(), do_atomic_virial=do_atomic_virial
    )
    for key in output_keys:
        assert isinstance(eager[key], torch.Tensor), key

    traced = model.forward_common_lower_exportable(
        **inputs.named(), do_atomic_virial=do_atomic_virial
    )
    static = torch.export.export(traced, inputs.args, strict=False).module()

    # Trace multiple frames without tying the frame axis to any input width.
    widths = {d for t in inputs.args if t is not None for d in t.shape[1:]}
    nframes = next_safe_prime(5, widths)
    sample = tuple(
        None if t is None else trace_pad_dim(t, 0, nframes) for t in inputs.args
    )
    symbolic = model.forward_common_lower_exportable(
        **inputs.named(sample),
        do_atomic_virial=do_atomic_virial,
        tracing_mode="symbolic",
        _allow_non_fake_inputs=True,
    )
    program = torch.export.export(
        symbolic,
        sample,
        dynamic_shapes=inputs.dynamic_shapes,
        strict=False,
        prefer_deferred_runtime_asserts_over_guards=True,
    )
    with tempfile.NamedTemporaryFile(suffix=".pte") as f:
        torch.export.save(program, f.name)
        loaded = torch.export.load(f.name).module()

    for module in (traced, static, loaded):
        torch.testing.assert_close(module(*inputs.args), eager, rtol=1e-10, atol=1e-10)
    return traced, static, loaded


def make_descriptor_dynamic_shapes(has_mapping: bool = False) -> tuple:
    """Build dynamic shapes for descriptor inputs (coord_ext, atype_ext, nlist[, mapping]).

    Note: coord_ext is in flattened form (nframes, nall*3), not (nframes, nall, 3).

    Parameters
    ----------
    has_mapping : bool
        Whether the descriptor takes a mapping argument.
    """
    nframes_dim = torch.export.Dim("nframes", min=1)
    nall_dim = torch.export.Dim("nall", min=1)
    nloc_dim = torch.export.Dim("nloc", min=1)

    shapes = (
        {0: nframes_dim, 1: 3 * nall_dim},  # coord_ext: (nframes, nall*3)
        {0: nframes_dim, 1: nall_dim},  # atype_ext: (nframes, nall)
        {0: nframes_dim, 1: nloc_dim},  # nlist: (nframes, nloc, nnei)
    )
    if has_mapping:
        shapes = (*shapes, {0: nframes_dim, 1: nall_dim})  # + mapping: (nframes, nall)
    return shapes


def make_fitting_dynamic_shapes(
    has_gr: bool = False,
    has_fparam: bool = False,
    has_aparam: bool = False,
) -> tuple:
    """Build dynamic shapes for fitting inputs (descriptor, atype[, gr][, fparam][, aparam]).

    Only nframes is marked dynamic. Fitting nets tested in isolation may
    specialize on nloc during symbolic tracing, making nloc incompatible
    with dynamic dim specs. In the full model pipeline, nloc comes from
    the descriptor output and remains dynamic; here we only test nframes.

    Parameters
    ----------
    has_gr : bool
        Whether the fitting takes a gr (rotation matrix) argument.
    has_fparam : bool
        Whether the fitting takes fparam.
    has_aparam : bool
        Whether the fitting takes aparam.
    """
    nframes_dim = torch.export.Dim("nframes", min=1)

    shapes: list = [
        {0: nframes_dim},  # descriptor: (nframes, nloc, dim_descrpt)
        {0: nframes_dim},  # atype: (nframes, nloc)
    ]
    if has_gr:
        shapes.append({0: nframes_dim})  # gr: (nframes, nloc, nnei, 3)
    if has_fparam:
        shapes.append({0: nframes_dim})  # fparam: (nframes, nfp)
    if has_aparam:
        shapes.append({0: nframes_dim})  # aparam: (nframes, nloc, nap)
    return tuple(shapes)
