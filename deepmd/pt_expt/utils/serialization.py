# SPDX-License-Identifier: LGPL-3.0-or-later
import contextlib
import ctypes
import dataclasses
import json
import logging
import os
from collections.abc import (
    Iterator,
)
from typing import (
    Any,
)

import numpy as np
import torch

from deepmd.dpmodel.utils.neighbor_graph import (
    PME_MESH,
    flatten_topologies,
    unflatten_topologies,
)
from deepmd.dpmodel.utils.nlist import (
    build_neighbor_list,
    extend_coord_with_ghosts,
)

log = logging.getLogger(__name__)
from deepmd.dpmodel.utils.region import (
    normalize_coord,
)
from deepmd.dpmodel.utils.serialization import (
    model_to_array_records,
    record_to_array,
    traverse_model_dict,
)
from deepmd.pt.utils.compile_compat import (
    _torch_release,
    traced_output_keys,
)
from deepmd.pt.utils.pt2 import (
    PT2_BINARY_PREFIX,
    PT2_EXTRA_PREFIX,
    pt2_package_path,
)
from deepmd.pt_expt.model.graph_lower import (
    CanonicalRoute,
    CanonicalStatus,
    graph_edge_dtype,
    graph_neutral_requires_n_global,
    graph_reads_n_global,
    model_exports_graph_lower,
    model_uses_graph_lower,
    prepare_canonical_weights,
    resolve_canonical_lower,
)
from deepmd.pt_expt.utils.aoti import (
    CUDAFreezeProfile,
    compile_lower_package,
    prepare_cuda_freeze,
)
from deepmd.pt_expt.utils.canonical_graph import (
    CANONICAL_LOWER_KIND,
)
from deepmd.utils.charge_state import (
    CHARGE_STATE_TABLE_RANGES,
)
from deepmd.utils.citation import (
    model_citation_keys,
)

# Backend conversion supplies the source artifact's lower ABI. Concrete target
# schemas pass through unchanged. PT SeZM's ``edge_vec`` identifies an edge-list
# source contract rather than a pt_expt schema; the target model capabilities
# determine whether that contract is materialized as NeighborGraph or dense
# nlist input.
_LOWER_INPUT_KINDS = frozenset({"nlist", "graph", "edge_vec", CANONICAL_LOWER_KIND})


def _strip_shape_assertions(graph_module: torch.nn.Module) -> None:
    """Neutralise deferred shape-guard assertion nodes in an exported graph.

    ``torch.export`` (with ``prefer_deferred_runtime_asserts_over_guards=True``)
    inserts ``aten._assert_scalar`` nodes for symbolic-shape relationships
    discovered during tracing.  The assertion messages use opaque symbolic names
    (e.g. ``Ne(s22, s96)``), so filtering by message content is not reliable; we
    replace each assertion's condition with ``True`` rather than erasing the node
    (erasing can disturb the FX graph and yield NaN gradients on some torch
    versions).

    Called from two export paths in ``_trace_and_export``:

    * **spin (dense) models** — atom-doubling slice patterns depend on
      ``(nall - nloc)``, producing spurious guards like ``Ne(nall, nloc)``; the
      model is correct even when ``nall == nloc`` (NoPBC, no ghosts).
    * **graph models** — the dynamic edge axis (``Dim("nedge")``) produces
      shape-specialization guards on the edge count ``E``.

    In both contexts every input is constructed well-formed by the
    builder (spin: valid atom doubling; graph: ``build_neighbor_graph`` /
    ``buildGraphTensors`` always emit ``E >= min_edges == 2`` with in-range,
    masked edges). Malformed runtime tensors are outside this exported ABI and
    are not guaranteed to trigger these shape assertions.
    """
    graph = graph_module.graph
    for node in list(graph.nodes):
        if (
            node.op == "call_function"
            and node.target is torch.ops.aten._assert_scalar.default
        ):
            node.args = (True, node.args[1])
    graph_module.recompile()


#: Graph-lower inputs that carry the source-major permutation of the edge axis.
_SOURCE_CSR_INPUTS = ("source_order", "source_row_ptr")


def _move_graph_program(
    exported: torch.export.ExportedProgram,
    device: torch.device,
    *,
    canonical: bool,
) -> torch.export.ExportedProgram:
    """Move a CPU-traced graph, preserving the compact ABI's host inputs.

    The border operators read the MPI communicator and swap table on the
    host. The compact long-range operator also reads its cell on the host.
    These are opaque operator inputs: their example tensors and FX input
    metadata must agree with the Python and C++ callers of the archive.
    """
    from torch.export.passes import (
        move_to_device_pass,
    )

    if not canonical:
        return move_to_device_pass(exported, device)
    host_names = {"communicator", "halo_swaps", "box"}
    host_meta = {
        node.name: node.meta["val"]
        for node in exported.graph.nodes
        if node.op == "placeholder" and node.name in host_names
    }
    examples = exported.example_inputs
    moved = move_to_device_pass(exported, device)
    if host_meta:
        args, kwargs = moved.example_inputs
        moved.example_inputs = (
            tuple(
                old if name in host_meta else new
                for name, old, new in zip(
                    moved.graph_signature.user_inputs, examples[0], args, strict=True
                )
            ),
            kwargs,
        )
        for node in moved.graph.nodes:
            if node.name in host_meta:
                node.meta["val"] = host_meta[node.name]
        moved.validate()
    return moved


def _graph_reads_source_csr(exported: Any) -> bool:
    """Return whether an exported graph lower consumes the source CSR.

    Only message passing and the magnetic cotangent reduce along the source
    axis; a one-hop destination-major descriptor leaves both inputs unread, and
    their placeholders then have no users. Reading that off the graph rather
    than off a model predicate keeps the answer exact as models change.

    Parameters
    ----------
    exported : torch.export.ExportedProgram
        The traced and exported graph lower.

    Returns
    -------
    bool
        Whether either source-CSR input reaches an operation. An absent
        placeholder counts as unread; an unrecognised graph counts as read, so
        that a consumer of the answer stays correct by default.
    """
    nodes = [
        node for node in exported.graph_module.graph.nodes if node.op == "placeholder"
    ]
    if not nodes:
        return True
    found = False
    for node in nodes:
        name = str(node.target)
        if any(candidate in name for candidate in _SOURCE_CSR_INPUTS):
            found = True
            if len(node.users) > 0:
                return True
    return not found


def _json_to_numpy(model_obj: dict) -> dict:
    """Convert JSON-serialized numpy arrays back to np.ndarray."""
    return traverse_model_dict(model_obj, record_to_array)


def _metadata_value_to_json(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _needs_with_comm_artifact(
    model: torch.nn.Module, lower_kind: str = "nlist"
) -> bool:
    """Return ``True`` if the model needs a "with-comm" AOTI artifact compiled.

    The with-comm artifact carries the per-layer ``deepmd_export::border_op``
    calls that exchange node-embedding tensors across MPI ranks. Multi-rank
    LAMMPS dispatches to it when the descriptor's message passing extends
    across rank boundaries (i.e. layers consume neighbour features that
    live on a different rank). Non-GNN descriptors and GNN descriptors with
    ``use_loc_mapping=True`` keep all per-layer messaging local to each
    rank's owned atoms; they need only the regular artifact.

    Capabilities are answered by the atomic model
    (``has_message_passing_across_ranks`` / ``supports_edge_parallel`` /
    ``dense_lower_supports_comm``); compositions aggregate over children,
    so linear/zbl models answer for themselves instead of being denied by
    wrapper type (issue #5906 Task 4).

    Not every lower path that needs cross-rank exchange implements it: DPA4's
    graph lower carries a real per-layer ``border_op`` exchange, but its
    dense (nlist) lower's adapter raises on ``comm_dict``. ``lower_kind``
    selects which lower is being traced so the gate can consult the
    per-lower capability instead of assuming both lowers agree. The dense
    lower checks ``dense_lower_supports_comm()`` (``True`` for
    dpa2/dpa3, whose dense lower is the production multi-rank path).
    Compact canonical lowers never use a separate with-comm artifact; the
    lower of a model with further message-passing blocks carries the halo
    exchange in its main ABI. The graph lower of a native-spin model does
    the same, so every native-spin archive is served by one program on one
    rank or several; its dense (nlist) lower has no multi-rank form at all.

    Parameters
    ----------
    model : torch.nn.Module
        The wrapped pt_expt model.
    lower_kind : str
        Which lower is being traced/frozen: ``"graph"``, ``"nlist"`` (dense),
        or ``"dpa_canonical"``. Defaults to ``"nlist"``.

    Returns
    -------
    bool
        Whether a with-comm artifact should be built for this lower kind.
    """
    from deepmd.dpmodel.model.native_spin_model import (
        NativeSpinModelKind,
    )

    if lower_kind not in ("graph", "nlist"):
        return False

    # Cross-backend family test: the dpmodel and pt_expt concrete classes
    # are parallel factory products with no subclass relation, so the shared
    # marker base -- not a concrete class -- is the membership check.
    if isinstance(model, NativeSpinModelKind):
        return False

    atomic_model = model.atomic_model
    if not (
        atomic_model.has_message_passing_across_ranks()
        and atomic_model.supports_edge_parallel()
    ):
        return False
    if lower_kind == "graph":
        return True
    # The dense wrapper requires its own cross-rank communication contract.
    return bool(atomic_model.dense_lower_supports_comm())


def check_graph_trace_torch_version(model: torch.nn.Module) -> None:
    """Fail fast when the graph trace needs unbacked-SymInt support torch lacks.

    The compact ``center_edge_pairs`` realization used by graph attention
    (``attn_layer > 0``) relies on unbacked-SymInt tracing
    (``torch._check_is_size`` hints on ``nonzero`` / tensor-``repeat`` outputs,
    see ``deepmd/dpmodel/utils/neighbor_graph/pairs.py``), which is only solid
    from torch >= 2.6. On older torch the trace dies deep inside
    ``make_fx``/AOTI with an obscure ``GuardOnDataDependentSymNode`` (or an
    ``AttributeError`` on ``_check_is_size``), so both graph trace sites (the
    ``.pt2`` export below and the training compile in
    ``execution.tracing.compile_graph``) call this guard first. Factorizable
    models (``attn_layer == 0``) trace with backed symbols only and are not
    restricted.

    Parameters
    ----------
    model
        The graph-eligible model about to be traced. The compact-pair usage
        is read from the descriptor capability
        ``uses_compact_edge_pairs()`` -- ``True`` for dpa1 with
        ``attn_layer > 0`` and for dpa2 with ``update_g2_has_attn`` or
        ``update_h2`` (keying on ``get_numb_attn_layer()`` alone missed
        dpa2, whose repformer attention rides ``center_edge_pairs`` without
        implementing that dpa1 accessor).  Compositions answer by
        aggregation (ANY child emitting compact pairs trips the guard);
        since graph-capable models auto-resolve onto the graph route,
        linear/zbl compositions are NOT exempt.

    Raises
    ------
    RuntimeError
        If the descriptor's graph lower traces compact edge pairs and the
        running torch is older than 2.6.
    """
    if not model.atomic_model.uses_compact_edge_pairs():
        return
    version = torch.__version__.split("+")[0]
    major_minor = tuple(int(p) for p in version.split(".")[:2] if p.isdigit())
    if len(major_minor) == 2 and major_minor < (2, 6):
        raise RuntimeError(
            "graph-form tracing of this descriptor's attention/pair updates "
            "requires torch >= 2.6 (unbacked-SymInt support for the compact "
            f"center_edge_pairs realization); found torch {torch.__version__}. "
            "Upgrade torch; or disable the compact-pair consumers "
            "(dpa1: set 'attn_layer: 0'; dpa2: set 'update_g2_has_attn: "
            "false' and 'update_h2: false'); or use the dense (nlist) path."
        )


def mesh_freeze_supported() -> bool:
    """Whether AOTInductor runs the mesh evaluation of a periodic graph lower.

    The graph lower of a periodic long-range model evaluates its reciprocal
    sum by FFTs over the mesh of every cell, and the derivatives of the real
    transforms allocate complex buffers through the proxy executor of
    AOTInductor. Its runtime allocates them with their declared dtype from
    PyTorch 2.12 on; older runtimes allocate booleans, which the
    complex-to-complex transform of the derivative rejects when the packaged
    model runs.
    """
    return _torch_release() >= (2, 12)


def mesh_compile_supported(device: torch.device) -> bool:
    """Whether ``torch.compile`` forms the virial of the mesh evaluation on ``device``.

    The CPU code generation of Inductor forms the strain derivative of the
    mesh energy in a compiled training graph correctly from PyTorch 2.13 on,
    the CUDA code generation in every release that compiles the model.
    """
    return device.type != "cpu" or _torch_release() >= (2, 13)


def check_mesh_freeze_torch_version(metadata: dict) -> None:
    """Fail fast before AOTInductor packages a mesh evaluation it cannot run.

    Parameters
    ----------
    metadata : dict
        The metadata of the traced lower, with its ``lower_input_kind`` and
        its ``topologies``.

    Raises
    ------
    RuntimeError
        If the graph lower reads the PME mesh and :func:`mesh_freeze_supported`
        does not hold.
    """
    if (
        metadata.get("lower_input_kind") == "graph"
        and PME_MESH in metadata.get("topologies", ())
        and not mesh_freeze_supported()
    ):
        raise RuntimeError(
            "freezing a periodic long-range model into a .pt2 graph lower "
            f"requires torch >= 2.12; found torch {torch.__version__}, whose "
            "AOTInductor runtime allocates the complex buffers of the mesh "
            "derivatives as booleans. Upgrade torch, freeze to a .pte file, "
            "or compress the model for the long-range operator on a CUDA "
            "device."
        )


def check_mesh_compile_torch_version(
    model: torch.nn.Module, device: torch.device
) -> None:
    """Fail fast before compiling a model whose virial Inductor forms wrongly.

    Parameters
    ----------
    model : torch.nn.Module
        The model about to be traced for compiled training.
    device : torch.device
        The device of the trace.

    Raises
    ------
    RuntimeError
        If the model reads the PME mesh and :func:`mesh_compile_supported`
        does not hold on ``device``.
    """
    if (
        PME_MESH in model.atomic_model.required_topologies()
        and not mesh_compile_supported(device)
    ):
        raise RuntimeError(
            "compiled training of a periodic long-range model on the PME mesh "
            f"requires torch >= 2.13 on the CPU; found torch {torch.__version__}, "
            "whose Inductor CPU code generation forms a wrong virial for it. "
            "Upgrade torch, train on a CUDA device, or set "
            "`training.enable_compile` to false."
        )


# Module-level cache for the trace-time sendlist buffer. The pointer
# value embedded in ``send_list_tensor`` references this numpy array's
# data; the array must outlive the trace + export call.  Caching here
# (rather than per-call) is fine because the contents are never read by
# the exported graph at runtime — only by the eager call inside
# ``make_fx`` when extracting output keys, and by ``torch.export`` when
# materializing example inputs.
_TRACE_SENDLIST_KEEPALIVE: list[np.ndarray] = []


def _make_comm_sample_inputs(
    nloc: int,
    nghost: int,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    """Build trivial-but-valid comm tensors for tracing the with-comm variant.

    Tracing with ``nswap == 0`` specializes the dimension, so the sample uses
    ``nswap == 1``
    with a single self-send swap whose sendlist points to ``nghost``
    local atoms (the actual indices don't matter for the trace — only
    the validity of the pointer matters; ``border_op`` is opaque to
    ``torch.export`` via the ``deepmd_export::border_op`` wrapper).

    Returns ``(send_list, send_proc, recv_proc, send_num, recv_num,
    communicator, nlocal_ts, nghost_ts)`` — 8 tensors, matching the
    canonical positional order of
    ``forward_common_lower_exportable_with_comm``.
    """
    nswap = 1
    send_count = max(1, nghost)
    # The trace-time sendlist must be a real ``int**``: a tensor of
    # int64 values, each value the address of a contiguous int32 array.
    indices = np.zeros(send_count, dtype=np.int32)
    _TRACE_SENDLIST_KEEPALIVE.append(indices)
    addr = indices.ctypes.data_as(ctypes.c_void_p).value
    send_list = torch.tensor([addr], dtype=torch.int64, device=device)
    send_proc = torch.zeros(nswap, dtype=torch.int32, device=device)
    recv_proc = torch.zeros(nswap, dtype=torch.int32, device=device)
    send_num = torch.tensor([send_count], dtype=torch.int32, device=device)
    recv_num = torch.tensor([send_count], dtype=torch.int32, device=device)
    communicator = torch.zeros(1, dtype=torch.int64, device=device)
    nlocal_ts = torch.tensor(nloc, dtype=torch.int32, device=device)
    nghost_ts = torch.tensor(nghost, dtype=torch.int32, device=device)
    return (
        send_list,
        send_proc,
        recv_proc,
        send_num,
        recv_num,
        communicator,
        nlocal_ts,
        nghost_ts,
    )


def _make_sample_inputs(
    model: torch.nn.Module,
    nframes: int = 1,
    nloc: int = 7,
    has_spin: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Create sample inputs for tracing forward_lower.

    Parameters
    ----------
    model : torch.nn.Module
        The pt_expt model (must have get_rcut, get_sel, get_type_map, etc.).
    nframes : int
        Number of frames.
    nloc : int
        Number of local atoms.
    has_spin : bool
        If True, create an extended spin tensor and return 7 tensors.

    Returns
    -------
    tuple
        (ext_coord, ext_atype, nlist, mapping, fparam, aparam, charge_spin) or
        (ext_coord, ext_atype, ext_spin, nlist, mapping, fparam, aparam,
        charge_spin) when has_spin.
    """
    rcut = model.get_rcut()
    sel = model.get_sel()
    ntypes = len(model.get_type_map())
    dim_fparam = model.get_dim_fparam()
    dim_aparam = model.get_dim_aparam()
    mixed_types = model.mixed_types()

    # Create a simple box large enough to avoid PBC issues
    box_size = rcut * 3.0
    box = np.eye(3, dtype=np.float64) * box_size
    box_np = box.reshape(1, 9)

    # Random coords inside the box
    rng = np.random.default_rng(42)
    coord_np = rng.random((nframes, nloc, 3), dtype=np.float64) * box_size * 0.5
    coord_np += box_size * 0.25  # center in box

    # Assign atom types: distribute across types
    atype_np = np.zeros((nframes, nloc), dtype=np.int32)
    for i in range(nloc):
        atype_np[:, i] = i % ntypes

    # Normalize and extend
    coord_normalized = normalize_coord(
        coord_np.reshape(nframes, nloc, 3),
        np.tile(box.reshape(1, 3, 3), (nframes, 1, 1)),
    )
    extended_coord, extended_atype, mapping = extend_coord_with_ghosts(
        coord_normalized,
        atype_np,
        np.tile(box_np, (nframes, 1)),
        rcut,
    )
    nlist = build_neighbor_list(
        extended_coord,
        extended_atype,
        nloc,
        rcut,
        sel,
        distinguish_types=not mixed_types,
    )
    extended_coord = extended_coord.reshape(nframes, -1, 3)

    # Convert to torch tensors
    import deepmd.pt_expt.utils.env as _env

    ext_coord = torch.tensor(extended_coord, dtype=torch.float64, device=_env.DEVICE)
    ext_atype = torch.tensor(extended_atype, dtype=torch.int64, device=_env.DEVICE)
    nlist_t = torch.tensor(nlist, dtype=torch.int64, device=_env.DEVICE)
    mapping_t = torch.tensor(mapping, dtype=torch.int64, device=_env.DEVICE)

    if dim_fparam > 0:
        fparam = torch.zeros(
            nframes, dim_fparam, dtype=torch.float64, device=_env.DEVICE
        )
    else:
        fparam = None

    if dim_aparam > 0:
        aparam = torch.zeros(
            nframes, nloc, dim_aparam, dtype=torch.float64, device=_env.DEVICE
        )
    else:
        aparam = None

    dim_chg_spin = model.get_dim_chg_spin()
    if dim_chg_spin > 0:
        charge_spin = torch.zeros(
            nframes, dim_chg_spin, dtype=torch.float64, device=_env.DEVICE
        )
    else:
        charge_spin = None

    if has_spin:
        nall = extended_coord.shape[1]
        ext_spin = torch.zeros(
            nframes, nall, 3, dtype=torch.float64, device=_env.DEVICE
        )
        return (
            ext_coord,
            ext_atype,
            ext_spin,
            nlist_t,
            mapping_t,
            fparam,
            aparam,
            charge_spin,
        )

    return ext_coord, ext_atype, nlist_t, mapping_t, fparam, aparam, charge_spin


def build_synthetic_graph_inputs(
    model: torch.nn.Module,
    e_max: int | None,
    nframes: int = 2,
    nloc: int = 7,
    *,
    dtype: torch.dtype,
    edge_dtype: torch.dtype | None = None,
    device: torch.device | None = None,
    want_fparam: bool = True,
    want_aparam: bool = True,
    want_charge_spin: bool = True,
    want_spin: bool = False,
    canonicalize: bool = True,
) -> tuple[torch.Tensor | None, ...]:
    """Build a synthetic carry-all ``NeighborGraph`` for graph-lower tracing.

    Single source of the trace-time graph inputs, shared by ``.pt2`` export
    (:func:`_trace_and_export`) and compiled training
    (:func:`deepmd.pt_expt.execution.tracing.compile_graph`). Builds a
    small deterministic system and runs the carry-all
    :func:`~deepmd.dpmodel.utils.neighbor_graph.build_neighbor_graph` with a
    padded ``GraphLayout(edge_capacity=e_max)`` trace sample. Export uses the
    destination-major graph with CSR metadata; compiled training selects the
    plain graph without CSR to match its runtime builders. The edge axis
    remains dynamic; the concrete capacity only supplies representative tensors
    to ``make_fx``. Inputs follow the positional order expected by
    ``forward_(common_)lower_graph``:
    ``(atype, n_node, n_local, edge_index, edge_vec, edge_mask, destination_order,
    destination_row_ptr, source_order, source_row_ptr, fparam, aparam,
    charge_spin)``. The native-spin ABI inserts ``spin`` before ``fparam``
    and retains the optional ``charge_spin`` input at the end.

    The system is identical for both callers and independent of dense neighbor
    capacities. For at least four atoms it includes an isolated center and a
    connected three-atom cluster. The highest atom type occurs in the cluster
    even when the type map is larger than the sample.

    Parameters
    ----------
    model : torch.nn.Module
        The pt_expt energy model (must expose ``get_rcut``/``get_type_map``/...).
    e_max : int or None
        Concrete edge-axis size used by the trace sample.  Must be at least
        the system's real edge count (the carry-all builder raises ``edge
        overflow`` otherwise) -- derive it from
        :func:`count_synthetic_graph_edges`, never from ``sel`` (the builder
        is sel-free).  ``None`` selects the dynamic layout (real edges plus
        ``min_edges`` guard rows); used by the edge-count probe itself.
    nframes : int
        Number of frames in the sample system.
    nloc : int
        Number of local atoms per frame (``N == nframes * nloc``).
    dtype : torch.dtype
        Float precision of ``coord``/``fparam`` and other conditioning inputs.
    edge_dtype : torch.dtype, optional
        Precision of ``edge_vec``. Defaults to ``dtype``. A compressed DPA1
        graph artifact uses float32 because its descriptor and analytical
        backward both compute in float32; generic graph artifacts preserve the
        model input precision.
    device : torch.device, optional
        Target device.  Defaults to ``deepmd.pt_expt.utils.env.DEVICE``; the
        export path passes ``cpu`` explicitly (make_fx traces on CPU).
    want_fparam, want_aparam, want_charge_spin : bool
        Whether to emit the optional conditioning tensor when its ``dim > 0``.
        Export passes the defaults (``True`` = include if present); training
        passes ``x is not None`` so the traced branch matches the run-time call.
    want_spin : bool
        Insert a sample spin tensor with shape ``(N, 3)`` at slot 10. A
        deterministic nonzero sample avoids tracing the degenerate
        zero-moment branch of an equivariant spin embedding.
    canonicalize : bool, optional
        Sort edges by destination and include destination/source CSR metadata,
        as required by the deployment ABI. If ``False``, preserve the builder's
        edge order and leave all four CSR metadata inputs as ``None``, matching
        the compiled-training graph contract.
    """
    import deepmd.pt_expt.utils.env as _env
    from deepmd.dpmodel.utils.neighbor_graph import (
        GraphLayout,
        build_neighbor_graph,
    )

    if device is None:
        device = _env.DEVICE
    if edge_dtype is None:
        edge_dtype = dtype

    rcut = model.get_rcut()
    ntypes = len(model.get_type_map())
    dim_fparam = model.get_dim_fparam()
    dim_aparam = model.get_dim_aparam()
    dim_chg_spin = model.get_dim_chg_spin()

    # Box large enough to avoid PBC degeneracy; centered coords.
    box_size = rcut * 3.0
    box_np = (np.eye(3, dtype=np.float64) * box_size).reshape(1, 9)
    rng = np.random.default_rng(42)
    coord_np = rng.random((nframes, nloc, 3)) * box_size * 0.5 + box_size * 0.25
    if nloc >= 4:
        # Exercise multi-edge aggregation and empty neighborhoods in the same
        # trace. Every other atom lies in [.75*rcut, 2.25*rcut]^3, so the
        # origin is isolated even under periodic minimum-image distances.
        coord_np[:, [0, 2, 3]] = rcut * np.array(
            [[1.5, 1.5, 1.5], [1.6, 1.5, 1.5], [1.5, 1.65, 1.5]]
        )
        # Keep the isolated center inside n_local (the final atom is a
        # synthetic ghost), including the minimal four-atom fixture.
        coord_np[:, 1] = 0.0
    atype_np = np.zeros((nframes, nloc), dtype=np.int64)
    for i in range(nloc):
        atype_np[:, i] = i % ntypes
    # Include the upper type-index boundary without growing the node axis.
    atype_np[:, 0] = ntypes - 1

    coord_t = torch.tensor(coord_np, dtype=dtype, device=device)
    atype_t = torch.tensor(atype_np, dtype=torch.int64, device=device)
    box_t = torch.tensor(np.tile(box_np, (nframes, 1)), dtype=dtype, device=device)
    graph = build_neighbor_graph(
        coord_t,
        atype_t,
        box_t,
        rcut,
        layout=GraphLayout(edge_capacity=e_max),
        canonicalize=canonicalize,
    )

    fparam = (
        torch.zeros(nframes, dim_fparam, dtype=dtype, device=device)
        if (want_fparam and dim_fparam > 0)
        else None
    )
    # aparam is FLAT on the node axis -- (N, nda), the same axis as ``atype``
    # -- like every per-node tensor of the graph ABI (a rectangular
    # ``(nf, nloc, nda)`` sample would hand torch.export three independent
    # symbols related by ``N == nf * nloc``, which it rejects).
    aparam = (
        torch.zeros(nframes * nloc, dim_aparam, dtype=dtype, device=device)
        if (want_aparam and dim_aparam > 0)
        else None
    )
    # Keep total and owned counts value-distinct during tracing so export does
    # not specialize the multi-rank ownership relation to ``n_local == n_node``.
    n_local = torch.clamp(graph.n_node - 1, min=1)

    if want_spin:
        n_node_total = nframes * nloc
        spin = (
            0.1 + 0.05 * torch.arange(n_node_total * 3, dtype=dtype, device=device)
        ).reshape(n_node_total, 3)
        charge_spin = (
            torch.zeros(nframes, dim_chg_spin, dtype=dtype, device=device)
            if (want_charge_spin and dim_chg_spin > 0)
            else None
        )
        return (
            atype_t.reshape(-1),
            graph.n_node,
            n_local,
            graph.edge_index,
            graph.edge_vec.to(edge_dtype),
            graph.edge_mask,
            graph.destination_order,
            graph.destination_row_ptr,
            graph.source_order,
            graph.source_row_ptr,
            spin,
            fparam,
            aparam,
            charge_spin,
        )

    charge_spin = (
        torch.zeros(nframes, dim_chg_spin, dtype=dtype, device=device)
        if (want_charge_spin and dim_chg_spin > 0)
        else None
    )
    return (
        atype_t.reshape(-1),
        graph.n_node,
        n_local,
        graph.edge_index,
        graph.edge_vec.to(edge_dtype),
        graph.edge_mask,
        graph.destination_order,
        graph.destination_row_ptr,
        graph.source_order,
        graph.source_row_ptr,
        fparam,
        aparam,
        charge_spin,
    )


def build_synthetic_topologies(
    model: torch.nn.Module,
    n_node_total: int,
    n_entry: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    nframes: int,
    forbidden: set[int] | frozenset[int] = frozenset(),
    mesh_regime: str | None = None,
) -> dict[str, Any]:
    """Build trace-time samples of the topologies a model declares.

    Single source of the trace-time topology inputs, shared by graph export
    and compiled training. Tracing reads only their shapes. The pair
    topology lists ``n_entry`` pairs, a length the caller keeps distinct from
    the other dynamic axes; a mesh takes the three smallest even dimensions,
    and a k grid the three smallest lengths for its slots, its blocks and the
    points of a block, of at least four that no other axis and no entry of
    ``forbidden`` has. Every length thus differs from the two rows of a pair
    index and the three components of a vector, and from every other dynamic
    axis, which a compiled graph would otherwise identify with it.

    Parameters
    ----------
    model : torch.nn.Module
        The model; its atomic model declares the topologies.
    n_node_total : int
        Length of the node axis.
    n_entry : int
        Length of the pair axis.
    dtype : torch.dtype
        Precision of the geometry.
    device : torch.device
        Target device.
    nframes : int
        Length of the frame axis.
    forbidden : set[int]
        Sizes of the static dimensions of the model, which the mesh and k-grid
        axes avoid.
    mesh_regime : str or None
        Optional PME mesh regime: ``"contact"`` builds a minimal ``(2, 2, 2)``
        mesh without spectral modes, ``"full_fft"`` sets the last axis to ``2``
        while keeping the first two axes dynamic, and ``None``/``"spectral"``
        builds three distinct even axes of at least four.

    Returns
    -------
    dict[str, PairGraph | KGrid | MeshGrid]
        A sample of every declared topology; empty when none is declared.
    """
    from deepmd.dpmodel.utils.neighbor_graph import (
        K_GRID,
        KGrid,
        PairGraph,
    )
    from deepmd.dpmodel.utils.neighbor_graph.reciprocal_graph import (
        mesh_grid_of_dims,
    )

    taken = set(forbidden) | {nframes, n_node_total, n_node_total + 1, n_entry}
    mesh_dims = []
    for size in range(4, 4 + 2 * len(taken) + 6, 2):
        if size not in taken and len(mesh_dims) < 3:
            mesh_dims.append(size)
    free = sorted(set(range(4, len(taken) + 10)) - taken - set(mesh_dims))
    n_slot, n_block, n_point = free[:3]
    coord = torch.ones(n_node_total, 3, dtype=dtype, device=device)
    # Contiguous like the inputs at run time: a compiled graph reads the
    # strides of its samples.
    box = torch.eye(3, dtype=dtype, device=device).repeat(nframes, 1, 1)
    topologies = {}
    for name in model.atomic_model.required_topologies():
        if name == K_GRID:
            slot = torch.arange(nframes * n_slot, dtype=torch.int64, device=device)
            blocks = (nframes, n_block, n_point)
            topologies[name] = KGrid(
                # Nonzero wave numbers: the kernel transform carries 1/k^2.
                vec=torch.ones(*blocks, 3, dtype=dtype, device=device),
                mask=torch.ones(*blocks, dtype=torch.bool, device=device),
                slot=(slot % n_node_total).reshape(nframes, n_slot),
                volume=torch.ones(nframes, dtype=dtype, device=device),
                coord=coord,
                strain=torch.zeros(nframes, 3, 3, dtype=dtype, device=device),
            )
        elif name == PME_MESH:
            if mesh_regime == "contact":
                dims = (2, 2, 2)
            elif mesh_regime == "full_fft":
                dims = (mesh_dims[0], mesh_dims[1], 2)
            else:
                dims = tuple(mesh_dims)
            topologies[name] = mesh_grid_of_dims(
                box,
                coord,
                dims,
                torch.ones(nframes, dtype=torch.bool, device=device),
            )
        else:
            index = torch.arange(2 * n_entry, dtype=torch.int64, device=device)
            topologies[name] = PairGraph(
                index=index.reshape(2, n_entry) % n_node_total,
                vec=torch.ones(n_entry, 3, dtype=dtype, device=device),
                mask=torch.ones(n_entry, dtype=torch.bool, device=device),
            )
    return topologies


def build_synthetic_canonical_graph_inputs(
    model: torch.nn.Module,
    e_max: int,
    nframes: int = 2,
    nloc: int = 7,
    *,
    device: torch.device,
    want_spin: bool = False,
    want_charge_spin: bool = False,
    want_long_range: bool = False,
    want_border: bool = False,
    border_sizes: tuple[int, int] = (3, 2),
) -> tuple[torch.Tensor, ...]:
    """Build compact canonical trace inputs.

    The graph is that of :func:`build_synthetic_graph_inputs` for ``nframes``
    frames of ``nloc`` atoms. The inputs that follow the eight graph tensors
    are those that the compact lower of the model reads, in this order: the
    per-node moment of a native-spin model (``want_spin``), matching
    :meth:`~deepmd.pt_expt.model.native_spin_model.NativeSpinEnergyModel.forward_lower_canonical_graph_exportable`;
    the float64 charge/spin condition of every frame of a model that reads it
    as an input (``want_charge_spin``); the float64 node positions of a model
    with a long-range module (``want_long_range``); the int64 communicator, a
    CPU tensor of one element, of a model with a long-range module or with
    further message-passing blocks (``want_border``); the float64 cells of the
    frames, a CPU tensor of shape ``(nf, 9)``, of a model with a long-range
    module; and the border plan of a model with further message-passing
    blocks, a send list of ``border_sizes[0]`` int32 entries and a swap table
    of ``border_sizes[1]`` int32 rows on the CPU, which serve a node set
    without halo nodes.
    """
    from deepmd.dpmodel.utils.neighbor_graph import (
        NeighborGraph,
    )
    from deepmd.pt_expt.utils.canonical_graph import (
        canonical_graph_from_neighbor_graph,
        canonical_index_bytes,
    )

    sample = build_synthetic_graph_inputs(
        model,
        e_max,
        nframes,
        nloc,
        dtype=torch.float32,
        edge_dtype=torch.float32,
        device=device,
        want_fparam=False,
        want_aparam=False,
        want_charge_spin=False,
        want_spin=want_spin,
    )
    (
        atype,
        n_node,
        n_local,
        edge_index,
        edge_vec,
        edge_mask,
        destination_order,
        destination_row_ptr,
        source_order,
        source_row_ptr,
        *tail,
    ) = sample
    spin = tail[0] if want_spin else None
    graph = NeighborGraph(
        n_node=n_node,
        edge_index=edge_index,
        edge_vec=edge_vec,
        edge_mask=edge_mask,
        n_local=n_local,
        destination_order=destination_order,
        destination_row_ptr=destination_row_ptr,
        source_order=source_order,
        source_row_ptr=source_row_ptr,
        destination_sorted=True,
    )
    compact = canonical_graph_from_neighbor_graph(graph)
    compact_sample = (
        atype,
        compact.n_node,
        compact.n_local,
        canonical_index_bytes(compact.source),
        compact.edge_vec,
        compact.destination_row_ptr,
        compact.source_row_ptr,
        compact.source_order,
    )
    trailing = [] if spin is None else [spin]
    if want_charge_spin:
        trailing.append(
            torch.zeros(
                n_node.shape[0],
                model.get_dim_chg_spin(),
                dtype=torch.float64,
                device=device,
            )
        )
    if want_long_range:
        # Tracing reads the shape of the positions alone; distinct values keep
        # the sample nodes apart.
        trailing.append(
            0.7
            * torch.arange(
                3 * atype.shape[0], dtype=torch.float64, device=device
            ).reshape(-1, 3)
        )
    border = (
        synthetic_border_plan(atype.shape[0], border_sizes, device)
        if want_border
        else None
    )
    if want_long_range or want_border:
        # The communicator of a single domain is zero.
        trailing.append(torch.zeros(1, dtype=torch.int64, device="cpu"))
    if want_long_range:
        trailing.append(
            torch.zeros(n_node.shape[0], 9, dtype=torch.float64, device="cpu")
        )
    if border is not None:
        trailing.extend(border[1:])
    return (*compact_sample, *trailing)


def synthetic_border_plan(
    n_node_total: int,
    border_sizes: tuple[int, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the sample communicator and border plan of a lower trace.

    The plan serves a node set without halo nodes: swaps of no rows that
    receive past the last node leave every node owned. Its send list and
    swap table take the sizes ``border_sizes``, which the caller keeps
    distinct from every other axis of the trace.

    Parameters
    ----------
    n_node_total
        Number of nodes of the sample graph.
    border_sizes
        Entries of the send list and rows of the swap table.
    device
        Device of the send list; the communicator and the swap table stay on
        the CPU.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        The communicator of a single domain, int64 with shape ``(1,)``, the
        int32 send list and the int32 swap table with shape ``(nswap, 5)``.
    """
    send_count, swap_count = border_sizes
    swaps = torch.zeros(swap_count, 5, dtype=torch.int32, device="cpu")
    swaps[:, 4] = n_node_total
    return (
        torch.zeros(1, dtype=torch.int64, device="cpu"),
        torch.zeros(send_count, dtype=torch.int32, device=device),
        swaps,
    )


def _graph_dim(name: str, minimum: int, components: int) -> torch.export.Dim:
    # Cells have nine components, forces and displacements three. The tensor's
    # signed-int64 element count bounds its row axis, including open-ended slices.
    return torch.export.Dim(
        name, min=minimum, max=torch.iinfo(torch.int64).max // components
    )


def _build_canonical_graph_dynamic_shapes(
    *,
    is_native_spin: bool = False,
    charge_spin: bool = False,
    long_range: bool = False,
    border: bool = False,
) -> tuple:
    """Build dynamic node, edge and index-word axes for the compact ABI.

    The trailing slots follow the order of
    :func:`build_synthetic_canonical_graph_inputs`: the moments of a
    native-spin model, the charge/spin condition of a model that reads it,
    the positions of a model with a long-range module, the communicator of
    such a model or of one with further message-passing blocks, the cells of
    the former, and the border plan of the latter. The communicator holds one
    address and is static; the positions and the moments follow the node
    axis, the condition and the cells the frame axis, and the send list and
    the swap table of the border plan have extents of their own, which may
    be zero.
    """
    nframes_dim = _graph_dim("nframes", 1, 9)
    node_dim = _graph_dim("n_node_total", 1, 3)
    edge_storage_dim = _graph_dim("nedge_storage", 2, 3)
    # The source CSR keeps extents of its own: a caller that declines the
    # per-atom virial passes two-entry placeholders in its place.
    source_row_dim = torch.export.Dim("n_source_row", min=2)
    source_order_dim = torch.export.Dim("n_source_order", min=2)
    word_bytes_dim = torch.export.Dim("index_word_bytes", min=4, max=8)
    shapes = (
        {0: node_dim},
        {0: nframes_dim},
        {0: nframes_dim},
        {0: edge_storage_dim, 1: word_bytes_dim},
        {0: edge_storage_dim},
        {0: node_dim + 1},
        {0: source_row_dim},
        {0: source_order_dim},
    )
    trailing = []
    if is_native_spin:
        trailing.append({0: node_dim})
    if charge_spin:
        trailing.append({0: nframes_dim})
    if long_range:
        trailing.append({0: node_dim})
    if long_range or border:
        trailing.append(None)
    if long_range:
        trailing.append({0: nframes_dim})
    if border:
        trailing.append({0: torch.export.Dim("n_halo_send", min=0)})
        trailing.append({0: torch.export.Dim("n_halo_swap", min=0)})
    return (*shapes, *trailing)


def count_synthetic_graph_edges(
    model: torch.nn.Module,
    nframes: int,
    nloc: int,
    *,
    dtype: torch.dtype,
    device: torch.device | None = None,
) -> int:
    """Count the real (unpadded) edges of the synthetic trace system.

    Probes :func:`build_synthetic_graph_inputs` with ``e_max=None`` (the
    dynamic carry-all layout, whose edge axis is the real edge count plus
    the ``min_edges`` guard rows) and counts the ``edge_mask`` real prefix
    (slot 5 of the 13-tuple).  The carry-all builder is sel-free -- edges
    are cutoff-determined, ``sel`` is only a normalization constant -- so
    the static trace capacity must derive from this geometry-determined
    count; a sel-based estimate overflows whenever the synthetic system's
    real degree exceeds ``sel`` (small-``sel`` models).

    Parameters
    ----------
    model : torch.nn.Module
        The pt_expt energy model (must expose ``get_rcut``/``get_type_map``).
    nframes : int
        Number of frames of the synthetic system; must match the subsequent
        :func:`build_synthetic_graph_inputs` call.
    nloc : int
        Local atoms per frame; must match the subsequent call.
    dtype : torch.dtype
        Float precision of the probe coordinates; must match the subsequent
        call (the edge count is cutoff-thresholded).
    device : torch.device, optional
        Probe device; must match the subsequent call.

    Returns
    -------
    int
        Number of real edges of the synthetic system at the model cutoff.
    """
    edge_mask = build_synthetic_graph_inputs(
        model,
        e_max=None,
        nframes=nframes,
        nloc=nloc,
        dtype=dtype,
        device=device,
    )[5]
    return int(edge_mask.sum())


def _topology_dynamic_shapes(
    topology_names: tuple[str, ...], shared: dict[str, Any]
) -> list[dict[int, Any]]:
    """Dynamic-shape specifications of the fields of the topologies of a graph lower.

    Every field follows the ``AXES`` its dataclass declares. The frame and
    node axes are those of the other inputs in ``shared``; the entry axis of
    every topology is a dimension of its own, of at least the two guard
    entries, and so are the slot axis and the point axis of a k grid; a mesh
    axis is twice a dimension, since the mesh dimensions are even.

    Parameters
    ----------
    topology_names : tuple[str, ...]
        The topologies, in the order of their inputs.
    shared : dict[str, Any]
        The dimensions of the ``"frame"`` and ``"node"`` axes.

    Returns
    -------
    list[dict[int, Any]]
        One specification per field, in the layout of flatten_topologies.
    """
    from deepmd.dpmodel.utils.neighbor_graph import (
        TOPOLOGY_TYPES,
    )

    specs = []
    for name in topology_names:
        cls = TOPOLOGY_TYPES[name]
        dims = dict(shared)
        dims["entry"] = torch.export.Dim(f"{name}_entries", min=2)
        dims["slot"] = torch.export.Dim(f"{name}_slots", min=2)
        dims["k_point"] = torch.export.Dim(f"{name}_block_points", min=2)
        for axis in ("mesh_1", "mesh_2", "mesh_3"):
            dims[axis] = 2 * _graph_dim(f"{name}_{axis}_half", 1, 2)
        specs += [
            {dim: dims[axis] for dim, axis in cls.AXES[field.name].items()}
            for field in dataclasses.fields(cls)
        ]
    return specs


def _build_graph_dynamic_shapes(
    *sample_inputs: torch.Tensor | None,
    is_native_spin: bool = False,
    border: bool = False,
    topology_names: tuple[str, ...] = (),
) -> tuple:
    """Build dynamic-shape specifications for the graph-form forward_lower export.

    ``nframes`` (the ``n_node`` axis), ``N`` (the flat node axis), and the edge
    axis ``E`` are all dynamic dimensions. Every graph carries at least two
    edge storage slots, including guards, with no model-specific capacity limit.

    Parameters
    ----------
    *sample_inputs : torch.Tensor | None
        Regular (energy) ABI: ``(atype, n_node, n_local, edge_index,
        edge_vec, edge_mask, destination_order, destination_row_ptr,
        source_order, source_row_ptr, fparam, aparam, charge_spin)`` — 13
        entries matching ``forward_lower_graph_exportable``. Native-spin ABI
        (``is_native_spin=True``): same shared CSR block (slots 0-9), but
        slot 10 is ``spin`` (mandatory, node-axis-shaped), slot 11
        ``fparam``, slot 12 ``aparam``, slot 13 the conditional
        ``charge_spin`` tail (see
        ``NativeSpinEnergyModel.forward_lower_graph_exportable``).
    is_native_spin : bool
        Whether ``sample_inputs`` follows the native-spin positional ABI
        (spin at slot 10) instead of the regular energy ABI (charge_spin at
        slot 12).
    border : bool
        Whether a native-spin lower takes the communicator and the border
        plan of further message-passing blocks after ``charge_spin``; the
        communicator is static, and the send list and the swap table have
        extents of their own, which may be zero.
    topology_names : tuple[str, ...]
        Topologies whose fields follow the inputs above (see
        :func:`_topology_dynamic_shapes`).
    """
    nframes_dim = _graph_dim("nframes", 1, 9)
    n_node_total_dim = _graph_dim("n_node_total", 1, 3)
    nedge_dim = _graph_dim("nedge", 2, 3)
    base = (
        {0: n_node_total_dim},  # atype: (N,)
        {0: nframes_dim},  # n_node: (nf,)
        {0: nframes_dim},  # n_local: (nf,)
        {1: nedge_dim},  # edge_index: (2, E) — E dynamic
        {0: nedge_dim},  # edge_vec: (E, 3) — E dynamic
        {0: nedge_dim},  # edge_mask: (E,) — E dynamic
        {0: nedge_dim},  # destination_order: (E,)
        {0: n_node_total_dim + 1},  # destination_row_ptr: (N + 1,)
        {0: nedge_dim},  # source_order: (E,)
        {0: n_node_total_dim + 1},  # source_row_ptr: (N + 1,)
    )
    topologies = _topology_dynamic_shapes(
        topology_names, {"frame": nframes_dim, "node": n_node_total_dim}
    )
    if is_native_spin:
        spin = sample_inputs[10]
        fparam = sample_inputs[11]
        aparam = sample_inputs[12]
        charge_spin = sample_inputs[13]
        return (
            *base,
            # spin: (N, 3) — shares atype's node-axis symbol, same pattern
            # as aparam below.
            {0: n_node_total_dim} if spin is not None else None,  # spin
            {0: nframes_dim} if fparam is not None else None,  # fparam
            {0: n_node_total_dim} if aparam is not None else None,  # aparam
            {0: nframes_dim} if charge_spin is not None else None,  # charge_spin
            *(
                (
                    None,
                    {0: torch.export.Dim("n_halo_send", min=0)},
                    {0: torch.export.Dim("n_halo_swap", min=0)},
                )
                if border
                else ()
            ),
            *topologies,
        )
    fparam = sample_inputs[10]
    aparam = sample_inputs[11]
    charge_spin = sample_inputs[12]
    return (
        *base,
        {0: nframes_dim} if fparam is not None else None,  # fparam: (nf, ndf)
        # aparam: (N, nda) — flat on the node axis, SHARING atype's ``N``
        # symbol (the graph fitting consumes aparam per node; an independent
        # dim would make torch.export prove/reject the equality).
        {0: n_node_total_dim} if aparam is not None else None,  # aparam
        {0: nframes_dim} if charge_spin is not None else None,  # charge_spin
        *topologies,
    )


def _build_graph_dynamic_shapes_with_comm(
    *sample_inputs: torch.Tensor | None,
) -> tuple:
    """Build dynamic-shape specs for the with-comm graph-form export.

    Same as :func:`_build_graph_dynamic_shapes` (the flat node axis ``N``
    and the edge axis ``E`` stay dynamic -- a with-comm graph carries owned
    PLUS ghost nodes in the "owned-prefix" layout) EXCEPT ``nframes`` is
    STATIC at ``1``: the pt_expt Repformer with-comm override only supports
    ``nf=1`` (LAMMPS always drives multi-rank inference with one frame).
    The 8 trailing comm tensors are all STATIC (``None``): ``nswap`` is
    baked in at the trace value, same rationale as the dense with-comm
    tail of ``_build_dynamic_shapes``.

    Parameters
    ----------
    *sample_inputs : torch.Tensor | None
        ``(atype, n_node, n_local, edge_index, edge_vec, edge_mask,
        destination_order, destination_row_ptr, source_order,
        source_row_ptr, fparam, aparam, charge_spin, send_list, send_proc,
        recv_proc, send_num, recv_num, communicator, nlocal, nghost)`` --
        21 entries matching ``forward_lower_graph_exportable_with_comm``.

    Returns
    -------
    tuple
        Per-input dynamic-shape specs (dicts of ``torch.export.Dim`` or
        ``None``) in the same order as ``sample_inputs``.
    """
    fparam = sample_inputs[10]
    aparam = sample_inputs[11]
    charge_spin = sample_inputs[12]
    nframes_val = 1
    n_node_total_dim = _graph_dim("n_node_total", 1, 3)
    nedge_dim = _graph_dim("nedge", 2, 3)
    return (
        {0: n_node_total_dim},  # atype: (N,)
        {0: nframes_val},  # n_node: (nf,) — nf STATIC at 1
        {0: nframes_val},  # n_local: (nf,)
        {1: nedge_dim},  # edge_index: (2, E) — E dynamic
        {0: nedge_dim},  # edge_vec: (E, 3) — E dynamic
        {0: nedge_dim},  # edge_mask: (E,) — E dynamic
        {0: nedge_dim},  # destination_order: (E,)
        {0: n_node_total_dim + 1},  # destination_row_ptr: (N + 1,)
        {0: nedge_dim},  # source_order: (E,)
        {0: n_node_total_dim + 1},  # source_row_ptr: (N + 1,)
        {0: nframes_val} if fparam is not None else None,  # fparam
        # aparam: (N, nda) — flat on the SAME extended node axis as atype
        # (owned prefix + ghost rows).
        {0: n_node_total_dim} if aparam is not None else None,  # aparam
        {0: nframes_val} if charge_spin is not None else None,  # charge_spin
        # 8 comm tensors: static, nswap baked in at the trace value.
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


def _build_dynamic_shapes(
    *sample_inputs: torch.Tensor | None,
    has_spin: bool = False,
    with_comm_dict: bool = False,
    model_nnei: int = 1,
) -> tuple:
    """Build dynamic shape specifications for torch.export.

    Marks nframes, nloc, nall and nnei as dynamic dimensions so the exported
    program handles arbitrary frame, atom and neighbor counts.

    When ``with_comm_dict`` is True, 8 additional comm tensors are
    appended to the returned tuple — matching the positional order of
    ``forward_common_lower_exportable_with_comm``.  ``nswap`` is the
    only dynamic dim among them; the rest are scalar or fixed-size.

    Parameters
    ----------
    *sample_inputs : torch.Tensor | None
        Sample inputs: 6 tensors (non-spin) or 7 (spin), optionally
        followed by 8 comm tensors when ``with_comm_dict``.
    has_spin : bool
        Whether the inputs include an extended_spin tensor.
    with_comm_dict : bool
        Whether the inputs include the 8 comm tensors.
    model_nnei : int
        The model's sum(sel).  Used as the min for the dynamic nnei dim.

    Returns
    -------
    tuple
        Dynamic-shape specifications in the positional order of the make_fx
        traced module. A tuple is required because traced argument names may
        carry generated suffixes such as ``_1``.
    """
    # When tracing the with-comm variant, nframes is static at 1.
    # Rationale: pt_expt's Repflow/Repformer parallel-mode override
    # mirrors pt's repflows.py:593 ``node_ebd.squeeze(0)`` /
    # ``…unsqueeze(0)`` pattern, which only works for nb=1. LAMMPS
    # always drives inference with one frame so this matches reality.
    # Marking nframes static (not dynamic) means it does not
    # participate in duck-sizing — so the nframes==2 collision-avoidance
    # chosen for the regular variant is *not* needed here, and the
    # static value (1) is safe regardless of other tensors' sizes.
    nframes_dim: torch.export.Dim | int = (
        1 if with_comm_dict else torch.export.Dim("nframes", min=1)
    )
    # Spin models double atom count internally (real + virtual). Some
    # GNN ops in the spin path generate a min=4 constraint on the
    # *pre-doubling* nall axis (matches "Suggested fixes" from
    # torch.export's CONSTRAINT_VIOLATION error). Bump the min for spin
    # so the export does not error on the inferred guard.
    nall_min = 4 if has_spin else 1
    nall_dim = torch.export.Dim("nall", min=nall_min)
    nloc_dim = torch.export.Dim("nloc", min=1)
    nnei_dim = torch.export.Dim("nnei", min=max(1, model_nnei))

    if has_spin:
        # (ext_coord, ext_atype, ext_spin, nlist, mapping, fparam, aparam, charge_spin)
        fparam = sample_inputs[5]
        aparam = sample_inputs[6]
        charge_spin = sample_inputs[7]
        base = (
            {0: nframes_dim, 1: nall_dim},  # extended_coord: (nframes, nall, 3)
            {0: nframes_dim, 1: nall_dim},  # extended_atype: (nframes, nall)
            {0: nframes_dim, 1: nall_dim},  # extended_spin: (nframes, nall, 3)
            {
                0: nframes_dim,
                1: nloc_dim,
                2: nnei_dim,
            },  # nlist: (nframes, nloc, nnei) — nnei is dynamic
            {0: nframes_dim, 1: nall_dim},  # mapping: (nframes, nall)
            {0: nframes_dim} if fparam is not None else None,  # fparam
            {0: nframes_dim, 1: nloc_dim} if aparam is not None else None,  # aparam
            {0: nframes_dim} if charge_spin is not None else None,  # charge_spin
        )
    else:
        # (ext_coord, ext_atype, nlist, mapping, fparam, aparam, charge_spin)
        fparam = sample_inputs[4]
        aparam = sample_inputs[5]
        charge_spin = sample_inputs[6]
        base = (
            {0: nframes_dim, 1: nall_dim},  # extended_coord: (nframes, nall, 3)
            {0: nframes_dim, 1: nall_dim},  # extended_atype: (nframes, nall)
            {
                0: nframes_dim,
                1: nloc_dim,
                2: nnei_dim,
            },  # nlist: (nframes, nloc, nnei) — nnei is dynamic
            {0: nframes_dim, 1: nall_dim},  # mapping: (nframes, nall)
            {0: nframes_dim} if fparam is not None else None,  # fparam
            {0: nframes_dim, 1: nloc_dim} if aparam is not None else None,  # aparam
            {0: nframes_dim} if charge_spin is not None else None,  # charge_spin
        )

    if not with_comm_dict:
        return base

    # All 8 comm tensors have static shapes:
    #   send_list, send_proc, recv_proc, send_num, recv_num: (nswap,)
    #   communicator: (1,)
    #   nlocal, nghost: scalar
    # nswap is fixed once at LAMMPS init (it depends on the processor
    # grid which doesn't change at runtime), so it's safe to bake it
    # in as static at the trace value.  Marking nswap dynamic instead
    # raises a Constraints-violated error because the trace specialises
    # it to the sample value (1) downstream of border_op anyway —
    # there is no graph variation across nswap values.
    return (*base, None, None, None, None, None, None, None, None)


def _supports_graph_export(model: torch.nn.Module) -> bool:
    """Whether the model has an exportable graph-lower implementation."""
    return bool(model.atomic_model.supports_graph_export())


def _spin_scheme(model_type: str | None) -> str | None:
    """Return the spin scheme a model wire type implements.

    ``"native"`` treats the magnetic moment as an equivariant descriptor input
    and keeps one node per atom; ``"deepspin"`` is the virtual-atom scheme.
    The scheme selects the C++ backend class that serves the artifact and is
    independent of the lower-forward schema it was frozen with.

    Parameters
    ----------
    model_type : str or None
        The serialized model wire type.

    Returns
    -------
    str or None
        ``"native"``, ``"deepspin"``, or ``None`` for a spin-free model.
    """
    if model_type == "native_spin":
        return "native"
    if model_type == "spin_ener":
        return "deepspin"
    return None


def collect_common_graph_metadata(
    model: torch.nn.Module,
    *,
    lower_kind: str,
    is_spin: bool,
) -> dict[str, Any]:
    """Collect model and graph-lower metadata shared by archives and eager loads.

    Archive-only fields such as ``has_message_passing``, ``fitting_output_defs``,
    and canonical evaluator entries are added by :func:`_collect_metadata`.

    Parameters
    ----------
    model : torch.nn.Module
        Evaluated pt_expt model.
    lower_kind : str
        Concrete lower-forward schema (``"nlist"``, ``"graph"``, or
        ``"dpa_canonical"``).
    is_spin : bool
        Whether the model carries spin inputs and outputs.

    Returns
    -------
    dict[str, Any]
        JSON-serializable metadata dictionary shared by frozen and eager paths.
    """
    type_map = model.get_type_map()
    default_chg_spin = _metadata_value_to_json(model.get_default_chg_spin())
    meta: dict[str, Any] = {
        "type_map": type_map,
        "ntypes": len(type_map),
        "rcut": model.get_rcut(),
        "sel": model.get_sel(),
        "dim_fparam": model.get_dim_fparam(),
        "dim_aparam": model.get_dim_aparam(),
        "dim_chg_spin": model.get_dim_chg_spin(),
        "mixed_types": model.mixed_types(),
        "has_default_fparam": model.has_default_fparam(),
        "default_fparam": _metadata_value_to_json(model.get_default_fparam()),
        "has_chg_spin_ebd": model.has_chg_spin_ebd(),
        "has_default_chg_spin": default_chg_spin is not None,
        "default_chg_spin": default_chg_spin,
        # The condition indexes embedding tables, so the archive carries their
        # row ranges and a deployment rejects an unaddressable state without a
        # Python model. Absent when the model reads no condition.
        "chg_spin_table_ranges": (
            [list(bounds) for bounds in CHARGE_STATE_TABLE_RANGES]
            if model.has_chg_spin_ebd()
            else None
        ),
        "is_spin": is_spin,
        # Which input schema the compiled AOTI forward consumes:
        #   "nlist" -> dense quartet (extended_coord, extended_atype, nlist, mapping)
        #   "graph" -> NeighborGraph (atype, n_node, edge_index, edge_vec, edge_mask)
        #   "dpa_canonical" -> compact canonical CSR graph
        "lower_input_kind": lower_kind,
        "graph_edge_dtype": graph_edge_dtype(model, lower_kind),
    }
    if is_spin:
        meta["ntypes_spin"] = model.spin.get_ntypes_spin()
        meta["use_spin"] = [bool(v) for v in model.spin.use_spin]
    if lower_kind in ("graph", CANONICAL_LOWER_KIND) and graph_reads_n_global(model):
        meta["graph_reads_n_global"] = True
        meta["graph_neutral_requires_n_global"] = graph_neutral_requires_n_global(model)
    # Topologies the lower reads beside the neighbor graph, and the parameters
    # they are built with; absent when the model reads none.
    topologies = model.atomic_model.required_topologies()
    if topologies:
        meta["topologies"] = list(topologies)
        meta["topology_params"] = model.atomic_model.topology_params()
    return meta


def _collect_metadata(
    model: torch.nn.Module,
    spin_scheme: str | None = None,
    lower_kind: str = "nlist",
    *,
    canonical_route: CanonicalRoute | None = None,
) -> dict:
    """Collect metadata from the model for C++ inference.

    This metadata is stored as ``metadata.json`` in both .pt2 and .pte archives.
    Training config is stored separately in ``model_def_script.json``.  C++ reads
    flat JSON fields because compiling model API methods as AOTInductor
    entry points is impractical (~12 s per trivial function) and string
    outputs (``get_type_map``) cannot be expressed as tensor I/O.

    The ``fitting_output_defs`` list is also included so that
    ``ModelOutputDef`` can be reconstructed without loading the full model.

    ``spin_scheme`` (see :func:`_spin_scheme`) is the model's spin scheme, or
    ``None`` for a spin-free model; it drives both the ``is_spin`` gate on the
    spin-only fields and the ``spin_scheme`` field the C++ backend factory
    dispatches on.
    """
    is_spin = spin_scheme is not None
    if is_spin:
        fitting_output_def = model.model_output_def().def_outp
    else:
        fitting_output_def = model.atomic_output_def()
    fitting_output_defs = []
    for vdef in fitting_output_def.get_data().values():
        # Keep metadata aligned with physical fitting outputs only.
        if is_spin and vdef.name == "mask":
            continue
        fitting_output_defs.append(
            {
                "name": vdef.name,
                "shape": list(vdef.shape),
                "reducible": vdef.reducible,
                "r_differentiable": vdef.r_differentiable,
                "c_differentiable": vdef.c_differentiable,
                "atomic": vdef.atomic,
                # OutputVariableCategory is an IntEnum; force plain int for
                # deterministic JSON serialisation across Python versions.
                "category": int(vdef.category),
                "r_hessian": vdef.r_hessian,
                "magnetic": vdef.magnetic,
                "intensive": vdef.intensive,
            }
        )
    meta = collect_common_graph_metadata(model, lower_kind=lower_kind, is_spin=is_spin)
    meta["nnei"] = sum(meta["sel"])
    meta["fitting_output_defs"] = fitting_output_defs
    # sel_type enables `DeepEval.get_sel_type()` without a dpmodel
    # round-trip; required for dipole/polar/wfc models in metadata-only
    # inference (energy models return []).
    meta["sel_type"] = [int(t) for t in model.get_sel_type()]
    if is_spin:
        # The scheme is what selects the serving backend class in C++
        # (``deepmd_create_deepspin_backend_v3``): "native" is served by
        # NativeSpinPTExpt, "deepspin" by DeepSpinPTExpt. It is a property of
        # the model alone, orthogonal to ``lower_input_kind`` below.
        meta["spin_scheme"] = spin_scheme
    # Whether multi-rank LAMMPS needs a second "with-comm" AOTI artifact
    # (per-layer ghost-feature MPI exchange via deepmd_export::border_op).
    # The C++ DeepPotPTExpt / DeepSpinPTExpt loaders branch on this flag.
    meta["has_comm_artifact"] = _needs_with_comm_artifact(model, lower_kind)

    # Whether the model's regular .pt2 graph consumes the ``mapping``
    # tensor to gather per-layer ghost-atom features from local atoms.
    # Mirrors the descriptor's ``has_message_passing()`` API: True for
    # any message-passing descriptor (DPA2, DPA3, hybrids over those);
    # False for non-message-passing descriptors (se_e2_a, DPA1, etc.).
    # The C++ side gates its fail-fast on this — an absent mapping is
    # fatal only for models that would silently corrupt ghost features
    # otherwise.
    #
    # Lookup order: model -> atomic_model -> descriptor.  Going through
    # ``atomic_model.has_message_passing()`` is important for composite
    # atomic models (e.g. ``LinearAtomicModel`` in DP-ZBL) which don't
    # expose a single ``.descriptor`` but do aggregate the flag across
    # their sub-models.  ``has_message_passing`` is declared on the base
    # model/atomic-model/descriptor classes, so every concrete object at
    # each level implements it; ``descriptor.has_message_passing()`` only
    # matters as a fallback when an upstream level raises
    # ``NotImplementedError`` (e.g. an atomic model that intentionally
    # opts out), never for a missing method.
    def _probe_has_message_passing(obj: object) -> bool | None:
        # has_message_passing is @abstractmethod on the base descriptor, so
        # every concrete descriptor implements it; a wrapper lacking it is a
        # construction bug that must raise, not degrade silently.
        if obj is None:
            return None
        try:
            return bool(obj.has_message_passing())
        except NotImplementedError:
            return None

    result: bool | None = None
    for obj in (
        model,
        getattr(model, "atomic_model", None),
        getattr(getattr(model, "atomic_model", None), "descriptor", None),
    ):
        result = _probe_has_message_passing(obj)
        if result is not None:
            break
    meta["has_message_passing"] = result if result is not None else False

    if lower_kind == CANONICAL_LOWER_KIND:
        route = (
            canonical_route
            if canonical_route is not None
            else resolve_canonical_lower(model)
        )
        meta["canonical_evaluator"] = route.evaluator
        if (
            route.status is CanonicalStatus.SELECTED
            and route.engine is not None
            and hasattr(route.engine, "extra_metadata")
        ):
            meta.update(route.engine.extra_metadata(model))
        meta["canonical_index_dtype"] = "auto"
        meta["canonical_index_storage"] = "byte_words"
        meta["canonical_requires_source_csr"] = route.requires_source_csr
        meta["canonical_requires_reciprocal"] = route.requires_reciprocal

    # Model-level pair-type exclusion (``pair_exclude_types``): a list of
    # ``[ti, tj]`` type pairs whose interaction is dropped.  Exclusion is a
    # BUILD-time transform on BOTH routes (decision #18/A4): the exported
    # lower (graph edge_mask / dense nlist) consumes a pre-excluded input and
    # never re-applies it, so every feeder — Python builders, DeepEval, C++
    # ``applyPairExclusion`` / ``applyPairExclusionNlist`` — MUST fold the
    # exclusion in at build.  This metadata field is what lets external
    # feeders (C++ ``DeepPotPTExpt::init``, metadata-only DeepEval) rebuild
    # the mask.  Descriptor-level ``exclude_types`` needs NO metadata: it is
    # fully inside the compiled artifact.
    from deepmd.dpmodel.atomic_model.base_atomic_model import (
        BaseAtomicModel,
    )

    pair_exclude_types: list[list[int]] = []
    for obj in (
        getattr(model, "atomic_model", None),
        model,
    ):
        # `obj` may be the atomic model (the owner of pair_exclude_types) or
        # the full model (e.g. the ``model`` fallback above); only the former
        # implements the accessor, so gate on it instead of getattr-probing.
        pet = obj.get_pair_exclude_types() if isinstance(obj, BaseAtomicModel) else None
        if pet:
            pair_exclude_types = [[int(ti), int(tj)] for (ti, tj) in pet]
            break
    meta["pair_exclude_types"] = pair_exclude_types
    return meta


def serialize_from_file(model_file: str) -> dict:
    """Serialize a .pte or .pt2 model file to a dictionary.

    Reads the model dict stored in the model archive.

    Parameters
    ----------
    model_file : str
        The model file to be serialized (.pte or .pt2).

    Returns
    -------
    dict
        The serialized model data.  If the archive contains
        ``model_def_script.json`` (training config), it is included
        under the ``"model_def_script"`` key. ``lower_input_kind`` records
        the concrete lower ABI and ``do_atomic_virial`` whether the archive
        exports the per-atom virial, both from the artifact metadata.
    """
    if model_file.endswith(".pt2"):
        return _serialize_from_file_pt2(model_file)
    else:
        return _serialize_from_file_pte(model_file)


def _serialize_from_file_pte(model_file: str) -> dict:
    """Serialize a .pte model file to a dictionary."""
    extra_files = {
        "model.json": "",
        "model_def_script.json": "",
        "metadata.json": "",
    }
    # Storage reconstruction requires CPU staging independently of the caller's
    # default device; tensor placement is restored from the archive metadata.
    with torch.device("cpu"):
        torch.export.load(model_file, extra_files=extra_files)
    model_dict = json.loads(extra_files["model.json"])
    model_dict = _json_to_numpy(model_dict)
    metadata = (
        json.loads(extra_files["metadata.json"]) if extra_files["metadata.json"] else {}
    )
    model_dict["lower_input_kind"] = metadata.get(
        "lower_input_kind", model_dict.get("lower_input_kind", "nlist")
    )
    model_dict["do_atomic_virial"] = bool(metadata.get("do_atomic_virial", False))
    if extra_files["model_def_script.json"]:
        model_dict["model_def_script"] = json.loads(
            extra_files["model_def_script.json"]
        )
    return model_dict


def _serialize_from_file_pt2(model_file: str) -> dict:
    """Serialize a .pt2 model file to a dictionary.

    Reads the model dict stored in the ``model/extra/`` directory of the
    ``.pt2`` ZIP archive.
    """
    import zipfile

    model_json_entry = PT2_EXTRA_PREFIX + "model.json"
    model_def_script_entry = PT2_EXTRA_PREFIX + "model_def_script.json"
    metadata_entry = PT2_EXTRA_PREFIX + "metadata.json"
    with zipfile.ZipFile(model_file, "r") as zf:
        names = zf.namelist()
        if model_json_entry not in names:
            raise ValueError(
                f"Invalid .pt2 file '{model_file}': missing '{model_json_entry}'"
            )
        model_json = zf.read(model_json_entry).decode("utf-8")
        model_def_script_json = ""
        if model_def_script_entry in names:
            model_def_script_json = zf.read(model_def_script_entry).decode("utf-8")
        metadata_json = ""
        if metadata_entry in names:
            metadata_json = zf.read(metadata_entry).decode("utf-8")
    model_dict = json.loads(model_json)
    model_dict = _json_to_numpy(model_dict)
    metadata = json.loads(metadata_json) if metadata_json else {}
    model_dict["lower_input_kind"] = metadata.get(
        "lower_input_kind", model_dict.get("lower_input_kind", "nlist")
    )
    model_dict["do_atomic_virial"] = bool(metadata.get("do_atomic_virial", False))
    if model_def_script_json:
        model_dict["model_def_script"] = json.loads(model_def_script_json)
    return model_dict


@contextlib.contextmanager
def _kernel_levels(levels: dict[str, str]) -> Iterator[None]:
    """Bind kernel settings for model construction and restore the caller's values."""
    saved = {name: os.environ.get(name) for name in levels}
    try:
        os.environ.update(levels)
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


# DPA4 uses the FP32 Triton mixing stack at level two. Level three uses
# split-compensated FP16 products and can perturb forces on wider models.
# The fused CUDA convolution selects blocks within the device's per-edge
# arithmetic budget. cuTile and CuTe support eager evaluation only.
_DPA4_EAGER_ONLY = ("DP_CUTILE_INFER", "DP_CUTE_INFER")
_DPA4_SERIALIZED_TYPES = frozenset(("dpa4", "SeZM"))
_LEVEL_TWO_GRAPH_TYPES = frozenset(("dpa1", "dpa4c", "se_atten", "se_atten_v2"))


def _serialized_components(value: Any) -> Iterator[dict]:
    """Visit typed components, including descriptors in nested energy models."""
    if isinstance(value, dict):
        if isinstance(value.get("type"), str):
            yield value
        for item in value.values():
            yield from _serialized_components(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _serialized_components(item)


def _uses_dpa4_kernel_policy(model_data: dict) -> bool:
    """DPA1 and DPA4C own the export policy in mixed descriptor families."""
    has_dpa4 = False
    for component in _serialized_components(model_data):
        tag = component["type"]
        if tag in _LEVEL_TWO_GRAPH_TYPES:
            return False
        if tag in _DPA4_SERIALIZED_TYPES:
            has_dpa4 = True
    return has_dpa4


def _export_kernel_levels(
    model_data: dict, *, aoti: bool, graph: bool
) -> dict[str, str]:
    """Select kernel levels before rebuilding the model for a frozen archive."""
    from deepmd.pt_expt.kernels.utils import (
        backend_device_type,
        cuda_infer_level,
    )

    if aoti and _uses_dpa4_kernel_policy(model_data):
        defaults = {"DP_TRITON_INFER": "2", "DP_CUDA_INFER": "2"}
        return {
            k: v for k, v in defaults.items() if k not in os.environ
        } | dict.fromkeys(_DPA4_EAGER_ONLY, "0")

    if graph and backend_device_type() == "cuda" and cuda_infer_level() < 2:
        return {"DP_CUDA_INFER": "2"}
    return {}


def _prepare_dpa4_triton_value_path_weights(
    model: torch.nn.Module,
    model_data: dict,
) -> None:
    """Prepare packed weights only for a bound DPA4 Triton value path."""
    if not _uses_dpa4_kernel_policy(model_data):
        return
    if not any(
        getattr(module, "_triton_value_path", None) is not None
        for module in model.modules()
    ):
        return

    from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
        prepare_triton_value_path_weights,
    )

    prepare_triton_value_path_weights(model)


@contextlib.contextmanager
def _dpa4_kernel_levels_for_target(
    model_data: dict,
    target_device: torch.device,
) -> Iterator[None]:
    """Select DPA4 kernel backends that a frozen target can execute.

    The model is constructed on CPU for every export. A CUDA target records
    CUDA-only operators through their fake implementations and moves the
    exported program afterwards; a non-CUDA target must construct the reference
    path instead. cuTile and CuTe remain eager-only for every target. The
    caller's environment is restored after the export.
    """
    if not _uses_dpa4_kernel_policy(model_data):
        yield
        return
    disabled = _DPA4_EAGER_ONLY
    if target_device.type != "cuda":
        disabled = (*disabled, "DP_TRITON_INFER", "DP_CUDA_INFER")
    with _kernel_levels(dict.fromkeys(disabled, "0")):
        yield


def _reject_unmerged_experts(model: torch.nn.Module) -> None:
    """Refuse a model whose experts are still mixed by a router.

    A deployed model has its experts merged for one scenario by
    ``dp --pt-expt moe-merge``; the weights of elements may remain.
    """
    from deepmd.dpmodel.model.expert_merge import (
        has_expert_router,
    )

    if has_expert_router(model):
        raise ValueError(
            "the model mixes experts by a router; merge them for a scenario "
            "with `dp --pt-expt moe-merge` and export the merged model"
        )


def _fold_case_embeddings(model: torch.nn.Module) -> None:
    """Fold the fixed case embedding of every fitting into its first layer.

    A deployed model evaluates a single case, so the schema selection, the
    launch tuners and the fused fitting operators see a plain fitting network
    (see :meth:`~deepmd.dpmodel.fitting.general_fitting.GeneralFitting.fold_case_embedding`).
    """
    from deepmd.dpmodel.fitting.general_fitting import (
        GeneralFitting,
    )

    # The fold replaces submodules, so the fittings are collected before it.
    fittings = [
        module for module in model.modules() if isinstance(module, GeneralFitting)
    ]
    for fitting in fittings:
        fitting.fold_case_embedding()
        if fitting.dim_case_embd:
            log.warning(
                "The case embedding of a fitting network is kept, since the "
                "residual of its first layer adds the input to the output; "
                "the export evaluates that network without the fused fitting "
                "operators."
            )


def deserialize_export_model(record: dict) -> torch.nn.Module:
    """Restore the PyTorch model used for deployment checks and tracing."""
    if _spin_scheme(record.get("type")) == "deepspin":
        from deepmd.pt_expt.model.spin_model import (
            SpinModel,
        )

        return SpinModel.deserialize(record)

    from deepmd.pt_expt.model.model import (
        BaseModel,
    )

    return BaseModel.deserialize(record)


def _canonical_export_route(
    model: torch.nn.Module,
    *,
    allow_canonical: bool,
    device: torch.device | None = None,
) -> CanonicalRoute | None:
    """Check the same deployment constraints for automatic and explicit lowers."""
    route = resolve_canonical_lower(model, device=device)
    if route.status is CanonicalStatus.REJECTED:
        raise ValueError(route.reason)
    if route.required and not allow_canonical:
        raise ValueError(
            f"This compressed {route.evaluator} model requires the compact canonical "
            "lower. Use automatic selection with .pt2 or freeze without compression."
        )
    if allow_canonical and route.status is CanonicalStatus.SELECTED:
        return route
    return None


def _select_graph_lower_kind(
    data: dict,
    *,
    allow_canonical: bool,
    device: torch.device | None = None,
) -> str | None:
    """Select the graph schema supported by the target model.

    Runs inside the export kernel-level policy on an eval-mode, case-folded
    model so automatic selection agrees with the subsequent export pass.

    Parameters
    ----------
    data : dict
        Serialized model data.
    allow_canonical : bool
        Whether an eligible compact canonical schema may replace NeighborGraph.
    device : torch.device or None, optional
        Explicit deployment target device. ``None`` resolves against the
        configured backend device.

    Returns
    -------
    str or None
        The supported graph schema, or ``None`` when the model uses the dense
        lower.
    """
    import deepmd.pt_expt.utils.env as _env

    target = _env.DEVICE if device is None else torch.device(device)
    levels = _export_kernel_levels(data["model"], aoti=True, graph=True)
    with _kernel_levels(levels), _dpa4_kernel_levels_for_target(data["model"], target):
        model = deserialize_export_model(data["model"])
        _fold_case_embeddings(model)
        model.eval()
        graph = model_exports_graph_lower(model) and _supports_graph_export(model)
        route = _canonical_export_route(
            model, allow_canonical=allow_canonical and graph, device=device
        )
        if route is not None:
            return CANONICAL_LOWER_KIND
        return "graph" if graph else None


def compressed_export_unsupported_reason(
    model: torch.nn.Module,
    *,
    device: torch.device | None = None,
) -> str | None:
    """Return why the compressed export of a model would be refused on the target.

    Evaluates a case-folded, eval-mode copy in its post-compression state
    through :func:`~deepmd.pt_expt.model.graph_lower.resolve_canonical_lower`.

    Parameters
    ----------
    model
        Uncompressed model to freeze.
    device
        Explicit deployment target device. ``None`` resolves against the
        configured backend device.

    Returns
    -------
    str or None
        Diagnostic of the refusal, or ``None`` when the compressed archive
        deploys on the target.
    """
    copy = deserialize_export_model(model.serialize())
    _fold_case_embeddings(copy)
    copy.eval()
    route = resolve_canonical_lower(copy, device=device, as_compressed=True)
    return route.reason if route.status is CanonicalStatus.REJECTED else None


def _resolve_lower_kind(model_file: str, data: dict, lower_kind: str) -> str:
    """Resolve ``lower_kind="auto"`` to a concrete lower-forward schema.

    ``"auto"`` selects the graph lower for a graph-lower model whose graph
    implementation is exportable to ``.pt2`` and the dense nlist lower for
    everything else. A model that the compact canonical lower serves (see
    :func:`~deepmd.pt_expt.model.graph_lower.resolve_canonical_lower`), such
    as a compressed DPA1 or DPA4C or a single-precision DPA4 energy model,
    selects it instead. Any explicit lower kind is returned unchanged.
    """
    if lower_kind != "auto":
        return lower_kind
    if not model_file.endswith(".pt2") or data["model"].get("type") == "spin_ener":
        return "nlist"
    return _select_graph_lower_kind(data, allow_canonical=True) or "nlist"


def _resolve_target_lower_kind(model_file: str, data: dict, lower_kind: str) -> str:
    """Resolve a source lower ABI to a concrete pt_expt export schema."""
    source_lower_kind = _resolve_lower_kind(model_file, data, lower_kind)
    if source_lower_kind not in _LOWER_INPUT_KINDS:
        raise ValueError(
            f"Unsupported lower_kind {source_lower_kind!r}; expected one of "
            f"{sorted(_LOWER_INPUT_KINDS)}."
        )
    target_lower_kind = source_lower_kind
    if source_lower_kind == "edge_vec":
        target_lower_kind = (
            _select_graph_lower_kind(data, allow_canonical=False) or "nlist"
        )

    if data["model"].get("type") == "native_spin" and target_lower_kind not in (
        "graph",
        CANONICAL_LOWER_KIND,
    ):
        if lower_kind == "auto":
            if not model_file.endswith(".pt2"):
                raise ValueError(
                    "automatic lower selection for native-spin models requires "
                    "a .pt2 output because native-spin models do not implement "
                    "the dense nlist lower"
                )
            raise ValueError(
                "automatic lower selection found no exportable graph lower for "
                "this native-spin model, which does not implement the dense "
                "nlist lower"
            )
        raise ValueError(
            "native-spin models implement only the NeighborGraph and compact "
            f"canonical lowers (got lower_kind={target_lower_kind!r}); use "
            "lower_kind='graph', or the compact canonical lower of an eligible "
            "DPA4 or compressed DPA4C model, with a .pt2 output."
        )
    return target_lower_kind


def deserialize_to_file(
    model_file: str,
    data: dict,
    model_json_override: dict | None = None,
    do_atomic_virial: bool = False,
    lower_kind: str = "nlist",
    *,
    with_comm: bool = True,
) -> list[str]:
    """Deserialize a dictionary to a .pte or .pt2 model file.

    Builds a pt_expt model from the dict, traces it via make_fx,
    exports with dynamic shapes, and saves.

    Parameters
    ----------
    model_file : str
        The model file to be saved (.pte or .pt2).
    data : dict
        The dictionary to be deserialized (same format as dpmodel's
        serialize output, with "model" and optionally "model_def_script" keys).
        If ``data["model_def_script"]`` is present, it is embedded in the
        output so that ``--use-pretrain-script`` can extract descriptor/fitting
        params at finetune time.
    model_json_override : dict or None
        If provided, this dict is stored in model.json instead of ``data``.
        Used by ``dp compress`` to store the compressed model dict while
        tracing the uncompressed model (make_fx cannot trace custom ops).
    do_atomic_virial : bool
        If True, export with per-atom virial correction (3 extra backward
        passes, ~2.5x slower).  Default False for best performance. Forced True
        for a graph lower, whose LAMMPS Kokkos consumer always reads it.
    lower_kind : str
        Which lower-forward schema the compiled AOTI graph consumes:
        ``"nlist"`` (default) traces the dense quartet
        (``extended_coord``/``extended_atype``/``nlist``/``mapping``);
        ``"graph"`` traces the NeighborGraph schema
        (``atype``/``n_node``/``edge_index``/``edge_vec``/``edge_mask`` and
        the destination/source CSR views) with a dynamic edge axis ``E`` that
        holds at least two storage slots, including guards.
        ``"auto"`` resolves to ``"graph"``, or to the compact canonical schema
        of an eligible model, for an exportable graph-lower ``.pt2`` and to
        ``"nlist"`` otherwise (see :func:`_resolve_lower_kind`).
        Backend conversion passes the source artifact's concrete lower kind;
        compatible source ABIs are mapped to the target's native schema while
        preserving their execution semantics. A graph lower preserves the
        selected inference operators and always includes the per-atom virial.
        The selected schema is recorded as ``lower_input_kind`` in
        ``metadata.json``.
    with_comm : bool, optional
        Include a communication artifact in ``.pt2`` exports for models with
        cross-rank message passing, by default True. Disable for
        single-process inference.

    Returns
    -------
    list[str]
        Ordered method citation keys embedded in the exported artifact.
    """
    lower_kind = _resolve_target_lower_kind(model_file, data, lower_kind)
    # A portable snapshot may carry compressed tables absent from the
    # traced model. Its required evaluator applies to the archive as well.
    if model_json_override is not None and any(
        component.get("@class") == "Descriptor" and "compress" in component
        for component in _serialized_components(model_json_override["model"])
    ):
        _select_graph_lower_kind(
            model_json_override, allow_canonical=lower_kind == CANONICAL_LOWER_KIND
        )
    descriptors = dict.fromkeys(
        component["type"]
        for component in _serialized_components(data["model"])
        if component.get("@class") == "Descriptor"
    )
    log.info(
        "Preparing model export to %s (descriptor=%s, lower=%s)...",
        model_file,
        ", ".join(descriptors) or "none",
        lower_kind,
    )
    log.debug("Exporting %s with the %s lower", model_file, lower_kind)
    aoti = model_file.endswith(".pt2")
    graph = lower_kind in ("graph", CANONICAL_LOWER_KIND)
    if graph:
        do_atomic_virial = True
    levels = _export_kernel_levels(data["model"], aoti=aoti, graph=graph)
    with _kernel_levels(levels):
        if aoti:
            return _deserialize_to_file_pt2(
                model_file,
                data,
                model_json_override,
                do_atomic_virial,
                lower_kind,
                with_comm=with_comm,
            )
        return _deserialize_to_file_pte(
            model_file,
            data,
            model_json_override,
            do_atomic_virial,
            lower_kind,
        )


@contextlib.contextmanager
def _graph_symbolic_shapes(lower_kind: str, *, aoti: bool = False) -> Iterator[None]:
    """Trace and lower variable-size graphs without specializing to sample sizes.

    A single frame and small node sets are valid deployment inputs. In
    particular, a matrix-multiply heuristic on the example's node count must
    not become a lower bound on the number of atoms accepted by the archive.
    """
    if lower_kind not in ("graph", CANONICAL_LOWER_KIND):
        yield
        return
    from torch.fx.experimental import _config as symbolic_config

    from deepmd.pt.utils.compile_compat import (
        aoti_graph_layout_guards,
    )

    with (
        aoti_graph_layout_guards() if aoti else contextlib.nullcontext(),
        symbolic_config.patch(backed_size_oblivious=True),
    ):
        yield


class _MeshLower(torch.nn.Module):
    """Select the spectral or self-only graph from the dynamic mesh axes.

    Both graphs consume the same input layout. The frame mask distinguishes
    isolated systems from periodic cells on a minimal mesh. The branch uses
    only shape metadata, so its selection reads no device values.
    """

    def __init__(
        self,
        full: torch.nn.Module,
        contact: torch.nn.Module,
        topologies: dict[str, Any],
        offset: int,
    ) -> None:
        super().__init__()
        self.full = full
        self.contact = contact
        self.names = tuple(topologies)
        self.start = offset
        self.end = offset + len(flatten_topologies(topologies))

    def forward(self, *args: Any) -> dict[str, torch.Tensor]:
        fields = unflatten_topologies(self.names, args[self.start : self.end])
        return torch.cond(
            fields[PME_MESH].has_spectral_modes(),
            lambda: self.full(*args),
            lambda: self.contact(*args),
            (),
        )


@dataclasses.dataclass
class _TracedLower:
    program: torch.export.ExportedProgram
    metadata: dict
    cuda_profile: CUDAFreezeProfile | None
    runtime_constant_folding: bool = False


def _trace_and_export(
    data: dict,
    *,
    with_comm_dict: bool = False,
    do_atomic_virial: bool = False,
    lower_kind: str = "nlist",
    aoti: bool = False,
    checkpointed: bool = False,
) -> _TracedLower:
    """Trace and export under the kernel levels of the deployment target."""
    import deepmd.pt_expt.utils.env as _env

    target_device = _env.DEVICE
    with (
        _dpa4_kernel_levels_for_target(data["model"], target_device),
        _graph_symbolic_shapes(lower_kind),
    ):
        return _trace_and_export_impl(
            data,
            with_comm_dict=with_comm_dict,
            do_atomic_virial=do_atomic_virial,
            lower_kind=lower_kind,
            target_device=target_device,
            aoti=aoti,
            checkpointed=checkpointed,
        )


@contextlib.contextmanager
def _cpu_reference_descriptors(model: torch.nn.Module) -> Iterator[None]:
    """Temporarily use CPU reference descriptors for the eager vacuum fold.

    Deployment descriptors bind accelerator operators at construction, before
    they move to CPU for fake tracing. Changing their device or the kernel
    environment cannot unbind those operators. Static FP64 biases use the
    portable atomic model directly. Other references need an eager CPU
    descriptor while folding. Tracing retains the deployment bindings.
    """
    from deepmd.dpmodel.atomic_model.dp_atomic_model import (
        DPAtomicModel,
    )
    from deepmd.pt_expt.model.vacuum import (
        uses_fp64_vacuum,
    )
    from deepmd.pt_expt.utils import (
        env,
    )

    atomic_models = [
        module
        for module in model.modules()
        if isinstance(module, DPAtomicModel)
        and module.fitting_net.needs_vacuum_descriptor()
        and not uses_fp64_vacuum(module)
    ]
    if not atomic_models:
        yield
        return

    levels = (
        "DP_CUDA_INFER",
        "DP_TRITON_INFER",
        "DP_CUTILE_INFER",
        "DP_CUTE_INFER",
        "DP_CUDA_TRAIN",
        "DP_TRITON_TRAIN",
        "DP_AMP_INFER",
    )
    with _kernel_levels(dict.fromkeys(levels, "0")):
        saved_device = env.DEVICE
        originals = []
        try:
            env.DEVICE = torch.device("cpu")
            for atomic_model in atomic_models:
                descriptor = atomic_model.descriptor
                reference = type(descriptor).deserialize(descriptor.serialize()).eval()
                # Virtual-spin backbones can disable this route at runtime; that
                # choice is deliberately absent from the portable descriptor.
                if not descriptor.uses_graph_lower() and reference.uses_graph_lower():
                    reference.disable_graph_lower()
                originals.append((atomic_model, descriptor))
                atomic_model.descriptor = reference
            yield
        finally:
            for atomic_model, descriptor in originals:
                atomic_model.descriptor = descriptor
            env.DEVICE = saved_device


def _validate_graph_export(
    model: torch.nn.Module,
    lower_kind: str,
    *,
    target_device: torch.device,
    is_spin: bool,
    is_native_spin: bool,
    with_comm_dict: bool,
) -> CanonicalRoute | None:
    """Validate graph-form export admission and resolve the compact canonical route.

    Parameters
    ----------
    model : torch.nn.Module
        Deserialized eval-mode model to export.
    lower_kind : str
        Concrete lower-forward schema (``"nlist"``, ``"graph"``, or
        ``CANONICAL_LOWER_KIND``).
    target_device : torch.device
        Deployment target device.
    is_spin : bool
        Whether the model carries spin degrees of freedom.
    is_native_spin : bool
        Whether the model uses the native-spin scheme.
    with_comm_dict : bool
        Whether the trace exports the multi-rank with-comm graph variant.

    Returns
    -------
    CanonicalRoute or None
        Resolved compact canonical route for ``CANONICAL_LOWER_KIND``, or
        ``None`` for ``"graph"`` and ``"nlist"``.
    """
    route = _canonical_export_route(
        model, allow_canonical=lower_kind == CANONICAL_LOWER_KIND, device=target_device
    )
    if lower_kind not in ("graph", CANONICAL_LOWER_KIND):
        return None
    if is_spin and not is_native_spin:
        # Only the native spin scheme (NativeSpinEnergyModel: per-local-atom
        # spin, no virtual atoms) has a graph-lower export. The virtual-atom
        # scheme (SpinModel / "spin_ener") has no graph-lower implementation
        # and stays on the dense (nlist) lower.
        raise NotImplementedError(
            "graph-form .pt2 export supports only the native spin "
            "scheme (native_spin); virtual-atom spin models "
            "export with the dense lower"
        )
    if not model_exports_graph_lower(model):
        raise ValueError(
            f"{type(model).__name__} does not support lower_kind={lower_kind!r}. "
            "Use automatic lower selection."
        )
    if lower_kind == "graph":
        if not _supports_graph_export(model):
            raise NotImplementedError(
                "graph-form export of a compressed descriptor requires its "
                "float32 fused graph operator; use lower_kind='nlist' for this model"
            )
        if with_comm_dict and not hasattr(
            model, "forward_lower_graph_exportable_with_comm"
        ):
            raise NotImplementedError(
                f"model {type(model).__name__} has no "
                "forward_lower_graph_exportable_with_comm; graph-form "
                "with-comm .pt2 export requires an energy model"
            )
        return None
    if not hasattr(model, "forward_lower_canonical_graph_exportable"):
        raise NotImplementedError(
            f"{type(model).__name__} has no compact canonical export interface"
        )
    if route is None:
        raise NotImplementedError(
            "compact canonical export requires an eligible compressed DPA1 "
            "or DPA4C energy model, or a graph-lower energy model whose "
            "descriptor evaluates the compact canonical graph, frozen for "
            "a CUDA device without frame or atomic parameters"
        )
    return route


def _trace_and_export_impl(
    data: dict,
    *,
    with_comm_dict: bool = False,
    do_atomic_virial: bool = False,
    lower_kind: str = "nlist",
    target_device: torch.device,
    aoti: bool = False,
    checkpointed: bool = False,
) -> _TracedLower:
    """Common logic: build model, trace, export.

    Parameters
    ----------
    data
        Serialized model dict (with "model" and optionally
        "model_def_script" keys).
    with_comm_dict
        If True, trace ``forward_common_lower_exportable_with_comm``
        instead of the regular variant. The resulting exported program
        accepts 8 additional positional comm tensors (``send_list``,
        ``send_proc``, ``recv_proc``, ``send_num``, ``recv_num``,
        ``communicator``, ``nlocal``, ``nghost``) used by the pt_expt
        Repflow/Repformer override to drive MPI ghost-atom exchange.
        Only valid for models that need cross-rank ghost-feature exchange
        (see ``_needs_with_comm_artifact``).
    do_atomic_virial
        If True, the traced graph computes per-atom virial (extra
        autograd.grad backward passes); off by default to keep .pt2
        inference fast. Mirrors PR #5407 in upstream master.
    lower_kind
        ``"nlist"`` (default) traces the dense quartet forward; ``"graph"``
        traces ``forward_lower_graph_exportable`` over the NeighborGraph schema
        with a dynamic edge axis. Recorded as ``lower_input_kind`` in metadata.
    target_device
        Device for which the exported program is compiled after CPU tracing.
    aoti
        Apply descriptor deployment transforms for an AOTInductor package.
    checkpointed
        Recompute local activations in the joint energy and force trace.

    Returns
    -------
    _TracedLower
        The traced program, its deployment metadata and optional CUDA compiler policy.
    """
    import deepmd.pt_expt.utils.env as _env

    spin_scheme = _spin_scheme(data["model"].get("type"))
    is_native_spin = spin_scheme == "native"
    is_spin = spin_scheme is not None

    # Geometry derivatives are traced with real parameters and fake inputs
    # on the CPU to keep accelerator streams out of the symbolic graph.
    model = deserialize_export_model(data["model"])
    if (
        lower_kind == "nlist"
        and model_uses_graph_lower(model)
        and not model_exports_graph_lower(model)
        and model.atomic_model.requires_full_neighbor_list()
    ):
        raise ValueError(
            f"{type(model).__name__} requires all neighbors within the cutoff "
            "and has no graph export interface. Evaluate the .pt checkpoint directly."
        )
    if with_comm_dict and not _needs_with_comm_artifact(model, lower_kind):
        raise ValueError(
            f"with_comm_dict=True is unsupported for lower_kind={lower_kind!r}: "
            "this model and lower do not use a separate with-comm artifact."
        )
    _reject_unmerged_experts(model)
    # The fold rebuilds the first fitting layers on the default device, where
    # the deserialized model resides, so it precedes the move below.
    _fold_case_embeddings(model)
    model.eval()
    # A frozen model evaluates the reciprocal sum of a periodic frame on the
    # mesh of its cell, whatever the mode it was trained in.
    from deepmd.dpmodel.long_range.latent_charge import (
        LatentChargeLongRange,
    )

    for module in model.modules():
        if isinstance(module, LatentChargeLongRange):
            module.use_mesh_evaluation()
    # Fold the vacuum reference on the CPU tracing device. vacuum_descriptor
    # evaluates an isolated atom of every type through the descriptor; on CUDA
    # that path can allocate several GiB even when export already holds most of
    # the GPU. Move first so the fold runs where tracing will, and so the
    # folded bias or vacuum table stays on that device with the rest of the
    # model.
    model.to("cpu")
    with torch.no_grad(), _cpu_reference_descriptors(model):
        model.fold_vacuum_reference()

    canonical = lower_kind == CANONICAL_LOWER_KIND
    graph_lower = lower_kind == "graph" or canonical
    cuda_profile = (
        prepare_cuda_freeze(model, graph=graph_lower)
        if aoti and target_device.type == "cuda"
        else None
    )

    from deepmd.pt_expt.kernels.utils import (
        set_dpa4_export_device,
    )

    set_dpa4_export_device(model, target_device)

    route = _validate_graph_export(
        model,
        lower_kind,
        target_device=target_device,
        is_spin=is_spin,
        is_native_spin=is_native_spin,
        with_comm_dict=with_comm_dict,
    )

    # Pack canonical weights and autotune checkpoint-specific custom-kernel
    # launch tables on the target GPU before tracing. The model itself remains
    # on CPU for tracing.
    if route is not None and aoti and target_device.type == "cuda":
        prepare_canonical_weights(model, torch.device("cpu"), route=route)
    if route is not None and route.uses_fitting_routes:
        import deepmd.pt_expt.kernels.fitting_routes  # noqa: F401
    autotune_kind = (
        "graph" if route is not None and route.evaluator == "graph" else lower_kind
    )
    from deepmd.pt_expt.kernels.autotune import (
        run_autotune,
    )

    run_autotune(model, target_device, autotune_kind)
    if autotune_kind != CANONICAL_LOWER_KIND:
        _prepare_dpa4_triton_value_path_weights(model, data["model"])

    # 2. Collect metadata
    metadata = _collect_metadata(
        model,
        spin_scheme=spin_scheme,
        lower_kind=lower_kind,
        canonical_route=route,
    )

    if cuda_profile is not None and route is not None and route.evaluator == "graph":
        # The private tracing copy selects its own schedule regardless of
        # the eager policy of the process that requested the freeze.
        units = [
            module
            for module in model.modules()
            if hasattr(module, "set_export_checkpointing")
        ]
        for unit in units:
            unit.set_export_checkpointing(checkpointed)
        metadata["checkpoint_units"] = len(units)
        for module in model.modules():
            if hasattr(module, "_prepare_canonical_csr"):
                module._prepare_canonical_csr(target_device)

    graph_name = "multi-rank inference graph" if with_comm_dict else "inference graph"

    # Graph-form exports use a dynamic edge axis and an energy-model contract.
    if graph_lower:
        import math

        check_graph_trace_torch_version(model)
        mesh_lower = None

        # Trace-time sizes must be pairwise-distinct AND avoid every static
        # model dim (dim_fparam / dim_aparam / parameter dims): make_fx's
        # duck-shaping merges same-valued dims into ONE symbol, so e.g.
        # ``numb_aparam == 2`` traced at ``nframes == 2`` aliases ``nda``
        # with ``nf`` and bakes outputs whose frame axis follows the STATIC
        # aparam width -- silently wrong shapes at any other runtime nf.
        # Mirrors the compiled-training trace (forbidden set + primes).
        from deepmd.pt.utils.compile_compat import (
            forbidden_dims_from_model,
            next_safe_prime,
        )

        _forbidden = forbidden_dims_from_model(model)
        _dim_cs = model.get_dim_chg_spin()
        if _dim_cs > 1:
            _forbidden.add(int(_dim_cs))
        nframes_sample = next_safe_prime(5, _forbidden)
        nloc_sample = (
            cuda_profile.sample_atoms
            if cuda_profile is not None and not with_comm_dict
            else CUDAFreezeProfile.sample_atoms
        )
        while (nframes_sample * nloc_sample) in (_forbidden | {nframes_sample}):
            nloc_sample += 1
        n_sample = nframes_sample * nloc_sample

        # The exported edge axis is DYNAMIC: the trace sample only supplies
        # representative tensors.  The concrete capacity derives from the
        # ACTUAL edge count of the synthetic system (the carry-all builder is
        # sel-free; a sel-derived estimate overflows for small-sel models):
        # 25% headroom keeps the masked padded tail genuinely traced, the
        # ``+ 2`` floor guarantees it even for tiny edge counts, and the
        # final bump keeps the concrete edge length collision-free under
        # duck-sizing.
        e_real = count_synthetic_graph_edges(
            model,
            nframes=nframes_sample,
            nloc=nloc_sample,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )
        e_sample = max(math.ceil(1.25 * e_real), e_real + 2)
        while e_sample in (_forbidden | {nframes_sample, n_sample}):
            e_sample += 1
        # The send list and the swap table of a border plan take sample
        # extents distinct from the other axes.
        border_sizes = (
            next_safe_prime(
                e_sample + 3,
                _forbidden | {nframes_sample, n_sample, n_sample + 1, e_sample},
            ),
            next_safe_prime(3, _forbidden | {nframes_sample, nloc_sample}),
        )
        # The global count is an independent device input. Use a distinct
        # sample so tracing cannot alias it with local or halo-inclusive counts.
        count_inputs = {}
        if metadata.get("graph_reads_n_global"):
            count_inputs["n_global"] = torch.full(
                (1 if with_comm_dict else nframes_sample,),
                nloc_sample + 1,
                dtype=torch.int64,
                device="cpu",
            )
        log.info("Tracing the %s...", graph_name)
        log.debug("Tracing the lower graph on CPU (make_fx).")
        if canonical:
            # The compact lower of a model with a long-range module reads the
            # node positions and the cells, from which its operator evaluates
            # the long range, and the communicator of the domains of a
            # decomposed frame.
            want_long_range = bool(model.atomic_model.required_topologies())
            # The compact lower of a model with further message-passing blocks
            # reads the border plan of a decomposed frame.
            want_border = bool(model.atomic_model.has_message_passing_across_ranks())
            if want_border:
                # Register the border-exchange operator's fake and autograd
                # metadata before the canonical trace reaches it.
                from deepmd.pt_expt.utils.comm import (
                    ensure_comm_registered,
                )

                ensure_comm_registered()
            # The compact lower of a model that reads its charge/spin
            # condition as an input takes it after the graph and the moment.
            want_charge_spin = model.get_dim_chg_spin() > 0
            sample_inputs = build_synthetic_canonical_graph_inputs(
                model,
                e_sample,
                nframes_sample,
                nloc_sample,
                device=torch.device("cpu"),
                want_spin=is_native_spin,
                want_charge_spin=want_charge_spin,
                want_long_range=want_long_range,
                want_border=want_border,
                border_sizes=border_sizes,
            )
            # The inputs after the graph, and the moment of a native-spin
            # model, reach the lower by name, in the order of the samples.
            graph_count = 9 if is_native_spin else 8
            names = (
                *(("charge_spin",) if want_charge_spin else ()),
                *(("coord",) if want_long_range else ()),
                *(("communicator",) if want_long_range or want_border else ()),
                *(("box",) if want_long_range else ()),
                *(("halo_send", "halo_swaps") if want_border else ()),
            )
            traced = model.forward_lower_canonical_graph_exportable(
                *sample_inputs[:graph_count],
                **dict(zip(names, sample_inputs[graph_count:], strict=True)),
                do_atomic_virial=do_atomic_virial,
                **count_inputs,
                tracing_mode="symbolic",
                _allow_non_fake_inputs=True,
            )
            dynamic_shapes = _build_canonical_graph_dynamic_shapes(
                is_native_spin=is_native_spin,
                charge_spin=want_charge_spin,
                long_range=want_long_range,
                border=want_border,
            )
        elif with_comm_dict:
            # Load libdeepmd_op_pt.so and register border_op fake/autograd
            # metadata now, mirroring the dense with-comm precedent below.
            from deepmd.pt_expt.utils.comm import (
                ensure_comm_registered,
            )

            ensure_comm_registered()
            # The pt_expt Repformer with-comm override only supports nf=1
            # (LAMMPS always drives multi-rank inference with one frame).
            # ``nloc_sample`` is the TOTAL flat node count carried by the
            # graph (owned + ghost, "owned-prefix" layout); the comm sample
            # splits it into an owned prefix and a ghost suffix so the
            # border_op self-send is genuinely exercised at trace time.
            # The builder's slot-2 ``n_local`` (clamp(n_node - 1, min=1))
            # already keeps owned != total for the in-graph mask symbols.
            nghost_sample = 2
            nlocal_sample = nloc_sample - nghost_sample
            edge_dtype = (
                torch.float32
                if metadata["graph_edge_dtype"] == "float32"
                else torch.float64
            )
            sample_inputs = build_synthetic_graph_inputs(
                model,
                e_max=e_sample,
                nframes=1,
                nloc=nloc_sample,
                dtype=torch.float64,
                edge_dtype=edge_dtype,
                device=torch.device("cpu"),
            )
            comm_inputs = _make_comm_sample_inputs(
                nloc=nlocal_sample,
                nghost=nghost_sample,
                device=torch.device("cpu"),
            )
            sample_inputs = sample_inputs + comm_inputs
            # Trace via make_fx on CPU (decomposes autograd.grad into aten
            # ops); single trace, comm tensors packed to comm_dict inside.
            traced = model.forward_lower_graph_exportable_with_comm(
                *sample_inputs,
                do_atomic_virial=do_atomic_virial,
                **count_inputs,
                tracing_mode="symbolic",
                _allow_non_fake_inputs=True,
            )
            dynamic_shapes = _build_graph_dynamic_shapes_with_comm(*sample_inputs)
        else:
            edge_dtype = (
                torch.float32
                if metadata["graph_edge_dtype"] == "float32"
                else torch.float64
            )
            sample_inputs = build_synthetic_graph_inputs(
                model,
                e_max=e_sample,
                nframes=nframes_sample,
                nloc=nloc_sample,
                dtype=torch.float64,
                edge_dtype=edge_dtype,
                device=torch.device("cpu"),
                want_spin=is_native_spin,
            )
            # The pair axis is dynamic; its sample length is kept distinct
            # from the other axes and from the CSR offsets.
            topologies = build_synthetic_topologies(
                model,
                n_sample,
                next_safe_prime(
                    e_sample + 2,
                    _forbidden | {nframes_sample, n_sample, n_sample + 1, e_sample},
                ),
                dtype=edge_dtype,
                device=torch.device("cpu"),
                nframes=nframes_sample,
                forbidden=_forbidden | {e_sample},
            )
            # The graph lower of a native-spin model with further
            # message-passing blocks reads the border plan of a decomposed
            # frame.
            want_border = is_native_spin and bool(
                model.atomic_model.has_message_passing_across_ranks()
            )
            if is_native_spin:
                # Native-spin ABI (NativeSpinEnergyModel.forward_lower_graph_exportable):
                # slot 10 is ``spin`` (mandatory), slots 11/12 are
                # fparam/aparam, slot 13 the conditional ``charge_spin`` tail
                # (combined native-spin + charge-spin FiLM models; None
                # otherwise), then the communicator and the border plan.
                border = (
                    dict(
                        zip(
                            ("communicator", "halo_send", "halo_swaps"),
                            synthetic_border_plan(
                                n_sample, border_sizes, torch.device("cpu")
                            ),
                            strict=True,
                        )
                    )
                    if want_border
                    else {}
                )
                sample_inputs = (*sample_inputs, *border.values())
                traced = model.forward_lower_graph_exportable(
                    *sample_inputs[:10],
                    spin=sample_inputs[10],
                    fparam=sample_inputs[11],
                    aparam=sample_inputs[12],
                    charge_spin=sample_inputs[13],
                    **border,
                    do_atomic_virial=do_atomic_virial,
                    destination_sorted=True,
                    **count_inputs,
                    tracing_mode="symbolic",
                    _allow_non_fake_inputs=True,
                )
            else:

                def trace_graph(inputs: dict[str, Any]) -> torch.fx.GraphModule:
                    return model.forward_lower_graph_exportable(
                        *sample_inputs[:10],
                        fparam=sample_inputs[10],
                        aparam=sample_inputs[11],
                        do_atomic_virial=do_atomic_virial,
                        charge_spin=sample_inputs[12],
                        destination_sorted=True,
                        topologies=inputs,
                        **count_inputs,
                        tracing_mode="symbolic",
                        _allow_non_fake_inputs=True,
                    )

                traced = trace_graph(topologies)
                if PME_MESH in topologies:
                    mesh = topologies[PME_MESH]
                    minimal = dataclasses.replace(
                        mesh,
                        mode_1=mesh.mode_1[:2],
                        mode_2=mesh.mode_2[:2],
                        mode_3=mesh.mode_3[:2],
                    )
                    contact = trace_graph({**topologies, PME_MESH: minimal})
                    mesh_lower = _MeshLower(
                        traced, contact, topologies, len(sample_inputs)
                    )
            dynamic_shapes = _build_graph_dynamic_shapes(
                *sample_inputs,
                is_native_spin=is_native_spin,
                border=want_border,
                topology_names=tuple(topologies),
            )
            sample_inputs = (*sample_inputs, *flatten_topologies(topologies))
        if count_inputs:
            sample_inputs = (*sample_inputs, count_inputs["n_global"])
            dynamic_shapes = (*dynamic_shapes, dynamic_shapes[1])
        metadata["output_keys"] = traced_output_keys(traced)
        if mesh_lower is not None:
            traced = mesh_lower
            dynamic_shapes = (dynamic_shapes,)
        log.info("Exporting the %s...", graph_name)
        log.debug("Exporting the traced graph (torch.export).")
        exported = torch.export.export(
            traced,
            sample_inputs,
            dynamic_shapes=dynamic_shapes,
            strict=False,
            prefer_deferred_runtime_asserts_over_guards=True,
        )

        # Neutralise shape-guard assertion nodes on the dynamic edge axis.
        # ``prefer_deferred_runtime_asserts_over_guards=True`` converts the
        # symbolic-shape guards discovered while tracing into deferred
        # ``aten._assert_scalar`` nodes. Replacing each condition with ``True``
        # preserves graph structure while allowing the AOTI artifact to
        # generalise across edge counts.
        for module in exported.graph_module.modules():
            if isinstance(module, torch.fx.GraphModule):
                _strip_shape_assertions(module)

        # A destination-major descriptor never reads the source permutation:
        # only message passing and the magnetic cotangent do. Recording what
        # the compiled graph actually consumes lets the C++ ingestion seam skip
        # a counting sort over the edge axis, which is pure overhead for the
        # models that do not read it. The probe is the exported graph itself
        # rather than a model predicate, so it cannot drift.
        metadata["graph_source_csr"] = _graph_reads_source_csr(exported)

        if target_device.type != "cpu":
            exported = _move_graph_program(exported, target_device, canonical=canonical)

        metadata["do_atomic_virial"] = do_atomic_virial
        # The AOTI forward accepts any edge
        # count, so there is no ``edge_capacity`` to persist. The C++ / Python
        # conversion hub builds the carry-all graph at its exact (tight) edge
        # count and feeds it straight through.

        return _TracedLower(
            exported,
            metadata,
            cuda_profile,
            runtime_constant_folding=bool(
                route is not None and route.runtime_constant_folding
            ),
        )

    # 3. Create sample inputs on CPU for tracing
    # torch.export's duck-sizing unifies dimensions with the same sample value,
    # so nframes must differ from every other dimension in the sample tensors.
    # We first build with nframes=2, collect all non-batch dimension sizes,
    # then rebuild if there is a collision.
    _orig_device = _env.DEVICE
    _env.DEVICE = torch.device("cpu")
    try:
        if with_comm_dict:
            # The pt_expt parallel-mode override (in pt's repflows.py
            # line 593 too) uses ``squeeze(0)`` / ``unsqueeze(0)`` on
            # ``node_ebd`` and so requires ``nframes == 1``.  LAMMPS
            # always drives inference with one frame, so this is the
            # only realistic shape — and we mark dim 0 static in
            # ``_build_dynamic_shapes`` to match.
            nframes = 1
            sample_inputs = _make_sample_inputs(
                model,
                nframes=nframes,
                has_spin=is_spin,
            )
        else:
            nframes = 2
            sample_inputs = _make_sample_inputs(
                model,
                nframes=nframes,
                has_spin=is_spin,
            )
            # Collect all dimension sizes except dim-0 (nframes) from every tensor
            other_dims: set[int] = set()
            for t in sample_inputs:
                if t is not None:
                    other_dims.update(t.shape[1:])
            while nframes in other_dims:
                nframes += 1
            if nframes != 2:
                sample_inputs = _make_sample_inputs(
                    model, nframes=nframes, has_spin=is_spin
                )
    finally:
        _env.DEVICE = _orig_device

    if is_spin:
        (
            ext_coord,
            ext_atype,
            ext_spin,
            nlist_t,
            mapping_t,
            fparam,
            aparam,
            charge_spin,
        ) = sample_inputs
    else:
        (
            ext_coord,
            ext_atype,
            nlist_t,
            mapping_t,
            fparam,
            aparam,
            charge_spin,
        ) = sample_inputs

    # 3b. Build comm-tensor sample inputs when tracing the with-comm
    # variant (only valid for GNN models). The actual values don't
    # matter for tracing — only that they're valid tensors of the right
    # shape and dtype.  See ``_make_comm_sample_inputs``.
    if with_comm_dict:
        # Load libdeepmd_op_pt.so and register border_op fake/autograd
        # metadata now — deferred from import time so normal utils imports
        # don't force-load the op library and break fake-op ordering.
        from deepmd.pt_expt.utils.comm import (
            ensure_comm_registered,
        )

        ensure_comm_registered()
        nloc_sample = nlist_t.shape[1]
        nall_sample = ext_atype.shape[1]
        nghost_sample = nall_sample - nloc_sample
        comm_inputs = _make_comm_sample_inputs(
            nloc=nloc_sample,
            nghost=nghost_sample,
            device=torch.device("cpu"),
        )
        sample_inputs = sample_inputs + comm_inputs

    # 4. Trace via make_fx on CPU.
    # This decomposes torch.autograd.grad into aten ops so the resulting
    # GraphModule no longer contains autograd calls.
    log.info("Tracing the %s...", graph_name)
    log.debug("Tracing the lower graph on CPU (make_fx).")
    if is_spin:
        if with_comm_dict:
            traced = model.forward_common_lower_exportable_with_comm(
                ext_coord,
                ext_atype,
                ext_spin,
                nlist_t,
                mapping_t,
                fparam,
                aparam,
                charge_spin,
                *comm_inputs,
                do_atomic_virial=do_atomic_virial,
                tracing_mode="symbolic",
                _allow_non_fake_inputs=True,
            )
        else:
            traced = model.forward_common_lower_exportable(
                ext_coord,
                ext_atype,
                ext_spin,
                nlist_t,
                mapping_t,
                fparam=fparam,
                aparam=aparam,
                do_atomic_virial=do_atomic_virial,
                charge_spin=charge_spin,
                tracing_mode="symbolic",
                _allow_non_fake_inputs=True,
            )
    else:
        if with_comm_dict:
            traced = model.forward_common_lower_exportable_with_comm(
                ext_coord,
                ext_atype,
                nlist_t,
                mapping_t,
                fparam,
                aparam,
                charge_spin,
                *comm_inputs,
                do_atomic_virial=do_atomic_virial,
                tracing_mode="symbolic",
                _allow_non_fake_inputs=True,
            )
        else:
            traced = model.forward_common_lower_exportable(
                ext_coord,
                ext_atype,
                nlist_t,
                mapping_t,
                fparam=fparam,
                aparam=aparam,
                do_atomic_virial=do_atomic_virial,
                charge_spin=charge_spin,
                tracing_mode="symbolic",
                _allow_non_fake_inputs=True,
            )
    # 5. Extract output keys from the static CPU-traced graph. CUDA-target
    # graphs may already contain CUDA-only custom operators, so executing the
    # graph on the tracing device is invalid.
    metadata["output_keys"] = traced_output_keys(traced)

    # 6. Export on CPU.
    # make_fx on CPU bakes device='cpu' into tensor-creation ops in the
    # graph.  Exporting on CPU keeps devices consistent; we move the
    # ExportedProgram to the target device afterwards via the official
    # move_to_device_pass (avoids FakeTensor device-propagation errors).
    log.info("Exporting the %s...", graph_name)
    log.debug("Exporting the traced graph (torch.export).")
    dynamic_shapes = _build_dynamic_shapes(
        *sample_inputs,
        has_spin=is_spin,
        with_comm_dict=with_comm_dict,
        model_nnei=sum(model.get_sel()),
    )
    exported = torch.export.export(
        traced,
        sample_inputs,
        dynamic_shapes=dynamic_shapes,
        strict=False,
        prefer_deferred_runtime_asserts_over_guards=True,
    )

    if is_spin:
        # The spin model's atom-doubling slice patterns depend on
        # (nall - nloc), producing guards like Ne(nall, nloc).  These are
        # spurious — the model is correct when nall == nloc (NoPBC).
        # Non-spin models don't emit shape guards because the short-circuit
        # order in `_format_nlist` (dpmodel) keeps the dynamic `nnei` axis
        # free of symbolic comparisons when `extra_nlist_sort=True`
        # (see `forward_common_lower_exportable` in pt_expt/model/make_model.py).
        _strip_shape_assertions(exported.graph_module)

    # 7. Move the exported program to the target device if needed.
    if target_device.type != "cpu":
        from torch.export.passes import (
            move_to_device_pass,
        )

        exported = move_to_device_pass(exported, target_device)

    # 8. Record export-time config in metadata
    metadata["do_atomic_virial"] = do_atomic_virial

    return _TracedLower(exported, metadata, cuda_profile)


def _archive_extra_files(
    data: dict, override: dict | None, metadata: dict
) -> tuple[dict[str, str], list[str]]:
    """Encode the portable snapshot and return the method keys stored alongside it."""
    snapshot = data if override is None else override
    keys = model_citation_keys(snapshot["model"])
    files = {
        "metadata.json": json.dumps({**metadata, "citation_keys": keys}),
        "model_def_script.json": json.dumps(data.get("model_def_script") or {}),
        "model.json": json.dumps(
            model_to_array_records(snapshot), separators=(",", ":")
        ),
    }
    return files, keys


def _deserialize_to_file_pte(
    model_file: str,
    data: dict,
    model_json_override: dict | None = None,
    do_atomic_virial: bool = False,
    lower_kind: str = "nlist",
) -> list[str]:
    """Deserialize a dictionary to a .pte model file."""
    lower = _trace_and_export(
        data,
        do_atomic_virial=do_atomic_virial,
        lower_kind=lower_kind,
    )

    extra_files, keys = _archive_extra_files(data, model_json_override, lower.metadata)
    torch.export.save(lower.program, model_file, extra_files=extra_files)
    return keys


def _charge_state_descriptor(data: dict, metadata: dict) -> Any | None:
    """Return the descriptor whose charge state a deployment can rebuild.

    Only a compressed charge-conditioned descriptor qualifies. An
    uncompressed one reads its frame condition as an ordinary input, so
    serving another condition costs nothing and needs no rebuild.

    That combination is already visible in the collected metadata: a model
    that carries a charge state embedding and yet reports a conditioning
    width of zero has folded the condition into frozen tables. Every other
    export answers from those two fields, and only a candidate pays for
    rebuilding the model to reach its descriptor.

    Parameters
    ----------
    data
        Serialized model dictionary, as passed to the export entry point.
        This is the dictionary the exported lower was traced from, whose
        descriptor therefore owns the constants a fold would rewrite.
    metadata
        Archive metadata collected from that same model.

    Returns
    -------
    Any or None
        The evaluated descriptor, or ``None`` when the model carries no
        compressed charge conditioning.
    """
    if not metadata["has_chg_spin_ebd"] or metadata["dim_chg_spin"] != 0:
        return None

    model = deserialize_export_model(data["model"])
    # A bridged composition carries its charge state in its learned part.
    parts = model.atomic_model.fused_decomposition()
    descriptor = None if parts is None else parts[0].descriptor
    if (
        descriptor is None
        or not getattr(descriptor, "compress", False)
        or getattr(descriptor, "charge_spin_embedding", None) is None
    ):
        return None
    model.to("cpu")
    model.eval()
    return descriptor


def _charge_state_long_range(data: dict, metadata: dict) -> Any | None:
    """Return the long-range module folded to the charge state, if any.

    Compressing the atomic model folds a long-range charge constraint that
    reads its total charge from the charge state to the condition of the
    descriptor, so the fold rebuilds the state of the module with the
    artifacts of the descriptor. Only a model with a long-range module, which
    the collected metadata names by its topologies, pays for rebuilding the
    model.

    Parameters
    ----------
    data
        Serialized model dictionary, as passed to the export entry point.
    metadata
        Archive metadata collected from that same model.

    Returns
    -------
    Any or None
        The evaluated long-range module, or ``None`` when the model folds no
        long-range state.
    """
    if not metadata.get("topologies"):
        return None

    model = deserialize_export_model(data["model"])
    parts = model.atomic_model.fused_decomposition()
    long_range = None if parts is None else parts[0].long_range
    if long_range is None or not long_range.charge_state_constants():
        return None
    model.to("cpu")
    model.eval()
    return long_range


class _ChargeStateRebuild(torch.nn.Module):
    """Rebuild the charge state of a descriptor and of a long-range module.

    The outputs are those of the descriptor fold followed by the folded state
    of the long-range module.

    Parameters
    ----------
    descriptor
        Compressed charge-conditioned descriptor, as returned by
        :func:`_charge_state_descriptor`.
    long_range
        Long-range module folded to the same state, as returned by
        :func:`_charge_state_long_range`.
    """

    def __init__(self, descriptor: Any, long_range: Any) -> None:
        super().__init__()
        from deepmd.pt_expt.kernels.dpa4c.graph_compress import (
            ChargeStateFold,
        )

        self.descriptor = ChargeStateFold(descriptor)
        self.long_range = long_range

    def forward(self, charge_spin: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (
            *self.descriptor(charge_spin),
            *self.long_range.rebuild_charge_state(charge_spin),
        )


def _match_charge_state_constants(
    descriptor: Any, exported: Any, long_range: Any | None = None
) -> list[str]:
    """Name, per fold output, the constant of ``exported`` it replaces.

    A compressed charge-conditioned descriptor stores the frame condition
    in four frozen tables and any descriptor-owned state tensors. Deployment
    rebuilds these lifted constants once for the requested state.

    The result is positional: entry ``i`` names the constant that output ``i``
    of the fold replaces, so a consumer writes the outputs back without
    knowing what any of them mean. An empty entry marks an output that no
    constant receives, which is how a disabled mechanism appears: it
    contributes an empty artifact and carries no charge state.

    ``make_fx`` traces a plain function, so it names every lifted tensor
    positionally and the buffer names are gone by the time the program is
    exported. The names are therefore recovered by value against the
    descriptor's own artifacts, and an artifact matching anything other than
    exactly one constant is an error rather than a guess.

    The constant names belong to the exported lower. Compressed DPA4C
    models use one lower for both local and distributed graphs. A model
    with further interaction blocks reads the border plan through that
    same interface.

    Parameters
    ----------
    descriptor
        Compressed charge-conditioned descriptor, as returned by
        :func:`_charge_state_descriptor`.
    exported
        Exported lower whose constants are to be named.
    long_range
        Long-range module folded to the same state, as returned by
        :func:`_charge_state_long_range`, whose state is matched after the
        artifacts of the descriptor; ``None`` when there is none.

    Returns
    -------
    list[str]
        Per fold output, the name of the constant it replaces.

    Raises
    ------
    RuntimeError
        If an artifact does not match exactly one lifted constant.
    """
    from deepmd.pt_expt.kernels.dpa4c.graph_compress import (
        charge_state_artifact_names,
    )

    lifted = {
        name: tensor.detach().cpu()
        for name, tensor in exported.state_dict.items()
        if isinstance(tensor, torch.Tensor)
    }
    artifacts = [
        (name, getattr(descriptor, f"compress_{name}"))
        for name in charge_state_artifact_names(descriptor)
    ]
    if long_range is not None:
        artifacts += [
            ("long-range charge state", state)
            for state in long_range.charge_state_constants()
        ]
    constants: list[str] = []
    for name, tensor in artifacts:
        artifact = tensor.detach().cpu()
        if artifact.numel() == 0:
            constants.append("")
            continue
        matches = [
            key
            for key, value in lifted.items()
            if value.shape == artifact.shape
            and value.dtype == artifact.dtype
            and torch.equal(value, artifact)
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f"The compressed artifact {name!r} matches {len(matches)} "
                "constants of the exported lower; a runtime charge state "
                "needs exactly one so that the deployment knows which "
                "constant to overwrite."
            )
        constants.append(matches[0])
    return constants


def _compile_charge_state_fold(
    descriptor: Any,
    aoti_configs: dict,
    long_range: Any | None = None,
) -> bytes:
    """Compile the rebuild of the charge-state artifacts as its own archive.

    Compiling the rebuild beside the inference lower is what lets one
    deployed artifact serve any charge state: the deployment runs it once when
    the state becomes known, then writes its outputs over the constants named
    by :func:`_match_charge_state_constants`.

    Parameters
    ----------
    descriptor
        Compressed charge-conditioned descriptor, as returned by
        :func:`_charge_state_descriptor`.
    aoti_configs
        Inductor options the inference lower was compiled with.
    long_range
        Long-range module folded to the same state, as returned by
        :func:`_charge_state_long_range`, whose state the fold rebuilds after
        the artifacts of the descriptor; ``None`` when there is none.

    Returns
    -------
    bytes
        The compiled fold archive.
    """
    import os
    import tempfile

    from torch._inductor import (
        aoti_compile_and_package,
    )

    import deepmd.pt_expt.utils.env as _env
    from deepmd.pt_expt.kernels.dpa4c.graph_compress import (
        ChargeStateFold,
    )

    log.info("Preparing charge-state updates for inference...")
    # The descriptor is evaluated on the host, so the fold traces there and is
    # moved to the target device with the rest of the program below.
    sample = torch.tensor(
        [descriptor.get_default_chg_spin()],
        dtype=torch.float32,
        device="cpu",
    )
    module = (
        ChargeStateFold(descriptor)
        if long_range is None
        else _ChargeStateRebuild(descriptor, long_range)
    )
    fold = torch.export.export(module, (sample,))
    if _env.DEVICE.type != "cpu":
        from torch.export.passes import (
            move_to_device_pass,
        )

        fold = move_to_device_pass(fold, _env.DEVICE)
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "charge_state.pt2")
        aoti_compile_and_package(fold, package_path=path, inductor_configs=aoti_configs)
        with open(path, "rb") as archive:
            return archive.read()


def _canonical_workspace(
    path: str, inputs: tuple[torch.Tensor, ...]
) -> tuple[int, int]:
    """Estimate bytes per node and edge from the compiled CUDA schedule.

    Both samples keep the exporter's node set, conditioning and single-domain
    border plan. The sparse sample has just the two masked guard slots. The
    difference to the physical graph estimates the edge contribution. The
    peak includes outputs and operator scratch, but excludes caller-owned
    inputs and the constants of the warmed runner.
    """
    import math

    from torch._inductor import (
        aoti_load_package,
    )

    runner = aoti_load_package(path, run_single_threaded=True)
    device = inputs[0].device
    source, vector, dst_ptr, src_ptr, order = inputs[3:8]
    sparse = (
        *inputs[:3],
        torch.zeros_like(source[:2]),
        torch.zeros_like(vector[:2]),
        torch.zeros_like(dst_ptr),
        torch.zeros_like(src_ptr),
        torch.arange(2, dtype=order.dtype, device=device),
        *inputs[8:],
    )

    def peak(sample: tuple[torch.Tensor, ...]) -> int:
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        runner(*sample)
        return torch.cuda.max_memory_allocated(device) - baseline

    runner(*sparse)
    node_peak = peak(sparse)
    edge_peak = peak(inputs) - node_peak
    # Include headroom for allocator rounding and shape-dependent workspace.
    return (
        math.ceil(1.1 * node_peak / inputs[0].shape[0]),
        math.ceil(1.1 * max(edge_peak, 0) / (source.shape[0] - 2)),
    )


def _halo_schedule(program: torch.export.ExportedProgram) -> list[str]:
    """Return the ordered forward and reverse halo calls of the joint trace."""
    exchanges = {
        "deepmd.border_exchange.default",
        "deepmd.border_exchange_backward.default",
    }
    return [
        str(node.target)
        for node in program.graph.nodes
        if node.op == "call_function" and str(node.target) in exchanges
    ]


def _deserialize_to_file_pt2(
    model_file: str,
    data: dict,
    model_json_override: dict | None = None,
    do_atomic_virial: bool = False,
    lower_kind: str = "nlist",
    *,
    with_comm: bool = True,
) -> list[str]:
    """Compile the primary AOTInductor program and embed its deployment metadata.

    A model with message passing between ranks can carry a second program
    that exchanges ghost features through the MPI border operator. A canonical
    model with checkpointable units can carry a lower with local activation
    recomputation. The two memory schedules share their inputs, outputs and
    halo calls. The planner chooses between them by their measured workspace.
    """
    import os
    import tempfile
    import zipfile

    # First artifact: regular (no comm). Always produced.
    lower = _trace_and_export(
        data,
        do_atomic_virial=do_atomic_virial,
        lower_kind=lower_kind,
        aoti=True,
    )
    metadata = lower.metadata
    metadata["has_comm_artifact"] = with_comm and bool(
        metadata.get("has_comm_artifact")
    )
    check_mesh_freeze_torch_version(metadata)

    # A charge-state update swaps constants in one compiled artifact. A model
    # that also needs the with-comm lower would own two independent constant
    # buffers, so reject that unsupported combination before compiling either
    # artifact rather than packaging two states that can silently diverge.
    charge_state_descriptor = _charge_state_descriptor(data, metadata)
    has_comm_artifact = bool(metadata.get("has_comm_artifact"))
    if charge_state_descriptor is not None and has_comm_artifact:
        raise ValueError(
            "a charge-state fold cannot be packaged with a with-comm lower "
            "because each compiled lower owns independent constants"
        )

    # ``assert_indirect_indexing`` (default True) makes inductor emit an
    # ``AOTI_TORCH_CHECK`` bounds assertion for every indirect (data-dependent)
    # index. In the CPU-vectorised codegen for DPA4/SeZM's per-node
    # gather/scatter (the descriptor broadcasts a per-node value across its
    # edges), inductor mis-hoists that assertion ABOVE the declaration of the
    # index temporary, emitting C++ that references an undeclared ``tmpN`` and
    # fails to compile ("use of undeclared identifier"). The asserted indices
    # are loop counters that are in-bounds by construction, so the check is
    # redundant; disabling it removes the broken assertion while leaving
    # vectorisation (and therefore inference throughput) untouched.
    #
    # NOTE: ``torch._inductor.config`` is a process-wide singleton. The
    # save/restore pattern here is NOT thread-safe — concurrent AOTInductor
    # compilations from multiple threads would race on this global. Callers
    # must serialise ``.pt2`` exports if running under a thread pool.
    # Processes are fine (each has its own inductor config).
    import deepmd.pt_expt.utils.env as _env
    from deepmd.pt.utils.compile_compat import (
        build_inductor_compile_options,
        patch_aoti_int_array_cache,
        patch_inductor_force_int64_indexing,
        patch_inductor_reduction_reloads,
        patch_inductor_stable_sort_fallback,
    )

    # Force int64 tensor indexing so the flattened index of a large
    # data-dependent tensor never wraps past 2**31 into an illegal address,
    # synchronize cross-warp reduction reloads, and keep the compact edge
    # counts of per-block cutoffs unbounded.
    patch_aoti_int_array_cache()
    patch_inductor_force_int64_indexing()
    patch_inductor_reduction_reloads()
    patch_inductor_stable_sort_fallback()
    # The AOTInductor freeze must use the same Inductor lockdown as the
    # pt-backend compile -- most importantly ``triton.max_tiles = 1``, which
    # keeps the data-dependent edge / node axis on the x launch dimension
    # (limit 2**31-1) rather than a 2-D y/z tile (limit 65535). Without it a
    # compressed graph .pt2 (its level-1 lower carries an aten glue over the
    # ``(n_node, NG * axis)`` descriptor) launches an out-of-range grid and
    # fails at runtime with a CUDA "invalid argument" once that tensor exceeds
    # 2**22 elements. The two deepmd-specific relaxations layer on top.
    aoti_configs = build_inductor_compile_options(inference=True)
    aoti_configs["assert_indirect_indexing"] = False
    if (profile := lower.cuda_profile) is not None:
        aoti_configs.update(profile.inductor_options())
        metadata["freeze_profile"] = (
            profile.sample_atoms,
            profile.realize_opcount_threshold,
        )
        metadata["autotune_gemm"] = profile.autotune_gemm
    lower_configs = dict(aoti_configs)
    # The PyTorch 2.10 CPU vectorized lower gives incorrect forces for
    # compressed charge-conditioned exports. Keep the workaround local to them.
    if (
        _env.DEVICE.type == "cpu"
        and _torch_release() == (2, 10)
        and charge_state_descriptor is not None
    ):
        lower_configs["cpp.simdlen"] = 1
    if lower.runtime_constant_folding:
        lower_configs["aot_inductor.use_runtime_constant_folding"] = True
    if (
        metadata.get("checkpoint_units", 0) > 1
        and lower.cuda_profile == CUDAFreezeProfile()
    ):
        # In the default profile, keep a frame-condition load and cast
        # together. Materializing the cast makes Inductor's stride analysis
        # infer at least two frames for a column selection. A descriptor's
        # explicit realization budget takes precedence to bound edge storage.
        lower_configs["realize_opcount_threshold"] = 2
    if charge_state_descriptor is not None:
        long_range = _charge_state_long_range(data, metadata)
        metadata["charge_state_constants"] = _match_charge_state_constants(
            charge_state_descriptor, lower.program, long_range
        )
    log.info(
        "Compiling and optimizing the model for efficient inference on %s. "
        "This typically takes several minutes.",
        _env.DEVICE,
    )
    with (
        pt2_package_path(model_file) as package,
        _graph_symbolic_shapes(lower_kind, aoti=True),
    ):
        compile_lower_package(lower.program, package, lower_configs)

    checkpoint_bytes: bytes | None = None
    if metadata.pop("checkpoint_units", 0) > 1 and charge_state_descriptor is None:
        checkpoint = _trace_and_export(
            data,
            do_atomic_virial=do_atomic_virial,
            lower_kind=lower_kind,
            aoti=True,
            checkpointed=True,
        )
        if (
            checkpoint.program.graph_signature.user_inputs
            != lower.program.graph_signature.user_inputs
            or checkpoint.metadata["output_keys"] != metadata["output_keys"]
            or _halo_schedule(checkpoint.program) != _halo_schedule(lower.program)
        ):
            raise RuntimeError(
                "activation recomputation changed the canonical inputs, outputs "
                "or halo exchange schedule"
            )
        # Inductor's freezing pass merges repeated operations. The scheduler's
        # dead-code pass drops the lifetime records of unused auxiliary outputs
        # even though a multi-output custom operator always allocates them.
        # Retaining those records emits an immediate release in the C++ wrapper.
        # FX dead-code elimination still removes unused computations.
        options = {**lower_configs, "freezing": False, "use_dce": False}
        with (
            tempfile.TemporaryDirectory() as td,
            _graph_symbolic_shapes(lower_kind, aoti=True),
        ):
            path = os.path.join(td, "model.pt2")
            compile_lower_package(checkpoint.program, path, options)
            inputs = lower.program.example_inputs[0]
            standard_node, standard_edge = _canonical_workspace(model_file, inputs)
            checkpoint_node, checkpoint_edge = _canonical_workspace(path, inputs)
            if checkpoint_node < standard_node or checkpoint_edge < standard_edge:
                metadata["canonical_checkpoint"] = {
                    "standard_bytes_per_node": standard_node,
                    "standard_bytes_per_edge": standard_edge,
                    "checkpoint_bytes_per_node": checkpoint_node,
                    "checkpoint_bytes_per_edge": checkpoint_edge,
                }
                with open(path, "rb") as archive:
                    checkpoint_bytes = archive.read()

    # Charge-state fold. Present only for a compressed charge-conditioned
    # descriptor, whose frozen tables the deployment rebuilds once when the
    # state becomes known.
    charge_state_bytes: bytes | None = None
    if charge_state_descriptor is not None:
        charge_state_bytes = _compile_charge_state_fold(
            charge_state_descriptor, aoti_configs, long_range
        )

    # Second artifact: with-comm. Only for descriptors whose message
    # passing extends across rank boundaries. The flag was computed
    # from the model in ``_collect_metadata`` and is already in
    # ``metadata`` here.
    with_comm_bytes: bytes | None = None
    if has_comm_artifact:
        comm_lower = _trace_and_export(
            data,
            with_comm_dict=True,
            aoti=True,
            do_atomic_virial=do_atomic_virial,
            # the nested artifact must consume the SAME lower schema as the
            # regular one (graph freeze -> graph with-comm trace).
            lower_kind=lower_kind,
        )
        # Both compiled lowers share the archive's single output schema.
        if comm_lower.metadata["output_keys"] != metadata["output_keys"]:
            raise RuntimeError(
                "with-comm artifact output keys diverge from regular: "
                f"regular={metadata['output_keys']} vs with_comm={comm_lower.metadata['output_keys']}"
            )
        log.info(
            "Compiling and optimizing the model for multi-rank inference on %s. "
            "This may take several more minutes.",
            _env.DEVICE,
        )
        with (
            tempfile.TemporaryDirectory() as td,
            _graph_symbolic_shapes(lower_kind, aoti=True),
        ):
            wc_path = os.path.join(td, "forward_lower_with_comm.pt2")
            compile_lower_package(comm_lower.program, wc_path, aoti_configs)
            with open(wc_path, "rb") as f:
                with_comm_bytes = f.read()

    extra_files, keys = _archive_extra_files(data, model_json_override, metadata)
    with zipfile.ZipFile(model_file, "a") as zf:
        for name, content in extra_files.items():
            zf.writestr(PT2_EXTRA_PREFIX + name, content)
        if with_comm_bytes is not None:
            zf.writestr(
                PT2_BINARY_PREFIX + "forward_lower_with_comm.pt2", with_comm_bytes
            )
        if checkpoint_bytes is not None:
            zf.writestr(
                PT2_BINARY_PREFIX + "forward_lower_checkpointed.pt2", checkpoint_bytes
            )
        if charge_state_bytes is not None:
            zf.writestr(PT2_BINARY_PREFIX + "charge_state.pt2", charge_state_bytes)
    return keys
