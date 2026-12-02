# SPDX-License-Identifier: LGPL-3.0-or-later
"""SeZM: Smooth equivariant Zone-bridging Model.

This module hosts the ``make_fx`` + Inductor pipeline that runs the SeZM
energy (``ener``) path on the GPU.  To the authors' knowledge this is the
first public implementation of a compiled, dynamically shaped
machine-learning potential whose *second-order* derivatives -- required by
force-loss training -- travel end-to-end through Inductor without any
eager fallback.

After ``make_fx`` captures the graph the two modes diverge at the backend.
**Training** lowers it with ``torch.compile``: the Dynamo frontend builds
the optimizer's second backward through the already-materialised first
derivative.  **Inference** lowers the same graph with
``aot_module_simplified`` -- AOTAutograd's forward-only path -- which skips
the Dynamo frontend entirely.  Dynamo's shape-guard production aborts on
the forward-only graph (``sources must not be empty for symbol s...``),
and its activation handling costs ~3x the peak memory; the AOTAutograd
inference path avoids both.  The ``dens`` path below uses a plain
``torch.compile`` wrapper and is not covered by the rest of this docstring.

Why force-loss training is hard to compile
==========================================

An ML potential models atomic energy ``E(x, theta)`` from coordinates
``x`` and parameters ``theta``.  Force-loss training minimizes

::

    L = alpha * ||E_pred - E_label||^2 + beta * ||f_pred - f_label||^2

with ``f_pred = -dE/dx``.  The parameter update needs ``dL/dtheta``,
which contains ``d(f_pred)/dtheta = -d^2 E / (dx dtheta)`` -- a full
second-order derivative of the network with respect to one input and
one parameter axis.

The standard ``torch.compile`` stack (AOT Autograd) captures forward and
first backward; it does *not* natively handle an
``autograd.grad(..., create_graph=True)`` call nested *inside* the
compiled region.  So we compose two lower-level tools:

1. ``make_fx`` traces the compute function *after* the inner
   ``autograd.grad`` has been materialised, producing an FX graph whose
   forward already contains the first-derivative graph as ordinary ops.
2. ``torch.compile(..., dynamic=True)`` lowers that traced FX graph to
   Inductor.  Because the graph no longer hides an autograd call,
   Inductor's normal backward pipeline can differentiate the whole
   thing a second time for the optimizer step.

Everything else in this file exists to make that composition correct
under dynamic shapes, FSDP/DDP, and the list of PyTorch bugs that
surface along the way.  Every non-obvious choice is pinned to a source
comment tagged ``NOTE:``; the numbered catalogue at the bottom of this
docstring explains each tag in depth.

The PyTorch ``torch.compile`` workarounds themselves -- the version
guard, the process-global patches, the post-``make_fx`` FX graph
repair, the trace-shape selection, and the Inductor option lockdown --
live in :mod:`deepmd.pt.utils.compile_compat` so they can be reused
independently of this model.

Pipeline for one training batch
===============================

::

    forward(coord, atype, ...)
        |-- input dtype cast
        |-- neighbor list built in the extended region
        '-- forward_common -- ener branch
              |-- coords pass through; edge_vec leaf is the grad endpoint (NOTE 9)
              |-- should_use_compile()?  yes ->
              |     |-- trace_and_compile() on cache miss
              |     |     |-- make_fx(compute_fn,
              |     |     |           tracing_mode="symbolic",
              |     |     |           _allow_non_fake_inputs=True,
              |     |     |           decomposition_table=<silu>)    (NOTE 0)
              |     |     |      * trace inputs use safe prime dims   (NOTE 1)
              |     |     |      * silu_backward is decomposed        (NOTE 2)
              |     |     |      * traced graph already contains the
              |     |     |        first autograd.grad over edge vecs
              |     |     |-- strip_saved_tensor_detach (train only) (NOTE 3)
              |     |     |-- rebuild_graph_module      (train only) (NOTE 4)
              |     |     |-- train: torch.compile(backend="inductor",
              |     |     |              dynamic=True, options=<locked>)  (NOTE 6)
              |     |     '-- eval:  aot_module_simplified (forward-only) (NOTE 13)
              |     |           stored in compiled_core_compute_cache[key]    (NOTE 8)
              |     '-- compiled_core_compute_cache[key](...)  under no_grad in eval
              '-- communicate_extended_output

Subsequent batches look up the cached callable at the same
``training`` slot of ``compiled_core_compute_cache``.
Each slot is retained independently, so train <-> eval toggles around every
``disp_freq`` / full-validation checkpoint reuse the other slot's compile
product instead of evicting it (NOTE 7).

Body of the traced compute
==========================

``compute_fn`` (defined inside ``trace_and_compile``) wraps
``core_compute`` so that make_fx sees a pure tensor-in / tensor-out
function:

* ``core_compute`` consumes the unified edge-vector schema prepared by its
  caller.  Two masked dummy edges are appended by the schema builders so the
  edge tensor has a non-singular symbolic lower bound (NOTE 10).
  Edge vectors are then **detached into a fresh leaf**
  (``edge_vec.detach().requires_grad_(True)``), so neighbor construction,
  shift application and coordinate gathers live outside the autograd region
  (NOTE 11).
* The SeZM descriptor and the analytical ZBL term (``InnerPotential``)
  both consume that edge-vector leaf, so the energy depends on coordinates
  *only* through ``edge_vec``.
* The fitting network predicts per-atom energy; ``apply_out_stat`` adds
  the per-type statistics and the atom mask zeroes out padding atoms.
* ``edge_energy_deriv(..., create_graph=self.training)`` runs a *single*
  ``autograd.grad(energy, edge_vec)`` (edge-force scatter) and assembles
  force, global virial and per-atom virial by scattering the per-edge
  gradient back onto the extended atoms.  ``create_graph`` is
  the single toggle that activates the second-derivative branch for
  training and omits it at inference (NOTE 12).

Because ``make_fx`` traces *after* that inner ``autograd.grad`` has
executed, the resulting FX graph encodes both the forward and the first
derivative as ordinary ops.  Any further ``.backward()`` on the compiled
output therefore just walks an FX-level backward that Inductor is
perfectly capable of lowering.

The ``NOTE:`` catalogue
=======================

NOTE 0 -- ``make_fx(tracing_mode="symbolic", _allow_non_fake_inputs=True)``
--------------------------------------------------------------------------

``tracing_mode="symbolic"`` tells the proxy tensor that shapes are
sympy-backed symbols; it is what makes ``dynamic=True`` compile work
later.  ``_allow_non_fake_inputs=True`` lets us feed *real* tensors
(not FakeTensors) to the trace.  We need real data because the edge
compactor contains data-dependent operations (``torch.nonzero``,
``index_select``) that cannot be executed on FakeTensors; the shapes
become symbolic immediately after the first op, so only the control
flow is decided by concrete values.

NOTE 1 -- Trace inputs with safe prime dimensions
-------------------------------------------------

``make_fx(tracing_mode="symbolic")`` replaces tensor shapes with sympy
symbols at trace time.  If two input dimensions happen to share the same
concrete value, PyTorch may assign them one duck-shaped symbol and bake a
false equality such as ``nloc == nall`` into the graph.  Dimensions that
match internal literals are also fragile: ``1`` triggers 0/1
specialization, while ``2`` / ``3`` / ``9`` commonly appear as
charge-spin, Cartesian-coordinate, and virial widths.

Before tracing, SeZM pads or trims real batch tensors so ``nf``, ``nloc``
and ``nall`` become pairwise-distinct primes >= 5 that do not collide
with fixed model dimensions.  ``nlist`` and ``mapping`` are clamped after
the shape coercion so their index values stay valid for the trace-only
sample.

NOTE 2 -- Decomposing ``silu_backward`` and ``sgn``
---------------------------------------------------

PyTorch ships forward and first-order backward for SiLU but *no*
symbolic higher-order derivative, while ``aten.sgn.default`` (emitted by
``abs`` backward) queries concrete ``aten.size`` in its C++ second-order
backward and specializes dynamic dimensions.  :func:`build_make_fx_decompositions`
decomposes ``silu_backward`` into ``sigmoid`` and pointwise products and
``sgn`` into ``sign``, keeping every traced first-derivative op twice
differentiable under symbolic shapes.

NOTE 3 -- Stripping autograd-inserted detach chains
---------------------------------------------------

When ``autograd.grad(create_graph=True)`` runs under make_fx, the
autograd engine wraps every saved forward activation in a double-detach
chain, e.g.::

    tanh  ->  detach_A  ->  detach_B  ->  tanh_backward

In eager autograd those detaches are informational -- they mark saved
tensors as belonging to a different graph.  After tracing, however,
they become ordinary ops inside the FX graph and sever the gradient
path from the force loss back to ``theta``; training then silently
produces zero parameter updates for the second-derivative term.

``strip_saved_tensor_detach`` removes them by pure graph topology --
no op-name matching -- so that user-explicit ``.detach()`` calls
(e.g. cached SO2 weights, activation lookup matrices) survive:

* *Chain inner*: input is another detach.
* *Dead node*:   no downstream users.
* *Chain head*:  every user is a detach.

Any detach that matches none of the three is treated as user intent and
is kept verbatim.  Stripping is guarded by ``self.training`` because
eval mode does not set ``create_graph=True``; the chain is never
inserted and removing it would be incorrect.

NOTE 4 -- Rebuilding the FX graph from scratch
----------------------------------------------

``Graph.erase_node`` inside ``strip_saved_tensor_detach`` unlinks nodes
from the doubly linked list that represents the graph.  On several
PyTorch builds (observed on 2.11+cu130) it leaves the C-level
``prev/next`` pointers of *neighbouring* Node objects stale.  Dynamo,
when it later re-traces the ``GraphModule`` and walks ``graph.nodes``
inside ``output_graph.py:_create_proxy`` to read ``nd.meta``,
dereferences one of those stale pointers and segfaults.

``rebuild_graph_module`` does a single ``node_copy`` pass into a
freshly allocated ``torch.fx.Graph``.  The result is an equivalent graph
whose linked list contains no erased entries, so dynamo can iterate it
safely.  We always rebuild -- including in eval -- because a fresh
graph is cheap while a segfault is fatal.

NOTE 5 -- Disabling ``DDPOptimizer``
------------------------------------

``torch._dynamo.config.optimize_ddp = False`` is set unconditionally at
import time.  DDPOptimizer is designed to split a DDP-wrapped model's
graph at bucket boundaries so that gradients can overlap with
all-reduce.  But here the compile region is *inside* the DDP-wrapped
model -- it wraps only ``core_compute``.  DDPOptimizer assumes it owns
the whole model, splits our inner graph at its internal bucket
heuristic, and the split produces subgraphs whose outputs include
symbolic integers.  AOT Autograd then crashes with
``'int' object has no attribute 'meta'`` (pytorch/pytorch#134182).
Disabling the optimizer globally is safe because SeZM always owns its
own compile boundary and the surrounding DDP wrapper operates on the
full model call.

NOTE 6 -- Inductor / Triton option lockdown
-------------------------------------------

One Inductor option set governs both backends: ``torch.compile`` takes it
as ``options=`` for training, and the eval path (NOTE 13) applies it via
``torch._inductor.config.patch`` around ``compile_fx_inner``.  The set
includes ``triton.max_tiles=1``, so the 1D launch-grid constraint applies to
both graphs.  The options are:

* ``max_autotune=False``
      Autotune regresses on dynamic shapes because each recompile rolls
      the search; deterministic kernels compiled once are consistently
      faster on our edge-level reductions.
* ``shape_padding=True``
      Pads tensors to SIMD-friendly sizes when symbolic shapes
      fluctuate batch-to-batch, eliminating tail-kernel generation cost.
* ``epilogue_fusion=False``
      Two independent reasons to keep it off.  (a) Inductor only
      enables epilogue fusion when ``max_autotune`` is on, and we
      deliberately disable autotune above; leaving the flag on would
      pay the scheduling cost without ever activating the fusion.
      (b) Fused epilogues occasionally reorder saved tensors in ways
      the second backward cannot recover; disabling the fusion keeps
      the backward graph shape-stable under make_fx.
* ``triton.cudagraphs=False``
      cudagraphs capture autograd metadata only once.  Higher-order
      gradients need fresh metadata per call, so cudagraphs would feed
      stale autograd state into the second backward.
* ``max_fusion_size=DP_FUSION_SIZE`` (default 8)
      Caps kernel fusion complexity so Inductor's scheduler does not
      time out on the large edge-level reductions inside the
      descriptor when nsel is big.  The tighter value keeps both
      training and inference fusions small enough for Triton IR
      generation on GPU backends that are sensitive to large dynamic
      edge graphs. An explicit environment value permits a wider fusion
      search on a validated compiler and workload without weakening the
      portable default.
* ``triton.persistent_reductions=False``
      Inductor's persistent-reduction scheduler fuses a ``sum`` with
      *all* neighbouring pointwise ops (``tanh_backward``, ``pow``,
      ``exp``, ``mul``, ``select``, ``slice``, ``view`` ...) into one
      ``triton_per_fused_...`` kernel.  On SeZM's dynamic edge graph
      this can hit Triton bug ``PassManager::run failed`` inside
      ``make_ttgir``.  Disabling it forces the reduction into its own
      kernel before either training or inference can form the
      pathological fused IR.
* ``triton.mix_order_reduction=False``
      Workaround for PyTorch <=2.11 bugs pytorch/pytorch#174379,
      #178080, #179494.  All three manifest only under data-dependent
      symbolic shapes -- exactly our edge count.
* ``inplace_buffers=False``
      Triton 3.7.1 can compute a reduction wrongly when the kernel stores
      its result over an input that it loads in the same loop and the
      tuned configuration replicates the block across warps; separate
      output buffers leave no kernel that stores over its own inputs.

NOTE 7 -- Multi-slot compile cache key
--------------------------------------

The key is ``training``:

* ``self.training`` switches ``create_graph`` in ``edge_energy_deriv`` --
  it toggles the entire second-derivative branch on or off.

No single compiled graph can serve both variants, so the cache is a
``dict[bool, Callable]`` named
``compiled_core_compute_cache``.  A single-slot
cache would have to evict on every flip, which turns the normal
training-loop pattern -- ``train -> eval at every disp_freq -> train``
and an occasional full validation on top of that -- into
two-recompile-per-disp_freq thrashing (each recompile costs tens of
seconds to minutes on SeZM).  With multi-slot caching the first
encounter of each mode pays the compile cost once, and every later
toggle is a dict lookup.

Multi-task runs add one module-level sharing layer on top of this
per-instance cache.  Tasks whose descriptor and fitting parameters are
the same Python objects after ``share_params(level=0)`` reuse a single
compiled callable.  Per-task tensors that must remain distinct
(``out_bias``, ``out_std``, ``bias_atom_e`` and ``case_embd``) are
promoted to explicit FX placeholders, so the shared graph reads their
current values at each call instead of baking the first task's tensors as
constants.

Enabling compile for eval is an opt-in via ``DP_COMPILE_INFER=1``
(``should_use_compile`` returns ``_env_use_compile_infer`` when
``self.training`` is ``False``).  Once enabled, regular validation,
full validation and EMA full validation all reuse the eval slot.
Eval TF32 is separately controlled by ``DP_TF32_INFER``:
``0 -> highest``, ``1 -> high``, ``2 -> medium``.

NOTE 8 -- Storing the compile cache outside the ``nn.Module`` tree
------------------------------------------------------------------

The cache dict is installed via ``object.__setattr__(self, ...)`` at
__init__ time rather than plain ``self.compiled_core_compute_cache = {}``, and
every later mutation writes into that same dict in place.
``nn.Module.__setattr__`` would register any module-looking value as a
submodule; the compiled wrappers held as *values* of this dict carry
duplicated flat views of the trainable parameters, and FSDP2 / DDP
would then shard or synchronise those duplicates and silently corrupt
training.  A plain ``dict`` container escapes parameter discovery
entirely because ``nn.Module.__setattr__`` only recognises
``nn.Parameter`` / ``nn.Module`` values, and ``named_parameters`` /
``named_modules`` walk ``self._parameters`` / ``self._modules``, never
arbitrary attributes; ``object.__setattr__`` merely belt-and-braces
this invariant for readers of the constructor.

NOTE 9 -- Coordinate detach (trace inputs only)
-----------------------------------------------

The force autograd endpoint is the per-edge ``edge_vec`` leaf created inside
``core_compute`` (NOTE 11), so the runtime forward passes coordinates through
as-is -- they are never a grad endpoint, and ``edge_vec.detach()`` inside
``core_compute`` already severs any upstream graph the batch might carry.
The trace paths still ``detach()`` their coordinate input: ``compute_fn``
(via ``_prepare_coord_for_trace``) and the export ``lower_fn`` do so to root
the make_fx / export graph cleanly at ``edge_vec`` with no stray coordinate
grad path.  ``autograd.grad`` then computes ``dE/d(edge_vec)`` against a graph
of known shape and ownership, while the coordinate gather sits outside the
differentiated region.

NOTE 10 -- Tail dummy edges
---------------------------

The edge-schema builders append two masked edges at the end of every batch.
Real edge compaction happens via
``torch.nonzero(valid_mask)``, whose output length is data-dependent
and can be zero in sparse or single-atom systems (e.g. isolated-atom
reference frames in training data).  make_fx cannot trace an
"if n_edges == 0: skip" branch symbolically; without the dummies it
would fall back to concrete shape specialization and break
``dynamic=True``.  A pair of dummy slots also gives Inductor's batched
matmul lowering a static ``E >= 2`` edge-axis bound, avoiding
data-dependent layout guards on ``E == 1`` that would otherwise cause
an extra recompile when the first batch contains no real edges.  Each
dummy's ``edge_mask`` is ``False`` so it contributes exactly zero to
every downstream sum or gather.

NOTE 11 -- Edge-vector leaf (gather outside the AD region)
----------------------------------------------------------

Edge geometry is gathered from the coordinates with ``torch.gather`` and
then detached into a fresh leaf, ``edge_vec.detach().requires_grad_(True)``.
The single ``autograd.grad(energy, edge_vec)`` of the edge-force scatter
truncates the backward at the edge vectors, so the coordinate gather is a
pure forward op whose backward is never traversed.  This keeps the
differentiated region a pure function ``(edge_vec, theta) -> E`` -- gather
and advanced indexing *inside* the differentiated region can silently
truncate the second-order gradient under make_fx, so keeping them out of
that region matters.  Force, virial and per-atom virial are then explicit
scatter / outer-product ops rather than autograd by-products.

NOTE 12 -- ``create_graph=self.training``
-----------------------------------------

The single toggle that turns force-loss training on.  When ``True``,
``autograd.grad(energy, edge_vec)`` keeps the graph over the first
derivative alive so the outer optimizer's ``.backward()`` can continue
walking ``d^2 E / (d edge dtheta)`` into the parameters (the per-edge
gradient feeds the explicit scatter, whose own backward is a cheap
gather).  When ``False`` the double-backward graph is never built,
saving memory during inference.

NOTE 13 -- Inference lowering through ``aot_module_simplified``
---------------------------------------------------------------

Training lowers the traced graph with ``torch.compile`` so the Dynamo
frontend can build the optimizer's second backward.  Inference needs no
such backward, and routing it through Dynamo is actively harmful:

* Dynamo re-traces the already-symbolic ``make_fx`` graph and re-runs
  shape-guard production.  On the forward-only graph one intermediate
  view's extended-atom (``nall``) axis becomes a backed symbol with no
  input source, and ``produce_guards`` aborts with ``sources must not be
  empty for symbol s...``.
* Even when it compiles, the materialised first-derivative graph (the
  edge backward baked into the forward) makes AOTAutograd treat the call
  as forward+backward and keep the whole forward activation set alive --
  ~3x the eager peak memory, OOM-ing on large inference sweeps.

So eval lowers the graph with ``aot_module_simplified`` -- AOTAutograd's
inference path -- with no Dynamo frontend.  It still functionalizes the
graph (in-place ops become out-of-place, so Inductor reuses buffers and
peak memory matches eager), and compiling under ``torch.no_grad`` selects
the forward-only partition.  The make_fx placeholders' fake values carry
the symbolic sizes, so the single lowered artifact stays dynamic across
``nframes`` / ``nall`` / edge count without recompiles.

Four details make the hand-wired AOTAutograd + Inductor path work:

* **Flat output.**  AOTAutograd rejects the dict ``core_compute``
  returns, so the graph output is rewritten to a tuple of the dict
  values and the dict is re-packed around the compiled callable.
* **Decomposition table.**  ``select_decomp_table()`` is passed so the
  decomposition set matches Inductor's fallback set; the default
  core-aten table clashes (``both a fallback and a decomp for same op:
  aten._to_copy.default``).
* **Compile-time default device.**  ``aot_module_simplified`` enters a
  ``PhiloxStateTracker`` that allocates an RNG-state tensor without an
  explicit device, so the compile runs under ``torch.device(model
  device)`` to keep it off any stray ambient default.
* **1D pointwise grids.**  ``triton.max_tiles=1`` keeps the
  data-dependent edge axis on Triton's ``x`` grid (limit ``2**31``); the
  default tiling places it on the ``y``/``z`` grid (limit ``65535``),
  which overflows past ~2e4 atoms with ``CUDA error: invalid argument``.

The random local-Z roll (``random_gamma``) is gated to training in the
descriptor, so the inference graph holds no ``aten.rand`` at all: the
model is roll-equivariant, which makes the roll a pure training
augmentation and inference deterministic.
"""

from __future__ import (
    annotations,
)

import logging
import math
import os
import time
from contextlib import (
    contextmanager,
    nullcontext,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
from einops import (
    rearrange,
)
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

if TYPE_CHECKING:
    from collections.abc import Generator

    from jaxtyping import Float, Int
    from torch import Tensor
    from deepmd.dpmodel.utils.neighbor_list import EdgeNeighborList, NeighborList

from deepmd.dpmodel.atomic_model.inner_potential import (
    check_end_inside_cutoff,
)
from deepmd.pt.model.atomic_model.sezm_atomic_model import (
    SeZMAtomicModel,
)
from deepmd.pt.model.descriptor.sezm_nn import (
    nvtx_range,
)
from deepmd.pt.model.model.dp_model import (
    DPModelCommon,
)
from deepmd.pt.model.model.make_model import (
    make_model,
)
from deepmd.pt.model.model.model import (
    BaseModel,
)
from deepmd.pt.model.model.transform_output import (
    edge_energy_deriv,
    fit_output_to_model_output,
)
from deepmd.pt.utils import (
    env,
)
from deepmd.pt.utils.compile_compat import (
    AM_PREFIX,
    FIT_PREFIX,
    apply_global_compile_patches,
    build_inductor_compile_options,
    build_make_fx_decompositions,
    check_compile_torch_version,
    get_task_buffer_names,
    get_task_buffer_values,
    next_safe_prime,
    rebuild_graph_module,
    relax_views_to_reshapes,
    strip_saved_tensor_detach,
    trace_pad_dim,
)
from deepmd.pt_expt.utils.auto_neighbor_list import (
    AdaptiveNeighborList,
)
from deepmd.pt_expt.utils.edge_schema import (
    edge_schema_from_extended,
)
from deepmd.pt_expt.utils.inner_potential import (
    InnerPotential,
)
from deepmd.utils.bridging import (
    DEFAULT_TRUNCATION,
)
from deepmd.utils.version import (
    check_version_compatibility,
)

log = logging.getLogger(__name__)

SeZMModel_ = make_model(SeZMAtomicModel)


# Apply the process-global PyTorch workarounds the compile pipeline relies on
# (autotune log suppression, DDP optimiser, and the 2.12 divisibility repair)
# once, before the first compilation in this run.
apply_global_compile_patches()

# ---------------------------------------------------------------------------
# Multi-task compile sharing
# ---------------------------------------------------------------------------
# Maps (structure_key..., training) to the compiled callable.
# Tasks whose descriptor and fitting parameters share the same Python-object
# identity after ``share_params(level=0)`` reuse one compiled graph, avoiding
# N x compile-cache growth and duplicated DDP graph boundaries.
_SEZM_COMPILE_CACHE: dict[tuple[Any, ...], Any] = {}

# Maps structure_key -> task_buf_order so every instance in the same group
# knows which buffers were promoted and in what order.
_SEZM_TASK_BUF_ORDER: dict[tuple[Any, ...], tuple[str, ...]] = {}

_ENV_BOOL_CHOICES = {
    "1": True,
    "true": True,
    "yes": True,
    "on": True,
    "0": False,
    "false": False,
    "no": False,
    "off": False,
}
_TF32_INFER_PRECISION_CHOICES = {
    "0": "highest",
    "1": "high",
    "2": "medium",
}


def _module_shared_key(module: torch.nn.Module) -> tuple[int, ...]:
    """Return the direct identities that define a shared compiled structure."""
    child_ids = tuple(id(child) for child in module.children())
    param_ids = tuple(id(param) for param in module.parameters(recurse=False))
    if child_ids or param_ids:
        return child_ids + param_ids
    return (id(module),)


def _int_tuple(values: Any) -> tuple[int, ...]:
    """Return a stable integer tuple for graph-state keys."""
    return tuple(int(value) for value in values)


def _int_pair_tuple(values: Any) -> tuple[tuple[int, int], ...]:
    """Return a stable integer-pair tuple for graph-state keys."""
    return tuple(sorted(tuple(int(type_id) for type_id in pair) for pair in values))


def _sezm_structure_key(model: SeZMModel) -> tuple[Any, ...]:
    """Return a key that is equal iff two SeZMModel instances can share a compiled graph.

    After ``share_params``, the descriptor and fitting-net module objects
    themselves remain *different* Python objects per task; only their
    submodules / parameters are replaced with shared references.  Using
    ``id(descriptor)`` or ``id(fitting_net)`` would therefore always differ
    between tasks and defeat the cache.

    The key uses direct child-module identities plus direct parameter
    identities.  This matches SeZM's ``share_params(level=0)`` implementation
    and avoids false sharing when only part of the descriptor is linked.
    Non-module state that changes ``core_compute`` branches or masks is
    included explicitly.
    """
    atomic_model = model.atomic_model
    descriptor = atomic_model.descriptor
    fitting = atomic_model.fitting_net
    descriptor_key = _module_shared_key(descriptor)
    fitting_key = _module_shared_key(fitting)
    descriptor_state = (
        _int_pair_tuple(descriptor.exclude_types),
        bool(descriptor.use_env_seed),
        bool(descriptor.use_gie),
        bool(descriptor.random_gamma),
        descriptor.charge_spin_embedding is not None,
        descriptor.spin_embedding is not None,
        descriptor.contact_clamp is not None,
        int(descriptor.get_dim_chg_spin()),
    )
    fitting_state = (
        _int_tuple(fitting.exclude_types),
        bool(fitting.needs_vacuum_descriptor()),
    )
    atomic_state = (
        _int_tuple(atomic_model.atom_exclude_types),
        # The reference conditions follow the task, the spin moments and the
        # charge/spin conditions its preset names, and the trace bakes them
        # in.
        tuple(
            (name, tuple(condition.flatten().tolist()))
            for name, condition in atomic_model.vacuum_conditions().items()
        ),
    )
    _lr = getattr(atomic_model, "long_range", None)
    lr_state = (
        None
        if _lr is None
        else (
            str(_lr.k_grid_mode),
            bool(_lr.periodic),
            tuple(int(v) for v in _lr.k_grid_bounds)
            if getattr(_lr, "k_grid_bounds", None) is not None
            else (),
            tuple(sorted((k, str(v)) for k, v in _lr.charge_constraint.items()))
            if getattr(_lr, "charge_constraint", None) is not None
            else None,
            bool(getattr(_lr, "decouple_k_grid", False)),
            _module_shared_key(_lr),
        )
    )
    model_state = (
        str(model.bridging_method),
        None if model.inter_potential is None else model.inter_potential.truncation,
        tuple(model.get_type_map()),
        lr_state,
    )
    return (
        descriptor_key
        + fitting_key
        + (
            descriptor_state,
            fitting_state,
            atomic_state,
            model_state,
        )
    )


@BaseModel.register("SeZM")
@BaseModel.register("sezm")
@BaseModel.register("DPA4")
@BaseModel.register("dpa4")
class SeZMModel(DPModelCommon, SeZMModel_):
    """
    SeZM energy model with an optional compiled sparse-edge path.

    By default it uses the traditional DeePMD neighbor list path with ghost atoms
    and padded neighbor matrix, compatible with LAMMPS and other MD engines.
    When `use_compile=True`, it builds a compact sparse edge list from the
    standard neighbor list and traces the local graph with ``make_fx`` for
    higher-order force training. Evaluation/inference compile usage is
    controlled by the `DP_COMPILE_INFER` environment variable read at model
    initialization time. This path is experimental and requires a PyTorch
    release listed in :data:`deepmd.pt.utils.compile_compat.SUPPORTED_COMPILE_TORCH`
    and CUDA >= 12.6 on NVIDIA GPUs. It may still expose PyTorch compiler bugs
    and can improve training speed by roughly 2-3x on supported workloads.
    """

    model_type = "SeZM"

    def __init__(
        self,
        *args: Any,
        use_compile: bool = False,
        enable_tf32: bool = True,
        bridging_method: str = "none",
        bridging_truncation: float = DEFAULT_TRUNCATION,
        lora: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        DPModelCommon.__init__(self)
        SeZMModel_.__init__(self, *args, **kwargs)
        self.redu_prec = env.GLOBAL_PT_ENER_FLOAT_PRECISION
        self.use_compile = bool(use_compile)
        self.enable_tf32 = bool(enable_tf32)
        self._inference_neighbor_list: NeighborList | None = None
        # LoRA injection happens in Trainer.__init__ after pre-trained state is loaded.
        self.lora_config: dict[str, Any] | None = None if lora is None else dict(lora)
        self._dens_compiled = False
        self._core_compute_pending_compile_t0: float | None = None
        self._core_compute_pending_compile_key: bool | None = None
        self._dens_pending_compile_t0: float | None = None
        # Store compiled callables outside the nn.Module tree so that
        # FSDP2 / DDP do not shard or sync its duplicated parameters.
        # ``compiled_core_compute_cache`` is keyed on
        # ``training`` so every graph topology has its own
        # slot; flipping between train and eval for validation -- regular,
        # full, or EMA full -- therefore reuses cached compile products
        # instead of evicting the other mode.
        object.__setattr__(self, "compiled_core_compute_cache", {})
        object.__setattr__(self, "compiled_embedding", None)
        object.__setattr__(self, "_embedding_task_buf_order", None)
        object.__setattr__(self, "compiled_dens_compute", None)
        # Maps cache_key -> task_buf_order for this instance so forward()
        # knows which buffers to pass and in what order.
        object.__setattr__(self, "_task_buf_order_cache", {})

        # Training follows `use_compile`. Evaluation/inference samples env
        # policy at init time so path and precision stay fixed per model.
        compile_infer_env = os.environ.get("DP_COMPILE_INFER")
        if compile_infer_env is None:
            self._env_use_compile_infer: bool | None = None
        else:
            compile_infer_env = compile_infer_env.strip().lower()
            if compile_infer_env not in _ENV_BOOL_CHOICES:
                choices = "/".join(_ENV_BOOL_CHOICES)
                raise ValueError(
                    f"DP_COMPILE_INFER must be one of {choices}, "
                    f"got {compile_infer_env!r}"
                )
            self._env_use_compile_infer = _ENV_BOOL_CHOICES[compile_infer_env]

        tf32_infer_env = os.environ.get("DP_TF32_INFER", "0").strip().lower()
        if tf32_infer_env not in _TF32_INFER_PRECISION_CHOICES:
            raise ValueError(
                f"DP_TF32_INFER must be one of 0/1/2, got {tf32_infer_env!r}"
            )
        self._tf32_infer_precision = _TF32_INFER_PRECISION_CHOICES[tf32_infer_env]
        if self._env_use_compile_infer is True:
            check_compile_torch_version()

        # === Bridging (optional analytical close-contact repulsion) ===
        self.bridging_method: str = str(bridging_method).upper()
        self.inter_potential: InnerPotential | None = (
            InnerPotential(
                type_map=self.get_type_map(),
                mode=self.bridging_method,
                truncation=bridging_truncation,
                precision=self.atomic_model.descriptor.precision,
            )
            if self.bridging_method != "NONE"
            else None
        )
        if self.inter_potential is not None:
            check_end_inside_cutoff(
                self.get_type_map(),
                self.inter_potential.truncation,
                self.atomic_model.descriptor.rcut,
            )

    # =========================================================================
    # Forward Methods
    # =========================================================================

    def _sanitize_atom_types(
        self,
        atype: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return lookup-safe atom types and the physical-atom mask.

        Phantom atoms use a negative type sentinel for rectangular mixed-nloc
        padding. Every type-table lookup receives the safe tensor, while the
        mask keeps the substituted row from acquiring physical meaning.
        """
        real_atom = self.atomic_model.make_atom_mask(atype)
        safe_atype = torch.where(real_atom, atype, torch.zeros_like(atype))
        return safe_atype, real_atom

    def forward(
        self,
        coord: Float[Tensor, "nf nloc 3"] | Float[Tensor, "nf nloc_x3"],
        atype: Int[Tensor, "nf nloc"],
        box: Float[Tensor, "nf 9"] | None = None,
        fparam: Float[Tensor, "nf ndf"] | None = None,
        aparam: Float[Tensor, "nf nloc nda"] | None = None,
        do_atomic_virial: bool = False,
        force_input: Float[Tensor, "nf nloc 3"] | None = None,
        noise_mask: torch.Tensor | None = None,
        charge_spin: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass using standard neighbor list.

        Parameters
        ----------
        coord
            Coordinates with shape (nf, nloc*3) or (nf, nloc, 3) in Å.
        atype
            Atom types with shape (nf, nloc).
        box
            Box tensor with shape (nf, 9) in Å, or None.
        fparam
            Frame parameters with shape (nf, ndf) or None.
        aparam
            Atomic parameters with shape (nf, nloc, nda) or None.
        do_atomic_virial
            Whether to compute atomic virial.
        force_input
            Optional atom-wise force input tensor with shape `(nf, nloc, 3)`.
            It stays optional at the public model boundary because validation /
            inference and clean `dens` batches may not provide force labels.
        noise_mask
            Optional corruption mask with shape `(nf, nloc)`. It stays optional
            at the public model boundary because validation / inference and
            clean `dens` batches may not provide corruption masks.
        charge_spin
            Frame-level charge and spin conditions with shape `(nf, 2)`.

        Returns
        -------
        dict[str, torch.Tensor]
            Model predictions including atom_energy, energy, force, virial,
            atom_virial, and mask.
        """
        model_ret = self.forward_common(
            coord,
            atype,
            box,
            fparam=fparam,
            aparam=aparam,
            do_atomic_virial=do_atomic_virial,
            force_input=force_input,
            noise_mask=noise_mask,
            charge_spin=charge_spin,
        )
        model_predict: dict[str, torch.Tensor] = {}

        # === Step 1. Energy ===
        model_predict["atom_energy"] = model_ret["energy"]
        model_predict["energy"] = model_ret["energy_redu"]

        # === Step 2. Force (independent branch) ===
        if self.do_grad_r("energy"):
            model_predict["force"] = rearrange(
                model_ret["energy_derv_r"],
                "nf nloc 1 three -> nf nloc three",
                three=3,
            )
        else:
            model_predict["force"] = model_ret["dforce"]

        if self.get_active_mode() == "dens":
            if "energy_norm" in model_ret:
                model_predict["energy_norm"] = model_ret["energy_norm"]
            if "atom_energy_norm" in model_ret:
                model_predict["atom_energy_norm"] = model_ret["atom_energy_norm"]
            if "dforce_norm" in model_ret:
                model_predict["force_norm"] = model_ret["dforce_norm"]
            if "clean_dforce_norm" in model_ret:
                model_predict["clean_force_norm"] = model_ret["clean_dforce_norm"]
            if "denoising_dforce_norm" in model_ret:
                model_predict["denoising_force_norm"] = model_ret[
                    "denoising_dforce_norm"
                ]

        # === Step 3. Virial ===
        if self.do_grad_c("energy"):
            model_predict["virial"] = rearrange(
                model_ret["energy_derv_c_redu"], "nf 1 nine -> nf nine", nine=9
            )
            if do_atomic_virial:
                model_predict["atom_virial"] = rearrange(
                    model_ret["energy_derv_c"],
                    "nf nloc 1 nine -> nf nloc nine",
                    nine=9,
                )

        # === Step 4. Mask ===
        if "mask" in model_ret:
            model_predict["mask"] = model_ret["mask"]

        return model_predict

    def forward_embedding(
        self,
        coord: Float[Tensor, "nf nloc 3"] | Float[Tensor, "nf nloc_x3"],
        atype: Int[Tensor, "nf nloc"],
        box: Float[Tensor, "nf 9"] | None = None,
        fparam: Float[Tensor, "nf ndf"] | None = None,
        aparam: Float[Tensor, "nf nloc nda"] | None = None,
        charge_spin: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Extract embeddings in a single forward, without force/virial autograd.

        Reuses the standard ``ener`` neighbor-list and descriptor path and honors
        the ``DP_COMPILE_INFER`` compile setting through a dedicated embedding
        graph cache.

        Parameters
        ----------
        coord
            Coordinates with shape (nf, nloc*3) or (nf, nloc, 3) in Å.
        atype
            Atom types with shape (nf, nloc).
        box
            Box tensor with shape (nf, 9) in Å, or None.
        fparam
            Frame parameters with shape (nf, ndf) or None.
        aparam
            Atomic parameters with shape (nf, nloc, nda) or None.
        charge_spin
            Frame-level charge and spin conditions with shape (nf, 2).

        Returns
        -------
        dict[str, torch.Tensor]
            ``descriptor`` with shape (nf, nloc, d), ``atomic_feature`` with
            shape (nf, nloc, h), and ``structural_feature`` with shape (nf, h).

        Raises
        ------
        NotImplementedError
            If the model is not in the ``ener`` execution mode.
        RuntimeError
            If called in training mode; call ``model.eval()`` first.
        """
        if self.get_active_mode() != "ener":
            raise NotImplementedError(
                "Embedding extraction is only supported in the SeZM `ener` mode."
            )
        if self.training:
            raise RuntimeError(
                "Embedding extraction requires eval mode; call model.eval() first."
            )
        with torch.no_grad():
            return self.forward_common(
                coord,
                atype,
                box,
                fparam=fparam,
                aparam=aparam,
                charge_spin=charge_spin,
                embedding_only=True,
            )

    def forward_common(
        self,
        coord: Float[Tensor, "nf nloc 3"] | Float[Tensor, "nf nloc_x3"],
        atype: Int[Tensor, "nf nloc"],
        box: Float[Tensor, "nf 9"] | None = None,
        fparam: Float[Tensor, "nf ndf"] | None = None,
        aparam: Float[Tensor, "nf nloc nda"] | None = None,
        do_atomic_virial: bool = False,
        force_input: Float[Tensor, "nf nloc 3"] | None = None,
        noise_mask: torch.Tensor | None = None,
        charge_spin: torch.Tensor | None = None,
        spin: torch.Tensor | None = None,
        embedding_only: bool = False,
        atomic_output_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        Return model prediction using standard neighbor list.

        Parameters
        ----------
        coord
            Coordinates with shape (nf, nloc*3) or (nf, nloc, 3) in Å.
        atype
            Atom types with shape (nf, nloc).
        box
            Box tensor with shape (nf, 9) in Å, or None.
        fparam
            Frame parameters with shape (nf, ndf) or None.
        aparam
            Atomic parameters with shape (nf, nloc, nda) or None.
        do_atomic_virial
            Whether to compute atomic virial.
        force_input
            Optional atom-wise force input tensor with shape `(nf, nloc, 3)`.
            It stays optional at the public model boundary because validation /
            inference and clean `dens` batches may not provide force labels.
        noise_mask
            Optional corruption mask with shape `(nf, nloc)`. It stays optional
            at the public model boundary because validation / inference and
            clean `dens` batches may not provide corruption masks.
        charge_spin
            Frame-level charge and spin conditions with shape `(nf, 2)`.
        atomic_output_only
            Whether to stop after assembling complete atomic outputs.

        Returns
        -------
        dict[str, torch.Tensor]
            Model predictions including energy, forces, etc.
        """
        with nvtx_range("SeZM/forward_common"):
            # === Step 1. Cast inputs to correct dtype ===
            with nvtx_range("SeZM/input_type_cast"):
                cc, bb, fp, ap, input_prec = self._input_type_cast(
                    coord, box=box, fparam=fparam, aparam=aparam
                )
                del coord, box, fparam, aparam
                atype = atype.to(device=cc.device, dtype=torch.long)
                nf, nloc = atype.shape[:2]
                if cc.ndim == 2:
                    cc = cc.view(nf, nloc, 3)
                if spin is not None:
                    spin = spin.to(device=cc.device, dtype=cc.dtype).reshape(
                        nf, nloc, 3
                    )

            # === Step 2. Build geometry schema ===
            with nvtx_range("SeZM/build_neighbor_list"):
                if self.get_active_mode() == "dens" and not atomic_output_only:
                    # extended_coord: (nf, nall, 3), extended_atype: (nf, nall)
                    # nlist: (nf, nloc, nsel), mapping: (nf, nall)
                    extended_coord, extended_atype, nlist, mapping = (
                        self.build_extended_neighbor_list(cc, atype, bb)
                    )
                else:
                    edge_schema = self.build_neighbor_list(cc, atype, bb)

            # === Step 3. Run the model compute path ===
            if self.get_active_mode() == "dens" and not atomic_output_only:
                return self.forward_common_lower_dens(
                    extended_coord,
                    extended_atype,
                    mapping,
                    nlist,
                    atype,
                    fp,
                    ap,
                    input_prec,
                    force_input=force_input,
                    noise_mask=noise_mask,
                    charge_spin=charge_spin,
                )
            return self.forward_common_lower(
                edge_schema.coord,
                edge_schema.atype,
                edge_schema.edge_index,
                edge_schema.edge_vec,
                edge_schema.edge_scatter_index,
                edge_schema.edge_mask,
                box=bb,
                fparam=fp,
                aparam=ap,
                charge_spin=charge_spin,
                spin=spin,
                input_prec=input_prec,
                embedding_only=embedding_only,
                atomic_output_only=atomic_output_only,
            )

    def forward_common_lower(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        edge_index: torch.Tensor,
        edge_vec: torch.Tensor,
        edge_scatter_index: torch.Tensor,
        edge_mask: torch.Tensor,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        comm_dict: dict[str, torch.Tensor] | None = None,
        extended_atype: torch.Tensor | None = None,
        charge_spin: torch.Tensor | None = None,
        spin: torch.Tensor | None = None,
        input_prec: torch.dtype | None = None,
        use_compile: bool | None = None,
        embedding_only: bool = False,
        atomic_output_only: bool = False,
        box: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Run the conservative SeZM lower interface on explicit edge vectors.

        ``edge_vec`` is the only coordinate-dependent geometry entering the
        descriptor.  ``edge_scatter_index`` defines the force/virial scatter
        domain, which may be local atoms for Python inference or local-plus-ghost
        slots for LAMMPS.

        ``comm_dict`` selects the parallel (LAMMPS multi-rank) path: the
        descriptor runs on the extended node set and exchanges ghost features via
        ``border_op`` between blocks. ``extended_atype`` (shape ``(nf, nall)``)
        is then required so the descriptor can embed ghost atom types; ``atype``
        stays local ``(nf, nloc)`` for fitting and the energy read-out. The
        parallel path always runs eager: its compiled artifact is produced
        separately by the ``.pt2`` with-comm export, not by the runtime cache.
        """
        coord, _, fp, ap, inferred_input_prec = self._input_type_cast(
            coord,
            fparam=fparam,
            aparam=aparam,
        )
        if input_prec is None:
            input_prec = inferred_input_prec
        if coord.ndim == 2:
            coord = coord.reshape(atype.shape[0], -1, 3)
        atype = atype.to(device=coord.device, dtype=torch.long)
        if extended_atype is not None:
            extended_atype = extended_atype.to(device=coord.device, dtype=torch.long)
        edge_index = edge_index.to(device=coord.device, dtype=torch.long)
        edge_vec = edge_vec.to(device=coord.device, dtype=coord.dtype)
        edge_scatter_index = edge_scatter_index.to(
            device=coord.device, dtype=torch.long
        )
        edge_mask = edge_mask.to(device=coord.device, dtype=torch.bool)
        if spin is not None:
            spin = spin.to(device=coord.device, dtype=coord.dtype)
        nf = atype.shape[0]
        self._check_long_range_cell(box)
        should_compile = (
            self.should_use_compile() if use_compile is None else use_compile
        )
        if atomic_output_only:
            should_compile = False
        if self._has_long_range_correction() and (
            box is None or not self._lr_compile_eligible()
        ):
            # The pme mesh and non-periodic/cell-free pair topologies are
            # data-dependent; passing a zero box into the periodic static-grid
            # graph would hit a singular cell in torch.linalg.inv.
            if (
                box is not None
                and should_compile
                and not getattr(self, "_lr_compile_fallback_warned", False)
            ):
                log.warning(
                    "`use_compile` is ignored for the long-range module in "
                    "k_grid_mode=%r: it runs eagerly. Use 'fixed', 'ellipsoid' "
                    "or 'metric-ellipsoid' to compile the long-range term.",
                    str(self.atomic_model.long_range.k_grid_mode),
                )
                self._lr_compile_fallback_warned = True
            should_compile = False
        if comm_dict is not None:
            if extended_atype is None:
                raise ValueError(
                    "`extended_atype` (nf, nall) is required when `comm_dict` "
                    "is provided."
                )
            should_compile = False
        charge_spin = self.convert_charge_spin(
            charge_spin,
            nf=nf,
            dtype=coord.dtype,
            device=coord.device,
        )
        # A bridged descriptor records the contacts of every training batch
        # before it is evaluated, frame by frame; the record happens outside
        # any compiled region.
        clamp = self.atomic_model.descriptor.contact_clamp
        if self.training and clamp is not None:
            node_atype = atype if comm_dict is None else extended_atype
            # The node axis holds the ``nf`` frames one after the other.
            node_frame = torch.arange(
                nf, dtype=torch.int64, device=node_atype.device
            ).repeat_interleave(node_atype.shape[1])
            clamp.observe_edges(
                edge_vec.detach(),
                edge_index,
                node_atype.reshape(-1),
                edge_mask,
                node_frame,
            )
        with self.tf32_precision_ctx():
            if should_compile:
                compile_box = (
                    box
                    if box is not None
                    else torch.zeros((nf, 3, 3), dtype=coord.dtype, device=coord.device)
                )
                fp, ap = self.convert_fp_ap(
                    fp,
                    ap,
                    nf=nf,
                    nloc=atype.shape[1],
                    dtype=coord.dtype,
                    device=coord.device,
                )
                if embedding_only:
                    # Eval-only graph: a single slot, with no
                    # training key and no cross-task sharing.
                    if self.compiled_embedding is None:
                        self.trace_and_compile(
                            coord,
                            atype,
                            edge_index,
                            edge_vec,
                            edge_scatter_index,
                            edge_mask,
                            fp,
                            ap,
                            charge_spin,
                            box=compile_box,
                            embedding_only=True,
                        )
                    cache_key = None
                    compiled_core_compute = self.compiled_embedding
                    task_buf_order = self._embedding_task_buf_order
                else:
                    cache_key = bool(self.training)
                    if cache_key not in self.compiled_core_compute_cache:
                        self.trace_and_compile(
                            coord,
                            atype,
                            edge_index,
                            edge_vec,
                            edge_scatter_index,
                            edge_mask,
                            fp,
                            ap,
                            charge_spin,
                            box=compile_box,
                            spin=spin,
                        )
                    compiled_core_compute = self.compiled_core_compute_cache[cache_key]
                    task_buf_order = self._task_buf_order_cache[cache_key]
                assert task_buf_order is not None
                task_buf_vals = get_task_buffer_values(self, task_buf_order)
                grad_ctx: Any = nullcontext() if self.training else torch.no_grad()
                with nvtx_range("SeZM/core_compute"), grad_ctx:
                    if spin is not None:
                        model_predict = compiled_core_compute(
                            coord,
                            atype,
                            edge_index,
                            edge_vec,
                            edge_scatter_index,
                            edge_mask,
                            fp,
                            ap,
                            charge_spin,
                            compile_box,
                            spin,
                            *task_buf_vals,
                        )
                    else:
                        model_predict = compiled_core_compute(
                            coord,
                            atype,
                            edge_index,
                            edge_vec,
                            edge_scatter_index,
                            edge_mask,
                            fp,
                            ap,
                            charge_spin,
                            compile_box,
                            *task_buf_vals,
                        )
                if (
                    self._core_compute_pending_compile_t0 is not None
                    and self._core_compute_pending_compile_key == cache_key
                ):
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    log.info(
                        "SeZM: finished compiling (mode=%s) in %.2fs",
                        "train" if self.training else "eval",
                        time.perf_counter() - self._core_compute_pending_compile_t0,
                        extra={"rank_scope": "all"},
                    )
                    self._core_compute_pending_compile_t0 = None
                    self._core_compute_pending_compile_key = None
            else:
                with nvtx_range("SeZM/core_compute"):
                    model_predict = self.core_compute(
                        coord,
                        atype,
                        edge_index,
                        edge_vec,
                        edge_scatter_index,
                        edge_mask,
                        box=box,
                        fparam=fp,
                        aparam=ap,
                        charge_spin=charge_spin,
                        comm_dict=comm_dict,
                        extended_atype=extended_atype,
                        spin=spin,
                        embedding_only=embedding_only,
                        atomic_output_only=atomic_output_only,
                    )
        return self._output_type_cast(model_predict, input_prec)

    def forward_common_lower_dens(
        self,
        extended_coord: torch.Tensor,
        extended_atype: torch.Tensor,
        mapping: torch.Tensor,
        nlist: torch.Tensor,
        atype: torch.Tensor,
        fp: torch.Tensor | None,
        ap: torch.Tensor | None,
        input_prec: torch.dtype,
        *,
        force_input: torch.Tensor | None = None,
        noise_mask: torch.Tensor | None = None,
        charge_spin: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Run the denoising/direct-force path from already-built extended inputs.

        Parameters
        ----------
        extended_coord
            Coordinates in extended region with shape (nf, nall, 3).
        extended_atype
            Atom types in extended region with shape (nf, nall).
        mapping
            Extended-to-local mapping with shape (nf, nall).
        nlist
            Neighbor list with shape (nf, nloc, nsel).
        atype
            Local atom types with shape (nf, nloc).
        fp
            Cast frame parameters with shape (nf, ndf), or None.
        ap
            Cast atomic parameters with shape (nf, nloc, nda), or None.
        input_prec
            Original input precision used for output casting.
        force_input
            Optional atom-wise force input for the ``dens`` path with shape
            (nf, nloc, 3).
        noise_mask
            Optional atom-wise corruption mask for the ``dens`` path with
            shape (nf, nloc).
        charge_spin
            Frame-level charge and spin conditions with shape `(nf, 2)`.

        Returns
        -------
        dict[str, torch.Tensor]
            Model predictions with the standard SeZM internal keys.
        """
        if self._has_long_range_correction():
            raise ValueError(
                "SeZM `dens` mode does not support `long_range` corrections; "
                "use `ener` mode instead."
            )
        nf, nloc = atype.shape[:2]
        charge_spin = self.convert_charge_spin(
            charge_spin,
            nf=nf,
            dtype=extended_coord.dtype,
            device=extended_coord.device,
        )
        # === Step 1. Denoising path (no coordinate gradients needed) ===
        extended_coord = extended_coord.detach()
        force_input, noise_mask = self.canonicalize_dens_inputs(
            force_input,
            noise_mask,
            nf=nf,
            nloc=nloc,
            dtype=extended_coord.dtype,
            device=extended_coord.device,
        )

        with self.tf32_precision_ctx():
            if self.should_use_compile():
                fp, ap = self.convert_fp_ap(
                    fp,
                    ap,
                    nf=nf,
                    nloc=nloc,
                    dtype=extended_coord.dtype,
                    device=extended_coord.device,
                )
                if self.compiled_dens_compute is None or not self._dens_compiled:
                    self.compile_dens()
                with nvtx_range("SeZM/core_compute_dens"):
                    compute_ret = self.compiled_dens_compute(
                        extended_coord,
                        extended_atype,
                        nlist,
                        mapping,
                        force_input=force_input,
                        noise_mask=noise_mask,
                        fparam=fp,
                        aparam=ap,
                        charge_spin=charge_spin,
                    )
                if self._dens_pending_compile_t0 is not None:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    log.info(
                        "SeZM: finished compiling dens path in %.2fs",
                        time.perf_counter() - self._dens_pending_compile_t0,
                        extra={"rank_scope": "all"},
                    )
                    self._dens_pending_compile_t0 = None
            else:
                with nvtx_range("SeZM/core_compute_dens"):
                    compute_ret = self.core_compute_dens(
                        extended_coord,
                        extended_atype,
                        nlist,
                        mapping,
                        force_input=force_input,
                        noise_mask=noise_mask,
                        fparam=fp,
                        aparam=ap,
                        charge_spin=charge_spin,
                    )
        with nvtx_range("SeZM/post_process"):
            model_predict = self.post_process_output_dens(
                compute_ret,
                atype,
                noise_mask=noise_mask,
            )

        # === Step 2. Type cast output ===
        with nvtx_range("SeZM/output_type_cast"):
            model_predict = self._output_type_cast(model_predict, input_prec)
            return model_predict

    # =========================================================================
    # Long-range hooks (pt backend, upstream ``long_range`` module)
    # =========================================================================
    def _has_long_range_correction(self) -> bool:
        """Whether the atomic model carries a latent-charge long-range module."""
        return getattr(self.atomic_model, "long_range", None) is not None

    @staticmethod
    def _releaf_long_range_topologies(topologies: dict[str, Any]) -> dict[str, Any]:
        """Make the geometry fields of every topology autograd leaves."""
        import dataclasses

        return {
            name: dataclasses.replace(
                topology,
                **{
                    leaf: getattr(topology, leaf).detach().requires_grad_(True)
                    for leaf in topology.LEAVES
                },
            )
            for name, topology in topologies.items()
        }

    def _lr_compile_eligible(self) -> bool:
        """Whether the long-range host can run inside ``torch.compile``."""
        lr = getattr(self.atomic_model, "long_range", None)
        if (
            lr is None
            or not bool(lr.periodic)
            or str(lr.k_grid_mode) not in ("fixed", "ellipsoid", "metric-ellipsoid")
            or lr.k_grid_bounds is None
        ):
            return False
        nk = [int(v) for v in lr.k_grid_bounds]
        if len(nk) != 3 or any(v < 0 for v in nk) or not any(nk):
            return False
        if str(lr.k_grid_mode) == "ellipsoid" and any(v <= 0 for v in nk):
            return False
        return True

    @staticmethod
    def _long_range_integer_grid(lr: Any) -> torch.Tensor:
        """The static integer k points of the compile-friendly modes."""
        import itertools

        nk = [int(v) for v in lr.k_grid_bounds]
        mode = str(lr.k_grid_mode)
        if len(nk) != 3 or any(v < 0 for v in nk) or not any(nk):
            raise ValueError(
                f"k_grid_bounds must be three non-negative integers, not all zero, got {nk}"
            )
        if mode == "ellipsoid" and any(v <= 0 for v in nk):
            raise ValueError(f"ellipsoid k_grid_bounds must all be positive, got {nk}")
        points = []
        for n0, n1, n2 in itertools.product(
            range(-nk[0], nk[0] + 1),
            range(-nk[1], nk[1] + 1),
            range(-nk[2], nk[2] + 1),
        ):
            if n0 == 0 and n1 == 0 and n2 == 0:
                continue
            if mode == "ellipsoid":
                if (n0 / nk[0]) ** 2 + (n1 / nk[1]) ** 2 + (n2 / nk[2]) ** 2 > 1.0:
                    continue
            points.append((n0, n1, n2))
        return torch.tensor(points, dtype=torch.float64, device="cpu")

    def _warn_static_grid_truncation(self, lr: Any, cell: torch.Tensor) -> None:
        """Warn once when a frame outgrows the static integer k grid."""
        if getattr(self, "_lr_grid_truncation_warned", False):
            return
        nk = torch.as_tensor(lr.k_grid_bounds, dtype=cell.dtype, device=cell.device)
        k_max = float(lr._k_max())
        length = torch.linalg.norm(cell, dim=-1)
        required = torch.ceil(k_max * length / (2.0 * math.pi))
        over = (required > nk).any(dim=-1)
        if bool(over.any().item()):
            f = int(torch.argmax(over.to(torch.int8)).item())
            log.warning(
                "frame %d needs integer k-grid bounds %s, beyond the %s grid "
                "%s: its k-space sum is truncated; enlarge `k_grid_bounds` "
                "for the full sum",
                f,
                [int(v) for v in required[f].tolist()],
                str(lr.k_grid_mode),
                [int(v) for v in nk.tolist()],
            )
            self._lr_grid_truncation_warned = True

    def _check_long_range_cell(self, box: torch.Tensor | None) -> None:
        """Validate the cell of a periodic long-range module.

        A tilted cell is rejected for the axis-aligned packed ellipsoid, and a
        static integer grid that cannot hold a frame's wave numbers warns
        instead of silently truncating the k-space sum.
        """
        lr = getattr(self.atomic_model, "long_range", None)
        if lr is None or box is None:
            return
        mode = str(lr.k_grid_mode)
        cell = box.reshape(-1, 3, 3)
        if mode == "ellipsoid":
            gram = torch.matmul(cell, cell.transpose(1, 2))
            off_diag = gram - torch.diag_embed(torch.diagonal(gram, dim1=1, dim2=2))
            scale = (
                torch.diagonal(gram, dim1=1, dim2=2)
                .abs()
                .amax(dim=-1, keepdim=True)
                .clamp_min(1.0)
            )
            if bool(torch.any(off_diag.abs() > 1e-8 * scale.unsqueeze(-1)).item()):
                raise ValueError(
                    "the `ellipsoid` k-grid requires orthogonal cells; use "
                    "`pme`, `ragged` or `metric-ellipsoid` for a tilted cell"
                )
        if mode in ("fixed", "ellipsoid", "metric-ellipsoid") and (
            getattr(lr, "k_grid_bounds", None) is not None
        ):
            self._warn_static_grid_truncation(lr, cell)

    def _build_long_range_topologies_pt(
        self,
        lr: Any,
        coord_flat: torch.Tensor,
        n_node: torch.Tensor,
        box: torch.Tensor | None,
        nf: int,
        nloc: int,
    ) -> dict[str, Any] | None:
        """Build the periodic topology with torch ops only (compile path)."""
        if box is None or not self._lr_compile_eligible():
            return None
        from deepmd.dpmodel.utils.neighbor_graph import (
            ALL_PAIRS,
            K_GRID,
            KGrid,
        )
        from deepmd.dpmodel.utils.neighbor_graph.pair_graph import (
            empty_pair_graph,
        )

        cell = box.reshape(nf, 3, 3)
        n_grid = self._long_range_integer_grid(lr).to(
            device=cell.device, dtype=cell.dtype
        )
        rec = 2.0 * math.pi * torch.linalg.inv(cell)
        k_vec = torch.matmul(n_grid.unsqueeze(0), rec.transpose(1, 2))
        k_sq = torch.sum(k_vec * k_vec, dim=-1)
        # ``lr._k_max()`` reads the parameters through numpy, which a traced
        # graph cannot do.  When decoupled, use the frozen cutoff; otherwise
        # express the SOG/LES cutoff with live torch tensors.
        if getattr(lr, "decouple_k_grid", False) and lr.frozen_k_max is not None:
            k_max = float(lr.frozen_k_max)
        else:
            kernel = lr.kernel
            if hasattr(kernel, "log_width"):
                sigma_min = torch.exp(kernel.log_width).min()
                k_max = math.sqrt(2.0 * math.log(1.0 / lr.kspace_tolerance)) / sigma_min
            else:
                alpha = torch.exp(kernel.log_alpha)
                k_max = 2.0 * alpha * math.sqrt(math.log(1.0 / lr.kspace_tolerance))
        mask = (k_sq > 0.0) & (k_sq <= k_max * k_max)
        volume = torch.linalg.det(cell).abs()
        slot = torch.arange(nloc, dtype=torch.long, device=coord_flat.device).unsqueeze(
            0
        ) + (
            torch.arange(nf, dtype=torch.long, device=coord_flat.device).unsqueeze(1)
            * nloc
        )
        kgrid = KGrid(
            vec=k_vec.unsqueeze(1),
            mask=mask.unsqueeze(1),
            slot=slot,
            volume=volume,
            coord=coord_flat,
            strain=torch.zeros_like(cell),
        )
        return {ALL_PAIRS: empty_pair_graph(coord_flat), K_GRID: kgrid}

    def _apply_long_range_correction(
        self,
        fit_ret: dict[str, torch.Tensor],
        descriptor: torch.Tensor,
        atype: torch.Tensor,
        coord: torch.Tensor,
        atom_mask: torch.Tensor,
        nloc: int,
        box: torch.Tensor | None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        charge_spin: torch.Tensor | None = None,
        comm_dict: dict[str, torch.Tensor] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any] | None]:
        """Inject the latent-charge reciprocal energy into ``fit_ret["energy"]``.

        The energy is added before ``edge_energy_deriv`` runs, so the same
        backward that produces the short-range force also produces the charge
        response ``-Σ_i φ_i ∂q_i/∂r``.  The direct force and the cell virial,
        which do not flow through ``edge_vec``, are added afterwards by
        :meth:`_apply_long_range_derivatives` from the topology leaves.
        """
        lr = getattr(self.atomic_model, "long_range", None)
        if lr is None:
            return fit_ret, None
        if comm_dict is not None:
            raise NotImplementedError(
                "the pt long-range host evaluates single-domain frames; use "
                "the pt_expt `.pt2` path for multi-rank inference"
            )
        from deepmd.dpmodel.utils.neighbor_graph import (
            build_topologies,
        )

        nf = coord.shape[0]
        dtype = fit_ret["energy"].dtype
        device = coord.device
        n_node = torch.full((nf,), nloc, dtype=torch.long, device=device)
        node_mask = atom_mask.reshape(-1).to(torch.bool)
        atype_flat = atype.reshape(-1).to(torch.long)
        coord_lr = coord[:, :nloc].to(dtype=dtype)
        box_lr = None if box is None else box.to(dtype=dtype)
        names = lr.required_topologies()
        has_reciprocal = any(name in ("k_grid", "pme_mesh") for name in names)
        pair_excl = None
        if getattr(self.atomic_model, "pair_exclude_types", None):
            if has_reciprocal:
                raise NotImplementedError(
                    "`pair_exclude_types` is not supported with a periodic "
                    "long-range module, whose reciprocal-space sum is global"
                )
            # The dpmodel mask carries the graph-native
            # ``build_edge_exclude_mask`` contract; the pt wrapper does not.
            from deepmd.dpmodel.utils.exclude_mask import (
                PairExcludeMask as PairExcludeMaskDP,
            )

            pair_excl = PairExcludeMaskDP(
                self.atomic_model.get_ntypes(),
                self.atomic_model.pair_exclude_types,
            )
        topologies = self._build_long_range_topologies_pt(
            lr, coord_lr.reshape(-1, 3), n_node, box_lr, nf, nloc
        )
        if topologies is None:
            topologies = build_topologies(
                names,
                coord_lr.reshape(-1, 3),
                n_node,
                box_lr,
                node_mask=node_mask,
                atype=atype_flat,
                pair_excl=pair_excl,
                topology_params=lr.topology_params(),
            )
        topologies = self._releaf_long_range_topologies(topologies)
        e_lr_atom, f_direct, box_a = lr.call_graph(
            descriptor.reshape(-1, descriptor.shape[-1]),
            atype_flat,
            node_mask,
            n_node,
            topologies,
            fparam=fparam,
            aparam=(
                None
                if aparam is None or int(aparam.shape[-1]) == 0
                else aparam.reshape(-1, aparam.shape[-1])
            ),
            charge_spin=charge_spin,
            want_derivatives=True,
        )
        e_lr_atom = e_lr_atom.reshape(nf, nloc, 1).to(dtype)
        mask = atom_mask[:, :, None].to(dtype)
        fit_ret["energy"] = fit_ret["energy"] + e_lr_atom * mask
        return fit_ret, {
            "e_lr": e_lr_atom.sum(),
            "force_direct": (
                None if f_direct is None else f_direct.reshape(nf, nloc, 3)
            ),
            "box_A": None if box_a is None else box_a.reshape(nf, 3, 3),
            "topologies": topologies,
            "has_box": box is not None,
            "coord": coord_lr,
            "n_node": n_node,
            "nloc": nloc,
            "atom_mask": atom_mask,
            "need_grad": self.do_grad_r("energy") or self.do_grad_c("energy"),
            "need_virial": self.do_grad_c("energy"),
        }

    def _apply_long_range_derivatives(
        self,
        model_ret: dict[str, torch.Tensor],
        lr_ctx: dict[str, Any] | None,
    ) -> dict[str, torch.Tensor]:
        """Add the direct force and cell virial from the topology leaves."""
        if lr_ctx is None or not lr_ctx["need_grad"]:
            return model_ret
        topologies = lr_ctx["topologies"]
        has_box = bool(lr_ctx.get("has_box", True))
        nf = lr_ctx["coord"].shape[0]
        nloc = lr_ctx["nloc"]
        dtype = model_ret["energy_derv_r"].dtype
        device = model_ret["energy_derv_r"].device
        if (
            has_box
            and lr_ctx["force_direct"] is not None
            and lr_ctx["box_A"] is not None
        ):
            # Closed-form k-space direct force and box term: no second
            # autograd traversal.
            f_flat = lr_ctx["force_direct"].reshape(nf * nloc, 3)
            virial_global = -lr_ctx["box_A"].reshape(nf, 3, 3)
        else:
            leaves: list[torch.Tensor] = []
            spec: list[tuple[str, str]] = []
            for name, topology in topologies.items():
                for leaf in topology.LEAVES:
                    leaves.append(getattr(topology, leaf))
                    spec.append((name, leaf))
            grads = torch.autograd.grad(
                [lr_ctx["e_lr"]],
                leaves,
                create_graph=self.training,
                retain_graph=True,
                allow_unused=True,
            )
            f_flat = torch.zeros((nf * nloc, 3), dtype=dtype, device=device)
            virial_global = torch.zeros((nf, 3, 3), dtype=dtype, device=device)
            for (name, leaf), grad in zip(spec, grads):
                if grad is None:
                    continue
                topology = topologies[name]
                if leaf == "vec":
                    # Pair topology: vec = r_src - r_dst.
                    src = topology.index[0].to(device)
                    dst = topology.index[1].to(device)
                    g = grad * topology.mask.to(dtype)[:, None]
                    f_flat = f_flat.index_add(0, src, -g)
                    f_flat = f_flat.index_add(0, dst, g)
                elif leaf == "coord":
                    f_flat = f_flat - grad.reshape(nf * nloc, 3)
                elif leaf == "strain":
                    virial_global = virial_global - grad.reshape(nf, 3, 3)
        atom_mask = lr_ctx["atom_mask"].to(dtype)
        f_direct = f_flat.reshape(nf, nloc, 3) * atom_mask[:, :, None]

        derv_r = model_ret["energy_derv_r"]
        corr_r = torch.zeros_like(derv_r)
        corr_r[:, :nloc] = f_direct.unsqueeze(-2)
        model_ret["energy_derv_r"] = derv_r + corr_r

        if not lr_ctx["need_virial"]:
            return model_ret

        coord = lr_ctx["coord"]
        pos_vir = torch.einsum("fai,faj->faij", f_direct, coord).reshape(nf, nloc, 1, 9)
        nreal = atom_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        corr_c = torch.zeros_like(model_ret["energy_derv_c"])
        corr_c[:, :nloc] = pos_vir
        if has_box and any(name in ("k_grid", "pme_mesh") for name in topologies):
            pos_sum = pos_vir.reshape(nf, nloc, 9).sum(dim=1).reshape(nf, 1, 9)
            cell_vir = virial_global.reshape(nf, 1, 9)
            residual = ((cell_vir - pos_sum) / nreal[:, :, None]).unsqueeze(1)
            corr_c[:, :nloc] = corr_c[:, :nloc] + residual * atom_mask[:, :, None, None]
        derv_c = model_ret["energy_derv_c"] + corr_c
        model_ret["energy_derv_c"] = derv_c
        model_ret["energy_derv_c_redu"] = torch.sum(
            derv_c.to(model_ret["energy_derv_c_redu"].dtype), dim=1
        )
        return model_ret

    def core_compute(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        edge_index: torch.Tensor,
        edge_vec: torch.Tensor,
        edge_scatter_index: torch.Tensor,
        edge_mask: torch.Tensor,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        charge_spin: torch.Tensor | None = None,
        comm_dict: dict[str, torch.Tensor] | None = None,
        extended_atype: torch.Tensor | None = None,
        spin: torch.Tensor | None = None,
        embedding_only: bool = False,
        conservative: bool = True,
        atomic_output_only: bool = False,
        box: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Compute SeZM lower outputs from the unified edge-vector schema.

        The caller owns neighbor-list construction.  Periodic images enter the
        model only through ``edge_vec``; LAMMPS ghost atoms are the zero-shift
        instance of the same contract.

        Parameters
        ----------
        coord
            Coordinates that define the force-scatter domain with shape
            ``(nf, nscatter, 3)``.
        atype
            Local atom types with shape ``(nf, nloc)``.
        edge_index
            Message-passing indices in flattened local-owner space.
        edge_vec
            Per-edge displacement vectors in Å.
        edge_scatter_index
            Force/virial scatter indices in flattened ``coord`` space.
        edge_mask
            Boolean validity mask aligned with ``edge_vec``.
        box
            Simulation cell with shape (nf, 3, 3) or (nf, 9), or ``None`` for
            a non-periodic system.  Read by the long-range module only.
        fparam
            Frame parameters with shape (nf, ndf), or ``None``.
        aparam
            Atomic parameters with shape (nf, nloc, nda), or ``None``.
        charge_spin
            Frame-level charge and spin conditions with shape `(nf, 2)`.
        comm_dict
            Border-exchange tensors for parallel (LAMMPS multi-rank) inference.
            When provided, the descriptor runs on the extended node set and
            exchanges ghost features via ``border_op`` between blocks.
        extended_atype
            Extended atom types with shape ``(nf, nall)``. Required when
            ``comm_dict`` is provided so the descriptor can embed ghost types;
            unused otherwise.
        spin
            Optional per-atom spin vectors with shape ``(nf, nloc, 3)`` for the
            native spin scheme. When provided on the conservative path, the
            spin tensor becomes a second autograd leaf so the magnetic force
            ``-dE/dspin`` is produced by the same backward as the force/virial.
        embedding_only
            When ``True``, return only the embedding outputs and skip the
            force/virial autograd entirely.
        conservative
            Whether to run the conservative energy derivative path. Energy
            fitting keeps this enabled. Non-conservative property fitting
            disables it, so fitting outputs are reduced by their output
            definition without constructing edge-force gradients.
        atomic_output_only
            Whether computation stops after assembling complete atomic outputs,
            before reductions and coordinate derivatives. Used by
            output-statistics prediction.

        Returns
        -------
        dict[str, torch.Tensor]
            DeePMD lower-style outputs (energy, energy_redu, energy_derv_r,
            energy_derv_c, energy_derv_c_redu, mask).  The per-atom virial
            (energy_derv_c) is always produced; callers decide whether to keep
            it.  When ``embedding_only`` is ``True``, instead returns
            ``descriptor`` (nf, nloc, d), ``atomic_feature`` (nf, nloc, h), and
            ``structural_feature`` (nf, h).
        """
        nf, nloc = atype.shape[:2]
        nscatter = coord.shape[1]
        if box is None and comm_dict is not None:
            box = comm_dict.get("box")
        if box is not None:
            box = box.to(device=coord.device, dtype=coord.dtype)
            if box.ndim == 2:
                box = box.reshape(nf, 3, 3)
        descriptor_model = self.atomic_model.descriptor

        # === Step 1. Establish the force-autograd endpoint ===
        # Neighbor-list construction and periodic-image resolution are explicit
        # caller responsibilities.  Once the edge displacements are supplied,
        # SeZM differentiates only the pure map ``(edge_vec, theta) -> E``.
        # This keeps coordinate gathering and shift application outside the
        # differentiated region while preserving conservative forces through the
        # scatter indices below.  The embedding path produces no force, so it
        # keeps ``edge_vec`` detached and never allocates an autograd leaf. The
        # same forward-only treatment is used by non-conservative property heads.
        if conservative and not embedding_only and not atomic_output_only:
            edge_vec = edge_vec.detach().requires_grad_(True)

        # Native spin: the per-atom spin is a second autograd leaf, so the
        # magnetic force -dE/dspin is produced by the same backward that
        # scatters the edge gradient into force/virial.
        if (
            spin is not None
            and conservative
            and not embedding_only
            and not atomic_output_only
        ):
            spin = spin.detach().requires_grad_(True)

        # === Atom mask ===
        # Phantom atoms (atype < 0) pad a mixed-nloc batch to a rectangular
        # shape and stand for no physical site. The edge builders keep them out
        # of every edge, so the networks see them as isolated nodes, and the
        # mask below zeroes whatever those nodes produce. Their type is still
        # read as a table index by the type embedding, the fitting bias and the
        # exclusion masks, none of which has a row for it. ``atype`` is
        # therefore rebound to a sanitized copy for the remainder of this
        # method, which is where a phantom would otherwise reach such a table.
        # The substitute type is immaterial: it reaches no real atom through
        # any edge, and the mask discards everything it produces.
        atype, real_atom = self._sanitize_atom_types(atype)
        atom_mask = real_atom.to(torch.int32)
        if self.atomic_model.atom_excl is not None:
            atom_mask = atom_mask * self.atomic_model.atom_excl(atype)

        if comm_dict is None:
            descriptor_atype = atype
            descriptor_real_atom = real_atom
        elif extended_atype is None:
            raise ValueError("`extended_atype` is required with `comm_dict`.")
        else:
            # Ghost atoms carry the type of the local atom they image, so this
            # sanitizes the phantoms among them on the same grounds as above.
            descriptor_atype, descriptor_real_atom = self._sanitize_atom_types(
                extended_atype
            )
        inter_potential_edge_mask = self._make_inter_potential_edge_mask(
            descriptor_atype,
            descriptor_real_atom,
            edge_index,
            edge_mask,
        )

        # === Step 2. Descriptor forward ===
        # ``extended_atype`` spans the extended region on the parallel path and
        # reduces to ``atype`` (owned atoms) on the single-domain path; the
        # descriptor returns the per-owner descriptor ``(nf, nloc, channels)``
        # either way. ``comm_dict`` (possibly ``None``) and ``nloc`` are
        # forwarded unconditionally -- ``forward_with_edges`` ignores ``nloc``
        # without ``comm_dict``, and ``extended_coord`` only supplies the device.
        fitting_net = self.atomic_model.fitting_net
        with nvtx_range("SeZM/descriptor"):
            descriptor, _, vacuum = descriptor_model.forward_with_edges(
                extended_coord=coord,
                extended_atype=descriptor_atype,
                edge_index=edge_index,
                edge_vec=edge_vec,
                edge_mask=edge_mask,
                charge_spin=charge_spin,
                spin=spin,
                comm_dict=comm_dict,
                nloc=nloc,
                vacuum_conditions=self.atomic_model.vacuum_conditions()
                if fitting_net.needs_vacuum_descriptor()
                else None,
            )

        # === Step 3. Fitting net ===
        # The same fitting forward serves both modes; ``embedding_only`` only asks
        # it to also return the last hidden activation.
        with nvtx_range("SeZM/fitting_net"):
            fit_ret = fitting_net(
                descriptor,
                atype,
                fparam=fparam,
                aparam=aparam,
                vacuum_descriptor=vacuum,
                return_atomic_feature=embedding_only,
            )

        # === Embedding short circuit ===
        # The embedding path returns three plain forward outputs: the per-atom
        # descriptor, the per-atom last hidden activation, and the
        # structure-level pooled feature (the masked atom-sum of the last hidden
        # activation).  All force/virial autograd below is skipped; the outputs
        # stay in native precision and are cast to float32 by the DeepEval
        # embedding API.
        if embedding_only:
            atomic_feature = fit_ret["atomic_feature"]
            structural_feature = (
                atomic_feature * atom_mask[:, :, None].to(atomic_feature.dtype)
            ).sum(dim=1)
            # The per-atom outputs are zeroed on the phantom rows alone, so
            # that a padded batch reports nothing for a slot holding no atom.
            # Excluded atoms, which ``atom_mask`` also covers, keep their
            # per-atom embeddings and are dropped from the pooled sum only.
            real = real_atom[:, :, None]
            return {
                "descriptor": descriptor * real.to(descriptor.dtype),
                "atomic_feature": atomic_feature * real.to(atomic_feature.dtype),
                "structural_feature": structural_feature,
            }

        # === Step 3b. Output statistics ===
        with nvtx_range("SeZM/apply_out_stat"):
            fit_ret = self.atomic_model.apply_out_stat(fit_ret, atype)

        # === Step 4. Inject analytical pair potential (edge form) ===
        # ZBL is evaluated from ``edge_vec`` (the autograd leaf) so its force
        # and virial flow through the same edge backward as the learned energy.
        if self.inter_potential is not None and "energy" in fit_ret:
            fit_ret["energy"] = fit_ret["energy"] + self.inter_potential(
                edge_vec=edge_vec,
                edge_index=edge_index,
                atype_flat=descriptor_atype.reshape(-1),
                edge_mask=inter_potential_edge_mask,
                n_node=nf * nloc,
            ).view(nf, nloc, 1)

        # === Step 4.5. Optional long-range correction (no-op without a module) ===
        # Runs before ``edge_energy_deriv`` so the reciprocal energy is part of
        # the energy the edge backward differentiates; the charge response
        # therefore rides the same backward as the short-range force.
        fit_ret, lr_ctx = self._apply_long_range_correction(
            fit_ret,
            descriptor,
            atype,
            coord,
            atom_mask,
            nloc,
            box,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            comm_dict=comm_dict,
        )

        # === Step 5. Apply atom mask to the complete physical output ===
        for key in fit_ret:
            out_shape = fit_ret[key].shape
            flat_dim = 1
            for axis_size in out_shape[2:]:
                flat_dim *= axis_size
            fit_ret[key] = (
                fit_ret[key].reshape([out_shape[0], out_shape[1], flat_dim])
                * atom_mask[:, :, None]
            ).view(out_shape)
        fit_ret["mask"] = atom_mask

        if atomic_output_only:
            return fit_ret

        if not conservative:
            return fit_output_to_model_output(
                fit_ret,
                self.atomic_output_def(),
                coord,
                create_graph=False,
                mask=fit_ret["mask"],
            )

        # === Step 6. Force / virial via edge-force scatter ===
        # A single ``autograd.grad(energy, edge_vec)`` inside
        # ``edge_energy_deriv`` produces force, global virial and per-atom
        # virial together as per-ghost extended tensors for the downstream
        # ``communicate_extended_output`` / lower-interface contract.
        # ``create_graph=self.training`` keeps the first-derivative graph alive
        # so the optimiser's backward can reach the parameters through
        # ``d^2 E / (d edge dtheta)`` during force-loss training.
        energy_atom = fit_ret["energy"]
        energy_redu = torch.sum(
            energy_atom.to(env.GLOBAL_PT_ENER_FLOAT_PRECISION), dim=1
        )
        energy_derv_r, energy_derv_c, energy_derv_c_redu, energy_derv_r_mag = (
            edge_energy_deriv(
                energy_redu,
                edge_vec,
                edge_scatter_index,
                edge_mask,
                nf,
                nscatter,
                create_graph=self.training,
                spin_leaf=spin,
            )
        )
        model_ret = {
            "energy": energy_atom,
            "energy_redu": energy_redu,
            "energy_derv_r": energy_derv_r,
            "energy_derv_c": energy_derv_c,
            "energy_derv_c_redu": energy_derv_c_redu,
            "mask": fit_ret["mask"],
        }
        if energy_derv_r_mag is not None:
            model_ret["energy_derv_r_mag"] = energy_derv_r_mag
        if lr_ctx is not None:
            model_ret = self._apply_long_range_derivatives(model_ret, lr_ctx)
        return model_ret

    def core_compute_dens(
        self,
        extended_coord: torch.Tensor,
        extended_atype: torch.Tensor,
        nlist: torch.Tensor,
        mapping: torch.Tensor | None = None,
        *,
        force_input: torch.Tensor,
        noise_mask: torch.Tensor,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        charge_spin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Compute SeZM ``dens`` energy/direct-force tensors from extended inputs.

        Parameters
        ----------
        extended_coord
            Extended coordinates with shape (nf, nall, 3).
        extended_atype
            Extended atom types with shape (nf, nall).
        nlist
            Neighbor list with shape (nf, nloc, nsel).
        mapping
            Extended-to-local mapping with shape (nf, nall), or ``None``.
        force_input
            Atom-wise force input tensor with shape ``(nf, nloc, 3)``.
        noise_mask
            Atom-wise corruption mask with shape ``(nf, nloc)``.
        fparam
            Frame parameters with shape ``(nf, ndf)``, or ``None``.
        aparam
            Atomic parameters with shape ``(nf, nloc, nda)``, or ``None``.
        charge_spin
            Frame-level charge and spin conditions with shape `(nf, 2)`.

        Returns
        -------
        torch.Tensor
            Concatenated local tensor with shape ``(nf, nloc, 7)`` and layout
            ``[atom_energy_norm | clean_dforce_norm | denoising_dforce_norm]``.
        """
        if self.inter_potential is not None:
            raise NotImplementedError(
                "SeZM `dens` path does not support analytical bridging potentials."
            )

        nlist = self.format_nlist(
            extended_coord,
            extended_atype,
            nlist,
            extra_nlist_sort=self.need_sorted_nlist_for_lower(),
        )
        _, nloc, _ = nlist.shape
        atype = extended_atype[:, :nloc]
        descriptor_model = self.atomic_model.descriptor

        # === Step 1. Build compact sparse edges ===
        edge_index, edge_vec, edge_mask, _ = self.build_edge_list_from_nlist(
            extended_coord=extended_coord,
            nlist=nlist,
            mapping=mapping,
        )

        # === Step 2. Force embedding ===
        dens_fitting = self.atomic_model.get_dens_fitting_net()
        force_embedding = dens_fitting.build_force_embedding(
            force_input,
            noise_mask=noise_mask,
        )

        # === Step 3. Descriptor forward with force embedding ===
        with nvtx_range("SeZM/descriptor_dens"):
            descriptor, latent, vacuum = descriptor_model.forward_with_edges(
                extended_coord=extended_coord[:, :nloc, :],
                extended_atype=atype,
                edge_index=edge_index,
                edge_vec=edge_vec,
                edge_mask=edge_mask,
                force_embedding=force_embedding,
                charge_spin=charge_spin,
                vacuum_conditions=self.atomic_model.vacuum_conditions()
                if dens_fitting.needs_vacuum_descriptor()
                else None,
            )

        # === Step 4. Dens fitting net ===
        with nvtx_range("SeZM/dens_fitting_net"):
            fit_ret = dens_fitting(
                descriptor,
                latent,
                atype,
                noise_mask=noise_mask,
                fparam=fparam,
                aparam=aparam,
                vacuum_descriptor=vacuum,
                return_components=True,
            )
        return torch.cat(
            [
                fit_ret["energy"],
                fit_ret["clean_dforce"],
                fit_ret["denoising_dforce"],
            ],
            dim=-1,
        )

    def forward_lower(
        self,
        coord: Float[Tensor, "nf nscatter_x3"] | Float[Tensor, "nf nscatter 3"],
        atype: Int[Tensor, "nf nloc"],
        edge_index: Int[Tensor, "two nedge"],
        edge_vec: Float[Tensor, "nedge 3"],
        edge_scatter_index: Int[Tensor, "two nedge"],
        edge_mask: torch.Tensor,
        fparam: Float[Tensor, "nf ndf"] | None = None,
        aparam: Float[Tensor, "nf nloc nda"] | None = None,
        do_atomic_virial: bool = False,
        comm_dict: dict[str, torch.Tensor] | None = None,
        charge_spin: torch.Tensor | None = None,
        extended_atype: Int[Tensor, "nf nall"] | None = None,
        box: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Lower-level public forward using the compact-edge contract.

        Parameters
        ----------
        coord
            Coordinates defining the force-scatter domain with shape
            ``(nf, nscatter*3)`` or ``(nf, nscatter, 3)`` in Å.
        atype
            Local atom types with shape (nf, nloc).
        edge_index
            Message-passing edge indices in flattened local-atom space.
        edge_vec
            Edge displacement vectors in Å.
        edge_scatter_index
            Force-scatter edge indices in flattened extended-atom space.
        edge_mask
            Boolean edge-validity mask aligned with `edge_index`.
        fparam
            Frame parameters with shape (nf, ndf) or None.
        aparam
            Atomic parameters with shape (nf, nall, nda) or None.
        do_atomic_virial
            Whether to compute atomic virial.
        comm_dict
            Communication dict forwarded to `forward_common_lower()`. When
            present, selects the parallel (LAMMPS multi-rank) path.
        charge_spin
            Frame-level charge and spin conditions with shape `(nf, 2)`.
        extended_atype
            Extended atom types with shape (nf, nall). Required on the parallel
            path so ghost atom types can be embedded; ignored otherwise.

        Returns
        -------
        dict[str, torch.Tensor]
            Lower-interface outputs. Always includes:
            - `atom_energy`: atomic energy on local atoms with shape (nf, nloc, 1)
            - `energy`: reduced energy with shape (nf, 1)
            It additionally includes:
            - `extended_force`: force on extended coordinates with shape (nf, nall, 3)
              when `self.do_grad_r("energy")` is true
            - `dforce`: fitting-net direct force output when energy is not coordinate differentiable
            - `virial`: reduced virial with shape (nf, 9) when `self.do_grad_c("energy")` is true
            - `extended_virial`: per-extended-atom virial with shape (nf, nall, 9)
              only when both `self.do_grad_c("energy")` and `do_atomic_virial` are true
        """
        if self.get_active_mode() == "dens":
            raise NotImplementedError(
                "SeZM `forward_lower` only supports the conservative `ener` mode."
            )
        model_ret = self.forward_common_lower(
            coord,
            atype,
            edge_index,
            edge_vec,
            edge_scatter_index,
            edge_mask,
            fparam=fparam,
            aparam=aparam,
            comm_dict=comm_dict,
            extended_atype=extended_atype,
            charge_spin=charge_spin,
            box=box,
        )
        model_predict: dict[str, torch.Tensor] = {}

        # === Step 1. Energy ===
        model_predict["atom_energy"] = model_ret["energy"]
        model_predict["energy"] = model_ret["energy_redu"]

        # === Step 2. Force (independent branch) ===
        if self.do_grad_r("energy"):
            model_predict["extended_force"] = rearrange(
                model_ret["energy_derv_r"],
                "nf nall 1 three -> nf nall three",
                three=3,
            )
        else:
            assert model_ret["dforce"] is not None
            model_predict["dforce"] = model_ret["dforce"]

        # === Step 3. Virial ===
        if self.do_grad_c("energy"):
            model_predict["virial"] = rearrange(
                model_ret["energy_derv_c_redu"], "nf 1 nine -> nf nine", nine=9
            )
            if do_atomic_virial:
                model_predict["extended_virial"] = rearrange(
                    model_ret["energy_derv_c"],
                    "nf nall 1 nine -> nf nall nine",
                    nine=9,
                )
        return model_predict

    # =========================================================================
    # Compile Utilities
    # =========================================================================

    def trace_and_compile(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        edge_index: torch.Tensor,
        edge_vec: torch.Tensor,
        edge_scatter_index: torch.Tensor,
        edge_mask: torch.Tensor,
        fp: torch.Tensor,
        ap: torch.Tensor,
        charge_spin: torch.Tensor,
        box: torch.Tensor | None = None,
        spin: torch.Tensor | None = None,
        embedding_only: bool = False,
    ) -> None:
        """Trace ``core_compute()`` with ``make_fx`` and cache the compiled callable.

        The full flow is: wrap ``core_compute`` in a tensor-only
        ``compute_fn`` that also owns the coordinate grad-endpoint, trace
        it with ``make_fx(tracing_mode="symbolic")`` so all shape axes
        become sympy symbols, strip autograd-inserted detach chains in
        training mode, rebuild the FX graph to flush stale linked-list
        pointers, and finally hand the clean ``GraphModule`` to
        ``torch.compile(backend="inductor", dynamic=True)``.  The
        compiled callable is stored outside the ``nn.Module`` tree so
        FSDP/DDP cannot see or shard its duplicated parameters.
        """
        check_compile_torch_version()

        mode = "train" if self.training else "eval"
        _compile_t0 = time.perf_counter()

        # --- Check module-level shared cache first ---
        # Tasks sharing the same descriptor+fitting structure (after share_params)
        # should share one compiled graph.  If a sibling task already compiled,
        # populate this instance's per-instance caches and return immediately.
        structure_key = _sezm_structure_key(self)
        cache_key = bool(self.training)
        full_cache_key = (*structure_key, cache_key)
        if not embedding_only and full_cache_key in _SEZM_COMPILE_CACHE:
            self.compiled_core_compute_cache[cache_key] = _SEZM_COMPILE_CACHE[
                full_cache_key
            ]
            self._task_buf_order_cache[cache_key] = _SEZM_TASK_BUF_ORDER[structure_key]
            log.debug(
                "SeZM: reusing shared compiled graph (mode=%s)",
                mode,
            )
            return

        log.info(
            "SeZM: start tracing and compiling (mode=%s)",
            mode,
            extra={"rank_scope": "all"},
        )

        # Promote the per-task buffers (see ``get_task_buffer_names``) to
        # explicit graph inputs so one compiled graph serves the whole task
        # group regardless of their per-task values.
        task_buf_names = get_task_buffer_names(self)
        task_buf_vals_trace = get_task_buffer_values(self, task_buf_names)

        # Resolve module references once for the buffer-patching closures.
        _am_patch = self.atomic_model
        _fitting_patch = _am_patch.fitting_net

        def _patch_task_bufs(
            vals: tuple[torch.Tensor, ...],
        ) -> dict[str, torch.Tensor]:
            """Temporarily replace task-local buffers with FX proxy tensors.

            Executed at trace time inside compute_fn.  make_fx records the
            proxy tensors as placeholder nodes, so the compiled graph reads them
            as live inputs rather than baked-in constants.  The ``finally``
            block in compute_fn always calls ``_restore_task_bufs`` to leave
            the model in its original state after tracing.
            """
            if len(vals) != len(task_buf_names):
                raise ValueError(
                    "SeZM task-buffer placeholder count mismatch: "
                    f"expected {len(task_buf_names)}, got {len(vals)}"
                )
            saved: dict[str, torch.Tensor] = {}
            try:
                for name, val in zip(task_buf_names, vals):
                    if name.startswith(AM_PREFIX):
                        actual = name[len(AM_PREFIX) :]
                        saved[name] = _am_patch._buffers[actual]
                        _am_patch._buffers[actual] = val
                    elif name.startswith(FIT_PREFIX):
                        actual = name[len(FIT_PREFIX) :]
                        saved[name] = _fitting_patch._buffers[actual]
                        _fitting_patch._buffers[actual] = val
            except Exception:
                _restore_task_bufs(saved)
                raise
            return saved

        def _restore_task_bufs(
            saved: dict[str, torch.Tensor],
        ) -> None:
            """Restore original task-local buffers after tracing."""
            for name, orig in saved.items():
                if name.startswith(AM_PREFIX):
                    actual = name[len(AM_PREFIX) :]
                    _am_patch._buffers[actual] = orig
                elif name.startswith(FIT_PREFIX):
                    actual = name[len(FIT_PREFIX) :]
                    _fitting_patch._buffers[actual] = orig

        def _prepare_coord_for_trace(coord: torch.Tensor) -> torch.Tensor:
            """Detach the trace input coordinates from any upstream graph.

            The force-autograd endpoint is the per-edge ``edge_vec`` leaf
            created inside ``core_compute`` (edge-force scatter), so the
            coordinates themselves do not carry a grad endpoint.  ``detach()``
            severs any upstream graph from the trace inputs; the inner
            ``autograd.grad(energy, edge_vec)`` then differentiates against a
            graph of known shape and ownership rooted at ``edge_vec`` -- the
            precondition for make_fx to capture dE/d(edge) as ordinary FX
            nodes -- while keeping the coordinate gather out of the AD region.
            """
            return coord.detach()

        # NOTE: compute_fn accepts *task_buf_vals after the fixed tensor args.
        # make_fx treats each element as a separate placeholder so the compiled
        # graph reads them as live inputs every call — not baked-in constants.
        # The buffer-patching trick: at trace time the proxy tensors are written
        # into _buffers so downstream code (apply_out_stat, fitting_net.forward)
        # reads the proxies and the ops are recorded in the FX graph. The
        # finally block restores original state unconditionally.
        if spin is not None:

            def compute_fn(  # type: ignore[misc]
                coord: torch.Tensor,
                atype: torch.Tensor,
                edge_index: torch.Tensor,
                edge_vec: torch.Tensor,
                edge_scatter_index: torch.Tensor,
                edge_mask: torch.Tensor,
                fp: torch.Tensor,
                ap: torch.Tensor,
                charge_spin: torch.Tensor,
                box: torch.Tensor,
                spin: torch.Tensor,
                *task_buf_vals: torch.Tensor,
            ) -> dict[str, torch.Tensor]:
                # NOTE: Native spin adds the per-atom spin as a second autograd
                # endpoint inside ``core_compute``; ``make_fx`` unfolds the same
                # single ``autograd.grad(energy, [edge_vec, spin])`` it already
                # captures for the edge-vector force, so the magnetic force is
                # produced by the compiled graph with no extra backward.
                _saved = _patch_task_bufs(task_buf_vals)
                try:
                    return self.core_compute(
                        _prepare_coord_for_trace(coord),
                        atype,
                        edge_index,
                        edge_vec,
                        edge_scatter_index,
                        edge_mask,
                        box=box,
                        fparam=fp,
                        aparam=ap,
                        charge_spin=charge_spin,
                        spin=spin,
                        embedding_only=embedding_only,
                    )
                finally:
                    _restore_task_bufs(_saved)

        else:

            def compute_fn(
                coord: torch.Tensor,
                atype: torch.Tensor,
                edge_index: torch.Tensor,
                edge_vec: torch.Tensor,
                edge_scatter_index: torch.Tensor,
                edge_mask: torch.Tensor,
                fp: torch.Tensor,
                ap: torch.Tensor,
                charge_spin: torch.Tensor,
                box: torch.Tensor,
                *task_buf_vals: torch.Tensor,
            ) -> dict[str, torch.Tensor]:
                _saved = _patch_task_bufs(task_buf_vals)
                try:
                    return self.core_compute(
                        _prepare_coord_for_trace(coord),
                        atype,
                        edge_index,
                        edge_vec,
                        edge_scatter_index,
                        edge_mask,
                        box=box,
                        fparam=fp,
                        aparam=ap,
                        charge_spin=charge_spin,
                        embedding_only=embedding_only,
                    )
                finally:
                    _restore_task_bufs(_saved)

        # Trace dims are pairwise-distinct primes >= 5 so ``make_fx`` neither
        # unifies two axes onto one symbol (duck-shape) nor specializes an axis
        # on a literal; ``next_safe_prime`` documents why.  The forbidden set
        # adds the model-contracted dims (fparam / aparam widths,
        # charge_spin) and the promoted task-buffer dims so the chosen primes
        # never collide with them.
        _forbidden: set[int] = {1, 2, 3, 9}
        for _tbv in task_buf_vals_trace:
            for _d in _tbv.shape:
                if _d > 1:
                    _forbidden.add(int(_d))
        # Model-contracted dims kept at their real values.  Add them to the
        # forbidden set so free symbolic axes do not collide.
        _dim_fp = int(fp.shape[1])
        _dim_ap = int(ap.shape[2])
        _dim_cs = int(charge_spin.shape[1])
        for _d in (_dim_fp, _dim_ap, _dim_cs):
            if _d > 1:
                _forbidden.add(_d)
        # Pick distinct primes for free axes. ``nscatter`` may be larger than
        # ``nloc`` for LAMMPS ghost domains, so keep it separately symbolic.
        trace_nf = next_safe_prime(5, _forbidden)
        _forbidden.add(trace_nf)
        trace_nloc = next_safe_prime(trace_nf + 1, _forbidden)
        _forbidden.add(trace_nloc)
        trace_nscatter = next_safe_prime(trace_nloc + 1, _forbidden)
        _forbidden.add(trace_nscatter)
        trace_nedge = next_safe_prime(trace_nscatter + 1, _forbidden)

        # Build trace inputs by padding/trimming real-data tensors into the
        # chosen prime shapes; ``trace_pad_dim`` documents how index-bearing
        # tensors keep valid values.
        coord_for_trace = trace_pad_dim(coord[:1], 0, trace_nf)
        coord_for_trace = trace_pad_dim(coord_for_trace, 1, trace_nscatter)
        atype_for_trace = trace_pad_dim(atype[:1], 0, trace_nf)
        atype_for_trace = trace_pad_dim(atype_for_trace, 1, trace_nloc)
        edge_index_for_trace = trace_pad_dim(edge_index, 1, trace_nedge)
        edge_index_for_trace = torch.clamp(
            edge_index_for_trace,
            min=0,
            max=trace_nf * trace_nloc - 1,
        )
        edge_scatter_for_trace = trace_pad_dim(edge_scatter_index, 1, trace_nedge)
        edge_scatter_for_trace = torch.clamp(
            edge_scatter_for_trace,
            min=0,
            max=trace_nf * trace_nscatter - 1,
        )
        edge_vec_for_trace = trace_pad_dim(edge_vec, 0, trace_nedge)
        edge_mask_for_trace = trace_pad_dim(edge_mask, 0, trace_nedge)
        fp_for_trace = trace_pad_dim(fp[:1], 0, trace_nf)
        ap_for_trace = trace_pad_dim(ap[:1], 0, trace_nf)
        ap_for_trace = trace_pad_dim(ap_for_trace, 1, trace_nloc)
        charge_spin_for_trace = trace_pad_dim(charge_spin[:1], 0, trace_nf)
        box_for_trace = (
            trace_pad_dim(box[:1], 0, trace_nf)
            if box is not None
            else torch.zeros((trace_nf, 3, 3), dtype=coord.dtype, device=coord.device)
        )

        trace_args = [
            coord_for_trace,
            atype_for_trace,
            edge_index_for_trace,
            edge_vec_for_trace,
            edge_scatter_for_trace,
            edge_mask_for_trace,
            fp_for_trace,
            ap_for_trace,
            charge_spin_for_trace,
            box_for_trace,
        ]
        if spin is not None:
            spin_for_trace = trace_pad_dim(spin[:1], 0, trace_nf)
            spin_for_trace = trace_pad_dim(spin_for_trace, 1, trace_nloc)
            trace_args.append(spin_for_trace)
        # Append task-buffer values last so they map to the *task_buf_vals
        # varargs in compute_fn.  Their shapes are static (they don't vary
        # batch-to-batch), so passing the actual tensors is correct; make_fx
        # will create one placeholder per element.
        trace_args.extend(task_buf_vals_trace)

        # NOTE: Decompose ``silu_backward`` and ``sgn`` into primitive ops so
        # the first-derivative graph stays twice differentiable without
        # specializing symbolic shapes (see ``build_make_fx_decompositions``).
        decomp_table = build_make_fx_decompositions()

        # NOTE: ``tracing_mode="symbolic"`` makes every shape a sympy
        # symbol so the compiled graph can later accept any
        # (nframes, nall, n_edges, ...) at runtime.
        # ``_allow_non_fake_inputs=True`` lets us feed real tensors to
        # the trace -- the edge compactor contains data-dependent ops
        # (``torch.nonzero``, ``index_select``) that cannot execute on
        # FakeTensors, so we need concrete values to resolve their
        # control flow exactly once; shapes become symbolic immediately
        # afterwards.
        # Eval lowers this make_fx graph verbatim through AOTAutograd, reusing
        # the traced placeholders' symbolic shapes; any duck-shape symbol
        # collision is therefore baked into the inference artifact. Disable
        # duck-shaping for the eval trace so every size and stride receives an
        # independent symbol -- a first frame whose ``nloc`` equals a trace axis
        # size (e.g. the edge count) can then never unify an unrelated axis onto
        # that symbol. Training re-derives its symbols through Dynamo from real
        # contiguous inputs, so it keeps the default duck-shaped behavior.
        from torch.fx.experimental import _config as fx_experimental_config

        saved_use_duck_shape = fx_experimental_config.use_duck_shape
        if mode == "eval":
            fx_experimental_config.use_duck_shape = False
        try:
            traced = make_fx(
                compute_fn,
                tracing_mode="symbolic",
                _allow_non_fake_inputs=True,
                decomposition_table=decomp_table,
            )(*trace_args)
        finally:
            fx_experimental_config.use_duck_shape = saved_use_duck_shape

        if self.training:
            # Only the training trace runs with ``create_graph=True``, so only
            # it carries the autograd-inserted detach chains that the FX repair
            # targets; ``strip_saved_tensor_detach`` and ``rebuild_graph_module``
            # document why each step is required.
            #
            # Eval/inference must not take this path: ``create_graph=False``
            # inserts no detach chains to strip, and the eval graph carries
            # data-dependent ``nonzero`` sizes from sparse edge compaction whose
            # unbacked symbols fail Dynamo's shape-guard generation once the
            # graph is copied.  The original eval GraphModule is kept so Inductor
            # sees the traced metadata it needs.
            strip_saved_tensor_detach(traced)
            traced = rebuild_graph_module(traced)

        # The conservative Inductor option set that keeps the dynamic edge
        # graph lowerable is centralised in ``deepmd.pt.utils.compile_compat``;
        # subclasses may augment it via ``_inductor_compile_options``.  The
        # inference lowering additionally disables the peak-memory reordering
        # pass, whose cost model is blind to the hint-less edge symbols of the
        # ``make_fx`` graph (see ``build_inductor_compile_options``).
        compile_options = self._inductor_compile_options(inference=not self.training)

        # NOTE: Store the compiled callable inside the plain-``dict``
        # cache ``compiled_core_compute_cache``.  The dict itself was installed
        # via ``object.__setattr__`` at __init__ time so that
        # ``nn.Module.__setattr__`` never saw any of this; mutating the
        # dict in place afterwards keeps the compile wrappers hidden
        # from parameter discovery (FSDP2/DDP would otherwise shard or
        # synchronise the wrapper's duplicated flat parameter views and
        # silently corrupt training).  The cache is keyed on
        # ``training`` so that distinct graph topologies
        # coexist without evicting each other on every ``model.eval()`` /
        # ``model.train()`` switch.
        # NOTE: ``dynamic=True`` emits a single kernel per traced
        # shape symbol, so changes in ``nframes``, ``nall`` or edge
        # count do not trigger recompiles; and the option dict above
        # disables every Inductor/Triton feature that has ever
        # interacted badly with ``make_fx`` + double backward in
        # this project.
        if self.training:
            compiled = torch.compile(
                traced,
                backend="inductor",
                dynamic=True,
                options=compile_options,
            )
        else:
            # NOTE 13: Eval lowers the symbolic make_fx graph through
            # AOTAutograd's inference path rather than torch.compile.  Re-tracing
            # with Dynamo re-runs shape-guard production, which on the
            # forward-only graph leaves an intermediate view's extended-atom
            # (nall) axis without an input source and aborts ("sources must not
            # be empty for symbol s...").  AOTAutograd skips Dynamo but still
            # functionalizes the graph, letting Inductor reuse buffers (a plain
            # torch._inductor.compile does not, at ~3x peak memory).  no_grad
            # selects the forward-only partition; the fake placeholder values
            # keep the lowering dynamic.
            from torch._functorch.aot_autograd import (
                aot_module_simplified,
            )
            from torch._inductor import config as _ind_cfg
            from torch._inductor.compile_fx import (
                compile_fx_inner,
            )
            from torch._inductor.decomposition import (
                select_decomp_table,
            )

            example_inputs = [
                node.meta["val"]
                for node in traced.graph.nodes
                if node.op == "placeholder"
            ]

            # AOTAutograd's flat-output contract rejects the dict that
            # ``core_compute`` returns.  Rewrite the graph's output to a tuple
            # of the dict values, remember the keys, and re-pack the dict around
            # the compiled callable.  Insertion order makes keys and values line
            # up.
            _output_node = next(
                node for node in reversed(traced.graph.nodes) if node.op == "output"
            )
            _out_struct = _output_node.args[0]
            if isinstance(_out_struct, dict):
                _out_keys: list[str] | None = list(_out_struct.keys())
                _output_node.args = (tuple(_out_struct.values()),)
                traced.recompile()
            else:
                _out_keys = None

            def _inductor_inference_compiler(
                fx_gm: torch.fx.GraphModule, fx_inputs: list[Any]
            ) -> Any:
                # This callback lowers the forward-only AOTAutograd inference
                # graph (the eval branch below owns it; training compiles
                # through the separate torch.compile branch above).
                # ``compile_options`` already includes ``triton.max_tiles=1``
                # from ``build_inductor_compile_options``.
                with _ind_cfg.patch(compile_options):
                    return compile_fx_inner(fx_gm, fx_inputs, is_inference=True)

            # select_decomp_table keeps the decomposition set aligned with
            # Inductor's fallback set (a mismatch raises an aten._to_copy
            # decomp/fallback clash).  The torch.device context pins the model's
            # device: AOTAutograd's PhiloxStateTracker allocates an RNG-state
            # tensor without an explicit device, which otherwise lands on a
            # stray default device and raises "invalid device ordinal".
            with torch.no_grad(), torch.device(coord.device):
                _compiled_flat = aot_module_simplified(
                    traced,
                    example_inputs,
                    fw_compiler=_inductor_inference_compiler,
                    inference_compiler=_inductor_inference_compiler,
                    decompositions=select_decomp_table(),
                )

            if _out_keys is None:
                compiled = _compiled_flat
            else:
                _keys = _out_keys

                def compiled(*args: Any, _fn: Any = _compiled_flat) -> dict[str, Any]:
                    return dict(zip(_keys, _fn(*args)))

        # The embedding graph is eval-only with a single slot (cache key
        # ``None``) and is not shared across tasks.  It reuses the pending-compile
        # timer so its compile time is logged after the first compiled call,
        # robust whether the AOT lowering is eager or lazy.
        if embedding_only:
            object.__setattr__(self, "compiled_embedding", compiled)
            object.__setattr__(self, "_embedding_task_buf_order", task_buf_names)
            self._core_compute_pending_compile_t0 = _compile_t0
            self._core_compute_pending_compile_key = None
            return

        # Populate both per-instance and module-level shared caches.
        # The shared cache (_SEZM_COMPILE_CACHE) lets a second task with the
        # same structure key skip re-tracing and re-compiling entirely.
        self.compiled_core_compute_cache[cache_key] = compiled
        self._task_buf_order_cache[cache_key] = task_buf_names
        _SEZM_COMPILE_CACHE[full_cache_key] = compiled
        _SEZM_TASK_BUF_ORDER[structure_key] = task_buf_names
        # NOTE: No dist.barrier() here.
        # The barrier premise is that all ranks reach trace_and_compile
        # simultaneously.  That is FALSE in several trainer code paths:
        #
        # 1. compute_or_load_stat (training.py:417) runs on rank 0 only.
        #    Rank 0 compiles → calls barrier → the other N-1 ranks are not
        #    inside trace_and_compile at that moment → deadlock.
        #
        # 2. Validation at disp_freq is rank-0-only inside the rank guard;
        #    if DP_COMPILE_INFER is set, same deadlock.
        #
        # Instead we rely on compilation being symmetric during the DDP
        # training loop itself: all ranks pick the same task per step (same
        # random seed), so they all hit trace_and_compile for the same task
        # at the same step.  The compile-time gap between ranks is on the
        # order of seconds while the NCCL default timeout is 30 minutes,
        # so no barrier is necessary for the training-loop case.
        # torch.compile is lazy; the "finished" log is emitted after the
        # first call triggers Inductor lowering (see forward_common).
        # ``pending_key`` pairs with ``pending_t0`` so the log is only
        # printed once, by the forward that actually triggers lowering
        # for *this* cache slot -- other slots may still be pending.
        self._core_compute_pending_compile_t0 = _compile_t0
        self._core_compute_pending_compile_key = cache_key

    def compile_dens(self) -> None:
        """Compile the direct-force `dens` path."""
        check_compile_torch_version()
        from torch._inductor import config as inductor_config

        log.info("SeZM: start compiling dens path", extra={"rank_scope": "all"})
        _compile_t0 = time.perf_counter()

        inductor_config.max_autotune_report_choices_stats = False
        inductor_config.autotune_num_choices_displayed = 0
        compile_options = self._inductor_compile_options(inference=not self.training)

        object.__setattr__(
            self,
            "compiled_dens_compute",
            torch.compile(
                self.core_compute_dens,
                backend="inductor",
                dynamic=True,
                options=compile_options,
            ),
        )
        self._dens_compiled = True
        # torch.compile is lazy; the "finished" log is emitted after the
        # first call triggers Inductor lowering (see forward_common).
        self._dens_pending_compile_t0 = _compile_t0

    def should_use_compile(self) -> bool:
        """Return whether the current forward should use the compile path."""
        if self.training:
            return self.use_compile
        return bool(self._env_use_compile_infer)

    def _inductor_compile_options(self, *, inference: bool = False) -> dict[str, Any]:
        """Return the Inductor lowering options for this model's compiled core.

        Subclasses may override this to augment the shared option set from
        :func:`build_inductor_compile_options` with model-specific entries.
        """
        return build_inductor_compile_options(inference=inference)

    # =========================================================================
    # Export Utilities
    # =========================================================================

    def trace_lower_exportable(
        self,
        fn: Any,
        *sample_inputs: torch.Tensor | None,
    ) -> torch.nn.Module:
        """Trace a lower-interface closure into an exportable FX graph."""
        check_compile_torch_version()

        traced = make_fx(
            fn,
            tracing_mode="symbolic",
            _allow_non_fake_inputs=True,
            decomposition_table=build_make_fx_decompositions(),
        )(*sample_inputs)
        # make_fx can lower a reshape to an unsound aten.view when the fake
        # stride diverges from the eager stride; relax views back to reshapes.
        relax_views_to_reshapes(traced)
        return traced

    def forward_common_lower_exportable(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        edge_index: torch.Tensor,
        edge_vec: torch.Tensor,
        edge_scatter_index: torch.Tensor,
        edge_mask: torch.Tensor,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        charge_spin: torch.Tensor | None = None,
    ) -> torch.nn.Module:
        """Trace ``forward_common_lower`` into an exportable FX ``GraphModule``.

        ``make_fx`` unfolds the inner ``autograd.grad(energy, edge_vec)``
        that ``edge_energy_deriv`` performs for force and virial, so
        the returned module can be handed to :func:`torch.export.export`
        directly.  ``silu_backward`` is decomposed to primitive ops so
        Inductor never sees an opaque higher-order derivative — the same
        decomposition the training compile path uses.

        Only the conservative ``ener`` mode is supported: ``dens``
        emits a direct-force tensor that has no ``DeepPotPTExpt`` consumer.
        """
        if self.get_active_mode() == "dens":
            raise NotImplementedError(
                "SeZM export supports only the conservative `ener` path."
            )

        model = self

        def lower_fn(
            coord_: torch.Tensor,
            atype_: torch.Tensor,
            edge_index_: torch.Tensor,
            edge_vec_: torch.Tensor,
            edge_scatter_index_: torch.Tensor,
            edge_mask_: torch.Tensor,
            fparam_: torch.Tensor | None,
            aparam_: torch.Tensor | None,
            charge_spin_: torch.Tensor | None,
        ) -> dict[str, torch.Tensor]:
            # Detach INSIDE the traced closure so the exported graph never
            # captures the upstream LAMMPS tensor.  The force-autograd
            # endpoint is the per-edge ``edge_vec`` leaf created inside
            # ``core_compute`` (edge-force scatter), so the coordinates carry
            # no grad endpoint here.
            coord_ = coord_.detach()
            edge_vec_ = edge_vec_.detach()
            return model.forward_common_lower(
                coord_,
                atype_,
                edge_index_,
                edge_vec_,
                edge_scatter_index_,
                edge_mask_,
                fparam=fparam_,
                aparam=aparam_,
                charge_spin=charge_spin_,
                # Export tracing must capture the eager lower graph itself.  The
                # runtime compile cache is a deployment optimisation around that
                # graph and must not be entered while make_fx is tracing it.
                use_compile=False,
            )

        def fn(
            coord_: torch.Tensor,
            atype_: torch.Tensor,
            edge_index_: torch.Tensor,
            edge_vec_: torch.Tensor,
            edge_scatter_index_: torch.Tensor,
            edge_mask_: torch.Tensor,
            fparam_: torch.Tensor | None,
            aparam_: torch.Tensor | None,
            charge_spin_: torch.Tensor | None,
        ) -> dict[str, torch.Tensor]:
            return lower_fn(
                coord_,
                atype_,
                edge_index_,
                edge_vec_,
                edge_scatter_index_,
                edge_mask_,
                fparam_,
                aparam_,
                charge_spin_,
            )

        if self.get_dim_chg_spin() > 0:
            charge_spin = self.convert_charge_spin(
                charge_spin,
                nf=atype.shape[0],
                dtype=coord.dtype,
                device=coord.device,
            )
        # Always include the charge_spin slot (possibly None) so the traced
        # module's forward signature matches the freeze pipeline
        # passes at runtime, regardless of whether the model is conditioned.
        trace_inputs = (
            coord,
            atype,
            edge_index,
            edge_vec,
            edge_scatter_index,
            edge_mask,
            fparam,
            aparam,
            charge_spin,
        )

        return self.trace_lower_exportable(
            fn,
            *trace_inputs,
        )

    def forward_common_lower_exportable_with_comm(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        extended_atype: torch.Tensor,
        edge_index: torch.Tensor,
        edge_vec: torch.Tensor,
        edge_scatter_index: torch.Tensor,
        edge_mask: torch.Tensor,
        fparam: torch.Tensor | None,
        aparam: torch.Tensor | None,
        charge_spin: torch.Tensor | None,
        send_list: torch.Tensor,
        send_proc: torch.Tensor,
        recv_proc: torch.Tensor,
        send_num: torch.Tensor,
        recv_num: torch.Tensor,
        communicator: torch.Tensor,
        nlocal: torch.Tensor,
        nghost: torch.Tensor,
    ) -> torch.nn.Module:
        """Trace the parallel lower interface into an exportable FX ``GraphModule``.

        This mirrors :meth:`forward_common_lower_exportable` but threads the
        extended atom types and the eight ``border_op`` communication tensors as
        explicit positional inputs, fixing the C++ ABI that ``DeepPotPTExpt``
        uses for the multi-rank with-comm ``.pt2`` artifact. The opaque
        ``deepmd_export::border_op`` is registered for tracing before
        ``make_fx`` runs so its forward and reverse exchanges enter the graph as
        external calls.
        """
        if self.get_active_mode() == "dens":
            raise NotImplementedError(
                "SeZM export supports only the conservative `ener` path."
            )
        # Imported lazily so plain pt inference never pulls the custom-op
        # registration module onto its import path.
        from deepmd.pt_expt.utils.comm import (
            ensure_comm_registered,
        )

        ensure_comm_registered()

        model = self

        def fn(
            coord_: torch.Tensor,
            atype_: torch.Tensor,
            extended_atype_: torch.Tensor,
            edge_index_: torch.Tensor,
            edge_vec_: torch.Tensor,
            edge_scatter_index_: torch.Tensor,
            edge_mask_: torch.Tensor,
            fparam_: torch.Tensor | None,
            aparam_: torch.Tensor | None,
            charge_spin_: torch.Tensor | None,
            send_list_: torch.Tensor,
            send_proc_: torch.Tensor,
            recv_proc_: torch.Tensor,
            send_num_: torch.Tensor,
            recv_num_: torch.Tensor,
            communicator_: torch.Tensor,
            nlocal_: torch.Tensor,
            nghost_: torch.Tensor,
        ) -> dict[str, torch.Tensor]:
            # Detach inside the closure so the exported graph roots at the
            # per-edge ``edge_vec`` leaf created in ``core_compute``, never at
            # the upstream LAMMPS coordinate tensor.
            coord_ = coord_.detach()
            edge_vec_ = edge_vec_.detach()
            comm_dict = {
                "send_list": send_list_,
                "send_proc": send_proc_,
                "recv_proc": recv_proc_,
                "send_num": send_num_,
                "recv_num": recv_num_,
                "communicator": communicator_,
                "nlocal": nlocal_,
                "nghost": nghost_,
            }
            return model.forward_common_lower(
                coord_,
                atype_,
                edge_index_,
                edge_vec_,
                edge_scatter_index_,
                edge_mask_,
                fparam=fparam_,
                aparam=aparam_,
                comm_dict=comm_dict,
                extended_atype=extended_atype_,
                charge_spin=charge_spin_,
                use_compile=False,
            )

        if self.get_dim_chg_spin() > 0:
            charge_spin = self.convert_charge_spin(
                charge_spin,
                nf=atype.shape[0],
                dtype=coord.dtype,
                device=coord.device,
            )
        trace_inputs = (
            coord,
            atype,
            extended_atype,
            edge_index,
            edge_vec,
            edge_scatter_index,
            edge_mask,
            fparam,
            aparam,
            charge_spin,
            send_list,
            send_proc,
            recv_proc,
            send_num,
            recv_num,
            communicator,
            nlocal,
            nghost,
        )
        return self.trace_lower_exportable(fn, *trace_inputs)

    # =========================================================================
    # Neighbor List Construction
    # =========================================================================

    def use_self_built_nlist(self) -> bool:
        """Whether inference should keep this model's own neighbor-list path.

        SeZM builds an O(N) Toolkit-Ops neighbor list in
        :meth:`build_neighbor_list` and runs the compiled ``forward`` path, so
        the inference driver must not substitute an external ``NeighborList``
        strategy -- that would route through the eager lower interface and bypass
        the compiled graph.
        """
        return True

    def set_inference_neighbor_list(self, neighbor_list: NeighborList | None) -> None:
        """Select inference geometry construction while retaining native forward.

        The strategy is runtime state, independent of model parameters and
        serialization. Training retains its own batch-aware builder policy.
        """
        self._inference_neighbor_list = neighbor_list

    def _get_neighbor_builder(self) -> NeighborList:
        if not self.training and self._inference_neighbor_list is not None:
            return self._inference_neighbor_list
        return AdaptiveNeighborList(method="native")

    def build_neighbor_list(
        self,
        coord: Float[Tensor, "nf nloc 3"] | Float[Tensor, "nf nloc_x3"],
        atype: Int[Tensor, "nf nloc"],
        box: Float[Tensor, "nf 9"] | None,
    ) -> EdgeNeighborList:
        """Build the unified edge-vector schema for the ``forward`` entry."""
        nf, nloc = atype.shape[:2]
        return self._get_neighbor_builder().build(
            coord.view(nf, nloc, 3),
            atype,
            box,
            self.get_rcut(),
            self.get_sel(),
            return_mode="edges",
        )

    def build_extended_neighbor_list(
        self,
        coord: Float[Tensor, "nf nloc 3"] | Float[Tensor, "nf nloc_x3"],
        atype: Int[Tensor, "nf nloc"],
        box: Float[Tensor, "nf 9"] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Build the extended-coordinate representation.

        This helper is retained for modes whose physical preprocessing still
        requires explicit extended atoms, such as the denoising path.
        The conservative SeZM energy path converts the
        result to :class:`EdgeNeighborList` before entering ``core_compute``.

        Returns the :class:`~deepmd.dpmodel.utils.neighbor_list.NeighborList`
        contract order ``(extended_coord, extended_atype, nlist, mapping)``.
        """
        nf, nloc = atype.shape[:2]
        return self._get_neighbor_builder().build(
            coord.view(nf, nloc, 3),
            atype,
            box,
            self.get_rcut(),
            self.get_sel(),
            return_mode="extended",
        )

    def build_edge_list_from_nlist(
        self,
        *,
        extended_coord: torch.Tensor,
        nlist: torch.Tensor,
        mapping: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Build a compact edge list from a DeePMD padded neighbor list.

        This adapter is retained for the denoising path and legacy tests.  The
        conservative energy path builds :class:`EdgeNeighborList` directly and
        enters ``forward_common_lower`` with explicit edge vectors.

        Two index spaces are returned.  ``edge_index`` uses *local* node
        indices ``[0, nf * nloc)`` (neighbours mapped to their local image)
        and drives message passing in the descriptor.  ``edge_index_ext``
        uses *extended* node indices ``[0, nf * nall)`` (neighbours kept as
        their ghost) and drives the edge-force scatter in ``core_compute``,
        which must emit per-ghost extended tensors for
        ``communicate_extended_output`` / ``forward_lower``.

        Parameters
        ----------
        extended_coord
            Extended coordinates with shape (nf, nall, 3).
        nlist
            DeePMD padded neighbor list with shape (nf, nloc, nsel).
        mapping
            Extended-to-local mapping with shape (nf, nall), or ``None``.

        Returns
        -------
        edge_index
            Local (src, dst) indices with shape (2, E+2), values in
            ``[0, nf * nloc)``; E is the valid edge count.
        edge_vec
            Edge vectors with shape (E+2, 3).
        edge_mask
            Boolean mask with shape (E+2,).  The two trailing elements are ``False``.
        edge_scatter_index
            Scatter-domain (src, dst) indices with shape (2, E+2), aligned
            1:1 with ``edge_index`` and ``edge_vec``.
        """
        nloc = nlist.shape[1]
        atype = torch.zeros(
            (nlist.shape[0], nloc),
            dtype=torch.long,
            device=extended_coord.device,
        )
        edge_schema = edge_schema_from_extended(
            extended_coord,
            atype,
            nlist,
            mapping,
        )
        return (
            edge_schema.edge_index,
            edge_schema.edge_vec,
            edge_schema.edge_mask,
            edge_schema.edge_scatter_index,
        )

    # =========================================================================
    # Input Canonicalization
    # =========================================================================

    def convert_fp_ap(
        self,
        fp: torch.Tensor | None,
        ap: torch.Tensor | None,
        nf: int,
        nloc: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert optional fitting inputs to tensor-only compile inputs."""
        dim_fparam = self.get_dim_fparam()
        dim_aparam = self.get_dim_aparam()

        # === Step 1. Canonicalize frame parameters ===
        if dim_fparam == 0:
            fp = torch.empty((nf, 0), dtype=dtype, device=device)
        elif fp is None:
            default_fparam = self.get_default_fparam()
            if default_fparam is None:
                raise ValueError(
                    "fparam is required because fitting net dim_fparam > 0"
                )
            fp = default_fparam.to(device=device, dtype=dtype).view(1, dim_fparam)
            fp = fp.expand(nf, -1)
        else:
            if fp.numel() != nf * dim_fparam:
                raise ValueError(
                    f"input fparam: cannot reshape {list(fp.shape)} "
                    f"into ({nf}, {dim_fparam})."
                )
            fp = fp.to(device=device, dtype=dtype).view(nf, dim_fparam)

        # === Step 2. Canonicalize atomic parameters ===
        if dim_aparam == 0:
            ap = torch.empty((nf, nloc, 0), dtype=dtype, device=device)
        elif ap is None:
            if dim_aparam > 0:
                raise ValueError(
                    "aparam is required because fitting net dim_aparam > 0"
                )
        else:
            if ap.numel() != nf * nloc * dim_aparam:
                raise ValueError(
                    f"input aparam: cannot reshape {list(ap.shape)} "
                    f"into ({nf}, {nloc}, {dim_aparam})."
                )
            ap = ap.to(device=device, dtype=dtype).view(nf, nloc, dim_aparam)

        return fp, ap

    def convert_charge_spin(
        self,
        charge_spin: torch.Tensor | None,
        nf: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Canonicalize optional charge/spin conditions for internal compute paths.

        Parameters
        ----------
        charge_spin
            Optional frame-level charge and spin conditions.
        nf
            Number of frames.
        dtype
            Target floating-point dtype.
        device
            Target device.

        Returns
        -------
        torch.Tensor
            Tensor with shape `(nf, 2)` when enabled, otherwise `(nf, 0)`.
        """
        dim_chg_spin = self.atomic_model.get_dim_chg_spin()
        if dim_chg_spin == 0:
            return torch.empty((nf, 0), dtype=dtype, device=device)

        if charge_spin is None:
            default_chg_spin = self.atomic_model.get_default_chg_spin()
            if default_chg_spin is None:
                raise ValueError("charge_spin is required for this SeZM model")
            charge_spin = default_chg_spin.to(device=device, dtype=dtype).view(1, 2)
        else:
            charge_spin = charge_spin.to(device=device, dtype=dtype)

        if charge_spin.ndim == 1:
            if charge_spin.numel() != dim_chg_spin:
                raise ValueError("charge_spin must contain [charge, spin]")
            charge_spin = charge_spin.view(1, dim_chg_spin)
        elif charge_spin.ndim != 2 or charge_spin.shape[-1] != dim_chg_spin:
            raise ValueError("charge_spin must have shape (nf, 2)")

        if charge_spin.shape[0] == 1 and nf != 1:
            charge_spin = charge_spin.expand(nf, -1)
        elif charge_spin.shape[0] != nf:
            raise ValueError("charge_spin first dimension must match nframes")
        return charge_spin

    def canonicalize_dens_inputs(
        self,
        force_input: torch.Tensor | None,
        noise_mask: torch.Tensor | None,
        nf: int,
        nloc: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Canonicalize optional public `dens` inputs to concrete tensors.

        Parameters
        ----------
        force_input
            Optional atom-wise force input tensor.
        noise_mask
            Optional atom-wise corruption mask.
        nf
            Number of frames.
        nloc
            Number of local atoms per frame.
        dtype
            Target floating-point dtype.
        device
            Target device.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Canonicalized force tensor with shape `(nf, nloc, 3)` and mask with
            shape `(nf, nloc)`.

        Notes
        -----
        `force_input` and `noise_mask` remain optional only at the outer model
        API. Internal `dens` compute functions always receive concrete tensors.
        """
        if force_input is None:
            force_input = torch.zeros((nf, nloc, 3), dtype=dtype, device=device)
        else:
            if force_input.ndim == 2:
                force_input = force_input.view(nf, nloc, 3)
            elif force_input.ndim != 3:
                raise ValueError(
                    "`force_input` must have shape (nf, nloc, 3) or (nf, nloc*3)."
                )
            force_input = force_input.to(device=device, dtype=dtype)

        if noise_mask is None:
            noise_mask = torch.zeros((nf, nloc), dtype=torch.bool, device=device)
        else:
            if noise_mask.ndim != 2:
                raise ValueError("`noise_mask` must have shape (nf, nloc).")
            noise_mask = noise_mask.to(device=device, dtype=torch.bool)

        return force_input, noise_mask

    # =========================================================================
    # Output Statistics
    # =========================================================================

    def predict_atomic_outputs_for_stat(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        charge_spin: torch.Tensor | None = None,
        spin: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Predict complete atomic outputs for residual output statistics.

        Parameters
        ----------
        coord
            Local coordinates with shape (nf, nloc, 3) in Å.
        atype
            Local atom types with shape (nf, nloc).
        box
            Simulation cells with shape (nf, 9), or ``None``.
        fparam
            Optional frame parameters.
        aparam
            Optional atomic parameters.
        charge_spin
            Optional frame-level charge and spin conditions.
        spin
            Optional native per-atom spin vectors.

        Returns
        -------
        dict[str, torch.Tensor]
            Complete atomic outputs evaluated without compilation or
            coordinate derivatives.
        """
        with (
            self.preserve_training_state(),
            torch.no_grad(),
            self.tf32_precision_ctx(),
        ):
            outputs = self.forward_common(
                coord,
                atype,
                box=box,
                fparam=fparam,
                aparam=aparam,
                charge_spin=charge_spin,
                spin=spin,
                atomic_output_only=True,
            )
            return {key: value.detach() for key, value in outputs.items()}

    # =========================================================================
    # Output Post-Processing
    # =========================================================================

    def post_process_output_dens(
        self,
        compute_ret: torch.Tensor,
        atype: torch.Tensor,
        *,
        noise_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Convert the concatenated `dens` output to DeePMD model outputs.

        Parameters
        ----------
        compute_ret
            Concatenated tensor with shape `(nf, nloc, 7)` or `(1, n_node, 7)`.
        atype
            Local atom types with shape `(nf, nloc)`.
        noise_mask
            Corruption mask with shape `(nf, nloc)`.

        Returns
        -------
        dict[str, torch.Tensor]
            Standard DeePMD model predictions for `dens` mode.
        """
        nf, nloc = atype.shape[:2]
        n_actual = nf * nloc
        dens_ret = {
            "energy": compute_ret[:, :n_actual, 0:1].view(nf, nloc, 1),
            "clean_dforce": compute_ret[:, :n_actual, 1:4].view(nf, nloc, 3),
            "denoising_dforce": compute_ret[:, :n_actual, 4:7].view(nf, nloc, 3),
        }
        return self.atomic_model.apply_out_stat_dens(
            dens_ret,
            atype,
            noise_mask=noise_mask,
            energy_redu_dtype=self.redu_prec,
        )

    # =========================================================================
    # Metadata
    # =========================================================================

    def has_chg_spin_ebd(self) -> bool:
        """Return whether charge/spin condition embedding is enabled."""
        return self.atomic_model.has_chg_spin_ebd()

    def get_dim_chg_spin(self) -> int:
        """Return charge/spin condition width."""
        return self.atomic_model.get_dim_chg_spin()

    def has_default_chg_spin(self) -> bool:
        """Return whether default charge/spin conditions are configured."""
        return self.atomic_model.has_default_chg_spin()

    def get_default_chg_spin(self) -> torch.Tensor | None:
        """Return default charge/spin conditions as a tensor."""
        return self.atomic_model.get_default_chg_spin()

    def has_message_passing(self) -> bool:
        """Return whether the descriptor performs message passing."""
        return self.atomic_model.has_message_passing()

    def supports_edge_parallel(self) -> bool:
        """Whether the edge-based LAMMPS multi-rank with-comm artifact applies.

        Delegates to the descriptor capability. Bridging participates: the
        contact clamp acts on each edge alone and the analytical term reads
        the extended types, so the parallel path reproduces the folded one.
        The native spin scheme reuses the edge_vec interface and therefore
        participates.
        """
        descriptor = self.atomic_model.descriptor
        return bool(descriptor.supports_edge_parallel())

    def export_lower_input_kind(self) -> str:
        """Return the ABI consumed by the exported ``.pt2`` lower graph.

        ``"edge_vec"`` means the graph receives the compact edge schema
        (``coord``, ``atype``, ``edge_index``, ``edge_vec``,
        ``edge_scatter_index``, ``edge_mask``) and the neighbor topology is
        built on the C++ side, matching :class:`DeepPotPTExpt`. The native
        spin scheme reuses this ABI with one extra per-local-atom spin input.
        """
        return "edge_vec"

    # =========================================================================
    # Mode Management
    # =========================================================================

    def get_active_mode(self) -> str:
        """Return the current SeZM execution mode."""
        return self.atomic_model.get_active_mode()

    def set_active_mode(self, mode: str) -> None:
        """
        Switch the active SeZM execution mode.

        Parameters
        ----------
        mode
            Target mode. Must be `ener` or `dens`.
        """
        self.atomic_model.set_active_mode(mode)

    def set_active_mode_from_loss(self, loss_type: str) -> None:
        """
        Select the active SeZM path from `loss.type`.

        Parameters
        ----------
        loss_type
            Loss type name.
        """
        normalized = str(loss_type).lower()
        if normalized in {"ener", "dens"}:
            self.set_active_mode(normalized)

    def reset_head_for_mode(self, mode: str) -> None:
        """
        Reinitialize one SeZM fitting head and reset mode-specific compile state.

        Parameters
        ----------
        mode
            Target mode to reset.
        """
        self.atomic_model.reset_head_for_mode(mode)
        self.drop_compiled_graphs(mode)

    def drop_compiled_graphs(self, mode: str) -> None:
        """
        Drop the compiled graphs of one head so the next forward retraces.

        Parameters
        ----------
        mode
            ``"dens"`` for the DeNS head; any other value for the energy head,
            whose embedding graph reads the same fitting head and is dropped
            together with it.
        """
        if mode == "dens":
            self._dens_compiled = False
            self._dens_pending_compile_t0 = None
            object.__setattr__(self, "compiled_dens_compute", None)
        else:
            self._core_compute_pending_compile_t0 = None
            self._core_compute_pending_compile_key = None
            self.compiled_core_compute_cache.clear()
            object.__setattr__(self, "compiled_embedding", None)
            object.__setattr__(self, "_embedding_task_buf_order", None)

    def fold_vacuum_reference(self) -> None:
        """
        Fold the vacuum reference into the energy fitting and drop its compiled graphs.

        A traced graph bakes in whether reference nodes trail the real nodes,
        so the energy head retraces after the fold. The DeNS head serves
        training alone and is not exported, so it keeps its reference.
        """
        self.atomic_model.fold_vacuum_reference()
        self.drop_compiled_graphs("ener")

    # =========================================================================
    # Bridging Helpers
    # =========================================================================

    def _make_inter_potential_edge_mask(
        self,
        atype: torch.Tensor,
        real_atom: torch.Tensor,
        edge_index: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Build the complete validity mask for analytical pair energies.

        The analytical term receives the pair exclusions of the descriptor and
        skips every edge that touches a phantom atom. Atom exclusions do not
        enter: they act on atomic outputs, so the final atom mask drops the
        half-energy of an excluded atom while its partner keeps its own half,
        as the composition of the other backends does.

        Parameters
        ----------
        atype
            Lookup-safe atom types with shape (nf, nall).
        real_atom
            Physical-atom mask with shape (nf, nall).
        edge_index
            Edge source and destination indices with shape (2, E).
        edge_mask
            Base edge-validity mask with shape (E,).

        Returns
        -------
        torch.Tensor
            Boolean analytical-potential mask with shape (E,).
        """
        if self.inter_potential is None:
            return edge_mask

        src = edge_index[0]
        dst = edge_index[1]
        real_atom_flat = real_atom.reshape(-1)
        keep = (
            edge_mask
            & real_atom_flat.index_select(0, src)
            & real_atom_flat.index_select(0, dst)
        )

        descriptor = self.atomic_model.descriptor
        if descriptor.exclude_types:
            keep = keep & descriptor._edge_type_keep_mask(atype.reshape(-1), src, dst)
        return keep

    # =========================================================================
    # Type and Output Metadata
    # =========================================================================

    def translated_output_def(self) -> dict[str, Any]:
        """
        Translate model output definition to a dictionary format.

        Returns
        -------
        dict[str, Any]
            Dictionary mapping output names to their corresponding output definitions.
        """
        out_def_data = self.model_output_def().get_data()
        output_def = {
            "atom_energy": out_def_data["energy"],
            "energy": out_def_data["energy_redu"],
        }
        if "dforce" in out_def_data:
            output_def["force"] = out_def_data["dforce"]
        elif self.do_grad_r("energy"):
            output_def["force"] = out_def_data["energy_derv_r"].squeeze(-2)
        if self.do_grad_c("energy"):
            output_def["virial"] = out_def_data["energy_derv_c_redu"].squeeze(-2)
            output_def["atom_virial"] = out_def_data["energy_derv_c"].squeeze(-2)
        if "mask" in out_def_data:
            output_def["mask"] = out_def_data["mask"]

        return output_def

    def get_observed_type_list(self) -> list[str]:
        """
        Get observed types (elements) of the model during data statistics.

        Returns
        -------
        list[str]
            A list of the observed types in this model.
        """
        type_map = self.get_type_map()
        out_bias = self.atomic_model.get_out_bias()[0]

        assert out_bias is not None, "No out_bias found in the model."
        assert out_bias.dim() == 2, "The supported out_bias should be a 2D tensor."
        assert out_bias.size(0) == len(type_map), (
            "The out_bias shape does not match the type_map length."
        )
        bias_mask = (
            torch.gt(torch.abs(out_bias), 1e-6).any(dim=-1).detach().cpu()
        )  # 1e-6 for stability

        # TorchScript does not support list comprehension with if clause
        result: list[str] = []
        for t, m in zip(type_map, bias_mask.tolist()):
            if m:
                result.append(t)
        return result

    # =========================================================================
    # Serialization
    # =========================================================================

    def serialize(self) -> dict[str, Any]:
        """
        Serialize the SeZM model including model-level bridging state.

        Returns
        -------
        dict[str, Any]
            Serialized SeZM model data.
        """
        return {
            "@class": "Model",
            "@version": 2,
            "type": self.model_type,
            "atomic_model": self.atomic_model.serialize(),
            "bridging_method": self.bridging_method,
            "bridging_truncation": (
                DEFAULT_TRUNCATION
                if self.inter_potential is None
                else self.inter_potential.truncation
            ),
            "lora": self.lora_config,
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> SeZMModel:
        """
        Deserialize the SeZM model including model-level bridging state.

        Parameters
        ----------
        data
            Serialized SeZM model data.

        Returns
        -------
        SeZMModel
            Deserialized SeZM model.
        """
        data = data.copy()
        version = int(data.pop("@version", 1))
        check_version_compatibility(version, 2, 1)
        if version == 1 and str(data.get("bridging_method", "none")).lower() not in (
            "none",
            "",
        ):
            raise ValueError(
                "A model trained with a bridging window requires retraining."
            )
        data.pop("@class", None)
        data.pop("type", None)
        atomic_model = SeZMAtomicModel.deserialize(data.pop("atomic_model"))
        model = cls(atomic_model_=atomic_model, **data)
        model._restore_lora_trainability()
        return model

    def _restore_lora_trainability(self) -> None:
        """Restore the adapter training policy after portable deserialization."""
        if self.lora_config is not None:
            from deepmd.pt.model.descriptor.sezm_nn.lora import (
                apply_lora_to_sezm,
            )

            apply_lora_to_sezm(
                self,
                rank=int(self.lora_config["rank"]),
                alpha=self.lora_config.get("alpha"),
            )

    # =========================================================================
    # Context Managers
    # =========================================================================

    @contextmanager
    def preserve_training_state(self) -> Generator[None, None, None]:
        """
        Evaluate temporarily and restore every module training flag.

        Yields
        ------
        None
            Control while the complete module tree is in evaluation mode.
        """
        training_states = [
            (submodule, submodule.training) for submodule in self.modules()
        ]
        root_training = self.training
        self.eval()
        try:
            yield
        finally:
            # ``train`` invokes module-specific cache invalidation hooks before
            # the exact per-module flags are restored below.
            self.train(root_training)
            for submodule, training in training_states:
                submodule.training = training

    @contextmanager
    def tf32_precision_ctx(self) -> Generator[None, None, None]:
        """Context manager to temporarily set TF32 matmul precision.

        Training follows ``enable_tf32`` independently of whether the current
        forward uses the compile path. Eval/inference follows ``DP_TF32_INFER``:
        0 keeps ``highest`` precision, 1 selects ``high``, and 2 selects
        ``medium``.
        """
        if not torch.cuda.is_available():
            yield
            return
        prev_precision = torch.get_float32_matmul_precision()
        try:
            if self.training:
                precision = "high" if self.enable_tf32 else "highest"
            else:
                precision = self._tf32_infer_precision
            torch.set_float32_matmul_precision(precision)
            yield
        finally:
            torch.set_float32_matmul_precision(prev_precision)
