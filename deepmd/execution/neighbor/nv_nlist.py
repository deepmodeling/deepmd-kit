# SPDX-License-Identifier: LGPL-3.0-or-later
"""Toolkit-Ops (``nvalchemiops``) neighbor-list strategy.

A :class:`~deepmd.dpmodel.neighbor.neighbor_list.NeighborList` implementation that
builds the extended representation ``(extended_coord, extended_atype, nlist,
mapping)`` using the device-resident neighbor-list kernels in ``nvalchemiops``.

Toolkit-Ops returns a dense ``[total_atoms, max_neighbors]`` neighbor matrix over
the flattened batch. The matrix is converted to the DeePMD extended-atom contract
by materializing each unique ghost ``(frame, src_local, shift)`` once. Candidates
are ranked by distance whenever the total or per-type limits can discard
neighbors. The search is non-differentiable and runs on
detached coordinates, while ``extended_coord`` is rebuilt from the input
coordinates so force and virial gradients propagate unchanged.
"""

from __future__ import (
    annotations,
)

import contextlib
import importlib
import importlib.util
import logging
import os
import sys
import threading
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.neighbor.neighbor_list import (
    EdgeNeighborList,
    NeighborList,
)
from deepmd.dpmodel.neighbor.region import (
    inter2phys,
    phys2inter,
)
from deepmd.execution.neighbor.edge_list import (
    edge_schema_from_neighbor_matrix,
    image_offsets,
    neighbor_matrix_edges,
    real_atom_edge_mask,
)

NV_CELL_LIST_THRESHOLD = 1024
NV_NONPERIODIC_CELL_LIST_THRESHOLD = 4096
# CPU has far less parallelism than CUDA, so the O(N^2) ``batch_naive`` method
# is overtaken by the O(N) ``batch_cell_list`` at a much smaller atom count;
# switch over early regardless of periodicity.
NV_CPU_CELL_LIST_THRESHOLD = 128

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.dpmodel.neighbor.exclusions import (
        PairExcludeMask,
    )


_CUDA12_WARP_REMEDIATION = (
    "On CUDA 12 drivers (R525-R575), install warp-lang<1.18 "
    "(for example, `uv pip install --torch-backend=cu126 "
    '"deepmd-kit[torch,nvalchemi]" "warp-lang<1.18"`) '
    "or a +cu12 wheel from NVIDIA Warp GitHub Releases, "
    "or upgrade the NVIDIA driver to R580+."
)
_WARP_LOCK = threading.Lock()
_WARP_STDERR_MUTED_ONCE = False
# Maps (device_type, device_index) -> (available, kind, diagnostic).
_NV_PROBE_CACHE: dict[tuple[str, int | None], tuple[bool, str, str]] = {}


def clear_nv_probe_cache() -> None:
    """Clear cached Toolkit-Ops device probes (intended for tests)."""
    with _WARP_LOCK:
        _NV_PROBE_CACHE.clear()


def configure_warp_quiet() -> None:
    """Configure NVIDIA Warp log level before initialization to prevent stdout banners."""
    if "warp" not in sys.modules and importlib.util.find_spec("warp") is None:
        return
    try:
        wp = importlib.import_module("warp")
    except (ImportError, OSError, RuntimeError):
        return
    config = getattr(wp, "config", None)
    if config is None:
        return
    log_warning = getattr(wp, "LOG_WARNING", None)
    if log_warning is not None and hasattr(config, "log_level"):
        if config.log_level < log_warning:
            config.log_level = log_warning
    elif hasattr(config, "quiet"):
        config.quiet = True


@contextlib.contextmanager
def _suppress_native_stderr_once() -> Iterator[None]:
    """Mute OS fd 2 once during Warp's first CPU-only CUDA probe."""
    global _WARP_STDERR_MUTED_ONCE
    if _WARP_STDERR_MUTED_ONCE:
        yield
        return
    try:
        saved_fd = os.dup(2)
    except OSError:
        _WARP_STDERR_MUTED_ONCE = True
        yield
        return
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), 2)
            _WARP_STDERR_MUTED_ONCE = True
            yield
    finally:
        os.dup2(saved_fd, 2)
        os.close(saved_fd)


def _format_warp_version(raw: Any) -> str:
    if isinstance(raw, tuple) and len(raw) >= 2:
        return f"{raw[0]}.{raw[1]}"
    if isinstance(raw, int) and raw > 0:
        return f"{raw // 1000}.{(raw % 1000) // 10}"
    return "unknown"


def _import_nv_warp() -> tuple[Any | None, tuple[bool, str, str] | None]:
    """Import ``nvalchemiops`` and ``warp``, returning ``(warp_mod, error_status)``."""
    configure_warp_quiet()
    try:
        importlib.import_module("nvalchemiops.torch.neighbors")
    except ImportError as err:
        log.debug("nvalchemiops Toolkit-Ops neighbor list is unavailable: %s", err)
        return None, (
            False,
            "missing",
            "nvalchemi-toolkit-ops is not installed. "
            "Install it with `pip install nvalchemi-toolkit-ops`.",
        )
    except (OSError, RuntimeError) as err:
        log.debug("nvalchemiops Toolkit-Ops initialization failed: %s", err)
        return None, (
            False,
            "load_error",
            f"Failed to initialize nvalchemi-toolkit-ops/Warp: {err}",
        )

    try:
        return importlib.import_module("warp"), None
    except (ImportError, OSError, RuntimeError) as err:
        return None, (
            False,
            "load_error",
            f"NVIDIA Warp is unavailable after importing nvalchemiops: {err}",
        )


def _probe_warp_device(wp: Any, target: torch.device) -> tuple[bool, str, str]:
    """Query Warp readiness on ``target`` while guarding lazy ``wp.init()`` failures."""
    try:
        if target.type == "cpu":
            is_cpu = getattr(wp, "is_cpu_available", None)
            if callable(is_cpu) and not is_cpu():
                return (False, "load_error", "NVIDIA Warp CPU backend is unavailable.")
            return (True, "ok", "")

        is_cuda = getattr(wp, "is_cuda_available", None)
        get_count = getattr(wp, "get_cuda_device_count", None)
        cuda_ok = bool(is_cuda()) if callable(is_cuda) else False
        count = int(get_count()) if callable(get_count) else (1 if cuda_ok else 0)
        if cuda_ok and count > 0:
            if target.index is None or (0 <= target.index < count):
                return (True, "ok", "")
            return (
                False,
                "unsupported_device",
                f"NVIDIA Warp sees {count} CUDA device(s); cannot target {target!s}.",
            )

        wp_ver = getattr(wp, "__version__", "unknown")
        get_ctk = getattr(wp, "get_cuda_toolkit_version", None)
        get_drv = getattr(wp, "get_cuda_driver_version", None)
        ctk = _format_warp_version(get_ctk()) if callable(get_ctk) else "unknown"
        drv = _format_warp_version(get_drv()) if callable(get_drv) else "unknown"
    except (OSError, RuntimeError) as err:
        return (False, "load_error", f"NVIDIA Warp initialization failed: {err}")

    return (
        False,
        "driver_mismatch",
        f"NVIDIA Warp {wp_ver} (CUDA Toolkit {ctk}) detected no usable CUDA "
        f"device (host CUDA driver {drv}) while PyTorch CUDA is available. "
        f"{_CUDA12_WARP_REMEDIATION}",
    )


def _probe_nv_device(device: str | torch.device | None) -> tuple[bool, str, str]:
    """Probe whether ``nvalchemiops`` and Warp can execute on ``device``."""
    target = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    if target.type not in ("cpu", "cuda"):
        return (
            False,
            "unsupported_device",
            f"nvalchemi-toolkit-ops requires CPU or CUDA tensors, got {target!s}.",
        )

    cache_key = (target.type, target.index)
    cached = _NV_PROBE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    torch_cuda = torch.cuda.is_available()
    if target.type == "cuda" and not torch_cuda:
        return (
            False,
            "unsupported_device",
            "nvalchemi-toolkit-ops on CUDA requires CUDA to be available in PyTorch.",
        )

    with _WARP_LOCK:
        cached = _NV_PROBE_CACHE.get(cache_key)
        if cached is not None:
            return cached
        # Mute native fd 2 once on CPU-only hosts without hiding GPU driver errors.
        import_ctx = (
            _suppress_native_stderr_once()
            if not torch_cuda
            else contextlib.nullcontext()
        )
        with import_ctx:
            wp, error = _import_nv_warp()
            result = error if error is not None else _probe_warp_device(wp, target)
        _NV_PROBE_CACHE[cache_key] = result
        return result


def is_nv_available(device: str | torch.device | None = None) -> bool:
    """Whether the ``nvalchemiops`` Toolkit-Ops neighbor list is usable on ``device``."""
    return _probe_nv_device(device)[0]


def nv_unavailable_reason(device: str | torch.device | None = None) -> str | None:
    """Return a diagnostic explaining why ``nvalchemiops`` cannot run on ``device``."""
    ok, _, reason = _probe_nv_device(device)
    return None if ok else reason


def require_nv_available(
    device: str | torch.device, context: str = "NV neighbor search"
) -> None:
    """Raise an informative error if ``nvalchemiops``/Warp cannot execute on ``device``."""
    ok, kind, reason = _probe_nv_device(device)
    if ok:
        return
    message = f"{context}: {reason}"
    if kind == "missing":
        raise ImportError(message)
    if kind == "unsupported_device":
        raise ValueError(message)
    raise RuntimeError(message)


def choose_nv_nlist_method(
    nloc: int, *, periodic: bool = True, device: torch.device | None = None
) -> str:
    """Choose the Toolkit-Ops neighbor method for a homogeneous batch.

    Parameters
    ----------
    nloc
        Number of local atoms per frame.
    periodic
        Whether the batch is periodic.
    device
        Target device. CPU uses a lower cell-list threshold than CUDA because
        the ``batch_naive`` method does not parallelize well there.

    Returns
    -------
    str
        Toolkit-Ops method name.
    """
    if device is not None and device.type == "cpu":
        threshold = NV_CPU_CELL_LIST_THRESHOLD
    elif periodic:
        threshold = NV_CELL_LIST_THRESHOLD
    else:
        threshold = NV_NONPERIODIC_CELL_LIST_THRESHOLD
    if nloc >= threshold:
        return "batch_cell_list"
    return "batch_naive"


@contextlib.contextmanager
def _input_device_context(device: torch.device) -> Iterator[None]:
    """Run third-party kernels with both default and current devices pinned."""
    if device.type == "cuda":
        with torch.device(device), torch.cuda.device(device):
            yield
    else:
        with torch.device(device):
            yield


def wrap_nv_coordinates(coord: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
    """Wrap positions in the fractional coordinates used by the NV matrix search.

    Both matrix decoding paths use the same round trip through the unit
    cell. Rounding in that conversion can decide a tie at the cutoff.
    """
    return inter2phys(torch.remainder(phys2inter(coord, cell), 1.0), cell)


def nv_search_matrix(
    coord: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    start_capacity: int,
    node_index: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Run the nvalchemiops neighbor search and return the raw matrix output.

    Parameters
    ----------
    coord : (nf, nloc, 3) local coordinates (already reshaped).
    box : (nf, 3, 3) simulation cell, or ``None`` for non-periodic.
    rcut : cutoff radius.
    start_capacity : initial max-neighbor capacity; grown automatically when
        any atom has more neighbors than the current capacity.
    node_index : (total_atoms,) positions, in the flattened batch, of the atoms
        to search over, frame-major and ascending. ``None`` searches every slot.
        The search itself is ragged -- nvalchemiops takes a flat position array
        with explicit per-frame bounds -- so restricting it to the real atoms of
        a padded batch keeps the phantom slots out of a cost that grows with the
        square of the frame width.

    Returns
    -------
    coord : (nf, nloc, 3) coordinates, normalized in-cell if periodic.
    cell : (nf, 3, 3) float box, or ``None`` for non-periodic.
    neighbor_matrix : (total_atoms, capacity) int neighbor matrix, indexed on
        the searched atoms rather than on the batch slots.
    num_neighbors : (total_atoms,) valid neighbor count per center.
    shifts : (total_atoms, capacity, 3) int periodic image shifts.
    """
    from nvalchemiops.torch.neighbors import (
        neighbor_list,
    )

    device = coord.device
    nf = coord.shape[0]
    nloc = coord.shape[1]
    periodic = box is not None

    with _input_device_context(device):
        if periodic:
            cell = box.reshape(nf, 3, 3).to(device=device, dtype=coord.dtype)
            coord = wrap_nv_coordinates(coord, cell)
            pbc = torch.ones((nf, 3), dtype=torch.bool, device=device)
        else:
            cell = None
            pbc = None

        positions = coord.reshape(nf * nloc, 3).detach()
        if node_index is None:
            batch_idx = torch.arange(
                nf, dtype=torch.int32, device=device
            ).repeat_interleave(nloc)
            batch_ptr = torch.arange(nf + 1, dtype=torch.int32, device=device) * nloc
            widest_frame = nloc
        else:
            positions = positions.index_select(0, node_index)
            batch_idx = (node_index // nloc).to(torch.int32)
            counts = torch.bincount(batch_idx.to(torch.int64), minlength=nf)
            batch_ptr = torch.zeros(nf + 1, dtype=torch.int32, device=device)
            batch_ptr[1:] = torch.cumsum(counts, 0).to(torch.int32)
            widest_frame = int(counts.max()) if nf > 0 else 0
        method = choose_nv_nlist_method(widest_frame, periodic=periodic, device=device)
        extra_nl_kwargs: dict[str, Any] = {}
        if method == "batch_naive":
            extra_nl_kwargs["max_atoms_per_system"] = int(widest_frame)

        search_capacity = start_capacity
        while True:
            nlist_result = neighbor_list(
                positions,
                float(rcut),
                cell=cell,
                pbc=pbc,
                batch_idx=batch_idx,
                batch_ptr=batch_ptr,
                method=method,
                max_neighbors=int(search_capacity),
                return_neighbor_list=False,
                wrap_positions=False,
                **extra_nl_kwargs,
            )
            if len(nlist_result) == 2:
                neighbor_matrix, num_neighbors = nlist_result
                shifts = torch.zeros(
                    (*neighbor_matrix.shape, 3), dtype=torch.int32, device=device
                )
            else:
                neighbor_matrix, num_neighbors, shifts = nlist_result
            max_found = (
                int(num_neighbors.max().item()) if num_neighbors.numel() > 0 else 0
            )
            if max_found <= search_capacity:
                break
            search_capacity = max(max_found, _grow_search_capacity(search_capacity))

    return coord, cell, neighbor_matrix, num_neighbors, shifts


def nv_requires_ranking(capacity: int, sel: list[int]) -> bool:
    """Rank Toolkit-Ops candidates only if a total or per-type limit can bind."""
    return capacity > sum(sel) or len(sel) > 1


class NvNeighborList(NeighborList):
    """Neighbor-list strategy using the ``nvalchemiops`` kernels.

    Implements the :class:`~deepmd.dpmodel.neighbor.neighbor_list.NeighborList`
    interface on torch tensors; the search runs on the device of the input
    coordinates. Periodic inputs materialize shifted ghost atoms; non-periodic
    inputs keep only local atoms.
    """

    def build(
        self,
        coord: Any,
        atype: Any,
        box: Any,
        rcut: float,
        sel: list[int],
        return_mode: str = "extended",
        pair_excl: PairExcludeMask | None = None,
    ) -> tuple[Any, Any, Any, Any] | EdgeNeighborList:
        """Build the extended system and neighbor list.

        See :meth:`deepmd.dpmodel.neighbor.neighbor_list.NeighborList.build`. The
        returned ``nlist`` has width ``sum(sel)`` and retains the nearest neighbors.

        Parameters
        ----------
        pair_excl : PairExcludeMask or None, optional
            When provided, excluded type pairs are erased from the returned
            neighbor list (entries set to ``-1``) by
            :func:`~deepmd.dpmodel.neighbor.nlist.apply_pair_exclusion_nlist`.
            Search and exclusion run on the input device, either CPU or CUDA.
            ``return_mode='edges'`` does not support ``pair_excl``; a
            :class:`NotImplementedError` is raised in that combination.
        """
        if return_mode == "edges" and pair_excl is not None:
            raise NotImplementedError(
                "pair_excl is not supported with return_mode='edges'; "
                "use apply_pair_exclusion (graph variant) on the returned EdgeNeighborList."
            )
        device = coord.device
        nf, nloc = atype.shape[:2]
        target_neighbors = int(sum(sel))
        coord = coord.reshape(nf, nloc, 3)
        coord, cell, neighbor_matrix, num_neighbors, shifts = nv_search_matrix(
            coord, box, rcut, start_capacity=target_neighbors
        )

        with _input_device_context(device):
            if return_mode == "edges":
                return edge_schema_from_neighbor_matrix(
                    coord=coord,
                    atype=atype,
                    cell=cell,
                    neighbor_matrix=neighbor_matrix,
                    num_neighbors=num_neighbors,
                    shifts=shifts,
                    rcut=float(rcut),
                )
            if return_mode != "extended":
                raise ValueError(
                    f"Unsupported neighbor-list return_mode: {return_mode!r}"
                )

            extended_coord, extended_atype, mapping, nlist = _matrix_to_extended_inputs(
                coord=coord,
                atype=atype,
                cell=cell,
                nloc=nloc,
                neighbor_matrix=neighbor_matrix,
                num_neighbors=num_neighbors,
                shifts=shifts,
            )
            if nv_requires_ranking(nlist.shape[-1], sel):
                nlist = _truncate_to_sel_compiled(
                    extended_coord, nlist, target_neighbors, float(rcut)
                )
            if pair_excl is not None:
                from deepmd.dpmodel.neighbor.nlist import (
                    apply_pair_exclusion_nlist,
                )

                nlist = apply_pair_exclusion_nlist(nlist, extended_atype, pair_excl)
            return extended_coord, extended_atype, nlist, mapping


def _grow_search_capacity(capacity: int) -> int:
    """Increase Toolkit-Ops capacity by 1.25x, rounded up."""
    return (capacity * 5 + 3) // 4


def _rank_distances(
    source: torch.Tensor, center: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    """Compute Toolkit-Ops selection keys with a fixed Cartesian reduction."""
    delta = (source - center).reshape(*valid.shape, 3)
    rr = torch.linalg.norm(delta, dim=-1)
    return torch.where(valid, rr, float("inf"))


# The compiled reduction can break ties differently from an eager norm.
# Both representations therefore compile the same three-component key.
nv_rank_distances = torch.compile(_rank_distances, dynamic=True)


@torch.no_grad()
def _truncate_to_sel(
    extended_coord: torch.Tensor,
    nlist: torch.Tensor,
    nsel: int,
    rcut: float,
) -> torch.Tensor:
    """Distance-sort the candidate neighbor list and keep the nearest ``nsel``
    within ``rcut``, padding with ``-1`` when fewer neighbors exist.

    The output is the integer ``nlist``; ``extended_coord`` is only read to rank
    candidates and is returned unchanged by the caller. The routine is therefore
    non-differentiable and runs under ``no_grad`` so it never participates in the
    autograd graph (forward, backward, or the second-order pass used to train
    forces), which also avoids retaining the distance temporaries for backward.
    """
    nf, nloc, nnei = nlist.shape
    real_neighbor = nlist >= 0
    safe_nlist = torch.where(real_neighbor, nlist, torch.zeros_like(nlist))
    coord0 = extended_coord[:, :nloc, :]
    index = safe_nlist.view(nf, nloc * nnei, 1).expand(-1, -1, 3)
    coord1 = torch.gather(extended_coord, 1, index).view(nf, nloc, nnei, 3)
    rr = _rank_distances(coord1, coord0[:, :, None, :], real_neighbor)
    rr, order = torch.sort(rr, dim=-1)
    sorted_nlist = torch.gather(safe_nlist, 2, order)
    sorted_nlist = torch.where(rr > rcut, -1, sorted_nlist)
    # ``.contiguous()`` is required: the bare ``[..., :nsel]`` slice keeps the
    # wider candidate stride, but the compiled lower interface freezes the nlist
    # sel axis and asserts a contiguous layout (``assert_size_stride``).
    return sorted_nlist[..., :nsel].contiguous()


# Lower the gather/distance-sort/mask pipeline of `_truncate_to_sel` into a single
# Inductor graph. ``dynamic=True`` keeps the per-system ``(nf, nloc, nnei)`` shapes
# on one compiled graph instead of recompiling per system size, and fusing the
# pipeline avoids materializing the full ``(nf, nloc, nnei, 3)`` distance
# temporaries, which lowers both this step's peak memory and its latency relative
# to eager. Compilation is lazy: it happens on first call, not at import.
_truncate_to_sel_compiled = torch.compile(_truncate_to_sel, dynamic=True)


def _matrix_to_extended_inputs(
    *,
    coord: torch.Tensor,
    atype: torch.Tensor,
    cell: torch.Tensor | None,
    nloc: int,
    neighbor_matrix: torch.Tensor,
    num_neighbors: torch.Tensor,
    shifts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert Toolkit-Ops matrix output to compact extended inputs.

    Toolkit-Ops returns neighbors as a dense matrix over flattened atoms:
    ``neighbor_matrix[dst_global, slot] = src_global`` and
    ``shifts[dst_global, slot] = (sx, sy, sz)``. Here ``dst_global`` and
    ``src_global`` are indices in the concatenated ``nf * nloc`` input.

    DeePMD lower paths use a different contract: ``nlist`` stores indices into
    ``extended_coord``. Local atoms occupy ``[0, nloc)`` in each frame, while
    shifted PBC images must be appended as ghost atoms. This conversion builds
    the minimal ghost set by materializing each unique
    ``(frame, src_local, shift)`` once, then redirects all shifted nlist entries
    to the corresponding compact ghost index.
    """
    nf = coord.shape[0]
    max_neighbors = neighbor_matrix.shape[1]
    device = coord.device
    dtype = coord.dtype
    local_mapping = torch.arange(nloc, dtype=torch.long, device=device)
    local_mapping = local_mapping.unsqueeze(0).expand(nf, -1)
    nlist = torch.full((nf, nloc, max_neighbors), -1, dtype=torch.long, device=device)

    # === Step 1. Flatten valid Toolkit-Ops matrix slots ===
    edge_idx, dst, src, shift = neighbor_matrix_edges(
        neighbor_matrix, num_neighbors, shifts
    )
    if edge_idx.numel() == 0:
        return coord, atype, local_mapping, nlist
    shift = shift.to(torch.long)
    src_local = src % nloc
    frame_idx = dst // nloc
    center_idx = dst % nloc
    slot_idx = edge_idx % max_neighbors
    zero_shift = torch.all(shift == 0, dim=1)

    # Phantom atoms (atype < 0) pad a mixed-nloc batch and have no physical
    # site, but the geometric search still pairs them with real atoms near
    # their placeholder coordinates. Edges touching one are neutralized here,
    # ahead of the ``sum(sel)`` truncation applied by the caller, so that a
    # phantom can never displace a genuine neighbor from a real atom's list.
    # Rather than compacting the edge arrays, which would cost a device sync,
    # such an edge is rewritten to carry the empty marker and routed through
    # the direct branch below: it then writes -1 into its own matrix slot,
    # which is what that slot already holds, and is excluded from the ghost
    # materialization of Step 3.
    real_pair = real_atom_edge_mask(atype.reshape(-1), src, dst)
    src_local = torch.where(real_pair, src_local, -1)
    zero_shift = zero_shift | ~real_pair

    # === Step 2. Direct neighbors keep their local extended indices ===
    # Zero-shift neighbors already live in the leading local block of
    # `extended_coord`, so their DeePMD nlist value is simply `src_local`.
    direct_edge_idx = torch.nonzero(zero_shift, as_tuple=False).flatten()
    nlist[
        frame_idx.index_select(0, direct_edge_idx),
        center_idx.index_select(0, direct_edge_idx),
        slot_idx.index_select(0, direct_edge_idx),
    ] = src_local.index_select(0, direct_edge_idx)

    shifted_edge_idx = torch.nonzero(~zero_shift, as_tuple=False).flatten()
    if shifted_edge_idx.numel() == 0:
        return coord, atype, local_mapping, nlist
    if cell is None:
        raise RuntimeError("Non-periodic Toolkit-Ops neighbor list returned shifts.")

    # === Step 3. Materialize each unique shifted atom once per frame ===
    # A shifted source may appear in many center atoms' neighbor slots.  Dedup by
    # `(frame, src_local, shift)` so all such slots share one compact ghost atom.
    ghost_keys = torch.cat(
        [
            frame_idx.index_select(0, shifted_edge_idx).unsqueeze(1),
            src_local.index_select(0, shifted_edge_idx).unsqueeze(1),
            shift.index_select(0, shifted_edge_idx),
        ],
        dim=1,
    )
    unique_keys, inverse = torch.unique(ghost_keys, dim=0, return_inverse=True)
    ghost_frame = unique_keys[:, 0].to(dtype=torch.long)
    ghost_src = unique_keys[:, 1].to(dtype=torch.long)
    ghost_shift = unique_keys[:, 2:]

    # Assign per-frame compact ghost indices.  `ghost_rank` is the offset within
    # a frame's ghost block, so the final extended index is `nloc + ghost_rank`.
    # The `.item()` sync is only used to size the padded dense output.
    ghost_count = torch.bincount(ghost_frame, minlength=nf)
    max_extra = int(ghost_count.max().item())
    order = torch.argsort(ghost_frame)
    sorted_frame = ghost_frame.index_select(0, order)
    frame_start = torch.cumsum(ghost_count, dim=0) - ghost_count
    sorted_rank = torch.arange(
        unique_keys.shape[0], dtype=torch.long, device=device
    ) - frame_start.index_select(0, sorted_frame)
    ghost_rank = torch.empty_like(sorted_rank)
    ghost_rank[order] = sorted_rank
    ghost_index = nloc + ghost_rank

    extended_coord = torch.zeros((nf, nloc + max_extra, 3), dtype=dtype, device=device)
    extended_atype = torch.full(
        (nf, nloc + max_extra), -1, dtype=atype.dtype, device=device
    )
    mapping = torch.zeros((nf, nloc + max_extra), dtype=torch.long, device=device)
    extended_coord[:, :nloc] = coord
    extended_atype[:, :nloc] = atype
    mapping[:, :nloc] = local_mapping

    # Convert integer cell shifts to Cartesian ghost coordinates and record the
    # extended-to-local mapping used later to scatter forces/virials back.
    shift_cart = image_offsets(ghost_shift, cell, ghost_frame)
    extended_coord[ghost_frame, ghost_index] = (
        coord[ghost_frame, ghost_src] + shift_cart
    )
    extended_atype[ghost_frame, ghost_index] = atype[ghost_frame, ghost_src]
    mapping[ghost_frame, ghost_index] = ghost_src

    # Redirect shifted neighbor slots to their compact ghost indices.  `inverse`
    # maps each shifted edge's key back to its row in `unique_keys`.
    shifted_nlist_values = ghost_index.index_select(0, inverse)
    shifted_frames = frame_idx.index_select(0, shifted_edge_idx)
    shifted_centers = center_idx.index_select(0, shifted_edge_idx)
    shifted_slots = slot_idx.index_select(0, shifted_edge_idx)
    nlist[shifted_frames, shifted_centers, shifted_slots] = shifted_nlist_values
    return extended_coord, extended_atype, mapping, nlist
