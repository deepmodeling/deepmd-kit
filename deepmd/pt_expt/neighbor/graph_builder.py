# SPDX-License-Identifier: LGPL-3.0-or-later
"""Runtime selection and dispatch for pt_expt carry-all graph builders."""

import logging
from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.data.lmdb.layout import (
    PHANTOM_ATOM_TYPE,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.dpmodel.neighbor.exclusions import (
        PairExcludeMask,
    )
    from deepmd.dpmodel.neighbor.graph import (
        GraphLayout,
        NeighborGraph,
    )
    from deepmd.pt_expt.neighbor.vesin_search import (
        VesinNeighborSearch,
    )

    FrameSearch = Callable[
        [int, torch.Tensor, torch.Tensor | None],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ]

log = logging.getLogger(__name__)

# Warn once per process: resolve_auto_graph_builder runs per batch after
# call-time resolution, but "install nvalchemi-toolkit-ops" is a one-shot
# action for the user.
_warned_auto_no_nv = False


def resolve_auto_graph_builder(
    device: torch.device | str,
    nf: int = 1,
) -> str:
    """Resolve ``neighbor_graph_method="auto"`` to a concrete inference builder.

    Single owner of graph inference / DeepEval auto selection. Training uses
    :func:`resolve_neighbor_graph_method`, which never selects ``vesin``.

    ``vesin`` is preferred for single-frame CUDA inference. Its API loops over
    frames in Python, so multi-frame CUDA batches prefer ``nv`` and fall back
    to ``dense`` when Toolkit-Ops is unavailable.

    Notes
    -----
    * CUDA + ``nf == 1`` + ``vesin.torch``: ``vesin``.
    * CUDA + ``nvalchemiops``: ``nv``.
    * CPU + the operator library: ``cell``, whose search is threaded.
    * ``nf == 1`` + ``vesin.torch``: ``vesin``.
    * otherwise: ``dense``.

    ``ase`` is never chosen automatically. All builders emit the same carry-all
    neighbor set; the choice is performance-only. Builders run eagerly outside
    traced / compiled regions, so this does not change ``.pt2`` artifacts.

    Parameters
    ----------
    device : torch.device or str
        Device the coordinates live on (or will be moved to). Controls whether
        the CUDA-only ``nv`` builder is eligible.
    nf : int, default: 1
        Number of frames in the batch. ``vesin`` is selected only when
        ``nf == 1`` and ``vesin.torch`` is importable.

    Returns
    -------
    str
        One of ``"nv"``, ``"cell"``, ``"vesin"``, or ``"dense"``.

    Raises
    ------
    ValueError
        If ``nf`` is not a positive ``int`` (``bool`` is rejected).
    """
    global _warned_auto_no_nv

    from deepmd.pt_expt.neighbor.cell_graph_builder import (
        is_cell_search_available,
    )
    from deepmd.pt_expt.neighbor.nv_nlist import (
        is_nv_available,
        nv_unavailable_reason,
    )
    from deepmd.pt_expt.neighbor.vesin_neighbor_list import (
        is_vesin_torch_available,
    )

    # ``bool`` is a subclass of ``int``; reject it explicitly.
    if type(nf) is not int:
        raise ValueError(f"nf must be a positive int, got {nf!r}")
    if nf < 1:
        raise ValueError(f"nf must be >= 1, got {nf}")

    dev = torch.device(device)
    if dev.type == "cuda" and nf == 1 and is_vesin_torch_available():
        return "vesin"
    nv_available = is_nv_available(dev) if dev.type == "cuda" else False
    if dev.type == "cuda" and nv_available:
        return "nv"
    if dev.type == "cpu" and is_cell_search_available():
        return "cell"
    if nf == 1 and is_vesin_torch_available():
        return "vesin"
    if dev.type == "cuda" and not nv_available and not _warned_auto_no_nv:
        _warned_auto_no_nv = True
        detail = (
            nv_unavailable_reason(dev)
            or "nvalchemi-toolkit-ops is unavailable; install it with `pip install nvalchemi-toolkit-ops`."
        )
        log.warning(
            "Falling back from neighbor_graph_method='auto' to the dense graph builder%s: %s",
            ""
            if nf == 1
            else " (vesin is not used for nf>1; its API loops frames in Python)",
            detail,
        )
    return "dense"


def resolve_neighbor_graph_method(
    requested: str,
    device: torch.device,
) -> str:
    """Resolve a training graph-builder policy to one concrete backend.

    Parameters
    ----------
    requested
        ``"auto"``, ``"dense"``, or ``"nv"``.
    device
        Device used by the model on the current rank.

    Returns
    -------
    str
        The concrete builder name, either ``"dense"`` or ``"nv"``.
        Training auto never selects ``vesin`` (per-frame Python loop); use
        :func:`resolve_auto_graph_builder` for inference auto selection.

    Raises
    ------
    ValueError
        If the requested method is unknown or NV is requested on a non-CUDA
        device.
    ImportError
        If NV is requested explicitly but ``nvalchemi-toolkit-ops`` is missing.
    RuntimeError
        If NV is requested explicitly on CUDA but Warp cannot use the host CUDA driver.
    """
    if requested not in {"auto", "dense", "nv"}:
        raise ValueError(
            f"unknown training neighbor_graph_method {requested!r}; "
            "use 'auto', 'dense', or 'nv'"
        )
    if requested == "dense":
        return "dense"

    from deepmd.pt_expt.neighbor.nv_nlist import (
        is_nv_available,
        nv_unavailable_reason,
        require_nv_available,
    )

    if requested == "auto":
        if device.type != "cuda":
            return "dense"
        if is_nv_available(device):
            return "nv"
        detail = (
            nv_unavailable_reason(device)
            or "nvalchemi-toolkit-ops is unavailable; install it with `pip install nvalchemi-toolkit-ops`."
        )
        log.warning(
            "Falling back from neighbor_graph_method='auto' to the dense graph builder: %s",
            detail,
        )
        return "dense"
    if device.type != "cuda":
        raise ValueError(
            "neighbor_graph_method='nv' requires a CUDA training device, "
            f"got {device!s}"
        )
    require_nv_available(device, "neighbor_graph_method='nv'")
    return "nv"


def build_neighbor_graph_from_frames(
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    layout: "GraphLayout | None",
    search: "FrameSearch",
    *,
    destination_sorted: bool,
    pair_excl: "PairExcludeMask | None",
    compact: bool,
    with_csr: bool,
    canonicalize: bool,
) -> "NeighborGraph":
    """Combine single-frame searches in frame order on the coordinate device.

    The search supplies detached local indices and image shifts. A single
    stable selection removes pairs incident on virtual atoms across all frames
    before the differentiable geometry and edge capacity are evaluated.
    """
    from deepmd.dpmodel.neighbor.graph import (
        neighbor_graph_from_ijs,
    )
    from deepmd.dpmodel.neighbor.graph.builder import (
        finalize_neighbor_graph,
    )

    if coord.ndim != 3:
        coord = coord.reshape(1, -1, 3)
    nf, nloc, _ = coord.shape
    if box is not None:
        box = box.reshape(nf, 3, 3)
    device = coord.device
    types = torch.as_tensor(atype, device=device).reshape(nf, nloc)
    parts = []
    for frame in range(nf if nloc else 0):
        center, source, image = search(
            frame, coord[frame], box[frame] if box is not None else None
        )
        parts.append((center, source, image, torch.full_like(center, frame)))

    if not parts:
        center = source = frame_id = torch.empty(0, dtype=torch.int64, device=device)
        image = center.reshape(0, 3)
    else:
        if nf == 1:
            center, source, image, frame_id = parts[0]
        else:
            center, source, image, frame_id = (
                torch.cat(fields) for fields in zip(*parts, strict=True)
            )
        keep = (types[frame_id, center] >= 0) & (types[frame_id, source] >= 0)
        indices = torch.nonzero(keep, as_tuple=False).flatten()
        center = center.index_select(0, indices)
        source = source.index_select(0, indices)
        image = image.index_select(0, indices)
        frame_id = frame_id.index_select(0, indices)

    graph = neighbor_graph_from_ijs(
        center,
        source,
        image,
        coord,
        box,
        frame_id,
        torch.full((nf,), nloc, dtype=torch.int64, device=device),
        layout=layout,
    )
    return finalize_neighbor_graph(
        graph,
        nf * nloc,
        atype=types,
        pair_excl=pair_excl,
        compact=compact,
        with_csr=with_csr,
        canonicalize=canonicalize,
        destination_sorted=destination_sorted,
    )


def pad_frames(
    coord: torch.Tensor, atype: torch.Tensor, n_node: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Widen ragged frames for a rectangular candidate search."""
    nf = int(n_node.shape[0])
    width = int(n_node.max()) if nf else 0
    # Position of each flat node in the padded batch, built without a pass over
    # the frames: its frame times the width, plus its rank within that frame.
    frame = torch.repeat_interleave(
        torch.arange(nf, dtype=n_node.dtype, device=n_node.device),
        n_node,
        output_size=coord.shape[0],
    )
    offset = torch.cumsum(n_node, 0) - n_node
    # The node total is the leading axis of the flat coordinates, so it is read
    # from the shape rather than from ``n_node.sum()``: summing on the device
    # and reading the result back synchronizes the stream once per step.
    slot = (
        torch.arange(coord.shape[0], dtype=n_node.dtype, device=n_node.device)
        - offset[frame]
    )
    padded_index = frame * width + slot

    padded_coord = coord.new_zeros((nf * width, 3))
    padded_atype = atype.new_full((nf * width,), PHANTOM_ATOM_TYPE)
    padded_coord[padded_index] = coord
    padded_atype[padded_index] = atype
    padded_coord = padded_coord.reshape(nf, width, 3)
    padded_atype = padded_atype.reshape(nf, width)

    return padded_coord, padded_atype


def _build_ragged_neighbor_graph_padded(
    method: str,
    coord: torch.Tensor,
    atype: torch.Tensor,
    n_node: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    pair_excl: "PairExcludeMask | None",
    *,
    with_csr: bool = False,
) -> "NeighborGraph":
    """Widen a flat ragged batch to a rectangular shape, search, and compact back."""
    from deepmd.dpmodel.neighbor.graph import (
        compact_nodes,
    )

    padded_coord, padded_atype = pad_frames(coord, atype, n_node)
    graph = build_neighbor_graph_for_method(
        method, padded_coord, padded_atype, box, rcut, pair_excl, with_csr=with_csr
    )
    return compact_nodes(graph, padded_atype.reshape(-1) >= 0)[0]


def build_ragged_neighbor_graph(
    method: str,
    coord: torch.Tensor,
    atype: torch.Tensor,
    n_node: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    pair_excl: "PairExcludeMask | None",
    *,
    with_csr: bool = False,
) -> "NeighborGraph":
    """Build a carry-all graph over a batch whose node axis is already flat.

    For ``method == "nv"`` on CUDA, the native ragged builder runs directly on
    the flat coordinates without rectangular padding or compaction. Other
    backends take a rectangular tensor, so the frames are widened to a common
    width and the resulting graph is narrowed back onto the flat axis.

    Parameters
    ----------
    method : str
        The concrete builder, as resolved by :func:`resolve_neighbor_graph_method`.
    coord : torch.Tensor
        Local coordinates with shape ``(N, 3)``, frame-major over ``n_node``.
    atype : torch.Tensor
        Local atom types with shape ``(N,)``.
    n_node : torch.Tensor
        Atoms per frame with shape ``(nf,)``.
    box : torch.Tensor or None
        Simulation cell with shape ``(nf, 3, 3)``, or ``None`` for non-periodic.
    rcut : float
        Cutoff radius.
    pair_excl : PairExcludeMask or None
        Model-level pair exclusion, folded into the edge mask at build time.
    with_csr : bool, default: False
        Whether to attach destination/source CSR views.

    Returns
    -------
    NeighborGraph
        A graph whose node axis is the one described by ``n_node``.
    """
    if method == "nv" and coord.is_cuda:
        from deepmd.pt_expt.neighbor.ragged_nv_graph import (
            build_ragged_neighbor_graph_nv,
        )

        return build_ragged_neighbor_graph_nv(
            coord, atype, n_node, box, rcut, pair_excl, with_csr=with_csr
        )
    return _build_ragged_neighbor_graph_padded(
        method, coord, atype, n_node, box, rcut, pair_excl, with_csr=with_csr
    )


def build_neighbor_graph_for_method(
    method: str,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    pair_excl: "PairExcludeMask | None",
    *,
    with_csr: bool = False,
    canonicalize: bool = False,
    search: "VesinNeighborSearch | None" = None,
) -> "NeighborGraph":
    """Build a carry-all graph with one concrete pt_expt backend."""
    if method == "vesin":
        from deepmd.pt_expt.neighbor.vesin_graph_builder import (
            build_neighbor_graph_vesin,
        )

        return build_neighbor_graph_vesin(
            coord,
            atype,
            box,
            rcut,
            with_csr=with_csr,
            canonicalize=canonicalize,
            pair_excl=pair_excl,
            search=search,
        )
    if method == "dense":
        from deepmd.dpmodel.neighbor.graph import build_neighbor_graph as build
    elif method == "ase":
        from deepmd.dpmodel.neighbor.graph import build_neighbor_graph_ase as build
    elif method == "cell":
        from deepmd.pt_expt.neighbor.cell_graph_builder import (
            build_neighbor_graph_cell as build,
        )
    elif method == "nv":
        from deepmd.pt_expt.neighbor.nv_graph_builder import (
            build_neighbor_graph_nv as build,
        )
    else:
        raise ValueError(
            f"unknown neighbor_graph_method {method!r}; use 'dense', 'ase', "
            "'cell', 'vesin', or 'nv'"
        )
    return build(
        coord,
        atype,
        box,
        rcut,
        with_csr=with_csr,
        canonicalize=canonicalize,
        pair_excl=pair_excl,
    )
