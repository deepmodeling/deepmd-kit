# SPDX-License-Identifier: LGPL-3.0-or-later
"""Runtime selection and dispatch for pt_expt carry-all graph builders."""

import logging
from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.dpmodel.utils.lmdb_data import (
    PHANTOM_ATOM_TYPE,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.utils.exclude_mask import (
        PairExcludeMask,
    )
    from deepmd.dpmodel.utils.neighbor_graph import (
        NeighborGraph,
    )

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

    from deepmd.pt.utils.nv_nlist import (
        is_nv_available,
    )
    from deepmd.pt_expt.utils.cell_graph_builder import (
        is_cell_search_available,
    )
    from deepmd.pt_expt.utils.vesin_neighbor_list import (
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
    nv_available = is_nv_available()
    if dev.type == "cuda" and nv_available:
        return "nv"
    if dev.type == "cpu" and is_cell_search_available():
        return "cell"
    if nf == 1 and is_vesin_torch_available():
        return "vesin"
    if dev.type == "cuda" and not nv_available:
        if not _warned_auto_no_nv:
            _warned_auto_no_nv = True
            log.warning(
                "nvalchemi-toolkit-ops is unavailable; falling back from "
                "neighbor_graph_method='auto' to the dense graph builder"
                + (
                    ""
                    if nf == 1
                    else " (vesin is not used for nf>1; its API loops frames in Python)"
                )
                + ". Install it with `pip install nvalchemi-toolkit-ops` to enable "
                "the NV graph builder."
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
        If NV is requested explicitly but nvalchemiops is unavailable.
    """
    if requested not in {"auto", "dense", "nv"}:
        raise ValueError(
            f"unknown training neighbor_graph_method {requested!r}; "
            "use 'auto', 'dense', or 'nv'"
        )
    if requested == "dense":
        return "dense"

    from deepmd.pt.utils.nv_nlist import (
        is_nv_available,
    )

    if requested == "auto":
        if device.type != "cuda":
            return "dense"
        if is_nv_available():
            return "nv"
        log.warning(
            "nvalchemi-toolkit-ops is unavailable; falling back from "
            "neighbor_graph_method='auto' to the dense graph builder. "
            "Install it with `pip install nvalchemi-toolkit-ops` to enable "
            "the NV graph builder."
        )
        return "dense"
    if device.type != "cuda":
        raise ValueError(
            "neighbor_graph_method='nv' requires a CUDA training device, "
            f"got {device!s}"
        )
    if not is_nv_available():
        raise ImportError(
            "neighbor_graph_method='nv' requires nvalchemi-toolkit-ops. "
            "Install the DeePMD-kit 'nvalchemi' extra or use 'auto'/'dense'."
        )
    return "nv"


def packed_counts(
    coord: torch.Tensor, atype: torch.Tensor, n_node: torch.Tensor
) -> tuple[torch.Tensor, list[int]]:
    """Validate packed frames and return device counts and host split sizes."""
    if n_node.ndim != 1 or n_node.dtype not in (torch.int32, torch.int64):
        raise ValueError("n_node must be a vector of integer counts")
    sizes = n_node.tolist()
    if (
        any(n < 0 for n in sizes)
        or coord.shape != (sum(sizes), 3)
        or atype.shape != (coord.shape[0],)
    ):
        raise ValueError("packed coord and atype must match n_node")
    return n_node.to(device=coord.device, dtype=torch.int64), sizes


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

    ASE, Vesin and NV search the packed batch directly. Rectangular builders use a padded
    batch and map the resulting graph back to the original node axis.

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
    from deepmd.dpmodel.utils.neighbor_graph import (
        attach_edge_csr,
        compact_nodes,
    )

    if method in ("dense", "cell"):
        coord, atype = _pad_frames(coord, atype, n_node)
        n_node = None
    graph = build_neighbor_graph_for_method(
        method, coord, atype, box, rcut, pair_excl, n_node=n_node
    )
    graph, kept = compact_nodes(graph, atype.reshape(-1) >= 0)
    return attach_edge_csr(graph, kept.shape[0]) if with_csr else graph


def pad_coordinates(
    coord: torch.Tensor, n_node: torch.Tensor, frame: torch.Tensor, width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return rectangular coordinates and the flat slot of each packed atom."""
    nf = n_node.shape[0]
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
    padded_coord.index_copy_(0, padded_index.long(), coord)
    return padded_coord.view(nf, width, 3), padded_index


def _pad_frames(
    coord: torch.Tensor, atype: torch.Tensor, n_node: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    nf = int(n_node.shape[0])
    width = int(n_node.max()) if nf else 0
    # Position of each flat node in the padded batch, built without a pass over
    # the frames: its frame times the width, plus its rank within that frame.
    frame = torch.repeat_interleave(
        torch.arange(nf, dtype=n_node.dtype, device=n_node.device), n_node
    )
    padded_coord, padded_index = pad_coordinates(coord, n_node, frame, width)
    padded_atype = atype.new_full((nf * width,), PHANTOM_ATOM_TYPE)
    padded_atype[padded_index] = atype
    padded_atype = padded_atype.reshape(nf, width)

    return padded_coord, padded_atype


def build_neighbor_graph_for_method(
    method: str,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    pair_excl: "PairExcludeMask | None",
    *,
    with_csr: bool = False,
    n_node: torch.Tensor | None = None,
) -> "NeighborGraph":
    """Build a carry-all graph with one concrete pt_expt backend."""
    if n_node is not None and method in ("dense", "cell"):
        raise ValueError(
            f"{method} requires rectangular inputs. Use build_ragged_neighbor_graph for packed inputs."
        )
    if method == "dense":
        from deepmd.dpmodel.utils.neighbor_graph import (
            build_neighbor_graph,
        )

        return build_neighbor_graph(
            coord,
            atype,
            box,
            rcut,
            with_csr=with_csr,
            pair_excl=pair_excl,
        )
    if method == "ase":
        from deepmd.dpmodel.utils.neighbor_graph import (
            build_neighbor_graph_ase,
        )

        return build_neighbor_graph_ase(
            coord,
            atype,
            box,
            rcut,
            n_node=n_node,
            with_csr=with_csr,
            pair_excl=pair_excl,
        )
    if method == "cell":
        from deepmd.pt_expt.utils.cell_graph_builder import (
            build_neighbor_graph_cell,
        )

        return build_neighbor_graph_cell(
            coord,
            atype,
            box,
            rcut,
            with_csr=with_csr,
            pair_excl=pair_excl,
        )
    if method == "vesin":
        from deepmd.pt_expt.utils.vesin_graph_builder import (
            build_neighbor_graph_vesin,
        )

        return build_neighbor_graph_vesin(
            coord,
            atype,
            box,
            rcut,
            n_node=n_node,
            with_csr=with_csr,
            pair_excl=pair_excl,
        )
    if method == "nv":
        from deepmd.pt_expt.utils.nv_graph_builder import (
            build_neighbor_graph_nv,
        )

        return build_neighbor_graph_nv(
            coord,
            atype,
            box,
            rcut,
            n_node=n_node,
            with_csr=with_csr,
            pair_excl=pair_excl,
        )
    raise ValueError(
        f"unknown neighbor_graph_method {method!r}; use 'dense', 'ase', "
        "'cell', 'vesin', or 'nv'"
    )
