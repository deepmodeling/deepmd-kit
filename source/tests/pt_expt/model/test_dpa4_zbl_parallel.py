# SPDX-License-Identifier: LGPL-3.0-or-later
"""Multi-rank layout of a bridged DPA4 composition, eager self-comm rung.

Reference = the folded single-rank graph forward (periodic carry-all graph,
sources folded onto owners). Candidate = the UNFOLDED extended-layout forward
(owners + ghost images, edges restricted to owned destinations -- the LAMMPS
layout) with a one-swap self-send ``comm_dict`` that refreshes the ghost rows
of every block from their owners. The composition adds an analytical pair term
and the contact clamp of the learned descriptor to the learned energy; both act
on one edge at a time, so neither needs an exchange of its own and the two
layouts must agree to round-off.

Geometry is the load-bearing part: the cell places a close pair ACROSS the
periodic x boundary, so the source of its edges is a ghost image row, and
places an oxygen pair inside the transition zone of its contact clamp. The gap
of the straddling pair is parametrized over a separation in the frozen zone of
the Ni-Ni clamp and one in its transition zone.
"""

import copy

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    attach_edge_csr,
    build_neighbor_graph,
)
from deepmd.dpmodel.neighbor.nlist import (
    build_neighbor_list,
    extend_coord_with_ghosts,
)
from deepmd.pt_expt.descriptor.dpa4 import (
    DescrptDPA4,
)
from deepmd.pt_expt.execution.communication import (
    ensure_comm_registered,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.neighbor.canonical_graph import (
    BorderPlan,
)

from ...dpa4_fixtures import (
    jitter_zero_arrays,
)
from ..export_helpers import (
    trace_model,
)
from .test_export_with_comm import (
    _self_comm_dict,
)
from .test_zbl_bridging import (
    ZBL_CONFIG,
)

_L = 6.0  # cubic box edge; > rcut so self-images never bond
# Ni-Ni data edge at its covalent start, 2.2 Å, with the default inner clamp
# fraction 0.75: separations up to 1.65 Å read as one frozen separation and
# those up to 2.2 Å lie in the transition zone.
_GAPS = [
    0.4,  # frozen zone of the Ni-Ni clamp
    1.9,  # transition zone of the Ni-Ni clamp
]


def _close_pair_coords(gap: float) -> np.ndarray:
    """4 atoms; atoms 0/1 straddle the x periodic boundary at ``gap``.

    Atom 0 sits at ``x = gap/2`` and atom 1 at ``x = L - gap/2``, so their
    minimum-image distance is exactly ``gap``. Atoms 2/3 give the
    descriptor a normal environment (their 1.118 A contact lies in the
    transition zone of the O-O clamp but does NOT straddle the boundary, so
    it pins the case that needs no image alongside).
    """
    half = gap / 2.0
    return np.array(
        [
            [half, 3.0, 3.0],
            [_L - half, 3.0, 3.0],
            [2.5, 3.0, 3.0],
            [3.6, 3.2, 3.0],
        ],
        dtype=np.float64,
    ).reshape(1, 4, 3)


def _make_bridged_model():
    """Bridged ZBL model with jittered zero-init residuals.

    A fresh DPA4 is architecturally edge-independent (zero-init residual
    projections -- see ``jitter_zero_arrays``), so an un-jittered model
    makes BOTH the parity and the ablation vacuous: the ghost-row exchange
    would refresh features that never reach the output.
    """
    model = get_model(copy.deepcopy(ZBL_CONFIG))
    learned = model.atomic_model.models[0]
    data = jitter_zero_arrays(learned.descriptor.serialize(), np.random.default_rng(99))
    learned.descriptor = DescrptDPA4.deserialize(data)
    return model.to(torch.float64).to("cpu").eval()


def _extended_quartet(coord: np.ndarray):
    """LAMMPS-layout quartet: ghosts materialized, nlist over owned dst."""
    atype = np.array([[0, 0, 1, 1]], dtype=np.int64)
    box = (_L * np.eye(3, dtype=np.float64)).reshape(1, 3, 3)
    rcut = 4.0
    ext_coord, ext_atype, mapping = extend_coord_with_ghosts(
        coord, atype, box.reshape(1, 9), rcut
    )
    # sel=128 is deliberately non-binding: this dense nlist only supplies
    # the owned-dst edge list; truncation would silently desynchronize the
    # two routes' neighbor sets.
    nlist = build_neighbor_list(
        ext_coord,
        ext_atype,
        4,
        rcut,
        [128],
        distinguish_types=False,
    )
    return (
        np.asarray(ext_coord).reshape(1, -1, 3),
        np.asarray(ext_atype),
        np.asarray(nlist),
        np.asarray(mapping),
    )


def _unfolded_graph_inputs(ext_coord, ext_atype, nlist):
    """Unfolded graph over owners+ghosts, edges for OWNED dst only."""
    nloc = nlist.shape[1]
    nall = ext_coord.shape[1]
    idx = nlist[0]  # (nloc, nnei), extended indices, -1 padding
    valid = idx >= 0
    src = idx[valid].astype(np.int64)
    dst = np.repeat(np.arange(nloc, dtype=np.int64), idx.shape[1])[valid.ravel()]
    edge_vec = ext_coord[0, src] - ext_coord[0, dst]
    return {
        "atype": torch.tensor(ext_atype[0], dtype=torch.int64),
        "n_node": torch.tensor([nall], dtype=torch.int64),
        "n_local": torch.tensor([nloc], dtype=torch.int64),
        "edge_index": torch.tensor(np.stack([src, dst]), dtype=torch.int64),
        "edge_vec": torch.tensor(edge_vec, dtype=torch.float64),
        "edge_mask": torch.ones(len(src), dtype=torch.bool),
    }


def _fold_forces(per_node_force: np.ndarray, mapping: np.ndarray) -> np.ndarray:
    """Sum ghost-image force rows onto their owners (LAMMPS reverse comm)."""
    nloc = 4
    out = np.zeros((nloc, 3), dtype=np.float64)
    np.add.at(out, mapping[0], per_node_force)
    return out


class TestBridgedGraphSelfComm:
    @pytest.fixture(autouse=True)
    def _setup(self):
        ensure_comm_registered()
        self.model = _make_bridged_model()

    def _run_folded(self, coord: np.ndarray):
        atype = np.array([[0, 0, 1, 1]], dtype=np.int64)
        box = (_L * np.eye(3, dtype=np.float64)).reshape(1, 3, 3)
        graph = build_neighbor_graph(coord, atype, box, 4.0, canonicalize=True)
        out = self.model.forward_common_lower_graph(
            torch.tensor(atype.reshape(-1), dtype=torch.int64),
            torch.as_tensor(np.asarray(graph.n_node), dtype=torch.int64),
            torch.as_tensor(np.asarray(graph.n_node), dtype=torch.int64),
            torch.as_tensor(np.asarray(graph.edge_index), dtype=torch.int64),
            torch.as_tensor(np.asarray(graph.edge_vec), dtype=torch.float64),
            torch.as_tensor(np.asarray(graph.edge_mask), dtype=torch.bool),
        )
        e = out["energy_redu"].detach().numpy().reshape(-1)
        f = -out["energy_derv_r"].detach().numpy().reshape(-1, 3)
        return e, f

    def _run_self_comm(self, coord: np.ndarray):
        ext_coord, ext_atype, nlist, mapping = _extended_quartet(coord)
        gi = _unfolded_graph_inputs(ext_coord, ext_atype, nlist)
        owners = torch.tensor(mapping[0, 4:], dtype=torch.int32, device="cpu")
        comm_dict = _self_comm_dict(owners, 4)
        out = self.model.forward_common_lower_graph(
            gi["atype"],
            gi["n_node"],
            gi["n_local"],
            gi["edge_index"],
            gi["edge_vec"],
            gi["edge_mask"],
            comm_dict=comm_dict,
        )
        e = out["energy_redu"].detach().numpy().reshape(-1)
        f_ext = -out["energy_derv_r"].detach().numpy().reshape(-1, 3)
        return e, _fold_forces(f_ext, mapping)

    @pytest.mark.parametrize("gap", _GAPS)  # separation of the straddling pair
    def test_self_comm_matches_folded_reference(self, gap: float) -> None:
        coord = _close_pair_coords(gap)
        e_ref, f_ref = self._run_folded(coord)
        e_par, f_par = self._run_self_comm(coord)
        np.testing.assert_allclose(e_par, e_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(f_par, f_ref, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("gap", _GAPS)  # separation of the straddling pair
    def test_ablation_identity_exchange_diverges(
        self, gap: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Negative contract: with the ghost-row exchange stubbed to identity
        the parity BREAKS -- proves the geometry actually exercises it.
        """
        from deepmd.pt_expt.descriptor.dpa4_nn import block as pe_block

        monkeypatch.setattr(pe_block, "exchange_ghost_features", lambda x, comm_dict: x)
        coord = _close_pair_coords(gap)
        e_ref, _ = self._run_folded(coord)
        e_par, _ = self._run_self_comm(coord)
        assert np.abs(e_par - e_ref).max() > 1e-6


def test_bridged_graph_with_comm_export() -> None:
    """The bridged graph exports both directions of the ghost exchange."""
    ensure_comm_registered()
    lower = trace_model(
        {"model": _make_bridged_model().serialize()},
        with_comm=True,
        lower_kind="graph",
    )
    targets = {str(node.target) for node in lower.program.graph.nodes}
    assert "deepmd_export.border_op_backward.default" in targets
    assert "deepmd_export.border_op.default" in targets


SPIN_ZBL_CONFIG = {
    **copy.deepcopy(ZBL_CONFIG),
    "spin": {"use_spin": [True, False], "scheme": "native"},
}


def _make_bridged_spin_model():
    """Native-spin + ZBL composition with jittered residuals (see above)."""
    model = get_model(copy.deepcopy(SPIN_ZBL_CONFIG))
    learned = model.atomic_model.models[0]
    data = jitter_zero_arrays(learned.descriptor.serialize(), np.random.default_rng(99))
    learned.descriptor = DescrptDPA4.deserialize(data)
    return model.to(torch.float64).to("cpu").eval()


class TestBridgedSpinGraphSelfComm:
    """Native spin + ZBL, the same ladder as the non-spin class. The ghost-row
    exchange sits below the spin wrapper (``NativeSpinEnergyModel`` re-classes
    the SAME composed atomic model), so these tests pin that the machinery
    composes. The exchange runs through the border plan that the graph lower
    of a native-spin model takes, here one self swap from the owners onto the
    ghost rows.
    """

    @pytest.fixture(autouse=True)
    def _setup(self):
        self.model = _make_bridged_spin_model()

    def _spins(self, n: int) -> np.ndarray:
        rng = np.random.default_rng(11)
        sp = rng.normal(size=(n, 3))
        return sp / np.linalg.norm(sp, axis=-1, keepdims=True)

    def _run_folded(self, coord: np.ndarray):
        atype = np.array([[0, 0, 1, 1]], dtype=np.int64)
        box = (_L * np.eye(3, dtype=np.float64)).reshape(1, 3, 3)
        graph = build_neighbor_graph(coord, atype, box, 4.0, canonicalize=True)
        spin = torch.tensor(self._spins(4), dtype=torch.float64)
        out = self.model.forward_common_lower_graph(
            torch.tensor(atype.reshape(-1), dtype=torch.int64),
            torch.as_tensor(np.asarray(graph.n_node), dtype=torch.int64),
            torch.as_tensor(np.asarray(graph.n_node), dtype=torch.int64),
            torch.as_tensor(np.asarray(graph.edge_index), dtype=torch.int64),
            torch.as_tensor(np.asarray(graph.edge_vec), dtype=torch.float64),
            torch.as_tensor(np.asarray(graph.edge_mask), dtype=torch.bool),
            spin=spin,
        )
        e = out["energy_redu"].detach().numpy().reshape(-1)
        f = -out["energy_derv_r"].detach().numpy().reshape(-1, 3)
        fm = -out["energy_derv_r_mag"].detach().numpy().reshape(-1, 3)
        return e, f, fm

    def _unfolded_frame(self, coord: np.ndarray):
        """Return the unfolded graph inputs, the extended spins, the self-swap
        plan that copies every owner onto its ghost rows, and the mapping.
        """
        ext_coord, ext_atype, nlist, mapping = _extended_quartet(coord)
        gi = _unfolded_graph_inputs(ext_coord, ext_atype, nlist)
        nghost = ext_coord.shape[1] - 4
        # ghost spins mirror their owners (LAMMPS forwards ``sp``)
        spin_ext = torch.tensor(self._spins(4)[mapping[0]], dtype=torch.float64)
        # swap columns: send rank, receive rank, send count, receive count,
        # first receiving row
        plan = BorderPlan(
            send_nodes=torch.as_tensor(mapping[0, 4:], dtype=torch.int32),
            swaps=torch.tensor([[0, 0, nghost, nghost, 4]], dtype=torch.int32),
            communicator=torch.zeros(1, dtype=torch.int64),
        )
        return gi, spin_ext, plan, mapping

    def _run_self_comm(self, coord: np.ndarray):
        gi, spin_ext, plan, mapping = self._unfolded_frame(coord)
        out = self.model.forward_common_lower_graph(
            gi["atype"],
            gi["n_node"],
            gi["n_local"],
            gi["edge_index"],
            gi["edge_vec"],
            gi["edge_mask"],
            spin=spin_ext,
            comm_dict=plan,
        )
        e = out["energy_redu"].detach().numpy().reshape(-1)
        f = _fold_forces(-out["energy_derv_r"].detach().numpy().reshape(-1, 3), mapping)
        fm = _fold_forces(
            -out["energy_derv_r_mag"].detach().numpy().reshape(-1, 3), mapping
        )
        return e, f, fm

    def _run_traced_lower(self, coord: np.ndarray):
        """Evaluate the traced graph lower, plan inputs included, as exported."""
        gi, spin_ext, plan, mapping = self._unfolded_frame(coord)
        graph = attach_edge_csr(
            NeighborGraph(
                n_node=gi["n_node"],
                edge_index=gi["edge_index"],
                edge_vec=gi["edge_vec"],
                edge_mask=gi["edge_mask"],
                n_local=gi["n_local"],
            ),
            gi["atype"].shape[0],
            canonicalize=True,
        )
        from deepmd.pt_expt.execution.graph import (
            GraphInputs,
        )
        from deepmd.pt_expt.export.graph import (
            trace_graph,
        )
        from deepmd.pt_expt.export.inputs import (
            graph_inputs,
        )

        inputs = graph_inputs(
            GraphInputs.from_graph(
                graph, gi["atype"], n_local=graph.n_local, spin=spin_ext
            ),
            border={
                "communicator": plan.communicator,
                "halo_send": plan.send_nodes,
                "halo_swaps": plan.swaps,
            },
        )
        traced = trace_graph(self.model, inputs)
        out = traced(*inputs.args)
        e = out["energy"].detach().numpy().reshape(-1)
        f = _fold_forces(-out["force"].detach().numpy().reshape(-1, 3), mapping)
        fm = _fold_forces(-out["force_mag"].detach().numpy().reshape(-1, 3), mapping)
        return e, f, fm

    @pytest.mark.parametrize("gap", _GAPS)  # separation of the straddling pair
    @pytest.mark.parametrize("route", ["eager", "traced"])
    def test_self_comm_matches_folded_reference(self, gap: float, route: str) -> None:
        coord = _close_pair_coords(gap)
        e_ref, f_ref, fm_ref = self._run_folded(coord)
        run = self._run_traced_lower if route == "traced" else self._run_self_comm
        e_par, f_par, fm_par = run(coord)
        np.testing.assert_allclose(e_par, e_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(f_par, f_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(fm_par, fm_ref, rtol=1e-12, atol=1e-12)
