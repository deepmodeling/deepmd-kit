# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph compression and inter-rank exchange for virtual-spin models."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.dpmodel.model.model import get_model as get_model_dp
from deepmd.pt_expt.execution.graph import (
    GraphInputs,
)
from deepmd.pt_expt.model.spin_ener_model import (
    SpinEnergyModel,
)
from deepmd.pt_expt.model.spin_graph import (
    build_spin_graph,
)

from .test_export_with_comm import (
    _self_comm_dict,
)
from .test_spin_ener_model import (
    SPIN_DATA,
    SPIN_DPA3_DATA,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )


def test_compressed_spin_snapshot(tmp_path: Path) -> None:
    """A virtual-spin snapshot preserves compression on the graph export path."""
    from deepmd.pt_expt.export.compress import (
        compress_model,
    )
    from deepmd.pt_expt.export.serialization import (
        serialize_from_file,
    )

    model = SpinEnergyModel.deserialize(get_model_dp(SPIN_DATA).serialize())
    path = str(tmp_path / "spin.pte")
    compress_model(model, path, min_nbor_dist=0.5)
    archive = serialize_from_file(path)
    assert archive["lower_input_kind"] == "graph"
    assert archive["bounded_neighbors"] is True
    assert archive["model"]["backbone_model"]["descriptor"]["compress"]


def test_spin_dpa3_eager_parity() -> None:
    """A physical halo carries both sites as the spin changes at fixed geometry."""
    model = SpinEnergyModel.deserialize(get_model_dp(SPIN_DPA3_DATA).serialize())
    model.cpu().eval()
    box = torch.eye(3, dtype=torch.float64) * 12.32
    coord = box.new_tensor([[1.0, 1.3, 1.3], [2.06, 1.5, 1.4], [9.2, 1.3, 1.3]])
    atype = torch.tensor([0, 1, 0])
    spin = torch.zeros_like(coord)
    spin[0, 0], spin[2, 0] = -2.0, 2.0

    # Across the periodic boundary the two magnetic atoms are 4.12 Å apart.
    # Their virtual sites enter the 4 Å cutoff for only one spin orientation.
    nloc = len(coord)
    owners = torch.tensor([2, 0, 1], dtype=torch.int32)
    mapping = torch.cat((torch.arange(nloc), owners))
    extended = coord[mapping]
    extended[nloc] -= box[0]
    extended[nloc + 1 :] += box[0]
    comm = _self_comm_dict(owners, nloc)
    offset = model.virtual_displacement(spin, atype, model.virtual_scale_mask)
    radius = model.get_rcut() + 2 * torch.linalg.vector_norm(offset, dim=-1).max()
    candidates = torch.cdist(coord, extended).fill_diagonal_(torch.inf) <= radius
    dst, src = torch.where(candidates)
    edges = torch.stack((src, dst))
    mask = torch.ones_like(src, dtype=torch.bool)

    for interacting, moment in ((True, spin), (False, -spin)):
        moments = moment[mapping]
        batch = build_spin_graph(
            model,
            extended,
            atype[mapping],
            moments,
            torch.tensor([len(mapping)]),
            torch.tensor([nloc]),
            edges,
            mask,
        )
        inputs = GraphInputs.from_graph(
            batch.graph, batch.atype, n_local=batch.graph.n_local, spin=moments
        )
        result = inputs.evaluate(model, {}, comm_dict=comm, do_atomic_virial=True)
        mapped = inputs.evaluate(
            model, {}, comm_dict={"owner_index": mapping}, do_atomic_virial=True
        )
        torch.testing.assert_close(result, mapped, atol=1e-12, rtol=0)
        assert bool(result["force_mag"][nloc:].any()) == interacting
        expected = model(
            coord[None], atype[None], moment[None], box[None], do_atomic_virial=True
        )
        for key in ("force", "force_mag", "atom_virial"):
            local, halo = result[key].split(nloc)
            actual = local.index_add(0, owners, halo)
            torch.testing.assert_close(actual, expected[key][0], atol=1e-12, rtol=0)
        for key in ("atom_energy", "mask_mag"):
            torch.testing.assert_close(
                result[key][:nloc], expected[key][0], atol=1e-12, rtol=0
            )
        for key in ("energy", "virial"):
            torch.testing.assert_close(result[key], expected[key], atol=1e-12, rtol=0)
