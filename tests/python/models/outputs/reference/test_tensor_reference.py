# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare tensor values and dipole derivatives with fixed periodic predictions."""

import json

import pytest

from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.paths import (
    REFERENCE,
)
from tests.cases.reference.inference.weights import (
    read_weights,
)

ROOT = REFERENCE / "tensor"


@pytest.mark.parametrize("task", ["dipole", "polar"])
def test_tensor_prediction(task: str) -> None:
    """Preserve site order and image contributions for both neighbor sources."""
    import torch

    from deepmd.atomistic.frames import (
        AtomicFrames,
    )
    from deepmd.dpmodel.composition.evaluation.selection import (
        BaseModel,
    )
    from deepmd.dpmodel.neighbor.local.graph import (
        NeighborGraph,
        NeighborSelection,
    )
    from deepmd.execution.geometry.frames import (
        GraphInputs,
        forward_graph,
    )
    from deepmd.infer import (
        open_session,
    )

    record = read_weights(ROOT / f"{task}.json")
    model = BaseModel.deserialize(record["model"]).to(default_device()).eval()
    model.restore_neighborhood(record["bounded_neighbors"])
    case = json.loads((ROOT / "case.json").read_text())
    coord = torch.tensor(case["coord"], dtype=torch.float64, device=default_device())
    box = torch.tensor(case["box"], dtype=torch.float64, device=default_device())
    atype = torch.tensor(case["atype"], device=default_device())
    mapping = torch.tensor(case["mapping"], device=default_device())
    shifts = torch.tensor(case["shifts"], dtype=coord.dtype, device=default_device())
    nlist = torch.tensor(case["nlist"], device=default_device())

    local = forward_graph(
        model, coord[None], atype[None], box[None], do_atomic_virial=True
    )
    # Keep an independent node for each periodic image. Only local centers
    # contribute to the global tensor and all nodes receive derivatives.
    positions = coord[mapping] + shifts @ box
    dst, slot = torch.where(nlist >= 0)
    src = nlist[dst, slot]
    graph = NeighborGraph(
        n_node=atype.new_tensor([mapping.numel()]),
        edge_index=torch.stack((src, dst)),
        edge_vec=positions[src] - positions[dst],
        edge_mask=torch.ones_like(src, dtype=torch.bool),
        selection=NeighborSelection(sum(model.get_sel()), positions, None),
    )
    owned = atype.numel()
    inputs = GraphInputs.from_graph(
        graph, atype[mapping], n_local=atype.new_tensor([owned])
    )
    extended = inputs.evaluate(model, {}, do_atomic_virial=True)

    def check(key: str, actual: torch.Tensor) -> None:
        expected = torch.tensor(case[key], dtype=torch.float64, device=default_device())
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-11)

    frames = AtomicFrames(coord, atype, cell=box, pbc=True)
    with open_session(model) as session:
        result = session.prepare(outputs=tuple(session.output_specs))(frames)
        if task == "polar":
            with pytest.raises(ValueError, match="Unknown output"):
                session.prepare(outputs=("polar_force",))
    total = f"global_{task}"
    assert result.contributions(total)[0].tolist() == case["mask"]
    check(total, result[total][0].flatten())
    if task == "dipole":
        assert result.valid("dipole_force").all()
        check("force", result["dipole_force"][0])
        check("virial", result["dipole_virial"][0].reshape(3, 9))
        check("atom_virial", result["dipole_atom_virial"][0].reshape(3, owned, 9))

    for values, mask in (
        (result[task][0], result.valid(task)[0]),
        (local[task][0], local["mask"][0]),
        (extended[task][:owned], extended["mask"][:owned]),
    ):
        assert mask.tolist() == case["mask"]
        check(task, values.reshape(owned, -1))
    for result in (local, extended):
        check(f"global_{task}", result[f"global_{task}"][0].flatten())
        if task == "dipole":
            check("virial", result["virial"][0])

    if task == "dipole":
        for key, image_key in (
            ("force", "extended_force"),
            ("atom_virial", "extended_virial"),
        ):
            physical = local[key][0]
            images = extended[key]
            check(key, physical.transpose(0, 1))
            check(image_key, images.transpose(0, 1))
            folded = torch.zeros_like(physical).index_add_(0, mapping, images)
            torch.testing.assert_close(folded, physical, rtol=0, atol=1e-11)
