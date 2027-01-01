# SPDX-License-Identifier: LGPL-3.0-or-later
"""Deployment with independent frame counts, atom counts and condition widths."""

import copy
from pathlib import (
    Path,
)

import pytest
import torch

from deepmd import (
    infer,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.execution.programs.graph import (
    forward_graph,
)
from deepmd.execution.programs.samples import (
    sample_geometry,
)
from deepmd.structures import (
    AtomicFrames,
)

from ...cases.models.bounded_descriptors import (
    DPA2_CONFIG,
    se_e2_a_child,
)
from ...cases.models.dpa1 import (
    SMALL_DPA1_CONFIG,
)
from .frames import (
    ENERGY,
    assert_frame_outputs,
    freeze_frames,
)

pytestmark = pytest.mark.cpu_ci


@pytest.mark.parametrize(
    ("family", "condition", "width"),
    [("se_a", "fparam", 7), ("dpa1", "aparam", 2), ("dpa2", "fparam", 2)],
)
def test_dynamic_conditions(
    tmp_path: Path, family: str, condition: str, width: int
) -> None:
    """A fixed channel count can coincide with a runtime frame or atom count."""
    if family == "se_a":
        config = {
            "type_map": ["O"],
            "descriptor": {**se_e2_a_child(), "sel": [1]},
            "fitting_net": {"neuron": [16, 16], "seed": 1},
        }
    elif family == "dpa1":
        config = copy.deepcopy(SMALL_DPA1_CONFIG)
        config["descriptor"].update(sel=2, attn_layer=1)
    else:
        config = copy.deepcopy(DPA2_CONFIG)
        config["descriptor"]["repformer"].update(nsel=3, nlayers=2)
    config["fitting_net"][f"numb_{condition}"] = width
    model = build(config).cpu().eval()
    model.restore_neighborhood(True)
    frozen = freeze_frames(model, tmp_path / "bounded.pt2")
    assert frozen.package.info.bounded_neighbors
    assert frozen.package.info.input_specs[condition].axes[-1] == width
    for nf, count in ((3, 11), (1, 7), (1, 1)):
        xyz, types, box = sample_geometry(
            model,
            nframes=nf,
            nloc=count,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )
        shape = (nf, count, width) if condition == "aparam" else (nf, width)
        values = torch.linspace(0.1, 0.9, torch.Size(shape).numel(), dtype=xyz.dtype)
        values = values.reshape(shape)
        fields = {condition: values}
        cell = box.reshape(nf, 3, 3)
        frames = AtomicFrames(xyz, types, pbc=True, cell=cell, conditions=fields)
        reference = forward_graph(
            model, xyz, types, box=cell, do_atomic_virial=True, **fields
        )
        result = frozen(frames)
        assert_frame_outputs(result, reference)
        if nf == 3:
            values[1] += 0.5
            changed = frozen(frames)
            assert not torch.allclose(result["energy"][1], changed["energy"][1])
            torch.testing.assert_close(result["energy"][::2], changed["energy"][::2])


def test_bounded_dpa2_without_site_virials(tmp_path: Path) -> None:
    """The absence of site virials leaves site energies and total virials available."""
    model = build(copy.deepcopy(DPA2_CONFIG)).cpu().eval()
    model.restore_neighborhood(True)
    path = tmp_path / "bounded.pt2"
    outputs = ENERGY[:-1]
    frozen = freeze_frames(model, path, outputs)
    assert frozen.package.info.bounded_neighbors
    with infer.open_session(path, device="cpu") as session:
        with pytest.raises(ValueError, match="atom_virial"):
            session.prepare(outputs=("atom_virial",))
    xyz = torch.tensor(
        [
            [[0, 0, 0], [0.9, 0, 0], [-0.3, 0.8, 0]],
            [[0, 0, 0], [1.1, 0, 0], [-0.3, 0.8, 0]],
        ],
        dtype=torch.float64,
    )
    types = torch.tensor([[0, 1, 1], [0, 1, 1]])
    for cell in (None, 10 * torch.eye(3, dtype=xyz.dtype).repeat(2, 1, 1)):
        frames = AtomicFrames(xyz, types, pbc=cell is not None, cell=cell)
        result = frozen(frames)
        assert tuple(result) == outputs
        assert_frame_outputs(result, forward_graph(model, xyz, types, box=cell))
