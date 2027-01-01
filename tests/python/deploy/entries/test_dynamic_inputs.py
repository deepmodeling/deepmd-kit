# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
from pathlib import (
    Path,
)

import pytest
import torch

from deepmd import (
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.execution.binding.samples import (
    sample_geometry,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from tests.cases.model_inputs.dpa1 import (
    SMALL_DPA1_CONFIG,
)
from tests.cases.model_inputs.dpa2 import (
    DPA2_CONFIG,
)
from tests.cases.model_inputs.dpa4c import (
    _compressed_config,
    _config,
    activate_charge_projection,
)
from tests.cases.model_inputs.se_a import (
    se_e2_a_child,
)
from tests.python.deploy.entries.frames import (
    ENERGY,
    freeze_frames,
)
from tests.support.deployment.artifacts.responses import (
    assert_energy_response,
)

pytestmark = pytest.mark.shard_group


@pytest.mark.cpu_ci
@pytest.mark.parametrize("compress", [False, True])
def test_dpa4c_site_responses(tmp_path: Path, compress: bool) -> None:
    """Test the full-precision model and the FP32 table without optional terms."""
    model = build(_compressed_config() if compress else _config()).cpu().eval()
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.1, 0.2, 0.3], [0.1, 1.3, 0.2]]],
        dtype=torch.float64,
    )
    types = torch.tensor([[0, 1, 0]])
    expected = forward_graph(model, coord, types, do_atomic_virial=True)
    model.train()
    state = torch.random.get_rng_state()
    frozen = freeze_frames(
        model, tmp_path / "sites.pt2", compression="required" if compress else "off"
    )
    assert model.training and not model.get_descriptor().compress
    torch.testing.assert_close(torch.random.get_rng_state(), state)
    assert (frozen.package.info.compression is not None) is compress
    assert "charge_spin" not in frozen.package.info.input_specs
    result = frozen(AtomicFrames(coord, types))
    assert all(expected[key].abs().max() > 1e-6 for key in result)
    if compress:
        assert_energy_response(result, expected, rtol=1e-4, atol=8e-6)
    else:
        assert_energy_response(result, expected)


@pytest.mark.cpu_ci
def test_dynamic_charge_spin(tmp_path: Path) -> None:
    """Explicit conditions apply per frame even after evaluating the default state."""
    config = _compressed_config()
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[2, 3])
    model = build(config).cpu().eval()
    activate_charge_projection(model)
    frozen = freeze_frames(model, tmp_path / "charged.pt2")
    assert frozen.package.info.default_values["charge_spin"] == (2, 3)
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.1, 0.2, 0.3], [0.1, 1.3, 0.2]]],
        dtype=torch.float64,
    ).repeat(2, 1, 1)
    types = torch.tensor([[0, 1, 0], [0, 1, 0]])
    default = frozen(AtomicFrames(coord, types))
    states = torch.tensor([[0, 1], [2, 3]], dtype=torch.int64)
    for charge in (states, states.flip(0), states):
        expected = forward_graph(
            model, coord, types, charge_spin=charge, do_atomic_virial=True
        )
        result = frozen(AtomicFrames(coord, types, conditions={"charge_spin": charge}))
        assert_energy_response(result, expected, rtol=1e-4, atol=8e-6)
        charged = charge[:, 0] == 2
        torch.testing.assert_close(
            result["energy"][charged], default["energy"][charged]
        )
        assert not torch.equal(result["energy"][0], result["energy"][1])


@pytest.mark.cpu_ci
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
        assert_energy_response(result, reference)
        if nf == 3:
            values[1] += 0.5
            changed = frozen(frames)
            assert not torch.allclose(result["energy"][1], changed["energy"][1])
            torch.testing.assert_close(result["energy"][::2], changed["energy"][::2])


@pytest.mark.cpu_ci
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
        assert_energy_response(
            result, forward_graph(model, xyz, types, box=cell), outputs
        )
