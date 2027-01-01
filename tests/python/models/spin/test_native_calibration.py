# SPDX-License-Identifier: LGPL-3.0-or-later
"""Native spin calibration, graph evaluation and parameter sharing."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    BaseModel,
    NativeSpinEnergyModel,
)
from deepmd.dpmodel.neighbor.local.neighborhood import (
    build_batch_graph,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
    forward_graph,
)
from tests.cases.compositions.native_spin import (
    build_response_model,
)
from tests.cases.model_inputs.dpa4 import (
    nio_model_config,
)


def test_spin_predictions_bias_and_reload() -> None:
    """Calibration and public predictions read the same atomic moments."""
    model = build_response_model(seed=11)
    rng = np.random.default_rng(5)
    coord = torch.from_numpy(rng.uniform(0.5, 5.5, size=(1, 6, 3)))
    atype = torch.tensor([[0, 0, 1, 0, 1, 1]])
    spin = torch.from_numpy(rng.normal(size=coord.shape))
    box = 8.0 * torch.eye(3, dtype=coord.dtype)[None]
    out = forward_graph(model, coord, atype, spin=spin, box=box)
    assert out["energy"].shape == (1, 1)
    assert out["atom_energy"].shape == (1, 6, 1)
    torch.testing.assert_close(out["mask_mag"][..., 0], atype == 0)
    assert {"mask_mag", "force_mag", "energy", "force"} <= set(
        model.translated_output_def()
    )
    doubled = forward_graph(model, coord, atype, spin=2.0 * spin, box=box)
    assert not torch.allclose(out["energy"], doubled["energy"])
    graph, types, _ = build_batch_graph(
        model.atomic_model, coord, atype, box, bounded_neighbors=False
    )
    flat = GraphInputs(graph, types, spin.reshape(-1, 3)).evaluate(model, {})
    for name in ("energy", "force", "force_mag"):
        torch.testing.assert_close(
            flat[name].reshape_as(out[name]), out[name], rtol=1e-12, atol=1e-12
        )
    with pytest.raises(ValueError, match="spin"):
        forward_graph(model, coord, atype, spin=spin[:, :1], box=box)

    data = model.serialize()
    shifts = coord.new_tensor([0.7, -1.2])
    for moments, reference in ((spin, out), (2.0 * spin, doubled)):
        calibrated = BaseModel.deserialize(data).cpu().eval()
        initial = calibrated.get_out_bias().clone()
        sample = {
            "coord": coord,
            "atype": atype,
            "box": box,
            "spin": moments,
            "atom_energy": reference["atom_energy"].detach() + shifts[atype, None],
            "find_atom_energy": np.float32(1.0),
        }
        calibrated.change_out_bias([sample])
        delta = calibrated.get_out_bias() - initial
        torch.testing.assert_close(delta[0, :, 0], shifts, rtol=1e-12, atol=1e-12)

    assert data["type"] == "native_spin"
    restored = BaseModel.deserialize(data).cpu().eval()
    assert isinstance(restored, NativeSpinEnergyModel)
    actual = forward_graph(restored, coord, atype, spin=spin, box=box)
    torch.testing.assert_close(out["energy"], actual["energy"], rtol=1e-12, atol=1e-12)


def test_spin_free_replica_shares_common_layers() -> None:
    base = build_response_model(seed=3)
    config = nio_model_config()
    # Native spin implies parity, which a spin-free replica sets explicitly.
    config["descriptor"]["parity"] = True
    replica = build(config).cpu().train()
    descriptor = replica.atomic_model.descriptor
    standalone = descriptor.state_dict().keys()
    base_descriptor = base.atomic_model.descriptor
    descriptor.share_params(base_descriptor, 0)

    assert descriptor.spin_embedding is None
    assert descriptor.training and not base_descriptor.training
    assert descriptor.env_seed_embedding is not base_descriptor.env_seed_embedding
    assert descriptor.state_dict().keys() == standalone
    shared = dict(base_descriptor.named_parameters())
    for name, parameter in descriptor.named_parameters():
        assert parameter is shared[name], name
    with pytest.raises(ValueError, match="native-spin branch"):
        base_descriptor.share_params(build(config).atomic_model.descriptor, 0)
