# SPDX-License-Identifier: LGPL-3.0-or-later
"""dpmodel tests for :class:`NativeSpinEnergyModel` (model-level native spin)."""

import numpy as np
import pytest

from deepmd.config.factory import (
    get_model,
)
from deepmd.dpmodel.atomic_model.geometry import (
    build_batch_graph,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.model.native_spin_model import (
    NativeSpinEnergyModel,
)

from ....cases.models.dpa4 import (
    jitter_zero_arrays,
    native_spin_config,
    nio_model_config,
)


def _jittered_model(seed: int) -> NativeSpinEnergyModel:
    """Activate residual projections so the predictions depend on spin."""
    config = native_spin_config()
    model = get_model(config)
    data = jitter_zero_arrays(model.serialize(), np.random.default_rng(seed))
    return BaseModel.deserialize(data)


def test_spin_predictions_bias_and_reload() -> None:
    """Calibration and public predictions read the same atomic moments."""
    model = _jittered_model(seed=11)
    rng = np.random.default_rng(5)
    coord = rng.uniform(0.5, 5.5, size=(1, 6, 3))
    atype = np.array([[0, 0, 1, 0, 1, 1]], dtype=np.int64)
    spin = rng.normal(size=coord.shape)
    box = 8.0 * np.eye(3)[None]
    out = model(coord, atype, spin, box=box)
    assert out["energy"].shape == (1, 1)
    assert out["atom_energy"].shape == (1, 6, 1)
    np.testing.assert_array_equal(out["mask_mag"][..., 0], atype == 0)
    assert {"mask_mag", "force_mag", "energy", "force"} <= set(
        model.translated_output_def()
    )
    doubled = model(coord, atype, 2.0 * spin, box=box)
    assert not np.allclose(out["energy"], doubled["energy"])
    graph, types, _ = build_batch_graph(
        model.atomic_model, coord, atype, box, bounded_neighbors=False
    )
    args = types, graph.n_node, graph.edge_index, graph.edge_vec, graph.edge_mask
    flat = model.call_lower_graph(*args, spin=spin.ravel())
    np.testing.assert_allclose(flat["energy_redu"], out["energy"], rtol=1e-12)
    with pytest.raises(ValueError, match="spin"):
        model.call_lower_graph(*args, spin=spin[0, :1])

    data = model.serialize()
    shifts = np.array([0.7, -1.2])
    for moments, reference in ((spin, out), (2.0 * spin, doubled)):
        calibrated = BaseModel.deserialize(data)
        initial = calibrated.get_out_bias().copy()
        sample = {
            "coord": coord,
            "atype": atype,
            "box": box,
            "spin": moments,
            "atom_energy": reference["atom_energy"] + shifts[atype, None],
            "find_atom_energy": np.float32(1.0),
        }
        calibrated.change_out_bias([sample])
        delta = calibrated.get_out_bias() - initial
        np.testing.assert_allclose(delta[0, :, 0], shifts, rtol=1e-12, atol=1e-12)

    assert data["type"] == "native_spin"
    restored = BaseModel.deserialize(data)
    assert isinstance(restored, NativeSpinEnergyModel)
    actual = restored(coord, atype, spin, box=box)
    np.testing.assert_allclose(out["energy"], actual["energy"], rtol=1e-12)


def test_spin_free_replica_shares_common_layers() -> None:
    base = _jittered_model(seed=3)
    config = nio_model_config()
    # Native spin implies parity, which a spin-free replica sets explicitly.
    config["descriptor"]["parity"] = True
    replica = get_model(config)
    standalone = replica.atomic_model.descriptor.serialize()["@variables"]
    descriptor = replica.atomic_model.descriptor
    base_descriptor = base.atomic_model.descriptor
    descriptor.share_params(base_descriptor, 0)

    assert descriptor.spin_embedding is None
    assert descriptor.env_seed_embedding is not base_descriptor.env_seed_embedding
    assert (
        descriptor.env_seed_embedding.g_layer1
        is base_descriptor.env_seed_embedding.g_layer1
    )
    assert descriptor.blocks is base_descriptor.blocks
    assert descriptor.serialize()["@variables"].keys() == standalone.keys()
    with pytest.raises(ValueError, match="native-spin branch"):
        base_descriptor.share_params(get_model(config).atomic_model.descriptor, 0)
