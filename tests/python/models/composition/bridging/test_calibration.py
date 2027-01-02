# SPDX-License-Identifier: LGPL-3.0-or-later
"""Analytical bridging, energy calibration and model checkpoints."""

import copy
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd import (
    checkpoint,
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    BaseModel,
    EnergyModel,
    LinearEnergyModel,
)
from deepmd.dpmodel.composition.terms.inner_potential import (
    InnerPotentialAtomicModel,
)
from deepmd.dpmodel.composition.terms.linear import (
    LinearEnergyAtomicModel,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.transfer import (
    to_torch_tensor,
)
from tests.cases.compositions.bridging import (
    CLAMP,
    TRUNCATION,
    TYPE_MAP,
    ZBL_CONFIG,
)
from tests.cases.reference.physics.zbl import (
    ZBLReference,
)
from tests.python.models.composition.bridging.zbl_dimer import (
    periodic_zbl_dimer,
)


def _close_pair_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(5)
    coord = rng.uniform(1.5, 5.5, size=(1, 6, 3))
    coord[0, 1] = coord[0, 0] + np.array([0.9, 0.0, 0.0])  # close Ni-Ni pair
    atype = np.array([[0, 0, 1, 0, 1, 1]], dtype=np.int64)
    box = 8.0 * np.eye(3, dtype=np.float64)[None]
    return coord, atype, box


def test_single_precision_bridge() -> None:
    """The analytical child inherits the descriptor precision on reload."""
    config = copy.deepcopy(ZBL_CONFIG)
    for component in ("descriptor", "fitting_net"):
        config[component]["precision"] = "float32"
    model = build(config)
    inner = model.atomic_model.models[1]
    assert inner.potential.pair_table.dtype == torch.float32
    restored = type(inner).deserialize(inner.serialize())
    assert restored.potential.pair_table.dtype == torch.float32


def test_bridged_energies_and_checkpoint(tmp_path: Path) -> None:
    """Check the analytical energy against all open-boundary pairs and restored weights."""
    coord, atype, box = _close_pair_inputs()
    model = build(ZBL_CONFIG)
    atomic = model.atomic_model
    learned, inner = atomic.models
    assert isinstance(atomic, LinearEnergyAtomicModel)
    assert isinstance(inner, InnerPotentialAtomicModel)
    assert atomic.weights == "sum"
    assert learned.descriptor.contact_clamp.inner == CLAMP
    assert inner.potential.truncation == TRUNCATION
    assert inner.potential.pair_table.dtype == torch.float64
    baseline = EnergyModel(atomic_model_=learned)
    pair_sum = ZBLReference(TYPE_MAP, TRUNCATION).total(coord[0], atype[0])
    assert pair_sum > 1e-3
    coords, types, cells = map(to_torch_tensor, (coord, atype, box))
    contribution = (
        forward_graph(model, coords, types)["energy"]
        - forward_graph(baseline, coords, types)["energy"]
    )
    torch.testing.assert_close(
        contribution,
        torch.full_like(contribution, pair_sum),
        rtol=1e-10,
        atol=1e-10,
    )
    x, elements, cell, expected = periodic_zbl_dimer()
    dimer = tuple(map(to_torch_tensor, (x, elements, cell)))
    contribution = (
        forward_graph(model, *dimer)["energy"]
        - forward_graph(baseline, *dimer)["energy"]
    )
    torch.testing.assert_close(
        contribution,
        torch.full_like(contribution, expected),
        rtol=1e-10,
        atol=1e-10,
    )
    periodic = forward_graph(model, coords, types, box=cells)
    nlh = build({**ZBL_CONFIG, "bridging_method": "nlh"})
    nlh_energy = forward_graph(nlh, coords, types, box=cells)["energy"]
    assert abs((periodic["energy"] - nlh_energy).item()) > 1e-6
    for mode, source in (("ZBL", model), ("NLH", nlh)):
        energy = forward_graph(source, coords, types, box=cells, method="dense")[
            "energy"
        ]
        data = source.serialize()
        assert data["type"] == "linear"
        assert data["models"][1]["mode"] == mode
        restored = BaseModel.deserialize(data)
        assert isinstance(restored, LinearEnergyModel)
        potential = restored.atomic_model.models[1].potential
        assert potential.mode == mode
        assert potential.pair_table.dtype == torch.float64
        torch.testing.assert_close(
            potential.pair_table,
            source.atomic_model.models[1].potential.pair_table,
            rtol=1e-12,
            atol=0,
        )
        public = forward_graph(restored, coords, types, box=cells)
        torch.testing.assert_close(public["energy"], energy, rtol=1e-12, atol=0)
        torch.testing.assert_close(
            public["atom_energy"].sum(dim=1), energy, rtol=1e-12, atol=0
        )

    with pytest.raises(ValueError, match="No pretrained weights"):
        model.change_type_map(["O", "Ni", "Cs"])
    assert model.get_type_map() == TYPE_MAP
    torch.testing.assert_close(
        forward_graph(model, coords, types, box=cells)["energy"],
        periodic["energy"],
        rtol=0,
        atol=0,
    )
    path = tmp_path / "bridged.pt"
    checkpoint.write(path, model)
    frames = AtomicFrames(coord, atype, TYPE_MAP, pbc=True, cell=box)
    with infer.open_session(path) as session:
        assert session.type_map == tuple(TYPE_MAP)
        result = session.predict(frames, outputs=("energy", "atom_energy"))
    for name in ("energy", "atom_energy"):
        np.testing.assert_allclose(
            result[name], periodic[name].detach().cpu().numpy()[..., 0], rtol=1e-12
        )


def test_bridged_preset_belongs_to_output_statistics() -> None:
    cfg = copy.deepcopy(ZBL_CONFIG)
    cfg["preset_out_bias"] = {"energy": {"Ni": 2.0, "O": 1.0}}
    model = build(cfg)
    am = model.atomic_model
    assert am.preset_out_bias == {"energy": [[2.0], [1.0]]}
    coord, atype, box = _close_pair_inputs()
    inputs = tuple(map(to_torch_tensor, (coord, atype, box)))
    before = forward_graph(model, *inputs)["energy"]
    sampled = [
        {
            "coord": coord,
            "atype": atype,
            "box": box,
            "natoms": np.array([[6, 6, 3, 3]]),
            "energy": np.array([[9.0]]),
            "find_energy": 1.0,
        }
    ]
    am.change_out_bias(sampled, bias_adjust_mode="set-by-statistic")
    torch.testing.assert_close(
        am.out_bias.reshape(-1), am.out_bias.new_tensor([2.0, 1.0])
    )
    after = forward_graph(model, *inputs)["energy"]
    torch.testing.assert_close(
        after - before, torch.full_like(after, 9.0), atol=1e-10, rtol=0
    )
    loaded = BaseModel.deserialize(model.serialize())
    assert loaded.atomic_model.preset_out_bias == am.preset_out_bias
    torch.testing.assert_close(loaded.atomic_model.out_bias, am.out_bias)


def test_conditioning_and_exclusions() -> None:
    """The bridge exposes all inputs and exclusions of the physical model."""
    plain = build(ZBL_CONFIG)
    assert plain.atomic_model.atom_exclude_types == []
    assert plain.atomic_model.pair_exclude_types == []
    assert not plain.has_chg_spin_ebd() and plain.get_dim_chg_spin() == 0
    config = copy.deepcopy(ZBL_CONFIG)
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[1.0, 2.0])
    config["pair_exclude_types"] = [[0, 1]]
    config["atom_exclude_types"] = [1]
    model = build(config)
    assert model.has_chg_spin_ebd()
    assert model.get_dim_chg_spin() == 2
    assert model.get_default_chg_spin() == [1.0, 2.0]
    assert model.atomic_model.pair_exclude_types == [[0, 1]]
    assert model.atomic_model.atom_exclude_types == [1]
    # An excluded O-O dimer has no atomic contribution, even at short range.
    coord = np.array([[[0.0, 0.0, 0.0], [0.8, 0.0, 0.0]]])
    result = forward_graph(
        model,
        to_torch_tensor(coord),
        to_torch_tensor(np.array([[1, 1]])),
        charge_spin=to_torch_tensor(np.array([[1.0, 2.0]])),
    )
    assert torch.count_nonzero(result["atom_energy"]) == 0


def test_bridged_spin_consumer() -> None:
    config = {
        **ZBL_CONFIG,
        "spin": {"use_spin": [True, False], "scheme": "native:exchange"},
        "pair_exclude_types": [[0, 1]],
    }
    atomic = build(config).atomic_model
    learned, inner = atomic.models
    assert atomic.supports_native_spin()
    assert not inner.supports_native_spin()
    assert learned.descriptor.spin_mode == "exchange"
    assert atomic.pair_exclude_types == [[0, 1]]


def test_bridged_frame_parameters() -> None:
    """The analytical child preserves the learned model's frame defaults."""
    config = copy.deepcopy(ZBL_CONFIG)
    config["fitting_net"].update(numb_fparam=3, default_fparam=[0.1, 0.2, 0.3])
    bridged = build(config)
    assert bridged.get_dim_fparam() == 3
    assert bridged.has_default_fparam()
    assert bridged.get_default_fparam() == [0.1, 0.2, 0.3]


def test_set_by_statistic_fits_raw_labels() -> None:
    """Set-by-statistic fits raw labels independently of both child energies."""
    model = build(copy.deepcopy(ZBL_CONFIG))
    rng = np.random.default_rng(5)
    coord = rng.uniform(1.0, 2.5, size=(1, 4, 3))
    box = (np.eye(3) * 8.0).reshape(1, 9)
    samples, labels, counts_rows = [], [], []
    for types in ([[0, 0, 1, 1]], [[0, 1, 1, 1]]):
        counts = np.bincount(np.asarray(types[0]), minlength=2)
        label = float(rng.normal())
        samples.append(
            {
                "coord": coord,
                "atype": np.array(types),
                "box": box,
                "energy": np.array([[label]]),
                "find_energy": np.float32(1.0),
                "natoms": np.array([[4, 4, *counts]]),
            }
        )
        labels.append(label)
        counts_rows.append(counts)
    # A nonzero initial bias distinguishes replacement from an additive update.
    model.atomic_model.out_bias.fill_(1.0)
    model.atomic_model.compute_or_load_out_stat(samples)
    bias = model.atomic_model.out_bias.cpu().numpy().reshape(-1)[:2]
    raw_fit = np.linalg.solve(np.array(counts_rows, dtype=np.float64), np.array(labels))
    np.testing.assert_allclose(bias, raw_fit, atol=1.0e-8)
    # Idempotence: repeating the call from the fitted state must land on
    # the same raw-label fit again.
    model.atomic_model.compute_or_load_out_stat(samples)
    repeated_bias = model.atomic_model.out_bias.cpu().numpy().reshape(-1)[:2]
    np.testing.assert_allclose(repeated_bias, raw_fit, atol=1.0e-8)
