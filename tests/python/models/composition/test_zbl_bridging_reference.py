# SPDX-License-Identifier: LGPL-3.0-or-later
"""Analytical bridging, energy calibration and portable model records."""

import copy
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.config.factory import (
    get_model,
)
from deepmd.dpmodel.atomic_model.dp_atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.atomic_model.inner_potential import (
    InnerPotentialAtomicModel,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    LinearEnergyAtomicModel,
)
from deepmd.dpmodel.model import (
    BaseModel,
    EnergyModel,
    LinearEnergyModel,
)

from ....cases.models.bridging import (
    CLAMP,
    TRUNCATION,
    TYPE_MAP,
    ZBL_CONFIG,
)
from .zbl import (
    ZBLReference,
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
    model = get_model(config)
    inner = model.atomic_model.models[1]
    assert inner.potential.pair_table.dtype == np.float32
    restored = type(inner).deserialize(inner.serialize())
    assert restored.potential.pair_table.dtype == np.float32


def test_bridged_energies_and_portable_records(tmp_path: Path) -> None:
    """Check the analytical energy against all open-boundary pairs and reload .dp."""
    from deepmd.dpmodel.serialization import (
        save_dp_model,
    )
    from deepmd.infer import (
        DeepPot,
    )

    coord, atype, box = _close_pair_inputs()
    model = get_model(ZBL_CONFIG)
    atomic = model.atomic_model
    learned, inner = atomic.models
    assert isinstance(atomic, LinearEnergyAtomicModel)
    assert isinstance(inner, InnerPotentialAtomicModel)
    assert atomic.weights == "sum"
    assert learned.descriptor.contact_clamp.inner == CLAMP
    assert inner.potential.truncation == TRUNCATION
    assert inner.potential.pair_table.dtype == np.float64
    assert atomic.atom_exclude_types == [] and atomic.atom_excl is None
    assert atomic.pair_exclude_types == []
    assert not model.has_chg_spin_ebd()
    assert model.get_dim_chg_spin() == 0

    baseline = EnergyModel(atomic_model_=learned)
    pair_sum = ZBLReference(TYPE_MAP, TRUNCATION).total(coord[0], atype[0])
    assert pair_sum > 1e-3
    np.testing.assert_allclose(
        model(coord, atype)["energy"] - baseline(coord, atype)["energy"],
        pair_sum,
        rtol=1e-10,
        atol=1e-10,
    )
    periodic = model(coord, atype, box=box)
    assert (
        periodic["energy"] - baseline(coord, atype, box=box)["energy"]
    ).item() > 1e-3

    nlh = get_model({**ZBL_CONFIG, "bridging_method": "nlh"})
    nlh_energy = nlh(coord, atype, box=box)["energy"]
    assert abs((periodic["energy"] - nlh_energy).item()) > 1e-6
    for mode, source in (("ZBL", model), ("NLH", nlh)):
        energy = source.call_common(
            coord, atype, box=box, neighbor_graph_method="dense"
        )["energy_redu"]
        data = source.serialize()
        assert data["type"] == "linear"
        assert data["models"][1]["mode"] == mode
        restored = BaseModel.deserialize(data)
        assert isinstance(restored, LinearEnergyModel)
        potential = restored.atomic_model.models[1].potential
        assert potential.mode == mode
        assert potential.pair_table.dtype == np.float64
        np.testing.assert_allclose(
            potential.pair_table,
            source.atomic_model.models[1].potential.pair_table,
            rtol=1e-12,
        )
        public = restored(coord, atype, box=box)
        np.testing.assert_allclose(public["energy"], energy, rtol=1e-12)
        np.testing.assert_allclose(
            public["atom_energy"].sum(axis=1), energy, rtol=1e-12
        )

    path = str(tmp_path / "bridged.dp")
    save_dp_model(path, {"model": model.serialize()})
    with DeepPot(path) as potential:
        total, _, _, atomic_energy, _ = potential.eval(
            coord, box, atype[0], atomic=True
        )
    np.testing.assert_allclose(total, periodic["energy"], rtol=1e-12)
    np.testing.assert_allclose(atomic_energy, periodic["atom_energy"], rtol=1e-12)


def test_bridged_preset_belongs_to_output_statistics() -> None:
    cfg = copy.deepcopy(ZBL_CONFIG)
    cfg["preset_out_bias"] = {"energy": {"Ni": 2.0, "O": 1.0}}
    model = get_model(cfg)
    am = model.atomic_model
    assert am.preset_out_bias == {"energy": [[2.0], [1.0]]}
    coord, atype, box = _close_pair_inputs()
    before = model.call_common(coord, atype, box=box, neighbor_graph_method="dense")[
        "energy_redu"
    ]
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
    np.testing.assert_allclose(np.asarray(am.out_bias).reshape(-1), [2.0, 1.0])
    after = model.call_common(coord, atype, box=box, neighbor_graph_method="dense")[
        "energy_redu"
    ]
    np.testing.assert_allclose(after - before, 9.0, atol=1e-10)
    loaded = BaseModel.deserialize(model.serialize())
    assert loaded.atomic_model.preset_out_bias == am.preset_out_bias
    np.testing.assert_allclose(loaded.atomic_model.out_bias, am.out_bias)


def test_linear_graph_requires_compatible_neighborhoods() -> None:
    """A bounded component cannot truncate an analytical full-cutoff term."""

    class BoundedTerm(InnerPotentialAtomicModel):
        def requires_full_neighbor_list(self) -> bool:
            return False

        def uses_graph_lower(self) -> bool:
            return False

    inputs = {"type_map": ["Ni", "O"], "rcut": 4.0, "sel": [8]}
    full = InnerPotentialAtomicModel(**inputs)
    compatible = LinearEnergyAtomicModel(
        [full, InnerPotentialAtomicModel(**inputs)], type_map=["Ni", "O"], weights="sum"
    )
    assert compatible.uses_graph_lower()
    assert not compatible.supports_native_spin()
    mixed = LinearEnergyAtomicModel(
        [full, BoundedTerm(**inputs)], type_map=["Ni", "O"], weights="sum"
    )
    assert not mixed.uses_graph_lower()
    assert mixed.requires_full_neighbor_list()
    with pytest.raises(ValueError, match="full neighbor list"):
        LinearEnergyModel(atomic_model_=mixed)


def test_conditioning_and_exclusions() -> None:
    """The bridge exposes all inputs and exclusions of the physical model."""
    config = copy.deepcopy(ZBL_CONFIG)
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[1.0, 2.0])
    config["pair_exclude_types"] = [[0, 1]]
    config["atom_exclude_types"] = [1]
    model = get_model(config)
    assert model.has_chg_spin_ebd()
    assert model.get_dim_chg_spin() == 2
    assert model.get_default_chg_spin() == [1.0, 2.0]
    assert model.atomic_model.pair_exclude_types == [[0, 1]]
    assert model.atomic_model.atom_exclude_types == [1]
    # An excluded O-O dimer has no atomic contribution, even at short range.
    coord = np.array([[[0.0, 0.0, 0.0], [0.8, 0.0, 0.0]]])
    result = model(coord, np.array([[1, 1]]), charge_spin=np.array([[1.0, 2.0]]))
    np.testing.assert_array_equal(result["atom_energy"], 0.0)


def test_bridged_spin_consumer() -> None:
    config = {
        **ZBL_CONFIG,
        "spin": {"use_spin": [True, False], "scheme": "native:exchange"},
        "pair_exclude_types": [[0, 1]],
    }
    atomic = get_model(config).atomic_model
    learned, inner = atomic.models
    assert atomic.supports_native_spin()
    assert not inner.supports_native_spin()
    assert learned.descriptor.spin_mode == "exchange"
    assert atomic.pair_exclude_types == [[0, 1]]


def _learned(dim: int, default: list[float] | None) -> DPAtomicModel:
    config = copy.deepcopy(ZBL_CONFIG)
    config.pop("bridging_method")
    config["fitting_net"].update(numb_fparam=dim, default_fparam=default)
    return get_model(config).atomic_model


def test_composition_frame_parameters() -> None:
    """Only children consuming frame parameters constrain their common default."""
    first = _learned(1, [1.0])
    with pytest.raises(ValueError, match="fparam dimension"):
        LinearEnergyAtomicModel(
            [first, _learned(2, None)], type_map=TYPE_MAP, weights="sum"
        )
    for default in ([1.0], [0.0], None):
        model = LinearEnergyAtomicModel(
            [first, _learned(1, default)], type_map=TYPE_MAP, weights="sum"
        )
        shared = default == [1.0]
        assert model.has_default_fparam() is shared
        assert model.get_default_fparam() == ([1.0] if shared else None)

    config = copy.deepcopy(ZBL_CONFIG)
    config["fitting_net"].update(numb_fparam=3, default_fparam=[0.1, 0.2, 0.3])
    bridged = get_model(config)
    assert bridged.get_dim_fparam() == 3
    assert bridged.has_default_fparam()
    assert bridged.get_default_fparam() == [0.1, 0.2, 0.3]


def test_incompatible_intensive_terms(monkeypatch: pytest.MonkeyPatch) -> None:
    """Linear combinations require consistent intensive or extensive outputs."""
    first = InnerPotentialAtomicModel(type_map=TYPE_MAP, rcut=4.0)
    second = InnerPotentialAtomicModel(type_map=TYPE_MAP, rcut=4.0)
    monkeypatch.setattr(second, "get_intensive", lambda: True)
    with pytest.raises(ValueError, match="intensive and extensive"):
        LinearEnergyAtomicModel([first, second], type_map=TYPE_MAP, weights="sum")


def test_set_by_statistic_fits_raw_labels() -> None:
    """Set-by-statistic fits raw labels independently of both child energies."""
    model = get_model(copy.deepcopy(ZBL_CONFIG))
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
    model.atomic_model.out_bias = np.ones_like(model.atomic_model.out_bias)
    model.atomic_model.compute_or_load_out_stat(samples)
    bias = np.asarray(model.atomic_model.out_bias).reshape(-1)[:2]
    raw_fit = np.linalg.solve(np.array(counts_rows, dtype=np.float64), np.array(labels))
    np.testing.assert_allclose(bias, raw_fit, atol=1.0e-8)
    # Idempotence: repeating the call from the fitted state must land on
    # the same raw-label fit again.
    model.atomic_model.compute_or_load_out_stat(samples)
    repeated_bias = np.asarray(model.atomic_model.out_bias).reshape(-1)[:2]
    np.testing.assert_allclose(repeated_bias, raw_fit, atol=1.0e-8)
