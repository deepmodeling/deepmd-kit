# SPDX-License-Identifier: LGPL-3.0-or-later
"""Periodic model predictions with conditions, external images and exclusions."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.options.model.composition import (
    model_args,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
    forward_graph,
)
from deepmd.execution.search.dense import (
    extend_input_and_build_neighbor_list,
)
from deepmd.tensors.transfer import (
    to_torch_tensor,
)
from tests.cases.data.graphs import (
    FixedNeighbors,
)
from tests.cases.data.water import (
    water_inputs,
)
from tests.python.models.outputs.reference.model_predictions import (
    assert_predictions,
)
from tests.python.models.outputs.reference.periodic_water import (
    attention_energy_config,
    blended_energy_config,
    dpa3_descriptor_config,
    standard_model_config,
)

_ENERGY = frozenset({"energy", "atom_energy"})


@pytest.mark.parametrize(
    ("case", "kind", "pairs", "atoms"),
    [
        ("excluded-atoms", "se", [], [1]),
        ("excluded-pairs", "se", [[0, 1]], []),
        ("linear-average", "linear", [], []),
        ("linear-excluded", "linear", [[0, 1]], [1]),
        ("zbl-atoms", "zbl", [], [1]),
        ("zbl-pairs", "zbl", [[0, 1]], []),
    ],
)
def test_energy_exclusions(case: str, kind: str, pairs: list, atoms: list) -> None:
    if kind == "linear":
        config = {
            "type": "linear_ener",
            "type_map": ["O", "H", "B"],
            "models": [attention_energy_config(seed) for seed in (1, 2)],
            "weights": "mean",
        }
    elif kind == "zbl":
        config = blended_energy_config()
    else:
        config = standard_model_config(
            {"neuron": [5, 5]},
            {"rcut_smth": 0.5, "neuron": [3, 6], "axis_neuron": 2},
        )
    config.update(pair_exclude_types=pairs, atom_exclude_types=atoms)
    model = build(model_args().normalize_value(config))
    output = forward_graph(
        model, *map(to_torch_tensor, water_inputs()), request=_ENERGY
    )
    assert_predictions(case, {key: output[key] for key in _ENERGY})


@pytest.mark.parametrize(
    ("case", "pairs", "atoms"),
    [("images", [], []), ("images-excluded", [[0, 1]], [1])],
)
def test_external_images(case: str, pairs: list, atoms: list) -> None:
    """Image nodes can contribute to local sites but never to the frame sum."""
    config = standard_model_config(
        {"neuron": [5, 5]},
        {"rcut_smth": 0.5, "neuron": [3, 6], "axis_neuron": 2},
    )
    config.update(pair_exclude_types=pairs, atom_exclude_types=atoms)
    model = build(model_args().normalize_value(config))
    coord, atype, box = water_inputs()
    positions, types, _, slots = extend_input_and_build_neighbor_list(
        coord,
        atype,
        model.get_rcut(),
        model.get_sel(),
        box=box,
        pair_excl=PairExclusions(2, [tuple(pair) for pair in pairs]) if pairs else None,
    )
    nloc, nall = atype.shape[1], types.shape[1]
    images = FixedNeighbors(
        positions,
        types,
        np.pad(slots, ((0, 0), (0, nall - nloc), (0, 0)), constant_values=-1),
        np.arange(nall)[None],
    )
    graph, flat = images.graph(model.atomic_model, to_torch_tensor)
    inputs = GraphInputs.from_graph(graph, flat, n_local=flat.new_tensor([nloc]))
    result = inputs.evaluate(model, {}, request=_ENERGY)
    assert_predictions(
        case,
        {"energy": result["energy"], "atom_energy": result["atom_energy"][None, :nloc]},
    )


@pytest.mark.parametrize(
    ("case", "mode", "smooth"),
    [
        ("strip", "strip", False),
        ("concat", "concat", False),
        ("smooth-strip", "strip", True),
    ],
)
def test_attention_energy(case: str, mode: str, smooth: bool) -> None:
    config = {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "se_atten",
            "sel": 40,
            "rcut_smth": 0.5,
            "rcut": 6.0,
            "neuron": [3, 6],
            "resnet_dt": False,
            "axis_neuron": 2,
            "seed": 1,
            "attn": 128,
            "attn_layer": 0,
            "precision": "float64",
            "tebd_input_mode": mode,
            "smooth_type_embedding": smooth,
        },
        "fitting_net": {
            "neuron": [5, 5],
            "resnet_dt": True,
            "precision": "float64",
            "seed": 1,
        },
    }
    model = build(model_args().normalize_value(config))
    result = forward_graph(
        model, *map(to_torch_tensor, water_inputs()), request=_ENERGY
    )
    assert_predictions(case, {key: result[key] for key in _ENERGY})


@pytest.mark.parametrize("conditioned", [True, False], ids=["charge-spin", "ordinary"])
def test_charge_spin_defaults(conditioned: bool) -> None:
    descriptor = dpa3_descriptor_config()
    descriptor["add_chg_spin_ebd"] = conditioned
    if conditioned:
        descriptor["default_chg_spin"] = [5.0, 1.0]
    config = {
        "type_map": ["O", "H"],
        "descriptor": descriptor,
        "fitting_net": {"neuron": [10, 10], "precision": "float64", "seed": 1},
    }
    model = build(model_args().normalize_value(config))
    coords, atype, box = map(to_torch_tensor, water_inputs())

    def predict(state: list[float] | None = None) -> dict[str, torch.Tensor]:
        charge_spin = coords.new_tensor([state]) if state is not None else None
        result = forward_graph(
            model, coords, atype, box, charge_spin=charge_spin, request=_ENERGY
        )
        return {key: result[key] for key in _ENERGY}

    default = predict()
    if not conditioned:
        assert_predictions("unconditioned", default)
        return
    assert_predictions("charge-default", default)
    torch.testing.assert_close(default, predict([5.0, 1.0]), rtol=1e-10, atol=1e-10)
    changed = predict([1.0, 2.0])
    assert_predictions("charge-explicit", changed)
    assert not torch.allclose(
        default["energy"], changed["energy"], rtol=1e-10, atol=1e-10
    )
