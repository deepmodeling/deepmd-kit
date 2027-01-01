# SPDX-License-Identifier: LGPL-3.0-or-later
"""Output definitions, fitted biases and normalization state for water models."""

from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)
from typing import (
    NamedTuple,
)

import h5py
import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    BaseModel,
)
from deepmd.dpmodel.options.model.composition import (
    model_args,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.execution.search.dense import (
    extend_input_and_build_neighbor_list,
)
from deepmd.tensors.transfer import (
    to_torch_tensor,
)
from deepmd.train.prepare.stat_cache import (
    StatFileSpec,
    open_stat_file,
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
    blended_energy_config,
    dpa3_descriptor_config,
    standard_model_config,
)
from tests.python.models.statistics.cache_checks import (
    check_cached_statistics,
    no_sampling,
)


class Head(NamedTuple):
    fitting: dict
    quantity: str
    width: int
    fields: tuple[str, str]
    derivatives: bool


_HEADS = {
    "energy": Head({}, "energy", 1, ("energy", "atom_energy"), True),
    "dipole": Head({"type": "dipole"}, "dipole", 3, ("global_dipole", "dipole"), True),
    "dos": Head({"type": "dos", "numb_dos": 2}, "dos", 2, ("dos", "atom_dos"), False),
    "polar": Head(
        {"type": "polar"}, "polarizability", 9, ("global_polar", "polar"), False
    ),
    "property": Head(
        {"type": "property", "property_name": "foo"},
        "foo",
        1,
        ("foo", "atom_foo"),
        False,
    ),
}
_OUTPUTS = {**_HEADS, "zbl": _HEADS["energy"]}


def _config(case: str) -> dict:
    if case == "zbl":
        return blended_energy_config()
    fit = {"numb_fparam": 2, "numb_aparam": 3, "default_fparam": [0.5, -0.3]}
    if case == "energy":
        return standard_model_config(
            {**fit, "neuron": [5, 5]},
            {"rcut_smth": 0.5, "neuron": [3, 6], "axis_neuron": 2},
        )
    return standard_model_config({**fit, **_HEADS[case].fitting})


@pytest.mark.parametrize("case", ["dipole", "dos", "polar", "property"])
def test_site_and_frame_predictions(case: str) -> None:
    head = _HEADS[case]
    config = standard_model_config({"numb_fparam": 0, **head.fitting})
    model = build(model_args().normalize_value(config))
    output = forward_graph(
        model, *map(to_torch_tensor, water_inputs()), request=frozenset(head.fields)
    )
    assert_predictions(
        case,
        {key: output[key] for key in head.fields},
        atol=1e-8 if head.width in (3, 9) else 1e-10,
    )


@pytest.mark.parametrize("case", _OUTPUTS)
def test_atomic_outputs(case: str) -> None:
    """Match explicit image edges and evaluate the declared atomic quantities."""
    head = _OUTPUTS[case]
    config = _config(case)
    model = build(model_args().normalize_value(config))
    assert model.get_type_map() == config["type_map"]
    assert model.get_dim_fparam() == config["fitting_net"].get("numb_fparam", 0)
    assert model.get_dim_aparam() == config["fitting_net"].get("numb_aparam", 0)
    assert model.do_grad_r(head.quantity) == head.derivatives
    assert model.do_grad_c(head.quantity) == head.derivatives
    assert set(head.fields) <= model.translated_output_def().keys()
    assert np.prod(model.atomic_output_def()[head.quantity].shape) == head.width
    atomic = model.atomic_model
    coords, atype, box = water_inputs()
    positions, types, owners, slots = extend_input_and_build_neighbor_list(
        coords,
        atype,
        atomic.get_rcut(),
        atomic.get_sel(),
        mixed_types=atomic.mixed_types(),
        box=box,
    )
    neighbors = FixedNeighbors(positions, types, slots, owners)
    reference, local_types = neighbors.graph(atomic, np.asarray)
    graph, flat = neighbors.graph(atomic, to_torch_tensor)
    np.testing.assert_array_equal(local_types, flat.cpu().numpy())
    for key in ("n_node", "edge_index", "edge_mask", "edge_vec"):
        np.testing.assert_array_equal(
            getattr(reference, key), getattr(graph, key).cpu().numpy()
        )
    aparam = None
    if width := atomic.get_dim_aparam():
        aparam = to_torch_tensor(
            np.random.default_rng(42).normal(size=(atype.size, width))
        )
    actual = atomic(graph, flat, aparam=aparam)
    assert_predictions(f"{case}-atomic", actual)


@pytest.mark.parametrize("case", _OUTPUTS)
def test_task_embedding(case: str) -> None:
    """The selected task controls both site and frame predictions."""
    head = _OUTPUTS[case]
    config = _config(case)
    config["fitting_net"].update(
        dim_case_embd=3, numb_fparam=0, numb_aparam=0, default_fparam=None
    )
    model = build(model_args().normalize_value(config))
    inputs = tuple(map(to_torch_tensor, water_inputs()))
    outputs = []
    for index in (0, 1):
        model.set_case_embd(index)
        result = forward_graph(model, *inputs, request=frozenset(head.fields))
        assert_predictions(
            f"{case}-case{index}", {key: result[key] for key in head.fields}
        )
        outputs.append(result[head.fields[0]])
    assert not torch.allclose(*outputs)


def _labels(case: str, atype: np.ndarray) -> dict:
    head = _OUTPUTS[case]
    coords, _, box = water_inputs()
    nframes, nloc = atype.shape
    ntypes = len(_config(case)["type_map"])
    counts = (atype[..., None] == np.arange(ntypes)).sum(axis=1)
    natoms = np.full((nframes, 2), nloc)
    return {
        "coord": np.tile(coords, (nframes, 1, 1)),
        "atype": atype,
        "atype_ext": atype,
        "box": np.tile(box.reshape(1, 3, 3), (nframes, 1, 1)),
        "natoms": np.column_stack((natoms, counts)).astype(np.int32),
        head.quantity: np.random.default_rng(123).normal(size=(nframes, head.width)),
        f"find_{head.quantity}": np.float32(1.0),
    }


@pytest.mark.parametrize("case", _OUTPUTS)
def test_minimum_norm_bias(case: str) -> None:
    """Identical compositions determine only the bias along the count vector."""
    head = _OUTPUTS[case]
    model = build(model_args().normalize_value(_config(case)))
    atype = np.array([[0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 1, 1]], dtype=np.int32)
    sample = _labels(case, atype)
    rng = np.random.default_rng(42)
    if width := model.get_dim_fparam():
        sample["fparam"] = rng.normal(size=(len(atype), width))
    if width := model.get_dim_aparam():
        sample["aparam"] = rng.normal(size=(*atype.shape, width))
    counts = sample["natoms"][0, 2:]
    mean = sample[head.quantity].mean(axis=0)
    expected = np.outer(counts, mean) / (counts @ counts)
    model.change_out_bias([sample], bias_adjust_mode="set-by-statistic")
    bias = model.get_out_bias().clone()
    assert bias.shape == (1, model.get_ntypes(), head.width)
    np.testing.assert_allclose(bias[0].cpu().numpy(), expected, rtol=1e-10, atol=1e-10)
    model.change_out_bias([sample], bias_adjust_mode="change-by-statistic")
    assert not torch.allclose(model.get_out_bias(), bias)


@pytest.mark.parametrize("case", _OUTPUTS)
def test_cached_oxygen_bias(case: str, tmp_path: Path) -> None:
    """Oxygen-only labels leave the unobserved rows zero after a cache read."""
    head = _OUTPUTS[case]
    config = model_args().normalize_value(_config(case))
    model = build(deepcopy(config))
    sample = _labels(case, np.zeros((2, 6), dtype=np.int32))
    expected = np.zeros((1, model.get_ntypes(), head.width))
    expected[0, 0] = sample[head.quantity].mean(axis=0) / 6
    filename = str(tmp_path / "stats.h5")
    with open_stat_file(StatFileSpec(filename)) as root:
        model.atomic_model.compute_or_load_out_stat([sample], stat_file_path=root)
    restored = build(config)
    with open_stat_file(StatFileSpec(filename, "read")) as root:
        restored.atomic_model.compute_or_load_out_stat(no_sampling, stat_file_path=root)
    for item in (model, restored):
        np.testing.assert_allclose(
            item.get_out_bias().cpu().numpy(), expected, rtol=1e-10, atol=1e-10
        )
        # A bias-only cache carries no observation history. Its nonzero
        # rows cannot establish which elements were present in training.
        assert item.atomic_model.observed_type is None
    torch.testing.assert_close(
        restored.atomic_model.out_std, model.atomic_model.out_std
    )
    with h5py.File(filename, "r") as saved:
        for prefix in ("bias_atom_", "std_atom_"):
            assert saved[prefix + head.quantity].shape == (
                model.get_ntypes(),
                head.width,
            )


def _type_map_model(case: str, type_map: list[str], seed: int) -> BaseModel:
    config = {
        "type_map": type_map,
        "descriptor": {
            "type": "se_atten",
            "sel": 20,
            "rcut_smth": 0.5,
            "rcut": 6.0,
            "neuron": [3, 6],
            "resnet_dt": False,
            "axis_neuron": 2,
            "precision": "float64",
            "seed": seed,
            "attn": 6,
            "attn_layer": 0,
        },
        "fitting_net": {
            "neuron": [4, 4, 4],
            "resnet_dt": True,
            "precision": "float64",
            "seed": seed,
            **_HEADS[case].fitting,
        },
    }
    return build(model_args().normalize_value(config))


@pytest.mark.parametrize("case", _HEADS)
def test_type_map_reuses_only_new_rows(case: str) -> None:
    """Reorder retained species and read only lithium statistics from the donor."""
    original = _type_map_model(case, ["O", "H"], seed=1)
    extended = ["O", "H", "Li"]
    donor = _type_map_model(case, extended, seed=2)
    bias = original.get_out_bias().clone()
    bias[:, 0, :] = 1.5
    bias[:, 1, :] = -3.7
    original.set_out_bias(bias.clone())
    if case == "energy":
        original.atomic_model.out_std[0, :, 0] = bias.new_tensor([2.0, 3.0])
        donor.atomic_model.out_bias[0, :, 0] = bias.new_tensor([4.0, 5.0, 6.0])
        donor.atomic_model.out_std[0, :, 0] = bias.new_tensor([7.0, 8.0, 9.0])
    rng = np.random.default_rng(42)
    for model in (original, donor):
        desc = model.get_descriptor()
        mean, std = desc.get_stat_mean_and_stddev()
        desc.set_stat_mean_and_stddev(
            mean.new_tensor(rng.random(mean.shape)),
            std.new_tensor(rng.random(std.shape)),
        )
    expected = [
        torch.cat((current, supplied[2:]))
        for current, supplied in zip(
            original.get_descriptor().get_stat_mean_and_stddev(),
            donor.get_descriptor().get_stat_mean_and_stddev(),
            strict=True,
        )
    ]
    original.change_type_map(["H", "O"])
    assert original.get_type_map() == ["H", "O"]
    torch.testing.assert_close(original.get_out_bias(), bias.flip(1))
    original.change_type_map(extended, model_with_new_type_stat=donor)
    assert original.get_type_map() == extended
    if case == "energy":
        torch.testing.assert_close(
            original.get_out_bias()[0, :, 0], bias.new_tensor([1.5, -3.7, 6.0])
        )
        torch.testing.assert_close(
            original.atomic_model.out_std[0, :, 0], bias.new_tensor([2.0, 3.0, 9.0])
        )
    actual = original.get_descriptor().get_stat_mean_and_stddev()
    torch.testing.assert_close(list(actual), expected, rtol=1e-10, atol=1e-10)


def test_extension_without_donor() -> None:
    """New elements start with zero bias and unit scale."""
    model = _type_map_model("energy", ["O", "H"], seed=1)
    bias = model.get_out_bias()
    model.set_out_bias(bias.new_tensor([[[1.5], [-3.7]]]))
    model.atomic_model.out_std[0, :, 0] = bias.new_tensor([2.0, 3.0])
    elements = ["H", "X1", "X2", "O", "B"]
    model.change_type_map(elements)
    assert model.get_type_map() == elements
    torch.testing.assert_close(
        model.get_out_bias()[0, :, 0], bias.new_tensor([-3.7, 0.0, 0.0, 1.5, 0.0])
    )
    torch.testing.assert_close(
        model.atomic_model.out_std[0, :, 0], bias.new_tensor([3.0, 1.0, 1.0, 2.0, 1.0])
    )


@pytest.mark.parametrize(
    ("case", "pairs", "atoms", "explicit"),
    [
        ("energy", [], [], True),
        ("energy", [[0, 1]], [1], False),
        ("dipole", [], [], True),
        ("dos", [], [1], False),
        ("polar", [[0, 1]], [], False),
        ("property", [[0, 1]], [1], True),
        ("zbl", [[0, 1]], [1], False),
    ],
)
def test_input_statistics(
    case: str, pairs: list, atoms: list, explicit: bool, tmp_path: Path
) -> None:
    head = _OUTPUTS[case]
    coord, atype, box = water_inputs()
    config = (
        blended_energy_config()
        if case == "zbl"
        else {
            "type_map": ["O", "H"],
            "descriptor": dpa3_descriptor_config(),
            "fitting_net": {
                **head.fitting,
                "neuron": [10, 10],
                "precision": "float64",
                "seed": 1,
                "numb_fparam": 2,
                "default_fparam": [0.5, -0.3],
                "numb_aparam": 3,
            },
        }
    )
    config.update(pair_exclude_types=pairs, atom_exclude_types=atoms)
    inputs = {"coord": coord, "atype": atype, "box": box}
    sample = _labels(case, np.array([[0, 0, 1, 1, 1, 1]] * 3, dtype=np.int32))
    rng = np.random.default_rng(42)
    sample["coord"] = rng.normal(size=(3, 6, 3))
    sample[head.quantity] = rng.normal(size=(3, head.width))
    if case != "zbl":
        sample["aparam"] = rng.normal(size=(3, 6, 3))
        sample["find_aparam"] = np.float32(1.0)
        sample["fparam"] = rng.normal(size=(3, 2)) if explicit else np.zeros((3, 2))
        sample["find_fparam"] = np.float32(explicit)
        inputs["aparam"] = rng.normal(size=(1, 6, 3))
    model = check_cached_statistics(config, sample, inputs, head.fields, tmp_path)
    if case != "zbl":
        fit = model.atomic_model.fitting_net
        expected = sample["fparam"].mean(axis=0) if explicit else [0.5, -0.3]
        np.testing.assert_allclose(
            fit.fparam_avg.cpu().numpy(), expected, rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(
            fit.aparam_avg.cpu().numpy(),
            sample["aparam"].mean(axis=(0, 1)),
            rtol=1e-10,
            atol=1e-10,
        )
