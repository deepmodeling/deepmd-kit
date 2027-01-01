# SPDX-License-Identifier: LGPL-3.0-or-later
from pathlib import (
    Path,
)
from typing import (
    NoReturn,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    BaseModel,
)
from deepmd.dpmodel.composition.terms.learned import (
    DPAtomicModel,
)
from deepmd.dpmodel.descriptor.se.se_a import (
    DescrptSeA,
)
from deepmd.dpmodel.fitting.projection.invariant import (
    InvarFitting,
)
from deepmd.dpmodel.fitting.projection.site_outputs import (
    FittingOutputDef,
    OutputVariableDef,
)
from deepmd.dpmodel.neighbor.local.neighborhood import (
    build_batch_graph,
)
from deepmd.dpmodel.stats.samples import (
    StatSampler,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.tensors.transfer import (
    to_torch_tensor,
)
from deepmd.train.prepare.stat_cache import (
    StatFileSpec,
    open_stat_file,
)
from deepmd.train.session.input import (
    normalize,
)
from tests.cases.compositions.long_range import _config as long_range_config
from tests.cases.model_inputs.dpa4 import (
    single_block_config,
)
from tests.cases.model_inputs.se_a import (
    energy_model_params,
)
from tests.cases.sources.npy import (
    energy_stat_sample,
)

TYPES = np.array([[0, 0, 1], [0, 1, 1]], dtype=np.int32)


COORD = np.array(
    [[[0, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 1, 0], [0, 0, 1], [0, 0, 0]]],
    dtype=np.float64,
)


class _FixedOutputs(InvarFitting):
    """Two scalar outputs and a tensor expose output and type ordering errors."""

    def output_def(self) -> FittingOutputDef:
        return FittingOutputDef(
            [
                OutputVariableDef(name, shape, reducible=True)
                for name, shape in (("foo", [1]), ("pix", [1]), ("bar", [1, 2]))
            ]
        )

    def call_graph(
        self, descriptor: torch.Tensor, atype: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        scalar = torch.arange(1, 7, dtype=descriptor.dtype, device=descriptor.device)
        return {
            "foo": scalar[:, None],
            "pix": scalar.reshape(2, 3).flip(1).reshape(-1, 1),
            "bar": torch.stack([scalar, scalar + 6.0], dim=-1)[:, None, :],
        }


def _model(preset: dict | None = None) -> DPAtomicModel:
    descriptor = DescrptSeA(2.2, 0.4, [5, 2], neuron=[4, 8], axis_neuron=2, seed=1)
    head = _FixedOutputs("foo", 2, descriptor.get_dim_out(), 1, neuron=[4], seed=2)
    return DPAtomicModel(descriptor, head, type_map=["A", "B"], preset_out_bias=preset)


def _labels(atomic: bool = False, only_a: bool = False) -> dict:
    """Two independent compositions determine both offsets from frame totals."""
    types = np.zeros_like(TYPES) if only_a else TYPES
    data = {
        "coord": COORD.copy(),
        "atype": types.copy(),
        "box": None,
        "natoms": np.array([[3, 3, *np.bincount(row, minlength=2)] for row in types]),
    }
    if atomic:
        data["atom_foo"] = np.array(
            [[5.0, 5.0, 5.0], [5.0, 6.0, 13.0 if only_a else 7.0]]
        )[..., None]
        data["find_atom_foo"] = np.float32(1.0)
    else:
        data["foo"] = np.array([[5.0], [7.0]])
        data["find_foo"] = np.float32(1.0)
    if not only_a:
        data["bar"] = np.array([[[5.0, 12.0]], [[7.0, 9.0]]])
        data["find_bar"] = np.float32(1.0)
    return data


def _predict(model: DPAtomicModel) -> dict[str, np.ndarray]:
    graph, types, _ = build_batch_graph(
        model, to_torch_tensor(COORD), to_torch_tensor(TYPES), None
    )
    return {key: to_numpy_array(value) for key, value in model(graph, types).items()}


def _unexpected_sample() -> NoReturn:
    raise AssertionError("Fixed or cached outputs must not sample the dataset.")


@pytest.mark.parametrize("source", ["frame", "atomic", "partial"])
def test_output_calibration(tmp_path: Path, source: str) -> None:
    """Partial atomic coverage leaves the full frame fit unchanged."""
    samples = [_labels()]
    if source != "frame":
        atomic = _labels(atomic=True, only_a=source == "partial")
        if source == "atomic":
            samples[0].update(atomic)
        else:
            samples.insert(0, atomic)
    # An empty output mapping leaves all observed types trainable.
    preset = {} if source == "frame" else None
    model = _model(preset)
    initial = _predict(model)
    cache = tmp_path / "statistics.h5"
    with open_stat_file(StatFileSpec(str(cache))) as path:
        model.compute_or_load_out_stat(samples, stat_file_path=path)
    fitted = _predict(model)
    bias = {"frame": [1, 3], "atomic": [5, 6], "partial": [1, 3]}[source]
    types = TYPES.ravel()
    np.testing.assert_allclose(
        fitted["foo"],
        initial["foo"] + np.array(bias)[types, None],
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        fitted["bar"],
        initial["bar"] + np.array([[1, 5], [3, 2]])[types, None],
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_array_equal(fitted["pix"], initial["pix"])
    expected_std = np.array(
        [[[0, 1], [0, 1]], [[1, 1], [1, 1]], [[0, 0], [0, 0]]], dtype=float
    )
    if source == "atomic":
        expected_std[0, 1, 0] = np.sqrt(2 / 3)
    np.testing.assert_allclose(
        to_numpy_array(model.out_std), expected_std, rtol=1e-12, atol=1e-12
    )

    loaded = _model(preset)
    # The unlabeled pix column has no cache record. Update mode can reuse the
    # complete pairs for labeled columns without reevaluating the sample.
    with open_stat_file(StatFileSpec(str(cache))) as path:
        loaded.compute_or_load_out_stat(
            _unexpected_sample, stat_file_path=path, data_types=["A", "B"]
        )
    actual = _predict(loaded)
    for key in ("foo", "pix", "bar"):
        np.testing.assert_array_equal(actual[key], fitted[key])
    torch.testing.assert_close(loaded.out_std, model.out_std, rtol=0, atol=0)

    # The residual fit compensates the learned prediction in addition to the bias.
    loaded.change_out_bias(samples, bias_adjust_mode="change-by-statistic")
    calibrated = _predict(loaded)
    offsets = np.array(
        {"frame": [2, -5], "atomic": [8 / 3, 4 / 3], "partial": [2, -5]}[source]
    )
    np.testing.assert_allclose(
        calibrated["foo"], initial["foo"] + offsets[types, None], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_array_equal(calibrated["pix"], initial["pix"])
    np.testing.assert_allclose(
        calibrated["bar"].reshape(2, 3, 1, 2).sum(axis=1),
        samples[-1]["bar"],
        rtol=1e-12,
        atol=1e-12,
    )
    if source == "atomic":
        expected_std[0, :, 0] = [np.std([4, 3, 1]), np.std([2, 1, 1])]
    np.testing.assert_allclose(
        to_numpy_array(loaded.out_std), expected_std, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("distinguish_types", [True, False])
def test_property_calibration_follows_remapped_atoms(distinguish_types: bool) -> None:
    """Inserting an unseen element must not change an existing dimer's prediction."""
    model = build(
        {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "dpa1",
                "rcut": 4.0,
                "rcut_smth": 3.5,
                "sel": 2,
                "neuron": [4, 8],
                "axis_neuron": 2,
                "attn_layer": 0,
                "seed": 3,
            },
            "fitting_net": {
                "type": "property",
                "distinguish_types": distinguish_types,
                "neuron": [8],
                "seed": 5,
            },
        }
    )
    record = model.serialize()
    del record["@variables"]["out_std"]
    with pytest.raises(ValueError, match="out_std"):
        BaseModel.deserialize(record)
    atomic = model.atomic_model
    atomic.out_bias[0, :, 0] = atomic.out_bias.new_tensor([2, 7])
    atomic.out_std[0, :, 0] = atomic.out_std.new_tensor([3, 4])
    coord = atomic.out_bias.new_tensor([[[0.0, 0, 0], [2.0, 0, 0]]])
    types = torch.tensor([[0, 1]], device=coord.device)
    reference = forward_graph(model, coord, types)["atom_property"]
    for elements in (["C", "H", "O"], ["H", "O", "C"]):
        model.change_type_map(elements)
        remapped = types.new_tensor([[elements.index("O"), elements.index("H")]])
        actual = forward_graph(model, coord, remapped)["atom_property"]
        torch.testing.assert_close(actual, reference, rtol=1e-12, atol=1e-12)


def test_preset_outputs_do_not_sample_for_coverage() -> None:
    """Partial assignments disable the fit and the search for labels."""
    model = _model({"foo": {"A": 0.0}, "pix": {}, "bar": {"A": [[3.0, 2.0]]}})
    model.compute_or_load_out_stat(_unexpected_sample)
    np.testing.assert_array_equal(to_numpy_array(model.out_bias)[2, 0], [3.0, 2.0])
    np.testing.assert_array_equal(to_numpy_array(model.out_std), 1.0)


def test_residual_prediction_checks_pinned_outputs() -> None:
    """Predicting a fitted output also evaluates the head's fixed outputs."""
    model = _model({"foo": {"A": 3.0}})
    data = _labels()
    sampled = StatSampler(lambda: [data], label_keys=frozenset({"bar"}))
    model.compute_or_load_out_stat(sampled)
    with pytest.raises(ValueError, match=r"sample frame 0.*foo.*'B'"):
        model.change_out_bias(sampled, bias_adjust_mode="change-by-statistic")


def test_mixed_labels_and_preset_override() -> None:
    """One calibration may combine pinned atomic, fitted scalar and tensor outputs."""
    pinned = _model({"foo": {"A": 1.0, "B": 2.0}})
    baseline = _predict(pinned)
    sampler = StatSampler(lambda: [_labels()], label_keys=frozenset())
    pinned.change_out_bias(sampler, bias_adjust_mode="set-by-statistic")
    fixed = _predict(pinned)
    np.testing.assert_array_equal(fixed["bar"], baseline["bar"])
    np.testing.assert_array_equal(
        fixed["foo"] - baseline["foo"], np.array([1.0, 2.0])[TYPES.ravel(), None]
    )

    data = _labels(atomic=True)
    data.update(pix=np.array([[5.0], [12.0]]), find_pix=np.float32(1.0))
    tensor = np.array([[[7.0, 5.0]], [[13.0, 11.0]]])
    model = _model({"foo": {"A": 3.0, "B": 2.0}, "bar": tensor})
    initial = _predict(model)
    model.compute_or_load_out_stat([data])
    fitted = _predict(model)
    types = TYPES.ravel()
    np.testing.assert_allclose(
        fitted["foo"],
        initial["foo"] + np.array([3, 2])[types, None],
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        fitted["bar"], initial["bar"] + tensor[types], rtol=1e-12, atol=1e-12
    )
    model.change_out_bias([data])
    changed = _predict(model)
    for key in ("foo", "bar"):
        np.testing.assert_array_equal(changed[key], fitted[key])
    np.testing.assert_allclose(
        changed["pix"],
        initial["pix"] + np.array([1 / 3, -5 / 3])[types, None],
        rtol=1e-12,
        atol=1e-12,
    )

    # A one-off override fits from the adjusted predictions without losing the preset.
    adjusted = {"foo": [10.0, 9.0], "bar": tensor}
    model.change_out_bias([data], preset_out_bias=adjusted)
    before = _predict(model)
    np.testing.assert_allclose(
        before["foo"], initial["foo"] + np.array([10, 9])[types, None]
    )
    np.testing.assert_array_equal(before["bar"], fitted["bar"])
    seen = []

    def predict(*args: object, **kwargs: object) -> dict[str, torch.Tensor]:
        result = model._predict_for_bias(*args, **kwargs)
        seen.append(to_numpy_array(result["foo"]).reshape(-1, 1))
        return result

    model.change_out_bias([_labels()], preset_out_bias={}, atomic_forward=predict)
    assert seen
    for values in seen:
        np.testing.assert_array_equal(values, before["foo"])
    adjusted_output = _predict(model)
    np.testing.assert_allclose(
        adjusted_output["foo"],
        initial["foo"] + np.array([2, -5])[types, None],
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        adjusted_output["bar"].reshape(2, 3, 1, 2).sum(axis=1),
        data["bar"],
        atol=1e-12,
    )
    model.change_out_bias([data])
    restored = _predict(model)
    for key in ("foo", "bar"):
        np.testing.assert_array_equal(restored[key], fitted[key])


@pytest.mark.parametrize("atomic", [False, True])
def test_incomplete_preset_rejects_observed_type(atomic: bool) -> None:
    model = _model({"foo": [None, 2]})
    with pytest.raises(ValueError, match="foo"):
        model.compute_or_load_out_stat([_labels(atomic=atomic)])


def test_bias_prediction_preserves_atomic_parameter_rows() -> None:
    """The statistics wrapper must pass each atom its own parameter row."""
    config = single_block_config()
    config["fitting_net"].update(numb_aparam=2, neuron=[16])
    model = build(config).atomic_model
    aparam = np.arange(TYPES.size * 2, dtype=np.float64).reshape(*TYPES.shape, 2) / 10
    actual = model._get_forward_wrapper_func()(COORD, TYPES, None, aparam=aparam)
    graph_energies = []
    for coord, types, values in zip(
        to_torch_tensor(COORD),
        to_torch_tensor(TYPES),
        to_torch_tensor(aparam),
        strict=True,
    ):
        graph, flat_types, _ = build_batch_graph(
            model, coord[None], types[None], None, bounded_neighbors=False
        )
        graph_energies.append(model(graph, flat_types, aparam=values)["energy"])
    expected = to_numpy_array(torch.stack(graph_energies))
    assert not np.allclose(expected[0, 0], expected[0, 1], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(actual["energy"], expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("field", ["data_stat_protect", "env_protection"])
def test_invalid_protection(field: str) -> None:
    model = energy_model_params()
    target = model if field == "data_stat_protect" else model["descriptor"]
    training = {"numb_steps": 1, "training_data": {"systems": "dataset"}}
    for value in (False, -1.5, float("inf"), float("nan")):
        target[field] = value
        with pytest.raises(ValueError, match=field):
            normalize({"model": model, "training": training})
        with pytest.raises(ValueError, match=field):
            build(model)


@pytest.mark.parametrize(
    "name,floor,value",
    [
        ("fparam", 0.0, 1.0),
        ("fparam", 1e-45, 1.0),
        ("fparam", 1e50, 1.0),
        ("aparam", 0.01, 1e50),
    ],
)
def test_fitting_statistics_require_representable_buffers(
    name: str, floor: float, value: float
) -> None:
    config = energy_model_params()
    config["data_stat_protect"] = floor
    config["fitting_net"]["precision"] = "float32"
    model = build(config)
    samples = energy_stat_sample()
    if floor == 0.0:
        model.atomic_model.compute_fitting_input_stats(samples)
        np.testing.assert_equal(
            to_numpy_array(model.get_fitting_net().fparam_inv_std), [1.0]
        )
    samples[0][name].fill(value)
    with pytest.raises(ValueError, match=rf"{name}.*0"):
        model.atomic_model.compute_fitting_input_stats(samples)


@pytest.mark.parametrize("source", ["fparam", "charge_spin"])
def test_bias_fit_respects_missing_conditions(source: str) -> None:
    """The model's own labels give zero residual for default and explicit inputs."""
    config = long_range_config(constraint={"source": source})
    if source == "charge_spin":
        default = [1.0, 2.0]
        config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=default)
    else:
        default = [1.0]
        config["fitting_net"].update(numb_fparam=1, default_fparam=default)
    model = build(config)
    samples = _labels()
    values = np.array([default, default])
    neutral = values.copy()
    neutral[:, 0] = 0.0
    coord, types = to_torch_tensor(COORD), to_torch_tensor(TYPES)
    implicit = to_numpy_array(forward_graph(model, coord, types)["energy"])
    explicit = to_numpy_array(
        forward_graph(model, coord, types, **{source: to_torch_tensor(neutral)})[
            "energy"
        ]
    )
    assert not np.allclose(implicit, explicit)
    for found, inputs, energy in (
        (False, np.zeros_like(values), implicit),
        (True, neutral, explicit),
        (True, values, implicit),
    ):
        samples.update(energy=energy, find_energy=True)
        samples[source] = inputs
        samples[f"find_{source}"] = found
        model.change_out_bias([samples])
        np.testing.assert_allclose(
            to_numpy_array(model.get_out_bias()), 0.0, atol=1e-12
        )


def test_calibration_requires_complete_tables() -> None:
    model = build(energy_model_params())
    record = model.serialize()
    tables = record["@variables"]
    del tables["out_bias"]
    with pytest.raises(ValueError, match="out_bias"):
        BaseModel.deserialize(record)
    record = model.serialize()
    record["@variables"]["out_std"] = np.ones(1)
    with pytest.raises(ValueError, match="out_std"):
        BaseModel.deserialize(record)


def test_calibrated_energy_roundtrip() -> None:
    """A constant frame input uses the requested scale floor before and after reload."""
    config = energy_model_params()
    config["data_stat_protect"] = 0.123
    samples = energy_stat_sample()
    row = samples[0]
    row["fparam"].fill(1.0)
    model = build(config)
    model.compute_or_load_stat(lambda: samples)
    inputs = {
        k: to_torch_tensor(row[k]) for k in ("coord", "atype", "fparam", "aparam")
    }
    expected = forward_graph(model, **inputs)
    restored = BaseModel.deserialize(model.serialize())
    for current in (model, restored):
        np.testing.assert_allclose(
            to_numpy_array(current.get_fitting_net().fparam_inv_std), 1.0 / 0.123
        )
        np.testing.assert_allclose(
            to_numpy_array(current.atomic_model.out_bias).reshape(-1), [1.0, 2.0]
        )
    actual = forward_graph(restored, **inputs)
    torch.testing.assert_close(
        actual["atom_energy"], expected["atom_energy"], rtol=1e-12, atol=1e-12
    )
    restored.get_fitting_net().fparam_inv_std.zero_()
    restored.atomic_model.compute_fitting_input_stats(samples)
    np.testing.assert_allclose(
        to_numpy_array(restored.get_fitting_net().fparam_inv_std), 1.0 / 0.123
    )
    restored.atomic_model.change_out_bias(samples)
    calibrated = forward_graph(restored, **inputs)
    np.testing.assert_allclose(
        to_numpy_array(calibrated["energy"]), row["energy"], rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("descriptor", ["se_e2_a", "dpa1"])
def test_residual_bias_fit_for_unequal_compositions(descriptor: str) -> None:
    """The change in elemental offsets fits the residuals before recalibration."""
    import torch

    from deepmd.dpmodel import (
        build,
    )
    from tests.cases.model_inputs.se_a import (
        se_a_water_model,
    )

    params = se_a_water_model()
    if descriptor == "dpa1":
        params["descriptor"] = {
            "type": "dpa1",
            "sel": 18,
            "rcut": 3.0,
            "rcut_smth": 0.5,
            "neuron": [8, 16],
            "axis_neuron": 4,
            "attn": 4,
            "seed": 1,
        }
    model = build(params).to(default_device()).eval()
    initial = np.array([[[0.75], [-1.25]]])
    model.set_out_bias(initial.copy())
    coord = np.array([[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.0, 1.1, 0.0]]])
    samples, residuals = [], []
    for types, label in (([0, 1], 2.5), ([0, 1, 1], -1.0)):
        sample = {
            "coord": coord[:, : len(types)],
            "atype": np.array([types]),
            "natoms": np.array([[len(types), len(types), 1, len(types) - 1]]),
            "energy": np.array([[label]]),
            "find_energy": np.float32(1.0),
        }
        samples.append(sample)
        prediction = forward_graph(
            model,
            torch.as_tensor(sample["coord"], device=default_device()),
            torch.as_tensor(sample["atype"], device=default_device()),
        )
        residuals.append(label - prediction["energy"].item())

    expected = np.linalg.lstsq([[1, 1], [1, 2]], residuals, rcond=None)[0]
    model.change_out_bias(samples, bias_adjust_mode="change-by-statistic")
    actual = model.get_out_bias().detach().cpu().numpy() - initial
    np.testing.assert_almost_equal(actual.ravel(), expected, decimal=10)
