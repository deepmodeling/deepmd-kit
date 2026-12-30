# SPDX-License-Identifier: LGPL-3.0-or-later
"""Calibrate type-dependent offsets from frame and atomic observations."""

from pathlib import (
    Path,
)
from typing import (
    NoReturn,
)

import numpy as np
import pytest

from deepmd.config.factory import (
    get_model,
)
from deepmd.data.stat_file import (
    StatFileSpec,
    open_stat_file,
)
from deepmd.dpmodel.atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.atomic_model.geometry import (
    build_batch_graph,
)
from deepmd.dpmodel.descriptor import (
    DescrptSeA,
)
from deepmd.dpmodel.fitting import (
    InvarFitting,
)
from deepmd.dpmodel.model import (
    BaseModel,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    OutputVariableDef,
)

from ..support.stat_file import (
    energy_model_params,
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
        self, descriptor: np.ndarray, atype: np.ndarray, **kwargs: object
    ) -> dict[str, np.ndarray]:
        scalar = np.arange(1.0, 7.0)
        return {
            "foo": scalar[:, None],
            "pix": scalar.reshape(2, 3)[:, ::-1].reshape(-1, 1),
            "bar": np.stack([scalar, scalar + 6.0], axis=-1)[:, None, :],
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
        data["atom_foo"] = np.array([[5.0, 5.0, 5.0], [5.0, 6.0, 7.0]])[..., None]
        data["find_atom_foo"] = np.float32(1.0)
    else:
        data["foo"] = np.array([[5.0], [7.0]])
        data["find_foo"] = np.float32(1.0)
    if not only_a:
        data["bar"] = np.array([[[5.0, 12.0]], [[7.0, 9.0]]])
        data["find_bar"] = np.float32(1.0)
    return data


def _predict(model: DPAtomicModel) -> dict[str, np.ndarray]:
    graph, types, _ = build_batch_graph(model, COORD, TYPES, None)
    return model.forward_common_atomic_graph(graph, types)


def _unexpected_sample() -> NoReturn:
    raise AssertionError("A complete statistics cache must not resample the dataset.")


@pytest.mark.parametrize("source", ["frame", "atomic", "partial"])
def test_output_calibration(tmp_path: Path, source: str) -> None:
    """Atomic observations take precedence, with global fallback per missing type."""
    samples = [_labels()]
    if source != "frame":
        samples.insert(0, _labels(atomic=True, only_a=source == "partial"))
    # An entirely unspecified preset leaves both observed types trainable.
    preset = {"foo": [None, None]} if source == "frame" else None
    model = _model(preset)
    initial = _predict(model)
    cache = tmp_path / "statistics.h5"
    with open_stat_file(StatFileSpec(str(cache))) as path:
        model.compute_or_load_out_stat(samples, stat_file_path=path)
    fitted = _predict(model)
    bias = {"frame": [1, 3], "atomic": [5, 6], "partial": [5.5, 3]}[source]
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
    if source == "partial":
        expected_std[0, 0, 0] = np.std([5, 5, 5, 5, 6, 7])
    np.testing.assert_allclose(model.out_std, expected_std, rtol=1e-12, atol=1e-12)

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
    np.testing.assert_array_equal(loaded.out_std, model.out_std)

    # The residual fit compensates the learned prediction in addition to the bias.
    loaded.change_out_bias(samples, bias_adjust_mode="change-by-statistic")
    calibrated = _predict(loaded)
    offsets = np.array([8 / 3, 4 / 3] if source == "atomic" else [2, -5])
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
    if source != "partial":
        np.testing.assert_allclose(loaded.out_std, expected_std, rtol=1e-12, atol=1e-12)


def test_mixed_labels_and_preset_override() -> None:
    """One calibration may combine pinned atomic, fitted scalar and tensor outputs."""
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
    seen = []

    def predict(*args: object, **kwargs: object) -> dict[str, np.ndarray]:
        result = model._predict_for_bias(*args, **kwargs)
        seen.append(result["foo"].reshape(-1, 1))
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
    assert not np.allclose(adjusted_output["bar"], fitted["bar"])
    model.change_out_bias([data])
    restored = _predict(model)
    for key in ("foo", "bar"):
        np.testing.assert_array_equal(restored[key], fitted[key])


@pytest.mark.parametrize("atomic", [False, True])
def test_incomplete_preset_rejects_observed_type(atomic: bool) -> None:
    model = _model({"foo": [None, 2]})
    with pytest.raises(ValueError, match="foo"):
        model.compute_or_load_out_stat([_labels(atomic=atomic)])


def test_calibrated_energy_roundtrip() -> None:
    """A constant frame input uses the requested scale floor before and after reload."""
    config = energy_model_params()
    config["data_stat_protect"] = 0.123
    samples = energy_stat_sample()
    row = samples[0]
    row["fparam"].fill(1.0)
    model = get_model(config)
    model.compute_or_load_stat(lambda: samples)
    inputs = {k: row[k] for k in ("coord", "atype", "fparam", "aparam")}
    expected = model(**inputs)
    restored = BaseModel.deserialize(model.serialize())
    restored.atomic_model.compute_fitting_input_stats(samples)
    for current in (model, restored):
        np.testing.assert_allclose(
            current.get_fitting_net().fparam_inv_std, 1.0 / 0.123
        )
        np.testing.assert_allclose(
            current.atomic_model.out_bias.reshape(-1), [1.0, 2.0]
        )
    actual = restored(**inputs)
    np.testing.assert_allclose(
        actual["atom_energy"], expected["atom_energy"], rtol=1e-12, atol=1e-12
    )
    restored.atomic_model.change_out_bias(samples)
    calibrated = restored(**inputs)
    np.testing.assert_allclose(
        calibrated["energy"], row["energy"], rtol=1e-12, atol=1e-12
    )
