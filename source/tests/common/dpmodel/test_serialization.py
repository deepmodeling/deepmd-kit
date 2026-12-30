# SPDX-License-Identifier: LGPL-3.0-or-later
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import h5py
import ml_dtypes
import numpy as np
import pytest

from deepmd.dpmodel.serialization import (
    load_dp_model,
    record_to_array,
    save_dp_model,
    serialize_from_file,
)


@pytest.mark.parametrize(
    "suffix",
    [
        pytest.param(".yaml", id="yaml"),
        pytest.param(".dp", id="native-hdf5"),
    ],
)
def test_save_dp_model_preserves_nested_input(tmp_path: Path, suffix: str) -> None:
    """Saving must not modify caller-owned containers or variables."""
    weights = np.arange(6, dtype=np.float64).reshape(2, 3)
    model_dict = {
        "model": {
            "layers": [
                {
                    "@variables": {
                        "weights": weights,
                        "bias": np.array([0.25, -0.5], dtype=np.float64),
                    }
                }
            ],
            "metadata": {"labels": ["energy", "force"]},
        }
    }
    expected = deepcopy(model_dict)

    path = tmp_path / f"model{suffix}"
    save_dp_model(str(path), model_dict)
    restored = load_dp_model(str(path))
    assert "software" in restored
    assert "version" in restored
    np.testing.assert_equal(restored["model"], expected["model"])
    np.testing.assert_equal(model_dict, expected)
    assert model_dict["model"]["layers"][0]["@variables"]["weights"] is weights


def test_save_dp_model_accepts_hdf5_dataset_without_mutation(tmp_path: Path) -> None:
    """Native saving must preserve non-copyable HDF5 variable objects."""
    values = np.arange(6, dtype=np.float64).reshape(2, 3)
    with h5py.File(tmp_path / "variables.h5", "w") as variable_file:
        weights = variable_file.create_dataset("weights", data=values)
        variables = {"weights": weights}
        layer = {"@variables": variables}
        layers = [layer]
        model_dict = {"model": {"layers": layers}}

        output = tmp_path / "model.dp"
        save_dp_model(str(output), model_dict)

        assert model_dict["model"]["layers"] is layers
        assert layers[0] is layer
        assert layer["@variables"] is variables
        assert variables["weights"] is weights
        np.testing.assert_equal(weights[()], values)

    loaded_model = load_dp_model(str(output))
    np.testing.assert_equal(
        loaded_model["model"]["layers"][0]["@variables"]["weights"], values
    )


@pytest.mark.parametrize("suffix", [".dp", ".yaml", ".yml"])
def test_inference_model_omits_portable_training_state(
    tmp_path: Path, suffix: str
) -> None:
    """Inference files retain model arrays without embedding optimizer records."""
    weights = np.arange(6, dtype=np.float64).reshape(2, 3)
    data = {
        "model": {"@variables": {"weights": weights}},
        "training": {"optimizer": {"momentum": np.ones_like(weights)}},
    }
    original = deepcopy(data)
    path = tmp_path / f"model{suffix}"
    save_dp_model(str(path), data)
    restored = load_dp_model(str(path))
    assert "training" not in restored
    np.testing.assert_array_equal(restored["model"]["@variables"]["weights"], weights)
    np.testing.assert_equal(data, original)


@pytest.mark.parametrize(
    ("stored_lower_kind", "expected_lower_kind"),
    [
        pytest.param(None, "auto", id="unbound"),
        pytest.param("graph", "graph", id="preserved"),
        pytest.param("edge_vec", "graph", id="portable-edges"),
    ],
)
def test_serialize_from_file_declares_lower_semantics(
    tmp_path: Path,
    stored_lower_kind: str | None,
    expected_lower_kind: str,
) -> None:
    """Portable records distinguish unbound and concrete lower interfaces."""
    data: dict = {"model": {}}
    if stored_lower_kind is not None:
        data["lower_input_kind"] = stored_lower_kind
    model_file = tmp_path / "model.dp"
    save_dp_model(str(model_file), data)

    serialized = serialize_from_file(str(model_file))

    assert serialized["lower_input_kind"] == expected_lower_kind


@pytest.mark.parametrize(
    "suffix",
    [
        pytest.param(".yaml", id="yaml"),
        pytest.param(".dp", id="native-hdf5"),
    ],
)
def test_saved_arrays_keep_shape_and_dtype(tmp_path: Path, suffix: str) -> None:
    """Shape, dtype and values of every array survive a save and a load.

    The text record of an empty array carries a nested list that has lost its
    trailing dimensions, such as the coupling layout of a compressed DPA4C
    without sparse degree triples, whose shape the compressed operator checks.
    """
    arrays = {
        "empty_rows": np.zeros((0, 8), dtype=np.int32),
        "empty_columns": np.zeros((3, 0), dtype=np.float32),
        "matrix": np.arange(6, dtype=np.float64).reshape(2, 3),
        "scalar": np.array(3.0, dtype=np.float64),
        "reduced": np.array([-2.5, 0.0, 1.125], dtype=ml_dtypes.bfloat16),
        "unsigned": np.array([0, 65535], dtype=np.uint16),
    }
    model_file = tmp_path / f"model{suffix}"
    save_dp_model(str(model_file), {"model": {"@variables": dict(arrays)}})

    restored = load_dp_model(str(model_file))["model"]["@variables"]
    for name, array in arrays.items():
        assert restored[name].shape == array.shape, name
        assert restored[name].dtype == array.dtype, name
        np.testing.assert_array_equal(restored[name], array)


def test_array_record_without_shape() -> None:
    """A record that names no shape takes the shape of its nested lists."""
    record = {
        "@class": "np.ndarray",
        "@is_variable": True,
        "dtype": "float64",
        "value": [[1.0, 2.0]],
    }
    np.testing.assert_array_equal(record_to_array(record), np.array([[1.0, 2.0]]))
