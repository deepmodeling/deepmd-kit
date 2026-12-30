# SPDX-License-Identifier: LGPL-3.0-or-later
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)
from unittest.mock import (
    Mock,
)

import h5py
import ml_dtypes
import numpy as np
import pytest
from yaml.representer import (
    RepresenterError,
)

from deepmd.dpmodel.serialization import (
    bounded_neighbors,
    load_dp_model,
    read_saved_min_nbor_dist,
    record_to_array,
    save_dp_model,
)


@pytest.mark.parametrize("suffix", [".yaml", ".dp", ".yml"])
def test_portable_weights(tmp_path: Path, suffix: str) -> None:
    """Save nested model arrays without training state or input mutation.

    Empty rows lose trailing dimensions in a plain nested list. The record
    must preserve them for sparse tensors such as DPA4C angular couplings.
    """
    weights = np.arange(6, dtype=np.float64).reshape(2, 3)
    arrays = {
        "weights": weights,
        "empty_rows": np.zeros((0, 8), dtype=np.int32),
        "empty_columns": np.zeros((3, 0), dtype=np.float32),
        "scalar": np.array(3.0, dtype=np.float64),
        "reduced": np.array([-2.5, 0.0, 1.125], dtype=ml_dtypes.bfloat16),
        "unsigned": np.array([0, 65535], dtype=np.uint16),
    }
    data = {
        "model": {
            "layers": [{"@variables": arrays}],
            "metadata": {"labels": ["energy", "force"]},
        },
        "training": {"optimizer": {"momentum": np.ones_like(weights)}},
    }
    expected = deepcopy(data)
    path = tmp_path / f"model{suffix}"
    save_dp_model(str(path), data)
    restored = load_dp_model(str(path))

    assert "training" not in restored
    assert "software" in restored and "version" in restored
    np.testing.assert_equal(data, expected)
    assert data["model"]["layers"][0]["@variables"]["weights"] is weights
    assert restored["model"]["metadata"] == expected["model"]["metadata"]
    variables = restored["model"]["layers"][0]["@variables"]
    assert variables.keys() == arrays.keys()
    for name, array in arrays.items():
        assert variables[name].shape == array.shape, name
        assert variables[name].dtype == array.dtype, name
        np.testing.assert_array_equal(variables[name], array)

    original = path.read_bytes()
    with pytest.raises((TypeError, RepresenterError)):
        save_dp_model(str(path), {"model": {"invalid": object()}})
    assert path.read_bytes() == original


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


@pytest.mark.parametrize(
    ("stored_lower_kind", "bounded"),
    [
        (None, None),
        ("auto", None),
        ("graph", False),
        ("edge_vec", False),
        ("nlist", True),
    ],
)
def test_portable_neighborhood(
    tmp_path: Path, stored_lower_kind: str | None, bounded: bool | None
) -> None:
    """Unbound records preserve defaults and edge records use full graphs."""
    data: dict = {"model": {}}
    if stored_lower_kind is not None:
        data["lower_input_kind"] = stored_lower_kind
    model_file = tmp_path / "model.dp"
    save_dp_model(str(model_file), data)

    record = load_dp_model(str(model_file))
    assert bounded_neighbors(record) is bounded
    if stored_lower_kind == "edge_vec":
        assert record["lower_input_kind"] == "graph"


def test_read_saved_min_nbor_dist() -> None:
    """A live distance supersedes the model entry, variables and constants."""
    record = {
        "min_nbor_dist": 2.5,
        "@variables": {"min_nbor_dist": 3.5},
        "constants": {"min_nbor_dist": 4.5},
    }
    model = Mock()
    model.get_min_nbor_dist.return_value = 1.5
    assert read_saved_min_nbor_dist(model, record) == 1.5
    model.get_min_nbor_dist.return_value = None
    assert read_saved_min_nbor_dist(model, record) == 2.5
    del record["min_nbor_dist"]
    assert read_saved_min_nbor_dist(None, record) == 3.5
    record["@variables"] = None
    assert read_saved_min_nbor_dist(None, record) == 4.5
    del record["constants"]
    assert read_saved_min_nbor_dist(None, record) is None


def test_array_record_without_shape() -> None:
    """A record that names no shape takes the shape of its nested lists."""
    record = {
        "@class": "np.ndarray",
        "@is_variable": True,
        "dtype": "float64",
        "value": [[1.0, 2.0]],
    }
    np.testing.assert_array_equal(record_to_array(record), np.array([[1.0, 2.0]]))
