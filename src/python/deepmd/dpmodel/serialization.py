# SPDX-License-Identifier: LGPL-3.0-or-later
import datetime
import json
import tempfile
from collections.abc import (
    Callable,
    Iterator,
)
from contextlib import (
    contextmanager,
)
from itertools import (
    count,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import h5py
import ml_dtypes
import numpy as np
import yaml

from deepmd import (
    __version__,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.model.base_model import (
        BaseModel,
    )

CANONICAL_LOWER_KIND = "dpa_canonical"


def check_version_compatibility(
    current_version: int,
    maximum_supported_version: int,
    minimal_supported_version: int = 1,
) -> None:
    """Reject component records outside the reader's inclusive version range."""
    if not minimal_supported_version <= current_version <= maximum_supported_version:
        raise ValueError(
            f"Current version {current_version} is not compatible with supported versions "
            f"[{minimal_supported_version}, {maximum_supported_version}]."
        )


def model_constants(model: Any) -> dict[str, Any]:
    """Describe the physical interface of a live model independently of the archive ABI.

    The conditioning defaults can be backed by device arrays. Store their
    values alongside the dimensions, so consumers can use the interface
    without constructing the model or transferring weights.
    """
    from deepmd.dpmodel.array_api import (
        to_numpy_array,
    )
    from deepmd.dpmodel.model.base_model import (
        get_property_var_name,
        model_output_kind,
    )

    def values(default: Any) -> list[float] | None:
        if default is None:
            return None
        return to_numpy_array(default).tolist()

    variable = get_property_var_name(model)
    metadata = {
        "output_kind": model_output_kind(model),
        "type_map": list(model.get_type_map()),
        "rcut": model.get_rcut(),
        "sel": list(model.get_sel()),
        "sel_type": [int(t) for t in model.get_sel_type()],
        "mixed_types": model.mixed_types(),
        "dim_fparam": model.get_dim_fparam(),
        "dim_aparam": model.get_dim_aparam(),
        "has_default_fparam": model.has_default_fparam(),
        "default_fparam": values(model.get_default_fparam()),
        "is_spin": model.has_spin(),
        "has_grid": model.has_grid(),
        "dim_chg_spin": model.get_dim_chg_spin(),
        "has_chg_spin_ebd": model.has_chg_spin_ebd(),
        "default_chg_spin": values(model.get_default_chg_spin()),
        "var_name": variable,
        "task_dim": model.get_task_dim() if variable is not None else None,
        "intensive": model.get_intensive() if variable is not None else False,
    }
    if metadata["is_spin"]:
        metadata["use_spin"] = [bool(value) for value in model.spin.use_spin]
    return metadata


def traverse_model_dict(
    model_obj: Any, callback: Callable[[Any], Any], is_variable: bool = False
) -> Any:
    """Map variable records and non-null leaves under ``@variables`` in order.

    The result owns its containers. Marked variable records pass to the
    callback as a whole. Arrays outside variable subtrees remain shared.
    """
    if isinstance(model_obj, dict):
        if model_obj.get("@is_variable", False):
            return callback(model_obj)
        return {
            key: traverse_model_dict(
                value, callback, is_variable or key == "@variables"
            )
            for key, value in model_obj.items()
        }
    if isinstance(model_obj, list):
        return [
            traverse_model_dict(value, callback, is_variable) for value in model_obj
        ]
    return callback(model_obj) if is_variable and model_obj is not None else model_obj


def network_record(value: Any, *, transform: Callable[[Any], Any] | None = None) -> Any:
    """Copy the network without deployment tables or their folded charge state.

    Apply ``transform`` to each node after rebuilding its children. The
    callback can edit the copied containers and replace individual weights.
    Unchanged arrays remain shared with the portable record.
    """
    if isinstance(value, dict):
        descriptor = value.get("descriptor")
        value = {
            key: network_record(item, transform=transform)
            for key, item in value.items()
            if key != "compress" or not isinstance(item, dict)
        }
        # A conditioned descriptor and its long-range constraint share one
        # frame input. Removing the tables restores that input to both terms.
        if (
            isinstance(descriptor, dict)
            and isinstance(descriptor.get("compress"), dict)
            and (long_range := value.get("long_range")) is not None
        ):
            long_range.pop("charge_state", None)
    elif isinstance(value, list):
        value = [network_record(item, transform=transform) for item in value]
    return value if transform is None else transform(value)


def bounded_neighbors(record: dict) -> bool | None:
    """Resolve the physical neighborhood of a portable model or program.

    A graph can carry either selected or full neighborhoods. Only records
    without that distinction derive the selection from a concrete input ABI.
    """
    kind = record.get("lower_input_kind")
    if kind not in (None, "auto", "nlist", "graph", CANONICAL_LOWER_KIND):
        raise ValueError(f"Unsupported lower_input_kind {kind!r}.")
    if "bounded_neighbors" in record:
        if not isinstance(record["bounded_neighbors"], bool):
            raise ValueError(
                "Expected a boolean 'bounded_neighbors' in the model record."
            )
        return record["bounded_neighbors"]
    return None if kind in (None, "auto") else kind == "nlist"


def execution_model(record: dict) -> dict:
    """Select the weights used for prediction, excluding storage-only tables."""
    model = record["model"]
    return network_record(model) if record.get("auxiliary_tables") else model


def read_saved_min_nbor_dist(model: Any | None, model_dict: dict) -> float | None:
    """Read the live minimum distance, falling back to the portable record.

    The top-level scalar takes precedence over the variable and constant
    records. An unmeasured distance remains unset.
    """
    if model is not None and (value := model.get_min_nbor_dist()) is not None:
        return float(value)
    for source in (
        model_dict,
        model_dict.get("@variables"),
        model_dict.get("constants"),
    ):
        if source is not None and (value := source.get("min_nbor_dist")) is not None:
            return float(value)
    return None


def deserialize_model(record: dict, *, external_neighbors: bool = False) -> "BaseModel":
    """Restore an Array API model with the neighborhood recorded for prediction.

    An unbound record keeps the model's default. External neighbor lists
    require the bounded interface and cannot replace a saved full graph.
    """
    from deepmd.dpmodel.model.base_model import (
        BaseModel,
    )

    bounded = bounded_neighbors(record)
    model = BaseModel.deserialize(execution_model(record))
    if bounded is False:
        if external_neighbors:
            raise ValueError(
                "A model saved with a full cutoff graph cannot be combined "
                "with an external neighbor_list."
            )
        if not model.can_use_full_neighbors():
            raise ValueError(
                f"{type(model).__name__} cannot evaluate the recorded full neighborhood."
            )
        model.full_graph_head = True
    elif bounded or external_neighbors:
        model.atomic_model.check_bounded_neighbors()
    model.model_def_script = json.dumps(record.get("model_def_script") or {})
    minimum = read_saved_min_nbor_dist(model, record)
    if minimum is not None:
        model.min_nbor_dist = minimum
    return model


def array_to_record(value: Any) -> Any:
    """Encode an array variable of a model dict as a text-serializable record.

    The record keeps the shape beside the nested lists, which do not carry the
    trailing dimensions of an empty array.

    Parameters
    ----------
    value : Any
        A variable of a model dict.

    Returns
    -------
    Any
        The record of an array; any other variable unchanged.
    """
    if not isinstance(value, (np.ndarray, np.generic)):
        return value
    return {
        "@class": "np.ndarray",
        "@is_variable": True,
        "@version": 1,
        "dtype": value.dtype.name,
        "shape": list(value.shape),
        "value": value.tolist(),
    }


def model_to_array_records(model_dict: dict) -> dict:
    """Encode array variables without mutating the model or duplicating its NumPy arrays."""
    return traverse_model_dict(model_dict, array_to_record)


def record_to_array(value: Any) -> Any:
    """Decode a record of :func:`array_to_record`.

    A record that names no shape takes the shape of its nested lists.

    Parameters
    ----------
    value : Any
        A variable of a model dict.

    Returns
    -------
    Any
        The array of a record; any other variable unchanged.
    """
    if not (isinstance(value, dict) and value.get("@class") == "np.ndarray"):
        return value
    array = np.asarray(value["value"], dtype=np.dtype(value["dtype"]))
    return array.reshape(value.get("shape", array.shape))


def _read_variable(dataset: h5py.Dataset) -> np.ndarray:
    """Restore annotated storage types that HDF5 cannot represent natively."""
    value = dataset[()]
    if value.dtype.type is np.uint16 and dataset.attrs.get("dtype") == "bfloat16":
        return value.astype(np.uint16, copy=False).view(ml_dtypes.bfloat16)
    return value


@contextmanager
def staged_model_path(
    destination: str, *, filename: str | None = None
) -> Iterator[str]:
    """Publish a model atomically after all writers have closed it.

    Staging in the destination directory keeps the rename on one filesystem.
    Archive writers can specify a fixed filename when the format derives
    internal entry names from the path.
    """
    target = Path(destination)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        staged = Path(directory) / (filename or target.name)
        yield str(staged)
        staged.replace(target)


def save_dp_model(filename: str, model_dict: dict) -> None:
    """Save an inference model in the native HDF5 or YAML format.

    Parameters
    ----------
    filename : str
        The filename to save to.
    model_dict : dict
        The model dict to save. The caller retains ownership, and this function does
        not modify it. Optimizer and EMA state belong to training checkpoints,
        so inference files omit the ``training`` record.
    """
    model_dict = {key: value for key, value in model_dict.items() if key != "training"}
    filename_extension = Path(filename).suffix
    extra_dict = {
        "software": "deepmd-kit",
        "version": __version__,
        # use UTC+0 time
        "time": str(datetime.datetime.now(tz=datetime.UTC)),
    }
    if filename_extension == ".dp":
        index = count()
        with staged_model_path(filename) as staged, h5py.File(staged, "w") as f:

            def save_variable(value: Any) -> str:
                name = f"variable_{next(index):04d}"
                if getattr(value, "dtype", None) == ml_dtypes.bfloat16:
                    # Store the exact bits with a type tag. HDF5 otherwise
                    # reads this array as untyped two-byte records.
                    dataset = f.create_dataset(name, data=value.view(np.uint16))
                    dataset.attrs["dtype"] = "bfloat16"
                    return dataset.name
                return f.create_dataset(name, data=value).name

            model_dict = traverse_model_dict(model_dict, save_variable)
            save_dict = {
                **extra_dict,
                **model_dict,
            }
            f.attrs["json"] = json.dumps(save_dict, separators=(",", ":"))
    elif filename_extension in {".yaml", ".yml"}:
        model_dict = model_to_array_records(model_dict)
        with staged_model_path(filename) as staged, open(staged, "w") as f:
            yaml.safe_dump(
                {
                    **extra_dict,
                    **model_dict,
                },
                f,
            )
    else:
        raise ValueError(f"Unknown filename extension: {filename_extension}")


def load_dp_model(filename: str) -> dict:
    """Load a DP model from a file in the native format.

    Parameters
    ----------
    filename : str
        The filename to load from.

    Returns
    -------
    dict
        The loaded model dict, including meta information.
    """
    filename_extension = Path(filename).suffix
    if filename_extension == ".dp":
        with h5py.File(filename, "r") as f:
            model_dict = json.loads(f.attrs["json"])
            model_dict = traverse_model_dict(model_dict, lambda x: _read_variable(f[x]))
    elif filename_extension in {".yaml", ".yml"}:
        with open(filename) as f:
            model_dict = yaml.safe_load(f)
            model_dict = traverse_model_dict(model_dict, record_to_array)
    else:
        raise ValueError(f"Unknown filename extension: {filename_extension}")
    # Portable edge records describe a complete cutoff graph, independent
    # of the target runtime's representation of its displacement tensors.
    if model_dict.get("lower_input_kind") == "edge_vec":
        model_dict["lower_input_kind"] = "graph"
    return model_dict
