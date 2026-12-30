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
from copy import (
    deepcopy,
)
from functools import (
    cached_property,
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
    model_obj: Any, callback: Callable, is_variable: bool = False
) -> Any:
    """Traverse a model dict and call callback on each variable.

    Parameters
    ----------
    model_obj : object
        The model object to traverse.
    callback : callable
        The callback function to call on each variable.
    is_variable : bool, optional
        Whether the current node is a variable.

    Returns
    -------
    object
        The model object after traversing.
    """
    if isinstance(model_obj, dict):
        if model_obj.get("@is_variable", False):
            return callback(model_obj)
        for kk, vv in model_obj.items():
            model_obj[kk] = traverse_model_dict(
                vv, callback, is_variable=is_variable or kk == "@variables"
            )
    elif isinstance(model_obj, list):
        for ii, vv in enumerate(model_obj):
            model_obj[ii] = traverse_model_dict(vv, callback, is_variable=is_variable)
    elif model_obj is None:
        return model_obj
    elif is_variable:
        model_obj = callback(model_obj)
    return model_obj


def network_record(value: Any, *, fp64: bool = False) -> Any:
    """Recover the network without its optional deployment tables.

    Isolated-site calculations can additionally promote the layer
    specifications and weights together for evaluation in double precision.
    Unchanged arrays remain shared with the portable record.
    """
    if isinstance(value, dict):
        record = {
            key: network_record(item, fp64=fp64)
            for key, item in value.items()
            if key != "compress" or not isinstance(item, dict)
        }
        if fp64 and "precision" in record:
            record["precision"] = "float64"
        if fp64 and "use_amp" in record:
            record["use_amp"] = False
        return record
    if isinstance(value, list):
        return [network_record(item, fp64=fp64) for item in value]
    if (
        fp64
        and isinstance(value, np.ndarray)
        and value.dtype in (np.float16, np.float32)
    ):
        return value.astype(np.float64)
    return value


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


def read_saved_min_nbor_dist(
    model: Any | None, model_dict: dict
) -> tuple[float | None, str]:
    """Read a measured neighbor distance from the model or portable record.

    A live model's buffer takes precedence over the top-level scalar and
    any distance stored among the portable variables. Pass None for a
    portable record without a corresponding live model.

    Returns
    -------
    float or None
        The stored minimal neighbor distance, None if the model has none.
    str
        Human-readable description of where the value was read from.
    """
    min_nbor_dist = model.get_min_nbor_dist() if model is not None else None
    if min_nbor_dist is not None:
        return float(min_nbor_dist), "the model"
    min_nbor_dist = model_dict.get("min_nbor_dist")
    if min_nbor_dist is not None:
        return float(min_nbor_dist), "the model file"
    for group in ("@variables", "constants"):
        min_nbor_dist = (model_dict.get(group) or {}).get("min_nbor_dist")
        if min_nbor_dist is not None:
            return float(min_nbor_dist), f"the model file ({group})"
    return None, ""


def deserialize_model(record: dict, *, external_neighbors: bool = False) -> "BaseModel":
    """Restore an Array API model with the neighborhood recorded for prediction.

    An unbound record keeps the model's default. External neighbor lists
    require the bounded interface and cannot replace a saved full graph.
    """
    from deepmd.dpmodel.model.base_model import (
        BaseModel,
    )
    from deepmd.dpmodel.model.make_model import (
        Model,
    )

    bounded = bounded_neighbors(record)
    model = BaseModel.deserialize(execution_model(record))
    if bounded is False:
        if external_neighbors:
            raise ValueError(
                "A model saved with a full cutoff graph cannot be combined "
                "with an external neighbor_list."
            )
        # A virtual-site wrapper can delegate to a full-graph backbone
        # while its own physical neighborhood still has a selection limit.
        if not (
            isinstance(model, Model)
            and model.mixed_types()
            and model.atomic_model.uses_graph_lower()
        ):
            raise ValueError(
                f"{type(model).__name__} cannot evaluate the recorded full neighborhood."
            )
        model.full_graph_head = True
    elif bounded or external_neighbors:
        model.atomic_model.check_bounded_neighbors()
    model.model_def_script = json.dumps(record.get("model_def_script") or {})
    minimum, _ = read_saved_min_nbor_dist(model, record)
    if minimum is not None:
        model.min_nbor_dist = minimum
    return model


def _copy_model_containers(model_obj: Any) -> Any:
    """Copy only containers that :func:`traverse_model_dict` mutates.

    Arrays and other variable objects can be large or may not support ``deepcopy``.
    They remain shared because traversal replaces their entries in parent containers
    without modifying the variable objects themselves.
    """
    if isinstance(model_obj, dict):
        if model_obj.get("@is_variable", False):
            return model_obj
        return {key: _copy_model_containers(value) for key, value in model_obj.items()}
    if isinstance(model_obj, list):
        return [_copy_model_containers(value) for value in model_obj]
    return model_obj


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
    return traverse_model_dict(_copy_model_containers(model_dict), array_to_record)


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
        "time": str(datetime.datetime.now(tz=datetime.timezone.utc)),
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

            model_dict = traverse_model_dict(
                _copy_model_containers(model_dict), save_variable
            )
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


def serialize_from_file(filename: str) -> dict:
    """Read a portable model record with explicit lower-input semantics.

    A portable file contains parameters and may specify the input interface
    used for prediction. An unspecified interface is reported as ``"auto"`` so
    the runtime can select one supported by the model.

    Parameters
    ----------
    filename : str
        The DPModel filename.

    Returns
    -------
    dict
        The serialized model data with declared lower-input semantics.
    """
    model_dict = load_dp_model(filename)
    model_dict.setdefault("lower_input_kind", "auto")
    return model_dict


def format_big_number(x: int) -> str:
    """Format a big number with suffixes.

    Parameters
    ----------
    x : int
        The number to format.

    Returns
    -------
    str
        The formatted string.
    """
    if x >= 1_000_000_000:
        return f"{x / 1_000_000_000:.1f}B"
    elif x >= 1_000_000:
        return f"{x / 1_000_000:.1f}M"
    elif x >= 1_000:
        return f"{x / 1_000:.1f}K"
    else:
        return str(x)


class Node:
    """A node in a serialization tree.

    Examples
    --------
    >>> model_dict = load_dp_model("model.dp")  # Example filename
    >>> root_node = Node.deserialize(model_dict["model"])
    >>> print(root_node)
    """

    def __init__(
        self,
        name: str,
        children: dict[str, "Node"],
        data: dict[str, Any],
        variables: dict[str, Any],
    ) -> None:
        self.name = name
        self.children: dict[str, Node] = children
        self.data: dict[str, Any] = data
        self.variables: dict[str, Any] = variables

    @cached_property
    def size(self) -> int:
        """Get the size of the node.

        Returns
        -------
        int
            The size of the node.
        """
        total_size = 0

        def count_variables(x: Any) -> Any:
            nonlocal total_size
            if isinstance(x, np.ndarray):
                total_size += x.size
            return x

        traverse_model_dict(
            self.variables,
            count_variables,
            is_variable=True,
        )
        for child in self.children.values():
            total_size += child.size
        return total_size

    @classmethod
    def deserialize(cls, data: Any) -> "Node":
        """Deserialize a Node from a dictionary.

        Parameters
        ----------
        data : Any
            The data to deserialize from.

        Returns
        -------
        Node
            The deserialized node.
        """
        if isinstance(data, dict):
            return cls.from_dict(data)
        elif isinstance(data, list):
            return cls.from_list(data)
        else:
            raise ValueError("Cannot deserialize Node from non-dict/list data.")

    @classmethod
    def from_dict(cls, data_dict: dict) -> "Node":
        """Create a Node from a dictionary.

        Parameters
        ----------
        data_dict : dict
            The dictionary to create the node from.

        Returns
        -------
        Node
            The created node.
        """
        class_name = data_dict.get("@class")
        type_name = data_dict.get("type")
        if class_name is not None:
            if type_name is not None:
                name = f"{class_name} {type_name}"
            else:
                name = class_name
        else:
            name = "Node"
        variables = {}
        children = {}
        data = {}
        for kk, vv in data_dict.items():
            if kk == "@variables":
                variables = deepcopy(vv)
            elif isinstance(vv, dict):
                children[kk] = cls.from_dict(vv)
            elif isinstance(vv, list):
                # drop if no children inside a list
                list_node = cls.from_list(vv)
                if len(list_node.children) > 0:
                    children[kk] = list_node
            else:
                data[kk] = vv
        return cls(name, children, data, variables)

    @classmethod
    def from_list(cls, data_list: list[Any]) -> "Node":
        """Create a Node from a list.

        Parameters
        ----------
        data_list : list
            The list to create the node from.

        Returns
        -------
        Node
            The created node.
        """
        variables = {}
        children = {}
        data = {}
        for ii, vv in enumerate(data_list):
            if isinstance(vv, dict):
                children[f"{ii:d}"] = cls.from_dict(vv)
            elif isinstance(vv, list):
                children[f"{ii:d}"] = cls.from_list(vv)
            else:
                data[f"{ii:d}"] = vv
        return cls("ListNode", children, data, variables)

    def __str__(self) -> str:
        elbow = "└──"
        pipe = "│  "
        tee = "├──"
        blank = "   "
        linebreak = "\n"
        buff = []
        buff.append(f"{self.name} (size={format_big_number(self.size)})")
        children_buff = []
        for ii, (kk, vv) in enumerate(self.children.items()):
            # add indentation
            child_repr = str(vv)
            if len(children_buff) > 0:
                # check if it is the same as the last one
                last_repr = children_buff[-1][1]
                if child_repr == last_repr:
                    # merge
                    last_kk, _ = children_buff[-1]
                    children_buff[-1] = (f"{last_kk}, {kk}", last_repr)
                    continue
            children_buff.append((kk, child_repr))

        def format_list_keys(kk: str) -> str:
            if self.name == "ListNode":
                keys = kk.split(", ")
                if len(keys) > 2:
                    return f"[{keys[0]}...{keys[-1]}]"
            return kk

        def format_value(vv: str, current_index: int) -> str:
            return vv.replace(
                linebreak,
                linebreak + (pipe if current_index < len(children_buff) - 1 else blank),
            )

        buff.extend(
            f"{tee if ii < len(children_buff) - 1 else elbow}{format_list_keys(kk)} -> {format_value(vv, ii)}"
            for ii, (kk, vv) in enumerate(children_buff)
        )
        return "\n".join(buff)
