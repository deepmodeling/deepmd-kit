# SPDX-License-Identifier: LGPL-3.0-or-later
import json
from collections.abc import (
    Callable,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

if TYPE_CHECKING:
    from deepmd.dpmodel.model.base_model import (
        BaseModel,
    )

CANONICAL_LOWER_KIND = "dpa_canonical"


def model_constants(model: Any) -> dict[str, Any]:
    """Describe the physical interface of a live model independently of the archive ABI.

    The conditioning defaults can be backed by device arrays. Store their
    values alongside the dimensions, so consumers can use the interface
    without constructing the model or transferring weights.
    """
    from deepmd.dpmodel.conditions import (
        frame_default_values,
    )
    from deepmd.dpmodel.model.base_model import (
        get_property_var_name,
        model_output_kind,
        model_uses_bounded_neighbors,
    )
    from deepmd.dpmodel.neighbor.graph.selection import (
        needs_ranked_view,
    )

    variable = get_property_var_name(model)
    metadata = {
        "output_kind": model_output_kind(model),
        "type_map": list(model.get_type_map()),
        "rcut": model.get_rcut(),
        "sel": list(model.get_sel()),
        "sel_type": [int(t) for t in model.get_sel_type()],
        "bounded_neighbors": model_uses_bounded_neighbors(model),
        "mixed_types": model.mixed_types(),
        "dim_fparam": model.get_dim_fparam(),
        "dim_aparam": model.get_dim_aparam(),
        "has_default_fparam": model.has_default_fparam(),
        "default_fparam": frame_default_values(model.get_default_fparam()),
        "is_spin": model.has_spin(),
        "has_grid": model.has_grid(),
        "dim_chg_spin": model.get_dim_chg_spin(),
        "has_chg_spin_ebd": model.has_chg_spin_ebd(),
        "default_chg_spin": frame_default_values(model.get_default_chg_spin()),
        "var_name": variable,
        "task_dim": model.get_task_dim() if variable is not None else None,
        "intensive": model.get_intensive() if variable is not None else False,
    }
    if metadata["is_spin"]:
        metadata["use_spin"] = [bool(value) for value in model.spin.use_spin]
    # Complete molecules need no local rows unless a second term consumes them.
    if metadata["bounded_neighbors"] and needs_ranked_view(model.atomic_model):
        metadata["graph_selection_limit"] = int(model.atomic_model.get_nsel())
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


def serialize_model(model: "BaseModel", model_def_script: dict | None = None) -> dict:
    """Record a live model's weights, neighborhood and minimum neighbor distance.

    The inner weights alone omit the choice between a full neighborhood and
    selection limits. Unmarked records retain the legacy neighborhood.
    """
    from deepmd.dpmodel.model.base_model import (
        model_uses_bounded_neighbors,
    )

    if model_def_script is None and (script := model.get_model_def_script()):
        model_def_script = json.loads(script)
    record = {
        "model": model.serialize(),
        "model_def_script": model_def_script,
        "lower_input_kind": "graph",
        "bounded_neighbors": model_uses_bounded_neighbors(model),
    }
    minimum = model.get_min_nbor_dist()
    if minimum is not None:
        record["min_nbor_dist"] = float(minimum)
    return record


def deserialize_model(record: dict) -> "BaseModel":
    """Restore an Array API model with the neighborhood recorded for prediction."""
    from deepmd.dpmodel.model.base_model import (
        BaseModel,
    )

    bounded = bounded_neighbors(record)
    model = BaseModel.deserialize(execution_model(record))
    model.restore_neighborhood(bounded)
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
