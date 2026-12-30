# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind portable weight records to live PyTorch models and their neighborhoods."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.serialization import (
    bounded_neighbors,
    execution_model,
    network_record,
    read_saved_min_nbor_dist,
)

if TYPE_CHECKING:
    import torch


def serialize_model(model: torch.nn.Module, model_def_script: dict | None) -> dict:
    """Snapshot the selected model, its construction parameters and neighbor statistic."""
    from deepmd.dpmodel.model.base_model import (
        model_uses_bounded_neighbors,
    )
    from deepmd.execution.programs.contract import (
        model_supports_embedding,
    )

    record = {
        "model": model.serialize(),
        "model_def_script": model_def_script,
        "lower_input_kind": "graph",
        "bounded_neighbors": model_uses_bounded_neighbors(model),
        "supports_embedding": model_supports_embedding(model),
    }
    minimum = model.get_min_nbor_dist()
    if minimum is not None:
        record["min_nbor_dist"] = float(minimum)
    return record


def _bind_eager_state(model: torch.nn.Module, record: dict) -> None:
    """Restore the selected neighborhood and distance statistic on a live model."""
    restore_neighborhood(model, bounded_neighbors(record))
    minimum, _ = read_saved_min_nbor_dist(model, record)
    if minimum is not None:
        model.min_nbor_dist = minimum


def _deserialize_weights(
    record: dict, *, restore_network: bool = False
) -> torch.nn.Module:
    """Load the embedding weights before applying a program's neighbor selection."""
    from deepmd.execution.bindings.models import (
        BaseModel,
    )

    data = (
        network_record(record["model"]) if restore_network else execution_model(record)
    )
    model = BaseModel.deserialize(data)
    # A portable record can restrict feature access. The restriction belongs
    # to the restored model even when a caller later requests another layout.
    declared = record.get("supports_embedding")
    if declared is not None and not isinstance(declared, bool):
        raise ValueError("Expected a boolean 'supports_embedding' in the model record.")
    if declared is False:
        model.embedding_enabled = False
    return model


def restore_neighborhood(model: torch.nn.Module, bounded: bool | None) -> None:
    """Apply a program's selection to the head before folding or tabulation."""
    from deepmd.dpmodel.model.base_model import (
        model_uses_bounded_neighbors,
    )
    from deepmd.execution.descriptors.base_descriptor import (
        GraphLowerState,
    )

    # A composition can already have the declared neighborhood with
    # independent child choices. Only an explicit override needs rebinding.
    if bounded is None or bounded == model_uses_bounded_neighbors(model):
        return
    if bounded and model.atomic_model.requires_full_neighbor_list():
        raise ValueError(
            f"{type(model).__name__} requires all neighbors within the cutoff "
            "and cannot use lower_kind='nlist'."
        )
    if bounded:
        for descriptor in model.modules():
            if (
                isinstance(descriptor, GraphLowerState)
                and descriptor.uses_graph_lower()
            ):
                descriptor.disable_graph_lower()
    if bounded != model_uses_bounded_neighbors(model):
        neighborhood = "bounded" if bounded else "full"
        raise ValueError(
            f"{type(model).__name__} cannot evaluate the recorded {neighborhood} neighborhood."
        )


def restore_feature_model(record: dict[str, Any]) -> tuple[torch.nn.Module, bool]:
    """Resolve feature support before applying the deployment neighborhood."""
    from deepmd.execution.programs.contract import (
        model_supports_embedding,
    )

    model = _deserialize_weights(record)
    support = model_supports_embedding(model)
    if (
        support
        and record.get("auxiliary_tables")
        and "supports_embedding" not in record
    ):
        # Without a declared capability, both the stored tables and the
        # evaluated network must expose the requested features.
        stored = _deserialize_weights({"model": record["model"]})
        support = model_supports_embedding(stored)
    _bind_eager_state(model, record)
    return model, support


def deserialize_export_model(
    record: dict, *, restore_network: bool = False
) -> torch.nn.Module:
    """Restore portable weights with the selected program's neighborhood.

    The executable uses its declared embedding and neighborhood. Training
    and tabulation restore the underlying network and unfused fitting offsets instead.
    """
    model = _deserialize_weights(record, restore_network=restore_network)
    _bind_eager_state(model, record)
    if restore_network:
        _restore_training_bias(model, record)
    return model


def _restore_training_bias(model: torch.nn.Module, record: dict) -> None:
    """Recover the fitting offsets before transferring any element rows."""
    import torch

    from deepmd.dpmodel.elements.output_bias import (
        preset_assigns,
    )
    from deepmd.dpmodel.model.expert_merge import (
        learned_atomic_models,
    )
    from deepmd.execution.bindings.vacuum import (
        static_vacuum_bias,
    )

    biases = (record.get("@variables") or {}).get("unfolded_bias", {})
    script = record.get("model_def_script") or {}
    references = [
        part.get("fitting_net", {}).get("vacuum_ref", False)
        for part in script.get("models", (script,))
        if "descriptor" in part
    ]
    for index, atomic in enumerate(learned_atomic_models(model.atomic_model)):
        fitting = atomic.fitting_net
        bias = biases.get(str(index))
        if bias is None and not (
            index < len(references)
            and references[index]
            and not fitting.vacuum_ref
            and fitting.uniform_conditioning()
            and preset_assigns(atomic.preset_out_bias, fitting.var_name)
        ):
            continue
        folded = fitting.bias_atom_e
        fitting.vacuum_ref = True
        atomic.init_vacuum_conditions()
        if bias is not None:
            fitting.bias_atom_e = folded.new_tensor(bias)
        else:
            # For a record carrying only B - R, folding zero under the
            # original reference conditions yields -R, including site terms.
            fitting.bias_atom_e = torch.zeros_like(folded)
            fitting.bias_atom_e = folded - static_vacuum_bias(atomic)
