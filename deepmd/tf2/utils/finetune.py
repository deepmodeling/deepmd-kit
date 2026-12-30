# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fine-tuning config utilities for the TensorFlow 2 backend."""

from __future__ import (
    annotations,
)

from copy import (
    deepcopy,
)
from typing import (
    Any,
)

from deepmd.dpmodel.train.finetune import (
    FinetuneRuleItem,
    get_finetune_rules_from_model_params,
)
from deepmd.tf2.model.base_model import (
    BaseModel,
)
from deepmd.tf2.utils.checkpoint import (
    CheckpointSource,
)


def get_finetune_rules(
    finetune_model: str | CheckpointSource,
    model_config: dict[str, Any],
    model_branch: str = "",
    change_model_params: bool = True,
) -> tuple[dict[str, Any], dict[str, FinetuneRuleItem]]:
    """Build TF2 fine-tuning rules for single-task or multi-task configs."""
    return get_finetune_rules_from_model_params(
        CheckpointSource.resolve(finetune_model).model_def_script,
        model_config,
        model_branch=model_branch,
        change_model_params=change_model_params,
    )


def transfer_model(
    target: BaseModel, source: dict[str, Any], rule: FinetuneRuleItem
) -> BaseModel:
    """Transfer matching parameters without modifying a sibling task's source."""
    if rule.get_update_type():
        model = BaseModel.deserialize(deepcopy(source))
        model.change_type_map(
            rule.get_finetune_tmap(),
            model_with_new_type_stat=target if rule.get_has_new_type() else None,
        )
        source = model.serialize()
    state = target.serialize()
    if rule.get_random_fitting():
        source = {"descriptor": source["descriptor"]}
    return BaseModel.deserialize(_transfer_state(state, source))


def _transfer_state(target: Any, source: Any) -> Any:
    """Preserve target configuration and copy compatible array leaves."""
    if isinstance(target, dict) and isinstance(source, dict):
        return {
            key: _transfer_state(value, source.get(key))
            for key, value in target.items()
        }
    if isinstance(target, list) and isinstance(source, list):
        return [
            _transfer_state(value, source[i]) if i < len(source) else value
            for i, value in enumerate(target)
        ]
    if (
        hasattr(target, "shape")
        and target.shape == getattr(source, "shape", None)
        and target.dtype == source.dtype
    ):
        return source
    return target
