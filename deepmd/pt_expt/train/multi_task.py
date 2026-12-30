# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

from deepmd.config.multi_task import (
    preprocess_shared_params as preprocess_shared_params_common,
)
from deepmd.pt_expt.descriptor.base_descriptor import (
    BaseDescriptor,
)
from deepmd.pt_expt.fitting import (
    BaseFitting,
)
from deepmd.pt_expt.long_range import (
    BaseLongRange,
)


def preprocess_shared_params(
    model_config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bind shared model components to the PyTorch registries."""
    return preprocess_shared_params_common(model_config, get_class_name)


def get_class_name(item_key: str, item_params: dict[str, Any]) -> type:
    if item_key == "descriptor":
        return BaseDescriptor.get_class_by_type(item_params.get("type", "se_e2_a"))
    elif item_key == "fitting_net":
        return BaseFitting.get_class_by_type(item_params.get("type", "ener"))
    elif item_key == "long_range":
        return BaseLongRange.get_class_by_type(item_params["type"])
    else:
        raise RuntimeError(f"Unknown class_name type {item_key}")
