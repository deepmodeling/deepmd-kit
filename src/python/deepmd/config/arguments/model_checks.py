# SPDX-License-Identifier: LGPL-3.0-or-later
"""Cross-component checks and conditional defaults for model input."""

import warnings
from typing import (
    Any,
)

from deepmd.config.model import (
    descriptor_leaves,
    protect_grid_centers,
    validate_srtab,
)
from deepmd.dpmodel.atomic_model.dp_atomic_model import (
    check_property_name,
)
from deepmd.dpmodel.descriptor import (
    BaseDescriptor,
)

from .experts import (
    validate_moe_configuration,
)


def check_model_config(data: dict[str, Any]) -> None:
    """Check each task independently, including the children of a composition."""
    model = data.get("model", {})
    for task, branch in model.get("model_dict", {"": model}).items():
        _check_branch(branch, task)


def _check_branch(branch: dict[str, Any], task: str) -> None:
    validate_srtab(branch)
    for child in branch.get("models", ()):
        _check_branch(child, task)
    descriptor = branch.get("descriptor")
    if not isinstance(descriptor, dict):
        return
    for leaf in descriptor_leaves(descriptor):
        cls = BaseDescriptor.find_class_by_type(leaf.get("type"))
        if cls is not None:
            cls.validate_config(leaf)
    validate_moe_configuration(branch, task)
    fitting = branch.get("fitting_net", {})
    if fitting.get("type") == "density":
        protect_grid_centers(descriptor)
    elif fitting.get("type") == "property":
        check_property_name(fitting.get("property_name", "property"))
        if branch.get("long_range") is not None:
            raise ValueError(
                "A long-range module requires an energy fitting. "
                "A property fitting does not define energy derivatives."
            )
    # Two independent frame parameters are valid, but can also indicate a
    # dataset with a charge and spin multiplicity stored together in fparam.
    if (
        descriptor.get("type") == "dpa3"
        and descriptor.get("add_chg_spin_ebd")
        and fitting.get("numb_fparam") == 2
    ):
        warnings.warn(
            "DPA3 with `add_chg_spin_ebd=True` and `numb_fparam=2` reads two "
            "independent frame parameters. Supply charge and spin multiplicity "
            "through `charge_spin` or `default_chg_spin` and exclude them "
            "from `fparam`.",
            stacklevel=3,
        )
