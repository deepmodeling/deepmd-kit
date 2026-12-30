# SPDX-License-Identifier: LGPL-3.0-or-later
"""Cross-component checks and conditional defaults for model input."""

import warnings
from typing import (
    Any,
)

from .experts import (
    validate_moe_configuration,
)


def _check_dpa3_chg_spin_migration(data: dict[str, Any]) -> None:
    """Warn on likely legacy DPA3 configs that packed charge/spin into fparam.

    A charge/spin embedding together with two frame parameters can indicate
    a legacy configuration. Independent frame parameters remain valid, so
    this combination warrants a warning rather than an error.
    """
    model = data.get("model", {}) if isinstance(data, dict) else {}
    if not isinstance(model, dict):
        return
    submodels = (
        [model] if "descriptor" in model else list(model.get("model_dict", {}).values())
    )
    for m in submodels:
        if not isinstance(m, dict):
            continue
        desc = m.get("descriptor", {})
        fitting = m.get("fitting_net", {})
        if not isinstance(desc, dict) or not isinstance(fitting, dict):
            continue
        if desc.get("type") != "dpa3":
            continue
        if not desc.get("add_chg_spin_ebd", False):
            continue
        if fitting.get("numb_fparam", 0) == 2:
            warnings.warn(
                "DPA3 `add_chg_spin_ebd=True` with `numb_fparam=2` matches the "
                "pre-decoupling pattern where charge/spin was carried via "
                "`fparam`. `charge_spin` is now an independent input, so "
                "`numb_fparam=2` will be treated as two genuine frame "
                "parameters. If you intended to feed charge/spin, remove the "
                "charge/spin part of `fparam` and use the `charge_spin` input "
                "or the descriptor's `default_chg_spin` instead.",
                stacklevel=2,
            )


def resolve_property_heads(model: dict[str, Any], multi_task: bool) -> dict[str, Any]:
    """Apply descriptor-specific property defaults before general input defaults."""
    from deepmd.dpmodel.model.model_factory import (
        resolve_property_model,
    )

    if not multi_task or not isinstance(model.get("model_dict"), dict):
        return resolve_property_model(model) or model
    return {
        **model,
        "model_dict": {
            key: (resolve_property_model(branch) or branch)
            if isinstance(branch, dict)
            else branch
            for key, branch in model["model_dict"].items()
        },
    }


def check_model_config(data: dict[str, Any]) -> None:
    """Validate cross-component settings and resolve conditional defaults."""
    from deepmd.dpmodel.atomic_model.dp_atomic_model import (
        check_property_name,
    )
    from deepmd.dpmodel.model.model_factory import (
        protect_grid_centers,
        validate_descriptors,
        validate_srtab,
    )

    _check_dpa3_chg_spin_migration(data)
    validate_moe_configuration(data)
    model = data.get("model", {})
    branches = model["model_dict"].values() if "model_dict" in model else (model,)
    for branch in branches:
        validate_descriptors(branch)
        if branch.get("fitting_net", {}).get("type") == "density":
            protect_grid_centers(branch["descriptor"])
        validate_srtab(branch)
        fitting = branch.get("fitting_net", {})
        if fitting.get("type") == "property":
            check_property_name(fitting.get("property_name", "property"))
            if branch.get("long_range") is not None:
                raise ValueError(
                    "A long-range module requires an energy fitting. "
                    "A property fitting does not define energy derivatives."
                )
