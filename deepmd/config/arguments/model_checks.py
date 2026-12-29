# SPDX-License-Identifier: LGPL-3.0-or-later
"""Cross-component checks and conditional defaults for model input."""

import logging
import warnings
from typing import (
    Any,
)

from .experts import (
    validate_moe_configuration,
)

log = logging.getLogger(__name__)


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


def validate_no_multitask_lora(
    data: dict[str, Any], multi_task: bool = False, *, backend: str | None = None
) -> None:
    """Reject multi-task LoRA where shared adapters are not supported.

    JAX supports shared adapters and validates their rank, scaling, and freezing
    policy while resolving shared descriptors. Other backends keep the
    single-task constraint because their trainers do not manage shared adapters.
    """
    if not multi_task or backend == "jax":
        return
    model_dict = (data.get("model") or {}).get("model_dict") or {}
    for branch_key, branch in model_dict.items():
        if branch.get("lora") is not None:
            raise ValueError(
                f"`lora` is only supported in single-task training; found in "
                f"branch '{branch_key}' (or inherited from the top-level "
                f"`model` cascade). Remove the `lora` entry, or switch to a "
                f"single-task input."
            )


def _apply_density_env_protection_default(model: dict[str, Any]) -> None:
    """Default env_protection to 1e-6 for density models.

    Applied at normalization time so that the recorded model_def_script and
    the built model agree on this field. Grid points may legitimately
    coincide with atoms, and the default 0.0 would let the 1/r terms in the
    environment matrix produce NaN densities. 1e-6 is chosen as the minimal
    perturbation that keeps those terms finite (order 1e6 at exact
    coincidence) without shifting normal environments measurably; users can
    still set any positive value (e.g. 0.1) explicitly. An explicit
    ``env_protection: 0.0`` cannot be distinguished from the schema default
    (which normalizes to 0.0) and receives the same override with a warning.
    """
    if model.get("fitting_net", {}).get("type") != "density":
        return
    descriptor = model.get("descriptor", {})
    fill = 1e-6
    # a hybrid descriptor has no top-level env_protection; each
    # sub-descriptor carries its own, and the model build requires all
    # of them to agree. Filling each omitted sub-descriptor with 1e-6
    # while a sibling carries an explicit value (e.g. 0.1) would produce
    # a mixed list that the build then rejects, so omitted entries take
    # the siblings' common explicit value instead.
    if descriptor.get("type") == "hybrid":
        sub_descriptors = descriptor.get("list", [])
        explicit = {sub.get("env_protection", 0.0) for sub in sub_descriptors}
        explicit.discard(0.0)
        if len(explicit) == 1:
            fill = explicit.pop()
    else:
        sub_descriptors = [descriptor]
    for sub in sub_descriptors:
        if sub.get("env_protection", 0.0) == 0.0:
            log.warning(
                "env_protection is 0.0 for a density model; grid points "
                "coincident with atoms would produce NaN densities. "
                "Setting env_protection to %s.",
                fill,
            )
            sub["env_protection"] = fill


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


def check_model_config(
    data: dict[str, Any], *, multi_task: bool, backend: str | None
) -> None:
    """Validate cross-component settings and resolve conditional defaults."""
    from deepmd.dpmodel.atomic_model.dp_atomic_model import (
        check_property_name,
    )
    from deepmd.dpmodel.model.model_factory import (
        validate_descriptors,
        validate_srtab,
    )

    _check_dpa3_chg_spin_migration(data)
    validate_moe_configuration(data)
    validate_no_multitask_lora(data, multi_task=multi_task, backend=backend)
    model = data.get("model", {})
    branches = model["model_dict"].values() if "model_dict" in model else (model,)
    for branch in branches:
        validate_descriptors(branch)
        _apply_density_env_protection_default(branch)
        if backend not in (None, "pt_expt", "jax", "tf2"):
            continue
        validate_srtab(branch)
        fitting = branch.get("fitting_net", {})
        if fitting.get("type") == "property":
            check_property_name(fitting.get("property_name", "property"))
            if branch.get("long_range") is not None:
                raise ValueError(
                    "A long-range module requires an energy fitting. "
                    "A property fitting does not define energy derivatives."
                )
