# SPDX-License-Identifier: LGPL-3.0-or-later
"""Multi-task sharing helpers for the TensorFlow 2 backend."""

from __future__ import (
    annotations,
)

import logging
from functools import (
    partial,
)
from typing import (
    Any,
)

import array_api_compat
import numpy as np

from deepmd.config.multi_task import preprocess_shared_params as expand_shared_params
from deepmd.dpmodel.sharing import apply_shared_links as apply_model_sharing
from deepmd.dpmodel.sharing import (
    get_descriptor_component,
    set_descriptor_component,
)
from deepmd.dpmodel.stats.env_mat import (
    merge_descriptor_stats,
)
from deepmd.tf2.descriptor.base_descriptor import (
    BaseDescriptor,
)
from deepmd.tf2.fitting.base_fitting import (
    BaseFitting,
)

log = logging.getLogger(__name__)


def preprocess_shared_params(
    model_config: dict[str, Any],
    *,
    saved_links: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Expand ``shared_dict`` references and generate runtime sharing links."""
    type_maps = {
        params["type_map"]
        for params in model_config["model_dict"].values()
        if isinstance(params.get("type_map"), str)
    }
    model_config, links = expand_shared_params(model_config, get_class_name)
    # Normalized training inputs contain the expanded components. Only the
    # checkpoint records which branches reference the same variables.
    if not type_maps and not links and saved_links is not None:
        links = saved_links
    elif len(type_maps) != 1:
        raise ValueError("TF2 shared models require one shared type_map reference.")
    validate_shared_levels(links)
    return model_config, links


def validate_shared_levels(
    shared_links: dict[str, Any] | None, models: dict[str, Any] | None = None
) -> None:
    """Check requested levels and, when built, the actual type embeddings."""
    for group in (shared_links or {}).values():
        for link in group["links"]:
            kind = link["shared_type"]
            level = int(link["shared_level"])
            if level == 0:
                continue
            if kind.startswith("descriptor") and level == 1:
                if models is None:
                    continue
                descriptor = get_descriptor_component(models[link["model_key"]], kind)
                if hasattr(descriptor, "type_embedding"):
                    continue
            raise NotImplementedError(
                f"TF2 task {link['model_key']!r} does not support {kind} "
                f"shared level {level}."
            )


def shared_owners(
    shared_links: dict[str, Any] | None,
) -> dict[tuple[str, str], tuple[str, str, int]]:
    """Identify each linked component by its owner and sharing level.

    Shared dictionary names and references used by a single branch do not
    affect the checkpoint's parameter or optimizer layout.
    """
    owners = {}
    for group in (shared_links or {}).values():
        links = group["links"]
        for link in links[1:]:
            base = links[0]
            owners[link["model_key"], link["shared_type"]] = (
                base["model_key"],
                base["shared_type"],
                int(link["shared_level"]),
            )
    return owners


def get_class_name(item_key: str, item_params: dict[str, Any]) -> type:
    if item_key == "descriptor":
        return BaseDescriptor.get_class_by_type(item_params.get("type", "se_e2_a"))
    if item_key == "fitting_net":
        return BaseFitting.get_class_by_type(item_params.get("type", "ener"))
    raise RuntimeError(f"Unknown class_name type {item_key}")


def apply_shared_links(
    models: dict[str, Any],
    shared_links: dict[str, Any] | None,
    *,
    model_key_prob_map: dict[str, float] | None = None,
    data_stat_protect: float = 1e-2,
    resume: bool = False,
) -> None:
    """Share TF2 model parameters according to ``shared_links``."""
    validate_shared_levels(shared_links, models)
    fitting_pairs: list[tuple[Any, Any]] = []
    apply_model_sharing(
        models,
        shared_links,
        share_descriptor=_share_descriptor,
        share_fitting=partial(_share_fitting, fitting_pairs=fitting_pairs),
        model_key_prob_map=model_key_prob_map,
        data_stat_protect=data_stat_protect,
        resume=resume,
        logger=log,
    )
    # Each merge replaces immutable tensors. Bind every branch only after the
    # last contribution so all users see the same final normalization.
    for link, base in fitting_pairs:
        for name in ("fparam_avg", "fparam_inv_std", "aparam_avg", "aparam_inv_std"):
            if getattr(link, name, None) is not None:
                setattr(link, name, getattr(base, name))


def _share_descriptor(
    link_model: Any,
    link_type: str,
    link_class: Any,
    base_class: Any,
    shared_level: int,
    model_prob: float,
    *,
    resume: bool,
) -> None:
    assert link_class.__class__ == base_class.__class__, (
        "Only descriptors of the same type can share params!"
    )
    if shared_level == 0:
        if not resume:
            merge_descriptor_stats(base_class, link_class, model_prob)
        set_descriptor_component(link_model, link_type, base_class)
        return
    link_class.type_embedding = base_class.type_embedding


def _share_fitting(
    link_class: Any,
    base_class: Any,
    _shared_level: int,
    model_prob: float,
    *,
    fitting_pairs: list[tuple[Any, Any]],
    protection: float,
    resume: bool,
) -> None:
    assert link_class.__class__ == base_class.__class__, (
        "Only fitting nets of the same type can share params!"
    )

    if not resume:
        for name in ("fparam", "aparam"):
            _merge_param_stats(link_class, base_class, name, model_prob, protection)
    fitting_pairs.append((link_class, base_class))
    link_class.nets = base_class.nets


def _merge_param_stats(
    link_class: Any,
    base_class: Any,
    name: str,
    model_prob: float,
    protection: float,
) -> None:
    base_stats = base_class.get_param_stats().get(name, [])
    link_stats = link_class.get_param_stats().get(name, [])
    if not base_stats or not link_stats:
        return
    merged = [
        base + link * model_prob
        for base, link in zip(base_stats, link_stats, strict=True)
    ]
    avg = np.array([stat.compute_avg() for stat in merged], dtype=np.float64)
    inv_std = 1.0 / np.array(
        [stat.compute_std(protection=protection) for stat in merged],
        dtype=np.float64,
    )
    _assign_array_like(base_class, f"{name}_avg", avg)
    _assign_array_like(base_class, f"{name}_inv_std", inv_std)
    base_class._param_stats[name] = merged


def _assign_array_like(obj: Any, attr: str, value: Any) -> None:
    current = getattr(obj, attr)
    current_xp = array_api_compat.array_namespace(current)
    setattr(
        obj,
        attr,
        current_xp.asarray(
            value,
            dtype=current.dtype,
            device=array_api_compat.device(current),
        ),
    )
