# SPDX-License-Identifier: LGPL-3.0-or-later
"""Create a joint training input for one auxiliary and one downstream task."""

from __future__ import (
    annotations,
)

import copy
import os
from typing import (
    TYPE_CHECKING,
)

from deepmd.config.model import (
    FITTING_FIELD_ALIASES,
    FITTING_TYPE_ALIASES,
    canonical_fields,
)
from deepmd.config.output_bias import (
    normalize_preset_out_bias,
    remap_preset_out_bias,
)
from deepmd.config.type_map import (
    map_atom_exclude_types,
    resolve_atom_ener,
)
from dpa_adapt.trainer import (
    DEFAULT_FITTING_NET,
    adaptation_inputs,
)

if TYPE_CHECKING:
    from dpa_adapt.mft import (
        MFTFineTuner,
    )


def _energy_head(t: MFTFineTuner, params: dict, indices: list[int]) -> dict:
    """Retain the selected potential while assigning the target task its own identity."""
    if "use_srtab" in params and params["type_map"] != t.type_map:
        raise ValueError(
            "MFT with use_srtab requires the checkpoint type_map in its original "
            "order because each table column represents a fixed element pair."
        )
    source = params.get("fitting_net", {})
    overrides = t.fitting_net_overrides(source)
    fitting = {}
    for options in (source, overrides):
        kind = options.get("type", fitting.get("type", "ener"))
        if kind in FITTING_TYPE_ALIASES["dpa4_ener"]:
            kind = "dpa4_ener"
        if kind not in ("ener", "dpa4_ener"):
            raise ValueError(f"MFT requires an auxiliary energy fitting, got {kind!r}.")
        fitting.update(canonical_fields(options, FITTING_FIELD_ALIASES[kind]))

    # The complete potential includes any long-range module or switched pair
    # table. Only the task identity and observed species belong to the old run.
    head = {
        key: value
        for key, value in params.items()
        if key not in ("task", "model_branch_alias", "info")
    }
    head["finetune_head"] = t.aux_branch
    head["fitting_net"] = fitting
    if "atom_ener" in fitting:
        fitting["atom_ener"] = resolve_atom_ener(
            source.get("atom_ener"),
            overrides,
            t.type_map,
            indices if params["type_map"] != t.type_map else None,
        )
    if params.get("atom_exclude_types"):
        head["atom_exclude_types"] = map_atom_exclude_types(
            params["atom_exclude_types"], indices
        )
    if params.get("preset_out_bias") and params["type_map"] != t.type_map:
        preset = normalize_preset_out_bias(
            params["preset_out_bias"], params["type_map"]
        )
        head["preset_out_bias"] = remap_preset_out_bias(preset, indices)
    return head


def _build_property_fitting_net(t: MFTFineTuner) -> dict:
    """Initialize the independent downstream head with the paper's case embedding."""
    fn = {**DEFAULT_FITTING_NET, "dim_case_embd": 31}
    fn.update(
        {
            "property_name": t.property_name,
            "task_dim": t.task_dim,
            "intensive": t.intensive,
            "seed": t.seed,
        }
    )
    if t.fparam_dim > 0:
        fn["numb_fparam"] = t.fparam_dim
    return fn


def _build_property_loss() -> dict:
    """Only the auxiliary branch supervises force and virial."""
    return {
        "type": "property",
        "loss_func": "mse",
        "metric": ["mae", "rmse"],
        "beta": 1.0,
    }


_ENER_LOSS = {
    "type": "ener",
    "start_pref_e": 0.2,
    "limit_pref_e": 20,
    "start_pref_f": 100,
    "limit_pref_f": 60,
    "start_pref_v": 0.02,
    "limit_pref_v": 1,
}


class MFTConfigManager:
    def __init__(self, tuner: MFTFineTuner) -> None:
        self.t = tuner

    def build(self, params: dict) -> dict:
        t = self.t
        inputs, indices = adaptation_inputs(params, t.type_map)
        descriptor = inputs.pop("descriptor")
        is_property = t.downstream_task_type == "property"
        downstream_key = t.downstream_head
        if t.aux_branch == downstream_key:
            raise ValueError(
                f"Auxiliary and downstream tasks both use {downstream_key!r}."
            )
        shared = {**inputs, "type_map": "type_map", "descriptor": "shared_descriptor"}
        if "data_stat_protect" in params:
            shared["data_stat_protect"] = params["data_stat_protect"]
        aux_head = {**_energy_head(t, params, indices), **shared}
        if is_property:
            downstream_head = {
                **shared,
                "finetune_head": "RANDOM",
                "fitting_net": _build_property_fitting_net(t),
            }
            downstream_loss = _build_property_loss()
        else:
            width = aux_head["fitting_net"].get("numb_fparam", 0)
            if t.fparam_dim > 0 and t.fparam_dim != width:
                raise ValueError(
                    "Energy MFT reuses the auxiliary fitting network with "
                    f"numb_fparam={width}, incompatible with fparam_dim={t.fparam_dim}."
                )
            downstream_head = copy.deepcopy(aux_head)
            downstream_loss = dict(_ENER_LOSS)

        decay_steps = t.decay_steps
        if decay_steps is None:
            decay_steps = 1000 if is_property else 5000
        aux_batch = t.aux_batch_size or ("auto:128" if is_property else t.batch_size)
        downstream_batch = t.downstream_batch_size or (
            "auto:512" if is_property else t.batch_size
        )
        downstream_prob = (1.0 - t.aux_prob) if is_property else 1.0

        training = {
            "model_prob": {t.aux_branch: t.aux_prob, downstream_key: downstream_prob},
            "data_dict": {
                t.aux_branch: {
                    "training_data": {"systems": t.aux_data, "batch_size": aux_batch}
                },
                downstream_key: {
                    "training_data": {
                        "systems": t.train_data,
                        "batch_size": downstream_batch,
                    }
                },
            },
            "numb_steps": t.max_steps,
            "save_freq": t.save_freq,
            "save_ckpt": os.path.join(t.output_dir, "model.ckpt"),
            "disp_freq": t.disp_freq,
            "seed": t.seed,
        }
        if t.valid_data is not None:
            training["data_dict"][downstream_key]["validation_data"] = {
                "systems": t.valid_data,
                "batch_size": downstream_batch,
            }

        if is_property:
            # Paper qm9_gap: gradient clipping at 5.0.
            training["gradient_max_norm"] = 5.0

        return {
            "model": {
                "shared_dict": {
                    "shared_descriptor": {**descriptor, "trainable": True},
                    "type_map": t.type_map,
                },
                "model_dict": {t.aux_branch: aux_head, downstream_key: downstream_head},
            },
            "learning_rate": {
                "type": "exp",
                "start_lr": t.learning_rate,
                "stop_lr": t.stop_lr,
                "decay_steps": decay_steps,
                **({"warmup_steps": t.warmup_steps} if t.warmup_steps > 0 else {}),
            },
            "loss_dict": {
                t.aux_branch: dict(_ENER_LOSS),
                downstream_key: downstream_loss,
            },
            "training": training,
        }
