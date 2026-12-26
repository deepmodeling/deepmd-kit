# SPDX-License-Identifier: LGPL-3.0-or-later
import json
import logging
from typing import (
    Any,
)

from deepmd.tf.utils.errors import (
    GraphWithoutTensorError,
)
from deepmd.tf.utils.graph import (
    get_tensor_by_name,
)
from deepmd.utils.finetune import (
    map_pair_exclude_types,
)

log = logging.getLogger(__name__)


def _set_davg_zero(descriptor: dict[str, Any]) -> bool:
    return descriptor.get("set_davg_zero", descriptor["type"] in ("se_atten", "dpa1"))


def replace_model_params_with_pretrained_model(
    jdata: dict[str, Any], pretrained_model: str, *, use_pretrain_script: bool = True
) -> tuple[dict[str, Any], list[str]]:
    """Replace the model params in input script according to pretrained model.

    Parameters
    ----------
    jdata : dict[str, Any]
        input script
    pretrained_model : str
        filename of the pretrained model
    use_pretrain_script : bool
        Inherit network settings in addition to the pretrained type map.
    """
    # Get the input script from the pretrained model
    try:
        t_jdata = get_tensor_by_name(pretrained_model, "train_attr/training_script")
    except GraphWithoutTensorError as e:
        raise RuntimeError(
            f"The input frozen pretrained model: {input} has no training script, "
            "which is not supported to perform finetuning. "
            "Please use the model pretrained with v2.1.5 or higher version of DeePMD-kit."
        ) from e
    pretrained_jdata = json.loads(t_jdata)

    # Check the model type
    assert pretrained_jdata["model"]["descriptor"]["type"] in [
        "se_atten",
        "dpa1",
        "se_atten_v2",
    ] and pretrained_jdata["model"]["fitting_net"]["type"] in ["ener"], (
        "The finetune process only supports models pretrained with 'se_atten', 'dpa1' or 'se_atten_v2' descriptor and 'ener' fitting_net!"
    )

    # Check the type map
    pretrained_type_map = pretrained_jdata["model"]["type_map"]
    cur_type_map = jdata["model"].get("type_map", [])
    out_line_type = []
    for i in cur_type_map:
        if i not in pretrained_type_map:
            out_line_type.append(i)
    assert not out_line_type, (
        f"{out_line_type!s} type(s) not contained in the pretrained model! "
        "Please choose another suitable one."
    )
    if cur_type_map != pretrained_type_map:
        log.info(
            f"Change the type_map from {cur_type_map!s} to {pretrained_type_map!s}."
        )
        jdata["model"]["type_map"] = pretrained_type_map

    if not use_pretrain_script:
        descriptor = jdata["model"]["descriptor"]
        pretrained_descriptor = pretrained_jdata["model"]["descriptor"]
        if _set_davg_zero(descriptor) != _set_davg_zero(pretrained_descriptor):
            raise ValueError(
                "Fine-tuning requires the same set_davg_zero as the pretrained descriptor."
            )
        fitting = jdata["model"].get("fitting_net", {})
        pretrained_energies = pretrained_jdata["model"]["fitting_net"].get("atom_ener")
        if pretrained_energies and not fitting.get("atom_ener"):
            raise ValueError(
                "Keep atom_ener when fine-tuning this model. Use null for each atomic energy to fit freely."
            )
        if (
            not pretrained_energies
            and fitting.get("atom_ener")
            and not _set_davg_zero(descriptor)
        ):
            raise ValueError("Fine-tuning with atom_ener requires set_davg_zero=true.")
        if cur_type_map and cur_type_map != pretrained_type_map:
            if descriptor.get("exclude_types"):
                if any(
                    not 0 <= index < len(cur_type_map)
                    for pair in descriptor["exclude_types"]
                    for index in pair
                ):
                    raise ValueError("exclude_types must index the input type_map")
                input_index = {name: i for i, name in enumerate(cur_type_map)}
                indices = [input_index.get(name, -1) for name in pretrained_type_map]
                descriptor["exclude_types"] = [
                    list(pair)
                    for pair in map_pair_exclude_types(
                        descriptor["exclude_types"], indices
                    )
                ]
            if fitting.get("atom_ener"):
                energies = fitting["atom_ener"]
                by_type = dict(zip(cur_type_map, energies, strict=True))
                fitting["atom_ener"] = [
                    by_type.get(name) for name in pretrained_type_map
                ]
        return jdata, cur_type_map

    # Change model configurations
    log.info("Change the model configurations according to the pretrained one...")
    for config_key in ["type_embedding", "descriptor", "fitting_net"]:
        if (
            config_key not in jdata["model"].keys()
            and config_key in pretrained_jdata["model"].keys()
        ):
            log.info(
                "Add the '{}' from pretrained model: {}.".format(
                    config_key, str(pretrained_jdata["model"][config_key])
                )
            )
            jdata["model"][config_key] = pretrained_jdata["model"][config_key]
        elif (
            config_key == "type_embedding"
            and config_key in jdata["model"].keys()
            and config_key not in pretrained_jdata["model"].keys()
        ):
            # 'type_embedding' can be omitted using 'se_atten' descriptor, and the activation_function will be None.
            cur_para = jdata["model"].pop(config_key)
            if "trainable" in cur_para and not cur_para["trainable"]:
                jdata["model"][config_key] = {
                    "trainable": False,
                    "activation_function": "None",
                }
                log.info("The type_embeddings from pretrained model will be frozen.")
        elif (
            config_key in jdata["model"].keys()
            and config_key in pretrained_jdata["model"].keys()
            and jdata["model"][config_key] != pretrained_jdata["model"][config_key]
        ):
            target_para = pretrained_jdata["model"][config_key]
            cur_para = jdata["model"][config_key]
            # TODO: keep some params that are irrelevant to model structures (need to discuss)
            if "trainable" in cur_para.keys():
                target_para["trainable"] = cur_para["trainable"]
            log.info(f"Change the '{config_key}' from {cur_para!s} to {target_para!s}.")
            jdata["model"][config_key] = target_para

    return jdata, cur_type_map
