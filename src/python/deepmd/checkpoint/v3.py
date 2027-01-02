# SPDX-License-Identifier: LGPL-3.0-or-later
"""Decode model state written by pt_expt."""

from typing import (
    Any,
)


def resolve_presets(model: dict[str, Any]) -> None:
    """Recover the omitted fields of an archived preset in task order.

    A pt_expt record may contain just the overrides or retain the name
    alongside the expanded definition. In both cases the recorded fields
    take precedence, and a versioned preset supplies only missing values.
    """
    from deepmd.dpmodel.definition.preset_data import (
        pt_expt_presets,
    )
    from deepmd.dpmodel.definition.presets import (
        expand_model_preset,
    )

    expanded = expand_model_preset(model, catalog=pt_expt_presets())
    model.clear()
    model.update(expanded)


def decode_embedding(leaf: dict[str, Any], kind: str) -> None:
    """Restore the effective DPA1 type-embedding mode of a pt_expt record."""
    if kind not in ("se_atten", "se_atten_v2"):
        return
    # A non-null boolean overrides even the fixed strip mode of
    # se_atten_v2. Its smooth switch remains active in concat mode.
    stripped = leaf.pop("stripped_type_embedding", None)
    if kind == "se_atten_v2" and stripped is False:
        kind = "se_atten"
        leaf["smooth_type_embedding"] = True
    leaf["type"] = kind
    if kind == "se_atten" and stripped is not None:
        leaf["tebd_input_mode"] = "strip" if stripped else "concat"


def merge_network_aliases(state: dict[str, Any]) -> None:
    """Retain one copy of each registered network after checking its aliases.

    The optimizer path names each network by its numeric index. The evaluation
    list registers the same layers again. DPA4 fitting networks register a third
    path. Separately stored copies must agree in dtype, shape and value.
    """
    import torch

    for key in tuple(state):
        owner, marker, path = key.rpartition("._module_networks.")
        if not marker or owner == "model":
            continue
        aliases = (
            ("_networks", "networks")
            if owner.endswith(".fitting_net.nets")
            else ("_networks",)
        )
        for name in aliases:
            alias = f"{owner}.{name}.{path}"
            if alias not in state:
                continue
            weight = state[key]
            other = state.pop(alias)
            if (
                not isinstance(weight, torch.Tensor)
                or not isinstance(other, torch.Tensor)
                or weight.dtype != other.dtype
                or not (weight.is_set_to(other) or torch.equal(weight, other))
            ):
                raise ValueError(
                    f"Conflicting checkpoint weights at {key!r} and {alias!r}."
                )


def model_key(key: str) -> str | None:
    """Map a task weight to its model key, omitting unused entries.

    The wrapper owns only the level directly below the task. A task or a
    submodule of its underlying model can independently use the same names.
    """
    if not key.startswith("model."):
        return key
    task, _, name = key.removeprefix("model.").partition(".")
    if name.startswith(("compiled_forward_lower.", "_task_")):
        return None
    # The DOS readout stored a separate bias_dos buffer but used only
    # bias_atom_e for prediction. The unused buffer cannot replace it.
    if name.endswith(".fitting_net.bias_dos"):
        return None
    return f"model.{task}.{name.removeprefix('original_model.')}"


def decode_weights(state: dict[str, Any]) -> None:
    """Decode pt_expt component layouts and reject classic PyTorch layers."""
    import torch

    for name, value in state.items():
        if name.endswith(".matrix") and (
            ".layers." in name or ".attention_layer." in name
        ):
            raise ValueError(
                f"Unsupported legacy PT layer {name!r}. "
                "Expected a pt_expt checkpoint or a version 4 model."
            )
        # LES stores the logarithm of its inverse width as a scalar in v3.
        if (
            name.endswith(".long_range.kernel.log_alpha")
            and isinstance(value, torch.Tensor)
            and value.ndim == 0
        ):
            state[name] = value.reshape(1)
    merge_network_aliases(state)
