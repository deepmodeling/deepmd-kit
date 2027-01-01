# SPDX-License-Identifier: LGPL-3.0-or-later
"""Method references for the components of a selected DeePMD model."""

from collections.abc import (
    Iterator,
)
from typing import (
    Any,
)

_DEEPPOT_SE = "Zhang_BookChap_NIPS_2018_v31_p4436"
_DPLR = "Zhang_JChemPhys_2022_v156_p124107"
_INTERPOLATION = "Wang_ApplPhysLett_2019_v114_p244101"

_DPA4_WRAPPERS = {
    "sezm",
    "dpa4",
    "sezm_native_spin",
    "sezmproperty",
    "sezm_property",
    "dpa4property",
    "dpa4_property",
}
_DESCRIPTOR_KEYS = {
    "loc_frame": (
        "Han_CommunComputPhys_2018_v23_p629",
        "Zhang_PhysRevLett_2018_v120_p143001",
    ),
    "se_e2_a": (_DEEPPOT_SE,),
    "se_e2_r": (_DEEPPOT_SE, _DPLR),
    "se_e3": (_DEEPPOT_SE, "Wang_NuclFusion_2022_v62_p126013"),
    "dpa1": (_DEEPPOT_SE, "Zhang_NpjComputMater_2024_v10_p94"),
    "dpa2": ("Zhang_npjComputMater_2024_v10_p293",),
    "dpa3": ("Zhang_npjComputMater_2026_DPA3",),
    "dpa4": ("Li_2026_DPA4",),
    "dpa4c": ("Li_2026_DPA4C",),
    "hybrid": (_DPLR,),
}
_DESCRIPTOR_ALIASES = {
    "se_a": "se_e2_a",
    "se_a_mask": "se_e2_a",
    "se_r": "se_e2_r",
    "se_at": "se_e3",
    "se_a_3be": "se_e3",
    "se_e3_tebd": "se_e3",
    "se_atten": "dpa1",
    "se_atten_v2": "dpa1",
    "sezm": "dpa4",
}
_FITTING_KEYS = {
    "dipole": ("Zhang_PhysRevB_2020_v102_p41121",),
    "polar": ("Sommers_PhysChemChemPhys_2020_v22_p10592",),
    "population": ("Ahart_2026_DeepPolaron",),
    "dos": ("Zeng_PhysRevB_2022_v105_p174109",),
    "property": ("Zhang_2026_multitaskfinetuning",),
}


def _component(value: dict | str, shared: dict) -> dict:
    """Resolve a selected component's name and optional sharing level."""
    return shared[value.partition(":")[0]] if isinstance(value, str) else value


def _descriptor_keys(descriptor: dict, shared: dict) -> Iterator[str]:
    kind = descriptor.get("type", "").lower()
    kind = _DESCRIPTOR_ALIASES.get(kind, kind)
    yield from _DESCRIPTOR_KEYS.get(kind, ())
    if kind == "hybrid":
        for child in descriptor["list"]:
            yield from _descriptor_keys(_component(child, shared), shared)


def _model_keys(model: dict, shared: dict) -> Iterator[str]:
    """Visit model components in execution order, excluding unrelated metadata."""
    kind = model.get("type", "standard").lower()
    if kind == "native_spin":
        kind = model.get("backbone_type", "standard")
    if kind == "spin_ener":
        yield from _model_keys(model["backbone_model"], shared)
    elif kind in _DPA4_WRAPPERS and "atomic_model" in model:
        yield from _model_keys(model["atomic_model"], shared)
    elif kind in ("linear", "linear_ener", "zbl"):
        shared = model.get("shared_dict", shared)
        for child in model["models"]:
            yield from _model_keys(child, shared)
        # A distance-weighted interpolation differs from an additive pair term.
        if kind == "zbl":
            yield _INTERPOLATION
    elif kind == "pairwise_dprc":
        yield from _model_keys(model["qm_model"], shared)
        yield from _model_keys(model["qmmm_model"], shared)
        yield "Zeng_JChemTheoryComput_2021_v17_p6993"
    elif kind in ("standard", "sezm_atomic", "sezm", "dpa4"):
        descriptor = _component(model.get("descriptor", {}), shared)
        if kind in ("sezm", "dpa4") and "type" not in descriptor:
            yield from _DESCRIPTOR_KEYS["dpa4"]
        yield from _descriptor_keys(descriptor, shared)
        fitting = _component(model.get("fitting", model.get("fitting_net", {})), shared)
        yield from _FITTING_KEYS.get(fitting.get("type"), ())
        if fitting.get("numb_fparam", 0) > 0:
            yield "Zhang_PhysPlasmas_2020_v27_p122704"
        if fitting.get("numb_aparam", 0) > 0 and not fitting.get("use_aparam_as_mask"):
            yield "Zeng_2023_TTMDPMD"
        if model.get("use_srtab"):
            yield _INTERPOLATION
        if (model.get("modifier") or {}).get("type") == "dipole_charge":
            yield _DPLR


def model_citation_keys(model: dict[str, Any]) -> list[str]:
    """Collect method keys in first-use order from a serialized model or selected head."""
    return list(dict.fromkeys(_model_keys(model, {})))
