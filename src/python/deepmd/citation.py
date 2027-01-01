# SPDX-License-Identifier: LGPL-3.0-or-later
"""Offline references shared by model export, training and LAMMPS."""

from __future__ import (
    annotations,
)

import logging
import re
from functools import (
    cache,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Iterator,
    )
    from pathlib import (
        Path,
    )

log = logging.getLogger(__name__)

SOFTWARE_KEY = "Zeng_JChemTheoryComput_2025_v21_p4375"


@cache
def bibliography(path: Path | None = None) -> dict[str, str]:
    """Index the project's bibtex-tidy records without rewriting their contents.

    Each unindented entry header names a key. Only the annotation and its
    link supply the short citation. TeX, nested braces and author lists in
    the BibTeX body pass through verbatim.
    """
    if path is None:
        from deepmd.resources import (
            resource,
        )

        path = resource("CITATIONS.bib")
    records = {}
    for entry in re.split(r"(?m)(?=^@)", path.read_text(encoding="utf-8"))[1:]:
        key = entry.partition("{")[2].partition(",")[0].strip()
        fields = dict(re.findall(r"(?m)^\s*(annote|doi|url)\s*=\s*\{([^{}]+)\}", entry))
        if (
            not key
            or key in records
            or "annote" not in fields
            or not ("doi" in fields or "url" in fields)
        ):
            raise ValueError(f"Invalid or duplicate citation {key!r} in {path}")
        label = fields["annote"].replace(r"\_", "_")
        link = "https://doi.org/" + fields["doi"] if "doi" in fields else fields["url"]
        link = link.strip().replace(r"\%", "%")
        records[key] = f"{' '.join(label.split())} ({link})\n\n{entry.rstrip()}\n\n"
    return records


def log_citations(keys: Iterable[str]) -> None:
    """Log the software paper and each distinct method used by a frozen model."""
    if log.isEnabledFor(logging.INFO):
        records = bibliography()
        log.info(
            "Please cite DeePMD-kit and the methods used by this model.\n\n%s",
            "".join(
                records[key] for key in dict.fromkeys((SOFTWARE_KEY, *keys))
            ).rstrip(),
        )


_DEEPPOT_SE = "Zhang_BookChap_NIPS_2018_v31_p4436"
_RADIAL_AND_HYBRID = "Zhang_JChemPhys_2022_v156_p124107"
_THREE_BODY = (_DEEPPOT_SE, "Wang_NuclFusion_2022_v62_p126013")
_ATTENTION = (_DEEPPOT_SE, "Zhang_NpjComputMater_2024_v10_p94")
_INTERPOLATION = "Wang_ApplPhysLett_2019_v114_p244101"

_DESCRIPTOR_KEYS = {
    "se_e2_a": (_DEEPPOT_SE,),
    "se_e2_r": (_DEEPPOT_SE, _RADIAL_AND_HYBRID),
    "se_e3": _THREE_BODY,
    "se_e3_tebd": _THREE_BODY,
    "se_atten": _ATTENTION,
    "se_atten_v2": _ATTENTION,
    "dpa2": ("Zhang_npjComputMater_2024_v10_p293",),
    "dpa3": ("Zhang_npjComputMater_2026_DPA3",),
    "dpa4": ("Li_2026_DPA4",),
    "dpa4c": ("Li_2026_DPA4C",),
    "unimol": ("Zhou_ICLR_2023_UniMol",),
    "hybrid": (_RADIAL_AND_HYBRID,),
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
    if isinstance(value, str):
        from deepmd.config.multi_task import (
            split_shared_reference,
        )

        name, _ = split_shared_reference(value)
        return shared[name]
    return value


def _descriptor_keys(descriptor: dict, shared: dict) -> Iterator[str]:
    # The standalone LAMMPS bibliography build needs no component registry.
    from deepmd.components import (
        canonical_descriptor_type,
    )

    kind = canonical_descriptor_type(descriptor.get("type", "").lower())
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
        yield "Yang_PhysRevB_2024_v110_p64427"
    elif kind == "inner_potential" and model.get("mode", "").lower() == "nlh":
        yield "Nordlund_PhysRevA_2025_v111_p32818"
        yield "Nordlund_PhysRevA_2025_v112_p59901"
        yield "Nordlund_Zenodo_2024_v1"
    elif kind in ("linear", "linear_ener", "zbl"):
        shared = model.get("shared_dict", shared)
        for child in model["models"]:
            yield from _model_keys(child, shared)
        # A distance-weighted interpolation differs from an additive pair term.
        if kind == "zbl":
            yield _INTERPOLATION
    elif kind in ("standard", "sezm", "dpa4"):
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


def model_citation_keys(model: dict[str, Any]) -> list[str]:
    """Collect method keys in first-use order from a serialized model or selected head."""
    return list(dict.fromkeys(_model_keys(model, {})))
