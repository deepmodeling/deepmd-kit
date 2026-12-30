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
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
    )

log = logging.getLogger(__name__)

SOFTWARE_KEY = "Zeng_JChemTheoryComput_2025_v21_p4375"


@cache
def bibliography() -> dict[str, str]:
    """Index the project's bibtex-tidy records without rewriting their contents.

    Each unindented entry header names a key. Only the annotation and its
    link supply the short citation. TeX, nested braces and author lists in
    the BibTeX body pass through verbatim.
    """
    package = Path(__file__).resolve().parents[1]
    path = package / "CITATIONS.bib"
    if not path.is_file():
        path = package.parents[1] / "CITATIONS.bib"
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
        label = (
            "DeePMD-kit v3"
            if key == SOFTWARE_KEY
            else fields["annote"].replace(r"\_", "_")
        )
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
