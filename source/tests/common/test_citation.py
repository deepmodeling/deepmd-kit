# SPDX-License-Identifier: LGPL-3.0-or-later
"""References of selected model components."""

import pytest

from deepmd.utils.bibliography import (
    SOFTWARE_KEY,
    bibliography,
    log_citations,
)
from deepmd.utils.citation import (
    model_citation_keys,
)


def test_composition_references_only_active_components() -> None:
    """Analytical bridging, nested wrappers and metadata preserve the learned method."""
    learned = {
        "descriptor": {"type": "SeZM"},
        "long_range": {"type": "les"},
        "info": {"descriptor": {"type": "dpa3"}},
    }
    spin = {
        "type": "native_spin",
        "backbone_type": "linear",
        "models": [learned, {"type": "inner_potential", "mode": "zbl"}],
    }
    assert (
        model_citation_keys(spin)
        == model_citation_keys({"type": "dpa4"})
        == ["Li_2026_DPA4"]
    )
    compact = {"descriptor": {"type": "dpa4c"}}
    assert model_citation_keys(compact) == ["Li_2026_DPA4C"]


def test_shared_components_keep_first_use_order() -> None:
    """Shared and inline descriptors contribute each applicable reference once."""
    config = {
        "type": "linear_ener",
        "shared_dict": {
            "radial": {"type": "se_r"},
            "unused": {"type": "dpa2"},
        },
        "models": [
            {"descriptor": {"type": "hybrid", "list": ["radial", {"type": "se_e3"}]}},
            {"descriptor": "radial:1", "fitting_net": {"numb_fparam": 1}},
        ],
    }
    assert model_citation_keys(config) == [
        "Zhang_JChemPhys_2022_v156_p124107",
        "Zhang_BookChap_NIPS_2018_v31_p4436",
        "Wang_NuclFusion_2022_v62_p126013",
        "Zhang_PhysPlasmas_2020_v27_p122704",
    ]


def test_freeze_reports_the_selected_papers_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Property models retain the descriptor and fitting citations through wrappers."""
    atomic = {
        "type": "sezm_atomic",
        "descriptor": {"type": "SeZM"},
        "fitting": {"type": "property"},
    }
    for kind in ("SeZMProperty", "sezm_property", "DPA4Property", "dpa4_property"):
        keys = model_citation_keys({"type": kind, "atomic_model": atomic})
        assert keys == ["Li_2026_DPA4", "Zhang_2026_multitaskfinetuning"]
    with caplog.at_level("INFO", logger="deepmd.utils.bibliography"):
        log_citations([*keys, *keys])
    (message,) = caplog.messages
    entries = bibliography()
    for key in (SOFTWARE_KEY, *keys):
        assert message.count(entries[key].strip()) == 1
    for key, entry in entries.items():
        header, bibtex = entry.split("\n\n", 1)
        assert "\n" not in header and "https://" in header
        assert f"{{{key}," in bibtex and bibtex.rstrip().endswith("}")
