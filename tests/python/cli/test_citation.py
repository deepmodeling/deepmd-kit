# SPDX-License-Identifier: LGPL-3.0-or-later
"""References of selected model components."""

import pytest

from deepmd.cli.export import (
    log_citations,
)
from deepmd.dpmodel.definition.citations import (
    model_citation_keys,
)
from deepmd.files.citation import (
    SOFTWARE_KEY,
    bibliography,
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
    virtual = {
        "type": "spin_ener",
        "backbone_model": {"descriptor": {"type": "dpa2"}},
    }
    assert model_citation_keys(virtual) == [
        "Zhang_npjComputMater_2024_v10_p293",
        "Yang_PhysRevB_2024_v110_p64427",
    ]
    compact = {
        "type": "linear",
        "models": [
            {"descriptor": {"type": "dpa4c"}},
            {"type": "inner_potential", "mode": "NLH"},
        ],
    }
    assert model_citation_keys(compact) == [
        "Li_2026_DPA4C",
        "Nordlund_PhysRevA_2025_v111_p32818",
        "Nordlund_PhysRevA_2025_v112_p59901",
        "Nordlund_Zenodo_2024_v1",
    ]
    assert model_citation_keys({"descriptor": {"type": "unimol"}}) == [
        "Zhou_ICLR_2023_UniMol"
    ]


@pytest.mark.parametrize("angular", ["se_t", "se_e3"])
def test_shared_components_keep_first_use_order(angular: str) -> None:
    """Historical shared_dict records retain citation order across aliases."""
    config = {
        "type": "linear_ener",
        "shared_dict": {
            "radial": {"type": "se_r"},
            "unused": {"type": "dpa2"},
        },
        "models": [
            {"descriptor": {"type": "hybrid", "list": ["radial", {"type": angular}]}},
            {"descriptor": "radial:1", "fitting_net": {"numb_fparam": 1}},
        ],
    }
    assert model_citation_keys(config) == [
        "Zhang_JChemPhys_2022_v156_p124107",
        "Zhang_BookChap_NIPS_2018_v31_p4436",
        "Wang_NuclFusion_2022_v62_p126013",
        "Zhang_PhysPlasmas_2020_v27_p122704",
    ]


def test_log_citations_deduplicates_selected_papers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A serialized property model identifies its descriptor and fitting papers."""
    keys = model_citation_keys(
        {
            "type": "standard",
            "descriptor": {"type": "SeZM"},
            "fitting": {"type": "property"},
        }
    )
    assert keys == ["Li_2026_DPA4", "Zhang_2026_multitaskfinetuning"]
    with caplog.at_level("INFO", logger="deepmd.cli.export"):
        log_citations([*keys, *keys])
    (message,) = caplog.messages
    entries = bibliography()
    for key in (SOFTWARE_KEY, *keys):
        assert message.count(entries[key].strip()) == 1


def test_bibliography_entries() -> None:
    for key, entry in bibliography().items():
        header, bibtex = entry.split("\n\n", 1)
        assert "\n" not in header and "https://" in header
        assert f"{{{key}," in bibtex and bibtex.rstrip().endswith("}")
