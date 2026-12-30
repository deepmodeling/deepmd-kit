# SPDX-License-Identifier: LGPL-3.0-or-later
"""Automatic neighborhood capacities at the model configuration boundary."""

from unittest.mock import (
    Mock,
    patch,
)

import pytest

from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.neighbor.update_sel import (
    UpdateSel,
    parse_auto_sel_ratio,
)


def test_hybrid_selection_keeps_each_blocks_policy() -> None:
    """Each block uses its own multiplier, cutoff and type grouping."""
    model = {
        "descriptor": {
            "type": "hybrid",
            "list": [
                {"type": "se_e2_a", "rcut": 6.0, "sel": "auto"},
                {"type": "se_e2_a", "rcut": 6.0, "sel": "auto:1.5"},
                {"type": "se_atten", "rcut": 4.0, "sel": 30},
            ],
        }
    }
    reader = Mock()
    selector = UpdateSel(reader, ["O", "H"])
    with patch.object(
        selector,
        "get_nbor_stat",
        side_effect=[(0.6, [10, 20]), (0.4, [25])],
    ):
        prepared = BaseModel.update_sel(model, selector)

    reader.assert_called_once_with()
    assert selector.min_nbor_dist == 0.4
    blocks = prepared["descriptor"]["list"]
    assert [block["sel"] for block in blocks] == [[12, 24], [16, 32], 30]
    assert model["descriptor"]["list"][0]["sel"] == "auto"


def test_auto_multiplier_rejects_invalid_input() -> None:
    for value in ("auto:1.2:1.3", "abc", [1, 2, 3]):
        with pytest.raises(RuntimeError, match="invalid auto sel format"):
            parse_auto_sel_ratio(value)
