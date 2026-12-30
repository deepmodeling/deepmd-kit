# SPDX-License-Identifier: LGPL-3.0-or-later
from unittest.mock import (
    patch,
)

from deepmd.pt.model.model.model import (
    BaseModel,
)
from deepmd.pt.utils.update_sel import (
    UpdateSel,
)


def test_hybrid_selection() -> None:
    """Dispatch per-type and mixed-type statistics to each PT descriptor."""
    model = {
        "descriptor": {
            "type": "hybrid",
            "list": [
                {"type": "se_e2_a", "rcut": 6, "sel": "auto:1.5"},
                {"type": "se_atten", "rcut": 6, "sel": "auto"},
                {"type": "se_atten", "rcut": 6, "sel": 30},
            ],
        }
    }

    def stats(*args: object, mixed_type: bool) -> tuple[float, list[int]]:
        return 0.5, [25] if mixed_type else [10, 20]

    with patch.object(UpdateSel, "get_nbor_stat", side_effect=stats):
        updated, distance = BaseModel.update_sel(None, None, model)
    assert distance == 0.5
    assert updated["descriptor"]["list"] == [
        {"type": "se_e2_a", "rcut": 6, "sel": [16, 32]},
        {"type": "se_atten", "rcut": 6, "sel": 28},
        {"type": "se_atten", "rcut": 6, "sel": 30},
    ]


def test_dpa2_selection() -> None:
    model = {
        "descriptor": {
            "type": "dpa2",
            "repinit": {
                "rcut": 6.0,
                "nsel": "auto",
                "three_body_rcut": 4.0,
                "three_body_sel": "auto",
            },
            "repformer": {"rcut": 3.0, "nsel": "auto"},
        }
    }

    def stats(
        train_data: None, type_map: None, rcut: float, mixed_type: bool
    ) -> tuple[float, list[int]]:
        assert mixed_type
        return 0.5, [{6: 25, 4: 20, 3: 10}[rcut]]

    with patch.object(UpdateSel, "get_nbor_stat", side_effect=stats):
        updated, distance = BaseModel.update_sel(None, None, model)
    assert distance == 0.5
    assert updated["descriptor"]["repinit"] == {
        "rcut": 6.0,
        "nsel": 28,
        "three_body_rcut": 4.0,
        "three_body_sel": 24,
    }
    assert updated["descriptor"]["repformer"] == {"rcut": 3.0, "nsel": 12}


def test_skip_frozen() -> None:
    assert BaseModel.update_sel(None, None, {"type": "frozen"}) == (
        {"type": "frozen"},
        None,
    )
