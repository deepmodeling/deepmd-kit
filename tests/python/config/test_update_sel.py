# SPDX-License-Identifier: LGPL-3.0-or-later
"""Automatic neighborhood capacities at the model configuration boundary."""

from pathlib import (
    Path,
)
from unittest.mock import (
    Mock,
    patch,
)

import numpy as np
import pytest

from deepmd.config.factory import (
    get_model,
)
from deepmd.config.input import (
    normalize,
)
from deepmd.data.array.system import (
    DeepmdDataSystem,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.neighbor.update_sel import (
    UpdateSel,
    parse_auto_sel_ratio,
)


def test_hybrid_selection_keeps_each_blocks_policy(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Each block uses its own multiplier, cutoff and type grouping."""
    model = {
        "descriptor": {
            "type": "hybrid",
            "list": [
                {"type": "se_e2_a", "rcut": 6.0, "sel": "auto"},
                {"type": "se_e2_a", "rcut": 6.0, "sel": "auto:1.5"},
                {"type": "se_atten", "rcut": 4.0, "sel": 12},
            ],
        }
    }
    # A chain spaced by 0.5 Å gives up to 11 neighbors on either side
    # within 6 Å and up to 7 on either side within 4 Å.
    system = _write_chain(tmp_path, [0] * 4 + [1] * 20, ["O", "H"])
    reader = Mock(return_value=DeepmdDataSystem([str(system)], batch_size=1))
    selector = UpdateSel(reader, ["O", "H"])
    stat = selector.neighbor_stat
    with patch.object(stat, "measure", wraps=stat.measure) as measure:
        prepared = BaseModel.resolve_selection(model, selector)

    reader.assert_called_once_with()
    assert sorted(
        (call.args[2], call.kwargs["mixed_type"]) for call in measure.call_args_list
    ) == [(4.0, True), (6.0, False)]
    assert selector.min_nbor_dist == 0.5
    blocks = prepared["descriptor"]["list"]
    # A center of type H can have all 19 other H atoms as neighbors.
    assert [block["sel"] for block in blocks] == [[4, 20], [8, 28], 12]
    assert "14 atoms within 4 Å" in caplog.text and "sel=12" in caplog.text
    assert model["descriptor"]["list"][0]["sel"] == "auto"


def test_auto_multiplier_rejects_invalid_input() -> None:
    message = "Expected 'auto' or 'auto:<factor>' with a positive finite factor"
    for value in ("auto:1.2:1.3", "abc", [1, 2, 3]):
        with pytest.raises(RuntimeError, match=message):
            parse_auto_sel_ratio(value)
    for value in ("auto:", "auto:bad", "auto:0", "auto:-1", "auto:nan", "auto:inf"):
        with pytest.raises(ValueError, match=message):
            parse_auto_sel_ratio(value)


def _write_chain(root: Path, types: list[int], type_map: list[str] | None) -> Path:
    set_dir = root / "set.000"
    set_dir.mkdir(parents=True)
    (root / "nopbc").touch()
    np.savetxt(root / "type.raw", np.asarray(types, dtype=np.int32), fmt="%d")
    if type_map is not None:
        (root / "type_map.raw").write_text("\n".join(type_map) + "\n")
    coord = np.zeros((1, len(types), 3), dtype=np.float64)
    coord[0, :, 0] = np.arange(len(types), dtype=np.float64) * 0.5
    np.save(set_dir / "coord.npy", coord.reshape(1, -1))
    return root


def _se_a(type_map: list[str], sel: str | list[int] = "auto") -> dict:
    return {
        "type_map": list(type_map),
        "descriptor": {
            "type": "se_e2_a",
            "rcut": 10.0,
            "rcut_smth": 0.5,
            "sel": sel,
            "neuron": [4],
            "axis_neuron": 2,
            "seed": 1,
        },
        "fitting_net": {"neuron": [4], "seed": 1},
    }


def _linear_se_a(parent: list[str], child: list[str]) -> dict:
    return {
        "type": "linear_ener",
        "type_map": list(parent),
        "models": [{"type_map": list(child), "descriptor": _se_a(child)["descriptor"]}],
    }


def test_selection_aligns_dataset_types_and_skips_full_neighbors(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Per-type counts follow dataset element maps; unmapped extras fail and full graphs skip surveys."""
    # All atoms lie within 10 A, yielding distinct per-type maxima 1, 5 and 9 (sel 4, 8 and 12).
    named = DeepmdDataSystem(
        [str(_write_chain(tmp_path / "hoc", [0] + [1] * 5 + [2] * 9, ["H", "O", "C"]))],
        batch_size=1,
    )
    selector = UpdateSel(lambda: named, ["O", "H"])
    resolved = BaseModel.resolve_selection(_se_a(["O", "H"]), selector)
    assert resolved["descriptor"]["sel"] == [8, 4]
    assert get_model(resolved).get_descriptor().get_sel() == [8, 4]
    assert BaseModel.resolve_selection(
        _linear_se_a(["O", "H"], ["C", "B", "H", "O"]), selector
    )["models"][0]["descriptor"]["sel"] == [12, 0, 4, 8]
    caplog.clear()
    BaseModel.resolve_selection(_se_a(["O", "H"], [4, 4]), selector)
    assert "5 atoms of type 0 within 10 Å, exceeding sel[0]=4" in caplog.text

    subset = DeepmdDataSystem(
        [str(_write_chain(tmp_path / "only_o", [0] * 6, ["O"]))], batch_size=1
    )
    assert BaseModel.resolve_selection(
        _se_a(["H", "O"]), UpdateSel(lambda: subset, ["H", "O"])
    )["descriptor"]["sel"] == [0, 8]

    unnamed_fewer = DeepmdDataSystem(
        [str(_write_chain(tmp_path / "u2", [0] + [1] * 5, None))], batch_size=1
    )
    fewer_sel = UpdateSel(lambda: unnamed_fewer, ["O", "H", "C"])
    assert BaseModel.resolve_selection(_se_a(["O", "H", "C"]), fewer_sel)["descriptor"][
        "sel"
    ] == [4, 8, 0]
    assert BaseModel.resolve_selection(
        _linear_se_a(["O", "H", "C"], ["C", "H", "B", "O"]), fewer_sel
    )["models"][0]["descriptor"]["sel"] == [0, 8, 0, 4]

    unnamed_extra = DeepmdDataSystem(
        [str(_write_chain(tmp_path / "u3", [0] + [1] * 5 + [2] * 9, None))],
        batch_size=1,
    )
    for model in (_se_a(["O", "H"]), _linear_se_a(["O", "H"], ["H", "O"])):
        with pytest.raises(ValueError, match=r"measured 3 atom types.*defines 2"):
            BaseModel.resolve_selection(
                model, UpdateSel(lambda: unnamed_extra, ["O", "H"])
            )

    for full in (
        {
            "type": "dpa4",
            "type_map": ["O", "H"],
            "descriptor": {"rcut": 6.0, "sel": "auto"},
        },
        {
            "type_map": ["O", "H"],
            "descriptor": {"type": "dpa4", "rcut": 6.0, "sel": "auto:1.5"},
        },
        {
            "type_map": ["O", "H"],
            "descriptor": {"type": "dpa4c", "rcut": 6.0, "sel": "auto"},
        },
    ):
        forbid = Mock(side_effect=AssertionError("full-neighborhood model opened data"))
        full_sel = UpdateSel(forbid, ["O", "H"])
        config = normalize(
            {
                "model": {**full, "fitting_net": {}},
                "training": {"numb_steps": 1, "training_data": {"systems": "unused"}},
            }
        )
        resolved = BaseModel.resolve_selection(config["model"], full_sel)
        assert get_model(resolved).get_rcut() == 6.0
        forbid.assert_not_called()
        assert full_sel.min_nbor_dist is None
