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

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.model import (
    BaseModel,
)
from deepmd.dpmodel.descriptor.representation.hybrid import (
    DescrptHybrid,
)
from deepmd.dpmodel.neighbor.local.capacity import (
    parse_auto_sel_ratio,
)
from deepmd.execution.geometry.statistics import (
    NeighborStat,
)
from deepmd.infer.analysis.neighbors import (
    neighbor_stat,
)
from deepmd.train.prepare.neighbors import (
    UpdateSel,
)
from deepmd.train.sampling.npy.stream import (
    DeepmdDataSystem,
)
from deepmd.train.sampling.plan.sources import (
    DataSelection,
)
from deepmd.train.session.input import (
    normalize,
)

pytestmark = pytest.mark.cpu_ci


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
    with patch.object(NeighborStat, "measure", wraps=NeighborStat.measure) as measure:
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


def test_selection_aligns_dataset_types(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Per-type counts follow element maps and reject unmapped extra types."""
    # All atoms lie within 10 A, yielding distinct per-type maxima 1, 5 and 9 (sel 4, 8 and 12).
    named = DeepmdDataSystem(
        [str(_write_chain(tmp_path / "hoc", [0] + [1] * 5 + [2] * 9, ["H", "O", "C"]))],
        batch_size=1,
    )
    selector = UpdateSel(lambda: named, ["O", "H"])
    resolved = BaseModel.resolve_selection(_se_a(["O", "H"]), selector)
    assert resolved["descriptor"]["sel"] == [8, 4]
    assert build(resolved).get_descriptor().get_sel() == [8, 4]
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


def test_training_survey_excludes_ineligible_frames(tmp_path: Path) -> None:
    """Copy and distance filters select geometries without repeating source rows."""
    root = _write_chain(tmp_path, [0] * 6, ["H"])
    spacing = np.array([0.0, 0.25, 1.0, 2.0, 1.125])
    positions = np.zeros((5, 6, 3))
    positions[:, :, 0] = spacing[:, None] * np.arange(6)
    np.save(root / "set.000/coord.npy", positions.reshape(5, 18))
    np.save(root / "set.000/numb_copy.npy", [1, 1, 3, 1, 0])
    config = {"systems": str(root), "min_pair_dist": 1.0}
    data = DataSelection(config).neighbor_data(["H"])
    (window,) = data.iter_neighbor_sets()
    np.testing.assert_array_equal(window.rows, [2, 3])
    np.testing.assert_array_equal(window.coord, positions[2:4].reshape(2, 18))
    selector = UpdateSel(lambda: data, ["H"])
    model = _se_a(["H"])
    model["descriptor"]["rcut"] = 1.5
    resolved = BaseModel.resolve_selection(model, selector)
    assert selector.min_nbor_dist == 1.0
    assert resolved["descriptor"]["sel"] == [4]
    with pytest.raises(RuntimeError, match="overlapping"):
        neighbor_stat(system=str(root), rcut=1.5, type_map=["H"])


def test_overlap_after_window_and_copy_filter(tmp_path: Path) -> None:
    """The diagnostic uses the source frame even after two levels of batching."""
    root = _write_chain(tmp_path, [0, 0], ["H"])
    positions = np.zeros((140, 6))
    positions[:-1, 3] = 1
    copies = np.ones(140, dtype=int)
    copies[128:130] = 0
    np.save(root / "set.000/coord.npy", positions)
    np.save(root / "set.000/numb_copy.npy", copies)
    data = DataSelection({"systems": str(root)}).neighbor_data(["H"])
    with pytest.raises(RuntimeError, match=r"overlapping.*set\.000, frame 139"):
        NeighborStat.measure(data, ["H"], 1.5)


def test_full_neighborhood_skips_data_scan() -> None:
    """An explicit automatic limit leaves full neighborhoods and cutoffs intact."""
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
        assert build(resolved).get_rcut() == 6.0
        forbid.assert_not_called()
        assert full_sel.min_nbor_dist is None


def test_recorded_capacity_preserves_element_slots() -> None:
    """Reuse effective slots without querying the new training systems."""
    reader = Mock(side_effect=AssertionError("unexpected neighbor survey"))
    types = ["O", "H"]
    saved = _se_a(types, [4, 8])
    selector = UpdateSel(reader, types, recorded=saved)
    assert BaseModel.resolve_selection(_se_a(types), selector) == saved
    assert BaseModel.resolve_selection(saved, selector) == saved
    with pytest.raises(ValueError, match=r"requires sel=\[4, 8\]"):
        BaseModel.resolve_selection(_se_a(types, [8, 4]), selector)
    reader.assert_not_called()

    saved["spin"] = {"scheme": "deepspin"}
    selector = UpdateSel(reader, types, recorded=saved)
    expanded = _se_a(types, [4, 8, 4, 8])
    assert BaseModel.resolve_selection(expanded, selector) == expanded
    with pytest.raises(ValueError, match="checkpoint requires"):
        BaseModel.resolve_selection(_se_a(types, [4, 8, 8, 4]), selector)
    reader.assert_not_called()


def test_hybrid_layout_tracks_ordered_radii_and_mixed_quotas() -> None:
    """A hybrid records every active cutoff in descriptor declaration order."""
    initial = {
        "rcut": 6.0,
        "nsel": [4, 8],
        "use_three_body": True,
        "three_body_rcut": 3.0,
        "three_body_sel": 4,
    }
    update = {"rcut": 5.0, "nsel": 8}
    flow = {"e_rcut": 4.0, "e_sel": 6, "a_rcut": 2.0, "a_sel": 3}
    children = [
        {"type": "dpa2", "repinit": initial, "repformer": update},
        {"type": "dpa3", "repflow": flow},
        {"type": "se_e2_a", "rcut": 6.0, "sel": [4, 8]},
    ]
    kinds, slots = DescrptHybrid.slot_layout({"list": children})
    assert kinds == ["dpa2", "dpa3", "se_e2_a"]
    assert slots == [
        (6.0, [12]),
        (5.0, [8]),
        (3.0, [4]),
        (4.0, [6]),
        (2.0, [3]),
        (6.0, [4, 8]),
    ]
