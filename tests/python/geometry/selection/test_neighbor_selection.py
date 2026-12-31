# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model-level neighbor limits and command-line statistics on NPY geometry."""

import copy
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.cli.neighbor_stat import (
    neighbor_stat,
)
from deepmd.config.input import (
    normalize,
)
from deepmd.data.sources import (
    DataSelection,
)
from deepmd.dpmodel.descriptor.base_descriptor import (
    BaseDescriptor,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.neighbor.update_sel import (
    UpdateSel,
)


def test_periodic_image_counts_with_absent_type(tmp_path: Path) -> None:
    """Only the real atom contributes periodic self images to the simple cubic cell."""
    frame = tmp_path / "set.000"
    frame.mkdir()
    (tmp_path / "type.raw").write_text("0 0\n")
    (tmp_path / "type_map.raw").write_text("H\nO\n")
    np.save(frame / "coord.npy", np.zeros((1, 6)))
    np.save(frame / "box.npy", np.eye(3).reshape(1, 9))
    np.save(frame / "real_atom_types.npy", [[0, -1]])
    shells = np.mgrid[-4:5, -4:5, -4:5]
    squared = np.sum(shells**2, axis=0)
    for rcut, mixed in ((0.5, True), (1.001, False), (4.001, False)):
        minimum, counts = neighbor_stat(
            system=str(tmp_path), rcut=rcut, type_map=["H", "O"], mixed_type=mixed
        )
        assert minimum == 1.0
        total = np.count_nonzero((squared > 0) & (squared < rcut**2))
        np.testing.assert_array_equal(counts, [total] if mixed else [total, 0])


@pytest.mark.parametrize(
    ("descriptor", "expected"),
    [
        ({"type": "dpa1", "rcut": 6.0}, 28),
        ({"type": "se_e2_a", "rcut": 6.0, "sel": [16, 16]}, [16, 16]),
        (
            {
                "type": "hybrid",
                "list": [
                    {"type": "dpa1", "rcut": 6.0, "attn_layer": 0},
                    {"type": "se_e2_a", "rcut": 6.0, "sel": "auto"},
                ],
            },
            [28, [16, 16]],
        ),
    ],
)
def test_model_prepares_bounded_neighbors(
    tmp_path: Path,
    descriptor: dict,
    expected: int | list,
) -> None:
    """The mixed count is 25, the maximum per species is 13 and padding is inert."""
    frame = tmp_path / "set.000"
    frame.mkdir()
    (tmp_path / "nopbc").touch()
    (tmp_path / "type.raw").write_text("0 " * 27 + "\n")
    (tmp_path / "type_map.raw").write_text("H\nO\n")
    coord = np.zeros((27, 3))
    coord[:26, 0] = np.arange(26) / 8
    np.save(frame / "coord.npy", coord.reshape(1, -1))
    np.save(frame / "real_atom_types.npy", [[0, 1] * 13 + [-1]])

    training_data = {"systems": [str(tmp_path)], "batch_size": 1}
    type_map = ["H", "O"]
    selection = DataSelection(training_data)
    selector = UpdateSel(lambda: selection.neighbor_data(type_map), type_map)
    model = normalize(
        {
            "model": {
                "type_map": type_map,
                "descriptor": descriptor,
                "fitting_net": {},
            },
            "learning_rate": {"start_lr": 0.001, "decay_steps": 10},
            "loss": {},
            "training": {"numb_steps": 1, "training_data": training_data},
        },
        check=True,
    )["model"]
    before = copy.deepcopy(model)
    updated = BaseModel.resolve_selection(model, selector)
    assert model == before
    assert selector.min_nbor_dist == 0.125
    result = updated["descriptor"]
    if "list" in result:
        assert [term["sel"] for term in result["list"]] == expected
        assert BaseDescriptor(**result, ntypes=2).get_sel() == [32]
    else:
        assert result["sel"] == expected
