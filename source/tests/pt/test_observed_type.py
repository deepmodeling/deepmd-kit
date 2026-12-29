# SPDX-License-Identifier: LGPL-3.0-or-later
"""Observed element statistics for tabulated and combined energy models."""

from copy import (
    deepcopy,
)

import pytest
import torch

from deepmd.pt.entrypoints.main import (
    get_trainer,
)
from deepmd.pt.model.atomic_model import (
    PairTabAtomicModel,
)

from .model.test_permutation import (
    model_zbl,
)
from .test_stat_file_mode import (
    _load_pt_training_example,
)


def test_pairtab_observed_types() -> None:
    """Collect valid types across systems and frames, ignoring virtual atoms."""
    model = PairTabAtomicModel(
        tab_file=model_zbl["use_srtab"],
        rcut=model_zbl["sw_rmax"],
        sel=2,
        type_map=model_zbl["type_map"],
    )
    sampled = [
        {"atype": torch.tensor([[0, 0]], device="cpu")},
        {"atype": torch.tensor([[-1, 5], [1, 1]], device="cpu")},
    ]
    model.compute_or_load_stat(lambda: sampled, compute_or_load_out_stat=False)
    assert model.observed_type == ["H", "O"]


@pytest.mark.parametrize("preset", [None, ["O", "H", "B"]])
def test_zbl_observed_types(preset: list[str] | None) -> None:
    """Both components inherit the parent's sampled or user-specified types."""
    config = _load_pt_training_example()
    config["model"] = deepcopy(model_zbl)
    if preset is not None:
        config["model"]["info"] = {"observed_type": preset.copy()}

    trainer = get_trainer(config)
    expected = ["H", "O"] if preset is None else preset
    params = trainer.wrapper.state_dict()["_extra_state"]["model_params"]
    assert params["info"]["observed_type"] == expected
    parent = trainer.model.atomic_model
    dp, pairtab = parent.models
    assert parent.observed_type == expected
    assert dp.observed_type == expected
    assert pairtab.observed_type == expected
