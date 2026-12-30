# SPDX-License-Identifier: LGPL-3.0-or-later
"""Regression tests for PyTorch checkpoint compatibility."""

from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)
from unittest import (
    mock,
)

import pytest
import torch

from deepmd.infer import (
    DeepPot,
)
from deepmd.pt.entrypoints.main import (
    freeze,
)
from deepmd.pt.infer.inference import Tester as PTTester
from deepmd.pt.model.model import (
    get_model,
)
from deepmd.pt.train.wrapper import (
    ModelWrapper,
)

from ..common.sezm_config import (
    _tiny_sezm_model_params,
)


def test_legacy_property_checkpoint_defaults_to_type_agnostic_stats(tmp_path) -> None:
    """Legacy property checkpoints retain their pre-#5322 statistics behavior."""
    model_params = {
        "type_map": ["A", "B"],
        "descriptor": {
            "type": "se_e2_a",
            "sel": [4, 4],
            "rcut": 3.0,
            "rcut_smth": 0.5,
            "neuron": [4],
            "axis_neuron": 2,
            "seed": 1,
        },
        "fitting_net": {
            "type": "property",
            "property_name": "property",
            "task_dim": 1,
            "intensive": True,
            "neuron": [4],
            "seed": 1,
            "distinguish_types": True,
        },
    }
    model = get_model(deepcopy(model_params)).to("cpu")
    wrapper = ModelWrapper(model, model_params=deepcopy(model_params))
    state_dict = wrapper.state_dict()
    state_dict["_extra_state"]["model_params"]["fitting_net"].pop("distinguish_types")
    checkpoint = tmp_path / "legacy.pt"
    torch.save({"model": state_dict}, checkpoint)

    loaded = PTTester(str(checkpoint))

    assert loaded.model.atomic_model.fitting_net.get_distinguish_types() is False


@pytest.mark.parametrize("hybrid", [False, True])
def test_standard_model_cannot_truncate_sezm(tmp_path: Path, hybrid: bool) -> None:
    """Standard and hybrid checkpoints remain loadable for training only."""
    params = _tiny_sezm_model_params()
    params["type"] = "standard"
    if hybrid:
        params["descriptor"] = {"type": "hybrid", "list": [params["descriptor"]]}
    wrapper = ModelWrapper(get_model(deepcopy(params)), model_params=params)
    checkpoint = tmp_path / "model.pt"
    torch.save({"model": wrapper.state_dict()}, checkpoint)
    with pytest.raises(ValueError, match="requires all neighbors"):
        DeepPot(str(checkpoint))
    with pytest.raises(ValueError, match="requires all neighbors"):
        freeze(str(checkpoint), str(tmp_path / "model.pth"))


def test_freeze_selects_branch_before_output_format(tmp_path: Path) -> None:
    """A mixed checkpoint uses the selected branch for weights and deployment."""
    graph = _tiny_sezm_model_params()
    graph["descriptor"]["precision"] = graph["fitting_net"]["precision"] = "float32"
    graph["model_branch_alias"] = ["Material"]
    dense = {
        "type_map": graph["type_map"],
        "descriptor": {"type": "se_e2_a", "sel": [4, 4], "rcut": 3.0, "rcut_smth": 2.5},
        "fitting_net": {"neuron": [4]},
        "model_branch_alias": ["Default"],
    }
    branches = {"first": graph, "second": dense}
    models = {name: get_model(deepcopy(cfg)).cpu() for name, cfg in branches.items()}
    models["first"].min_nbor_dist.fill_(0.85)
    single = tmp_path / "single.pt"
    torch.save(ModelWrapper(models["first"], model_params=graph).state_dict(), single)
    with pytest.raises(ValueError, match="Task 'missing' not found"):
        DeepPot(str(single), head="missing")
    with pytest.raises(ValueError, match="Task 'missing' not found"):
        freeze(str(single), str(tmp_path / "unused.pth"), head="missing")

    wrapper = ModelWrapper(models, model_params={"model_dict": branches})
    checkpoint = tmp_path / "model.pt"
    torch.save({"model": wrapper.state_dict()}, checkpoint)

    with pytest.raises(ValueError, match="neighbor_list"):
        DeepPot(str(checkpoint), head="Material", neighbor_list=object())

    with (
        mock.patch("torch.load", wraps=torch.load) as load,
        mock.patch(
            "deepmd.pt_expt.export.serialization.deserialize_to_file", return_value=[]
        ) as export,
    ):
        freeze(str(checkpoint), str(tmp_path / "graph.pth"), head="material")
    assert load.call_count == 1
    export.assert_called_once_with(
        str(tmp_path / "graph.pt2"), mock.ANY, lower_kind="auto", with_comm=True
    )
    data = export.call_args.args[1]
    assert data["model_def_script"] == graph
    assert data["lower_input_kind"] == "graph"
    assert data["@variables"]["min_nbor_dist"] == 0.85

    freeze(str(checkpoint), str(tmp_path / "dense.pt2"))
    restored = torch.jit.load(str(tmp_path / "dense.pth"), map_location="cpu")
    assert restored.get_type_map() == dense["type_map"]
