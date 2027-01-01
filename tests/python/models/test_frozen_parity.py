# SPDX-License-Identifier: LGPL-3.0-or-later
"""Neighborhood and output contracts when resolving a frozen model reference."""

import json
from pathlib import (
    Path,
)

import numpy as np
import pytest

from ..support.serialization import (
    INSTALLED_TORCH,
)


@pytest.mark.skipif(not INSTALLED_TORCH, reason="PyTorch is not installed")
@pytest.mark.parametrize(
    ("bounded", "kind"),
    [(False, "ener"), (True, "ener"), (True, "property"), (True, "population")],
)
def test_frozen_neighborhood(tmp_path: Path, bounded: bool, kind: str) -> None:
    """Portable records and checkpoints preserve the source neighborhood and outputs."""
    import torch

    from deepmd.config.factory import get_model as reference_model
    from deepmd.dpmodel.model.base_model import (
        model_output_kind,
        model_uses_bounded_neighbors,
    )
    from deepmd.dpmodel.serialization import (
        model_constants,
        save_dp_model,
    )
    from deepmd.execution.bindings.factory import (
        get_model,
    )
    from deepmd.execution.bindings.state import (
        ModelState,
    )
    from deepmd.execution.contract import (
        can_export_selected_graph,
    )
    from deepmd.execution.runtime.env import (
        DEVICE,
    )
    from deepmd.infer.session.torch import (
        InferenceSession,
    )

    from ...cases.models.dpa1 import (
        DPA1_CONFIG,
    )

    config = {
        **DPA1_CONFIG,
        "descriptor": {**DPA1_CONFIG["descriptor"], "sel": 1},
        "info": {"observed_type": ["H", "O"]},
    }
    if kind == "property":
        config["fitting_net"] = {
            **config["fitting_net"],
            "type": kind,
            "property_name": "foo",
            "task_dim": 2,
            "intensive": True,
        }
    elif kind == "population":
        config["fitting_net"] = {**config["fitting_net"], "type": kind}

    # Two neighbors compete for the single slot at each center. The head
    # selects the full neighborhood until a bounded record is loaded.
    coord = torch.tensor(
        [[[0, 0, 0], [1, 0, 0], [0, 1.5, 0]]], dtype=torch.float64, device=DEVICE
    )
    atype = torch.tensor([[0, 1, 1]], device=DEVICE)
    coords = coord.cpu().numpy()
    types = atype.cpu().numpy()
    field = {"ener": "energy", "property": "foo", "population": "population"}[kind]
    model = get_model(config).eval()
    initial = reference_model(config)
    assert not model_uses_bounded_neighbors(initial)
    np.testing.assert_allclose(
        initial(coords, types)[field], model(coord, atype)[field].detach().cpu().numpy()
    )
    model.min_nbor_dist = 0.5
    # Hydrogen is observed but has zero bias, so only the recorded metadata
    # distinguishes it from an unobserved type.
    model.atomic_model.out_bias[:, 0].fill_(1.25)
    portable = tmp_path / "model.dp"
    save_dp_model(
        str(portable),
        {
            "model": model.serialize(),
            "model_def_script": config,
            "lower_input_kind": "graph",
            "bounded_neighbors": bounded,
            "min_nbor_dist": model.get_min_nbor_dist(),
        },
    )
    if bounded:
        model.atomic_model.descriptor.select_ranked_neighbors()
    checkpoint = tmp_path / "model.pt"
    torch.save(ModelState(model, config).state_dict(), checkpoint)

    expected = model(coord, atype, do_atomic_virial=True)
    numpy_model = reference_model({"type": "frozen", "model_file": str(portable)})
    assert numpy_model.get_min_nbor_dist() == model.get_min_nbor_dist()
    assert json.loads(numpy_model.get_model_def_script()) == config
    numpy_result = numpy_model(coords, types)
    np.testing.assert_allclose(
        numpy_result[field], expected[field].detach().cpu().numpy()
    )
    observations = {"type_num": 2, "observed_type": ["H", "O"]}
    with InferenceSession(str(checkpoint)) as reference:
        assert reference.get_observed_types() == observations
        input_kind = reference.metadata["lower_input_kind"]
        outputs = reference.eval(coords, None, types, atomic=True)
    for path in (portable, checkpoint):
        with torch.inference_mode():
            frozen = get_model({"type": "frozen", "model_file": str(path)}).eval()
        assert not any(parameter.requires_grad for parameter in frozen.parameters())
        assert frozen.get_min_nbor_dist() == model.get_min_nbor_dist()
        script = json.loads(frozen.get_model_def_script())
        assert script["descriptor"] == config["descriptor"]
        assert can_export_selected_graph(frozen)
        assert model_uses_bounded_neighbors(frozen) == bounded
        assert frozen.get_var_name() == model.get_var_name()
        assert model_output_kind(frozen) == kind
        assert model_constants(frozen) == model_constants(model)
        assert frozen.model_output_def().keys() == model.model_output_def().keys()
        assert (
            frozen.atomic_model.fitting_output_def().keys()
            == model.atomic_model.fitting_output_def().keys()
        )
        actual = frozen(coord, atype, do_atomic_virial=True)
        torch.testing.assert_close(actual, expected)

        with InferenceSession(frozen) as evaluator:
            assert evaluator.get_model_def_script() == script
            assert evaluator.get_observed_types() == observations
            assert evaluator.metadata["lower_input_kind"] == input_kind
            assert evaluator.metadata["bounded_neighbors"] == bounded
            result = evaluator.eval(coords, None, types, atomic=True)
        assert result.keys() == outputs.keys()
        for name, value in outputs.items():
            np.testing.assert_allclose(
                result[name],
                value,
                rtol=1e-10,
                atol=1e-10,
                equal_nan=False,
                err_msg=name,
            )
