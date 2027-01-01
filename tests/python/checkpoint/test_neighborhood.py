# SPDX-License-Identifier: LGPL-3.0-or-later
"""Neighborhood and output contracts of self-contained checkpoints."""

from pathlib import (
    Path,
)

import numpy as np
import pytest


@pytest.mark.parametrize(
    ("bounded", "kind"),
    [(False, "ener"), (True, "ener"), (True, "property"), (True, "population")],
)
def test_checkpoint_neighborhood(tmp_path: Path, bounded: bool, kind: str) -> None:
    """The checkpoint preserves the source neighborhood and output definitions."""
    import torch

    from deepmd.dpmodel.model.base_model import (
        model_output_kind,
        model_uses_bounded_neighbors,
    )
    from deepmd.dpmodel.serialization import (
        model_constants,
        serialize_model,
    )
    from deepmd.execution.bindings.factory import (
        get_model,
    )
    from deepmd.execution.bindings.records import (
        deserialize_export_model,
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
    assert not model_uses_bounded_neighbors(model)
    model.min_nbor_dist = 0.5
    # Hydrogen is observed but has zero bias, so only the recorded metadata
    # distinguishes it from an unobserved type.
    model.atomic_model.out_bias[:, 0].fill_(1.25)
    if bounded:
        model.atomic_model.descriptor.select_ranked_neighbors()
    checkpoint = tmp_path / "model.pt"
    state = ModelState(model, config)
    state.record_observed_types({"Default": ["O"]})
    torch.save(state.state_dict(), checkpoint)

    expected = model(coord, atype, do_atomic_virial=True)
    recovered = deserialize_export_model(serialize_model(model, config)).eval()
    assert recovered.get_min_nbor_dist() == model.get_min_nbor_dist()
    torch.testing.assert_close(recovered(coord, atype)[field], expected[field])
    observations = {"type_num": 2, "observed_type": ["H", "O"]}
    with InferenceSession(model) as reference:
        assert reference.get_observed_types() == observations
        input_kind = reference.metadata["lower_input_kind"]
        outputs = reference.eval(coords, None, types, atomic=True)
    with InferenceSession(str(checkpoint)) as evaluator:
        restored = evaluator.get_model()
        script = evaluator.get_model_def_script()
        assert restored.get_min_nbor_dist() == model.get_min_nbor_dist()
        assert script["descriptor"] == config["descriptor"]
        assert can_export_selected_graph(restored)
        assert model_uses_bounded_neighbors(restored) == bounded
        assert restored.get_var_name() == model.get_var_name()
        assert model_output_kind(restored) == kind
        assert model_constants(restored) == model_constants(model)
        assert restored.model_output_def().keys() == model.model_output_def().keys()
        assert (
            restored.atomic_model.fitting_output_def().keys()
            == model.atomic_model.fitting_output_def().keys()
        )
        actual = restored(coord, atype, do_atomic_virial=True)
        torch.testing.assert_close(actual, expected)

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


def test_element_rows_survive_checkpoint(tmp_path: Path) -> None:
    """A restored element name cannot revive rows removed by a subset."""
    import torch

    from deepmd.checkpoint import (
        read,
        write,
    )
    from deepmd.execution.bindings.factory import (
        get_model,
    )
    from deepmd.execution.bindings.state import (
        ModelState,
    )

    from ...cases.models.dpa1 import (
        DPA1_CONFIG,
    )

    config = {
        **DPA1_CONFIG,
        "type_map": ["H", "O"],
        "info": {"observed_type": ["H", "O"]},
        "atom_exclude_types": [0],
        "preset_out_bias": {"energy": [1.0, 8.0]},
        "fitting_net": {**DPA1_CONFIG["fitting_net"], "atom_ener": [1.0, None]},
    }
    model = get_model(config).eval()
    wrapper = ModelState(model, config)
    bias = model.get_out_bias()
    model.set_out_bias(bias.new_tensor([[[1.0], [8.0]]]))
    path = tmp_path / "model.pt"
    for names, expected in [
        (["O", "H"], [8.0, 1.0]),
        (["O"], [8.0]),
        (["H", "O"], [0.0, 8.0]),
    ]:
        model.change_type_map(names)
        assert model.definition["type_map"] == names
        write(path, wrapper)
        restored = read(path).restore()
        assert restored.definition == model.definition
        assert restored.get_type_map() == names
        assert restored.get_out_bias()[0, :, 0].tolist() == expected
        torch.testing.assert_close(restored.state_dict(), model.state_dict())
    assert restored.definition["info"]["observed_type"] == ["O"]
    assert restored.definition["preset_out_bias"]["energy"] == [None, [8.0]]
    assert restored.get_fitting_net().zero_reference_mask == (True,)
    assert config["atom_exclude_types"] == [0]
