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
    from deepmd import (
        checkpoint,
        infer,
    )
    from deepmd.atomistic.frames import (
        AtomicFrames,
    )
    from deepmd.dpmodel import (
        build,
    )
    from deepmd.dpmodel.assembly.tasks import (
        TaskModels,
    )
    from deepmd.dpmodel.composition.evaluation.model import (
        model_output_kind,
        model_uses_bounded_neighbors,
    )
    from tests.cases.model_inputs.dpa1 import (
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
    frames = AtomicFrames(
        np.array([[[0.0, 0, 0], [1, 0, 0], [0, 1.5, 0]]]), np.array([[0, 1, 1]])
    )
    model = build(config).eval()
    assert not model_uses_bounded_neighbors(model)
    model.min_nbor_dist = 0.5
    # Hydrogen is observed but has zero bias, so only the recorded metadata
    # distinguishes it from an unobserved type.
    model.atomic_model.out_bias[:, 0].fill_(1.25)
    if bounded:
        model.atomic_model.descriptor.select_ranked_neighbors()
    path = tmp_path / "model.pt"
    state = TaskModels(model, config)
    state.record_observed_types({"Default": ["O"]})
    checkpoint.write(path, state)
    restored = checkpoint.read(path).restore()
    assert restored.get_min_nbor_dist() == model.get_min_nbor_dist()
    assert restored.definition["descriptor"] == {
        **config["descriptor"],
        "precision": "float64",
        "set_davg_zero": False,
        "smooth_type_embedding": True,
        "use_tebd_bias": False,
    }
    assert restored.definition["info"]["observed_type"] == ["H", "O"]
    assert model_uses_bounded_neighbors(restored) == bounded
    assert model_output_kind(restored) == kind
    assert restored.output_specs == model.output_specs
    assert restored.input_specs == model.input_specs
    names = {
        "ener": ("energy", "atom_energy", "force", "virial", "atom_virial"),
        "property": ("foo", "atom_foo"),
        "population": ("population",),
    }[kind]
    with (
        infer.open_session(model) as reference,
        infer.open_session(path) as session,
    ):
        expected = reference.predict(frames, outputs=names)
        actual = session.predict(frames, outputs=names)
    assert actual.keys() == expected.keys() == set(names)
    for name in names:
        np.testing.assert_array_equal(actual.valid(name), expected.valid(name))
        np.testing.assert_allclose(
            actual[name], expected[name], rtol=1e-10, atol=1e-10, equal_nan=False
        )


def test_element_rows_survive_checkpoint(tmp_path: Path) -> None:
    """A restored element name cannot revive rows removed by a subset."""
    import torch

    from deepmd.checkpoint import (
        read,
        write,
    )
    from deepmd.dpmodel import (
        build,
    )
    from deepmd.dpmodel.assembly.tasks import (
        TaskModels,
    )
    from tests.cases.model_inputs.dpa1 import (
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
    model = build(config).eval()
    wrapper = TaskModels(model, config)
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
