# SPDX-License-Identifier: LGPL-3.0-or-later
"""Contributions, responses and internal features of fixed water models."""

import numpy as np
import pytest

from deepmd import (
    infer,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.models import (
    BaseModel,
)
from deepmd.structures import (
    AtomicFrames,
)

from ...cases.deployment.case import (
    get_cases,
)
from ...cases.deployment.generators.gen_common import (
    read_weights,
)
from ...cases.models.bounded_descriptors import (
    se_e2_a_child,
)


@pytest.mark.parametrize("key", ["se_e2_a", "fparam_aparam"])
def test_water_reference(key: str) -> None:
    """Compare every source slot with independent predictions in both boundaries."""
    case = get_cases()[key]
    model = BaseModel.deserialize(read_weights(case.filename)["model"]).eval()
    with infer.open_session(model) as session:
        assert session.type_map == tuple(case.type_map)
        for item in case.results:
            conditions = {name: getattr(item, name) for name in session.input_specs}
            frames = AtomicFrames(
                item.coord,
                item.atype,
                pbc=item.box is not None,
                cell=item.box,
                conditions=conditions,
            )
            expected = {
                "energy": item.energy,
                "force": item.force,
                "virial": item.virial,
                "atom_energy": item.atomic_energy,
                "atom_virial": item.atomic_virial,
            }
            features = {"descriptor": item.descriptor, "atomic_feature": item.fit_ll}
            result = session.predict(
                frames, outputs=tuple(expected), features=tuple(features)
            )
            for name, value in result.outputs.items():
                np.testing.assert_almost_equal(
                    value, expected[name].reshape(value.shape), decimal=case.places
                )
            for name, value in features.items():
                if value is not None:
                    np.testing.assert_almost_equal(
                        result.features[name][0], value, decimal=case.feature_places
                    )


def test_molecular_neighbors() -> None:
    """Local candidate reuse leaves whole-molecule attention intact."""
    molecule = {
        "type": "unimol",
        "encoder_layers": 1,
        "encoder_embed_dim": 8,
        "encoder_ffn_embed_dim": 8,
        "encoder_attention_heads": 2,
        "seed": 3,
    }
    params = {"type_map": ["C", "N"], "fitting_net": {"neuron": [4], "seed": 5}}
    standalone = get_model({**params, "descriptor": molecule})
    frames = AtomicFrames(np.eye(3), [0, 1, 0])
    with (
        infer.open_session(standalone, neighbor_skin=0.5) as molecular,
        pytest.raises(ValueError, match="candidates"),
    ):
        molecular.predict(frames, outputs=("energy",))

    descriptor = {"type": "hybrid", "list": [molecule, se_e2_a_child()]}
    model = get_model({**params, "descriptor": descriptor})
    with (
        infer.open_session(model) as direct,
        infer.open_session(model, neighbor_skin=0.5) as cached,
    ):
        for distance in (2.0, 2.1):
            frames.positions[0, 0] = distance
            names = ("energy", "force")
            expected = direct.predict(frames, outputs=names)
            actual = cached.predict(frames, outputs=names)
            for name in names:
                np.testing.assert_allclose(actual[name], expected[name])
