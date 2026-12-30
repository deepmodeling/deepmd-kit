# SPDX-License-Identifier: LGPL-3.0-or-later
"""Verify the bounded reference program used for DPA2 host comparisons."""

import copy
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.records import (
    serialize_model,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.infer import (
    DeepPot,
)

from ...cases.deployment.generators.gen_dpa2 import (
    _eval_bounded_reference,
    _export_bounded_reference,
)
from ...cases.models.bounded_descriptors import (
    DPA2_CONFIG,
)


def test_bounded_reference(tmp_path: Path) -> None:
    """Site energies and total virials do not require site virial derivatives."""
    config = copy.deepcopy(DPA2_CONFIG)
    config["descriptor"]["seed"] = 17
    model = get_model(copy.deepcopy(config)).double().to(DEVICE).eval()
    data = serialize_model(model, config)
    original = copy.deepcopy(data)
    path = tmp_path / "bounded.pte"
    _export_bounded_reference(str(path), data)
    np.testing.assert_equal(data, original)
    coords = np.array(
        [
            [[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [-0.3, 0.8, 0.0]],
            [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [-0.3, 0.8, 0.0]],
        ]
    )
    types = [0, 1, 1]
    with DeepPot(path) as dp:
        assert dp.metadata["bounded_neighbors"]
        assert not dp.metadata["has_comm_artifact"]
        assert not dp.metadata["do_atomic_virial"]
        with pytest.raises(NotImplementedError, match="without atomic virials"):
            dp.predict(coords, None, types, output="atom_virial")
        for box in (None, np.tile(np.eye(3) * 10, (2, 1, 1))):
            reference = model(
                torch.as_tensor(coords, device=DEVICE),
                torch.tensor([types, types], device=DEVICE),
                None if box is None else torch.as_tensor(box, device=DEVICE),
            )
            result = _eval_bounded_reference(
                dp, coords.ravel(), None if box is None else box.ravel(), types
            )
            fields = ("energy", "force", "virial", "atom_energy")
            for value, key in zip(result, fields, strict=True):
                np.testing.assert_allclose(
                    value,
                    reference[key].detach().cpu().numpy(),
                    rtol=1e-10,
                    atol=1e-10,
                    equal_nan=False,
                )
