# SPDX-License-Identifier: LGPL-3.0-or-later
"""Checkpoint inference on padded clusters and periodic cells."""

import pathlib

import numpy as np
import pytest
import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.infer import (
    DeepPot,
)

from ...cases.data.long_range import (
    _periodic_case,
)
from ...cases.models.long_range import (
    _config,
)
from ...cases.training.checkpoints import (
    _save_pt_checkpoint,
)
from ..support.energy import (
    _assert_energy_outputs,
)
from ..support.long_range import (
    _batch,
    _tensor,
)
from ..support.torch_module import (
    message_sensitive_descriptor,
)


@pytest.mark.parametrize(
    ("kernel", "descriptor", "grid_mode"),
    [("les", "dpa4", None), ("les", "dpa4c", "ragged"), ("sog", "dpa4c", "pme")],
)
def test_checkpoint_inference_matches_direct_forward(
    tmp_path: pathlib.Path, kernel: str, descriptor: str, grid_mode: str | None
) -> None:
    """A checkpoint rebuilds the topology over real atoms for clusters and cells."""
    config = _config(kernel, descriptor=descriptor)
    if grid_mode is None:
        positions, types = _batch(seed=7)
        coord, atype, box = positions.cpu().numpy(), types.cpu().numpy(), None
    else:
        config["long_range"].update(periodic=True, k_grid_mode=grid_mode)
        coord, atype, box = _periodic_case()
    model = get_model(config).to(env.DEVICE).eval()
    if descriptor == "dpa4":
        model.atomic_model.descriptor = message_sensitive_descriptor(
            model.atomic_model.descriptor
        )
    checkpoint = tmp_path / "long_range.pt"
    _save_pt_checkpoint(model, config, str(checkpoint))
    dp = DeepPot(str(checkpoint), auto_batch_size=False)

    def check(reference: torch.nn.Module) -> np.ndarray:
        expected = reference(
            _tensor(coord),
            _tensor(atype, torch.int64),
            box=None if box is None else _tensor(box),
            do_atomic_virial=True,
        )
        actual = dp.eval(coord, box, atype, atomic=True, mixed_type=True)
        _assert_energy_outputs(actual, expected, tol=1e-10 if box is None else 1e-9)
        return actual[0]

    energy = check(model)
    if box is None:
        coord[1, 3:] += 40.0
        moved = dp.eval(coord, None, atype, mixed_type=True)
        np.testing.assert_allclose(moved[0], energy, rtol=0, atol=1e-12)
        return

    # Doubling the cutoff at fixed cell changes both reciprocal representations.
    live = dp.get_model()
    interaction = live.atomic_model.long_range.kernel
    with torch.no_grad():
        if kernel == "les":
            interaction.log_alpha.add_(np.log(2.0))
        else:
            interaction.log_width.sub_(np.log(2.0))
    updated = get_model(config).to(env.DEVICE).eval()
    updated.load_state_dict(live.state_dict())
    check(updated)
    live.load_state_dict(model.state_dict())
    check(model)
