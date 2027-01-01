# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical selection and derivatives from external candidate images."""

import numpy as np
import pytest
import torch

from deepmd import (
    execution,
)
from deepmd.execution.bindings.factory import (
    restore_checkpoint_head,
)
from deepmd.execution.geometry.candidates import (
    build_candidates,
    with_candidates,
)
from deepmd.structures import (
    AtomicFrames,
)

from ...cases.paths import (
    REFERENCE,
)


def test_periodic_candidates() -> None:
    """A shared search preserves image ties, vacancies and the hybrid cutoff."""
    path = REFERENCE / "pt_expt" / "trained.pt"
    model, _, _ = restore_checkpoint_head(str(path))
    model.cpu()
    with np.load(path.with_suffix(".npz")) as ref:
        positions = torch.tensor(ref["coord"])
        cell = torch.tensor(ref["box"]).reshape(-1, 3, 3)
        types = torch.tensor(ref["atype"], dtype=torch.int64)
        expected = {k: torch.tensor(ref[k]) for k in ("energy", "force", "virial")}
    positions[:, 1] += cell[:, 0]
    frames = AtomicFrames(positions, types, pbc=True, cell=cell)
    evaluate = execution.bind(
        model, execution.Request(tuple(expected)), positions.device
    )
    with torch.inference_mode():
        offsets, source, shifts = build_candidates(frames, 7.0)
        result = with_candidates(evaluate, offsets, source, shifts)(frames)
    for name, value in expected.items():
        torch.testing.assert_close(
            result[name], value.reshape_as(result[name]), atol=1e-11, rtol=1e-11
        )

    with pytest.raises(ValueError, match="cross frames"):
        with_candidates(evaluate, offsets, source.flip(0), shifts)(frames)

    # Six equidistant self images compete for five slots. The second
    # atom slot is vacant, so its candidate row has zero length.
    frames = AtomicFrames(
        positions[:1], torch.tensor([0, -1]), pbc=True, cell=cell[:1] / 8
    )
    offsets, source, shifts = build_candidates(frames, 6.5)
    result = with_candidates(evaluate, offsets, source, shifts.flip(0))(frames)
    for name, value in evaluate(frames).items():
        torch.testing.assert_close(result[name], value, atol=1e-11, rtol=1e-11)
    assert not result.valid("force")[0, 1]
