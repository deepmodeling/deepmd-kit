# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical selection and derivatives from external candidate images."""

import numpy as np
import pytest
import torch

from deepmd import (
    checkpoint,
    execution,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.execution.geometry.candidates import (
    build_candidates,
    with_candidates,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.structures import (
    AtomicFrames,
)

from ...cases.models.dpa4c import (
    _config,
)
from ...cases.paths import (
    REFERENCE,
)


def test_periodic_candidates() -> None:
    """A shared search preserves image ties, vacancies and the hybrid cutoff."""
    path = REFERENCE / "pt_expt" / "trained.pt"
    model = checkpoint.read(path).restore().cpu().eval()
    with np.load(path.with_suffix(".npz")) as ref:
        positions = torch.tensor(ref["coord"])
        cell = torch.tensor(ref["box"]).reshape(-1, 3, 3)
        types = torch.tensor(ref["atype"], dtype=torch.int64)
        expected = {k: torch.tensor(ref[k]) for k in ("energy", "force", "virial")}
    positions[:, 1] += cell[:, 0]
    frames = AtomicFrames(positions, types, pbc=True, cell=cell)
    evaluate = execution.bind(
        model, execution.Request(tuple(expected)), execution.Target(positions.device)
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

    # Repeated lattice rows can leave a nonzero floating determinant.
    bad = cell.clone()
    bad[-1] = cell.new_tensor([[2.6, 3.2, 4.3], [2.6, 3.2, 4.3], [2.3, 4.5, 1.4]])
    invalid = AtomicFrames(positions, types, pbc=True, cell=bad)
    for call in (evaluate, with_candidates(evaluate, offsets, source, shifts)):
        with pytest.raises(ValueError, match=f"periodic cell in frame {len(cell) - 1}"):
            call(invalid)
    with pytest.raises(ValueError, match="periodic cell"):
        build_candidates(invalid, 7.0)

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


def test_full_search_inclusive_cutoff() -> None:
    """Keep exactly the two self images on the x faces across batch sizes."""
    model = build(_config()).to(DEVICE).eval()
    evaluate = execution.bind(
        model, execution.Request(("force",)), execution.Target(DEVICE)
    )
    cutoff = model.get_rcut()
    lengths = [cutoff, np.nextafter(cutoff, np.inf), 2 * cutoff]
    cell = torch.diag(torch.tensor(lengths, dtype=torch.float64, device=DEVICE))
    for count in (1, 2):
        positions = cell.new_zeros((count, 1, 3))
        types = torch.zeros((count, 1), dtype=torch.long, device=DEVICE)
        frames = AtomicFrames(positions, types, pbc=True, cell=cell.repeat(count, 1, 1))
        graph, _, _ = evaluate.computation.neighborhood(frames)
        vectors = graph.edge_vec[graph.edge_mask].abs()
        torch.testing.assert_close(
            vectors, cell[0].repeat(2 * count, 1), atol=0, rtol=0
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_periodic_cutoff_rounds_at_the_source_image(dtype: torch.dtype) -> None:
    """Adding the shift to the source can round only one direction onto the cutoff."""
    model = build(_config()).to(DEVICE).eval()
    evaluate = execution.bind(
        model, execution.Request(("force",)), execution.Target(DEVICE)
    )
    for count, length, steps in ((1, 10.0, 1), (2, 1024.0, 128)):
        # The error of the image sum scales with the cell, even at fixed cutoff.
        right = 2.0 + steps * 2.0 * torch.finfo(dtype).eps
        x = torch.tensor(
            [[length - 1, 0, 0], [right, 0, 0]], dtype=dtype, device=DEVICE
        )
        positions = x.repeat(count, 1, 1).requires_grad_()
        cell = (
            x.new_tensor([length, 10, 10]).diag().repeat(count, 1, 1).requires_grad_()
        )
        types = torch.zeros((count, 2), dtype=torch.long, device=DEVICE)
        frames = AtomicFrames(positions, types, pbc=True, cell=cell)
        graph, _, _ = evaluate.computation.neighborhood(frames)
        vectors = graph.edge_vec[graph.edge_mask]
        expected = positions[:, 1] + cell[:, 0] - positions[:, 0]
        torch.testing.assert_close(vectors, expected, atol=0, rtol=0)
        grads = torch.autograd.grad(vectors.sum(), (positions, cell))
        reference = torch.autograd.grad(expected.sum(), (positions, cell))
        torch.testing.assert_close(grads, reference, atol=0, rtol=0)
