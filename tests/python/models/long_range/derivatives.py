# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import torch

from deepmd.execution.geometry.frames import (
    forward_graph,
)
from tests.cases.compositions.long_range import (
    _tensor,
)
from tests.support.numerics.derivatives import (
    assert_derivative,
)


def _assert_energy_derivatives(
    model: torch.nn.Module,
    coord: np.ndarray,
    atype: np.ndarray,
    box: np.ndarray | None = None,
    *,
    force_atol: float,
    step: float = 1e-5,
    hessian_step: float | None = None,
    output: dict[str, torch.Tensor] | None = None,
    virial_atol: float | None = None,
    hessian_atol: float | None = None,
) -> None:
    """Batch the two signs of every Cartesian or strain perturbation."""
    types = _tensor(atype, torch.int64)
    cell = None if box is None else _tensor(box)
    out = (
        forward_graph(model, _tensor(coord), types, box=cell)
        if output is None
        else output
    )

    def negative_slope(samples: torch.Tensor, step: float) -> np.ndarray:
        minus, plus = samples.detach().chunk(2)
        return ((minus - plus) / (2 * step)).cpu().numpy()

    def displace(step: float, *fields: str) -> dict[str, torch.Tensor]:
        delta = np.eye(coord.size).reshape(coord.size, -1, 3) * step
        positions = np.concatenate((coord - delta, coord + delta))
        cells = None if cell is None else cell.repeat(len(positions), 1, 1)
        return forward_graph(
            model,
            _tensor(positions),
            types.repeat(len(positions), 1),
            box=cells,
            request=frozenset(fields),
        )

    shared = hessian_atol is not None and hessian_step in (None, step)
    displaced = (
        displace(step, "energy", "force") if shared else displace(step, "energy")
    )
    force_fd = negative_slope(displaced["energy"], step).reshape(coord.shape)
    assert_derivative(
        "force",
        out["force"].detach().cpu().numpy(),
        force_fd,
        atol=force_atol,
        rtol=1e-7,
    )

    if virial_atol is not None:
        # Positions and cell vectors transform together at fixed fractional
        # coordinates. The first virial index is the displaced component.
        delta = np.eye(9).reshape(9, 3, 3) * step
        strain = np.concatenate((np.eye(3) - delta, np.eye(3) + delta))
        transform = strain.transpose(0, 2, 1)
        samples = forward_graph(
            model,
            _tensor(coord @ transform),
            types.repeat(len(strain), 1),
            box=None if box is None else _tensor(box @ transform),
            request=frozenset({"energy"}),
        )
        virial_fd = negative_slope(samples["energy"], step)
        assert_derivative(
            "virial",
            out["virial"].detach().cpu().numpy().reshape(3, 3),
            virial_fd.reshape(3, 3),
            atol=virial_atol,
            rtol=1e-7,
        )

    if hessian_atol is not None:
        hessian = forward_graph(
            model, _tensor(coord), types, box=cell, compute_hessian=True
        )["hessian"]
        hessian = hessian.detach().cpu().numpy().reshape(coord.size, coord.size)
        if hessian_step is not None and hessian_step != step:
            step = hessian_step
            displaced = displace(step, "force")
        hessian_fd = negative_slope(displaced["force"], step)
        hessian_fd = hessian_fd.reshape(coord.size, coord.size).T
        assert_derivative("hessian", hessian, hessian_fd, atol=hessian_atol, rtol=1e-7)
        np.testing.assert_allclose(hessian, hessian.T, atol=1e-10)
