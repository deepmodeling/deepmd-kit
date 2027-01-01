# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

import pytest
import torch

from deepmd.dpmodel.neighbor.topology.reciprocal import (
    mesh_dims_of_cells,
)
from deepmd.execution.kernels.matching.registration import (
    operator_available,
)
from deepmd.execution.kernels.readout.long_range import (
    kernel_operator_arguments,
)
from tests.python.execution.kernels.long_range.charges import (
    _CUDA,
    KERNELS,
    _cells,
    _system,
)

pytestmark = pytest.mark.usefixtures("kernel_device")

_requires_multipoles = pytest.mark.skipif(
    not _CUDA or not operator_available("multipole_sum", device="cuda"),
    reason="Requires the CUDA multipole operator",
)


@pytest.mark.cuda_ci
@_requires_multipoles
def test_shared_mesh_capacity() -> None:
    """The longest axes of three narrow meshes would overflow an int64 product."""
    coord, moments, mask, counts, _ = _system([2, 2, 2], 4, 0, 15, 0.0)
    axes = torch.eye(3, dtype=torch.float64) * (2**22 - 2) + 2
    cell = torch.diag_embed(axes).reshape(3, 9)
    code, coefficient = kernel_operator_arguments(KERNELS["les"]().to(coord.device))
    with pytest.raises(RuntimeError, match=r"shared mesh.*int32"):
        torch.ops.deepmd.multipole_sum(
            coord,
            moments.double(),
            mask,
            counts,
            cell,
            coefficient,
            torch.zeros(1, dtype=torch.int64, device="cpu"),
            code,
            4,
            1.0,
        )


@pytest.mark.cuda_ci
@pytest.mark.parametrize(
    ("kernel_name", "order", "cell", "spacing", "mesh_shape", "knot"),
    [
        pytest.param("les", 5, None, 0.8, None, None, id="nonperiodic"),
        pytest.param("sog", 5, None, 0.8, None, None, id="sog-nonperiodic"),
        pytest.param("les", 5, _cells(1, 7.5), 0.8, (8, 10, 12), None, id="triclinic"),
        pytest.param(
            "sog", 5, _cells(1, 7.5), 0.8, (8, 10, 12), None, id="sog-triclinic"
        ),
        pytest.param(
            "les",
            2,
            torch.tensor([[9, 0, 0, 5, 8, 0, 0, 0, 8]], dtype=torch.float64),
            1.2,
            (8, 8, 8),
            (4.25, 5.0, 3.25),
            id="linear-spline-knot",
        ),
        pytest.param(
            "les",
            5,
            torch.tensor(
                [[69, 0, 0, 3, 53, 0, -1, 2, 53], [68, 0, 0, -2, 53, 0, 1, 1, 52]],
                dtype=torch.float64,
            ),
            1.0,
            (70, 54, 54),
            None,
            id="factored-transform",
        ),
    ],
)
@_requires_multipoles
def test_external_multipoles(
    kernel_name: str,
    order: int,
    cell: torch.Tensor | None,
    spacing: float,
    mesh_shape: tuple[int, int, int] | None,
    knot: tuple[float, float, float] | None,
) -> None:
    """Check both forms of the charge-dipole interaction by differentiating the energy."""
    from deepmd.dpmodel.long_range.multipole import (
        MultipoleOperator,
    )
    from deepmd.dpmodel.long_range.reciprocal import (
        prepare_reciprocal,
    )
    from deepmd.dpmodel.neighbor.topology.all_pairs import (
        ALL_PAIRS,
    )
    from deepmd.dpmodel.neighbor.topology.geometry import (
        build_topologies,
    )
    from deepmd.dpmodel.neighbor.topology.reciprocal import (
        PME_MESH,
    )

    frames = 1 if cell is None else len(cell)
    coord, moments, valid, counts, _ = _system([9] * frames, 4, 0, 15, 0.0)
    coord[2] = coord[1]
    periodic = cell is not None
    if periodic:
        assert mesh_dims_of_cells(cell, spacing) == (mesh_shape,) * frames
    if knot is not None:
        # Fractional x is 1/8. Rounding below the knot changes the derivative.
        coord[1] = coord.new_tensor(knot)
    coord.requires_grad_()
    source = moments.double().requires_grad_()
    kernel = KERNELS[kernel_name](precision="float64").to(coord.device)
    code, coefficient = kernel_operator_arguments(kernel)
    frame = torch.arange(frames, device=coord.device).repeat_interleave(9)
    topologies = build_topologies(
        (ALL_PAIRS, PME_MESH),
        coord,
        counts,
        None if cell is None else cell.to(coord.device),
        valid,
        atype=frame,
        topology_params={PME_MESH: {"spacing": spacing}},
    )
    strain = coord.new_zeros((frames, 3, 3), requires_grad=True)
    topologies[PME_MESH].strain = strain
    mesh = (
        prepare_reciprocal(
            topologies, "pme", frame, kernel, order=order, dipoles=True, node_mask=valid
        )
        if periodic
        else None
    )
    operator = MultipoleOperator.prepare(
        topologies[ALL_PAIRS], frame, kernel, source.dtype, mesh, valid
    )

    # Spread the same sources over 129 warp tiles to exercise both the
    # directed and triangular pair sums with a nine-row autograd reference.
    rows = torch.tensor([1, 0, 32, 2080, 33, 2081, 4064, 65, 4096], device=coord.device)

    def expand(value: torch.Tensor, size: int) -> torch.Tensor:
        if size == len(value):
            return value.detach()
        return value.new_zeros((size, *value.shape[1:])).index_copy_(
            0, rows, value.detach()
        )

    for left in (None, source.detach().roll(1, 0).requires_grad_()):
        energy = operator.interaction(source, left)
        if left is None:
            energy = 0.5 * energy
        inputs = [source if left is None else left, coord]
        if periodic:
            inputs.append(strain)
        field, gradient, *stress = torch.autograd.grad(
            energy.sum(), inputs, retain_graph=True
        )
        virial = (-stress[0] if periodic else -gradient.mT @ coord).reshape(frames, 9)
        for size in (len(valid),) if periodic else (9, 4097):
            mask = expand(valid, size)
            values, response, force, atomic, total = torch.ops.deepmd.multipole_sum(
                expand(coord, size),
                expand(source, size),
                mask,
                counts if periodic else counts.new_tensor([size]),
                cell,
                coefficient,
                torch.zeros(1, dtype=torch.int64, device="cpu"),
                code,
                order,
                spacing,
                None if left is None else expand(left, size),
            )
            atomic_sum = atomic.reshape(frames, -1, 9).sum(1)
            torch.testing.assert_close(
                (values.flatten(), response, force, total, atomic_sum),
                (
                    expand(energy, size),
                    expand(field, size),
                    expand(-gradient, size),
                    virial,
                    virial,
                ),
                atol=2e-10,
                rtol=2e-10,
            )
            assert not torch.count_nonzero(atomic[~mask])
