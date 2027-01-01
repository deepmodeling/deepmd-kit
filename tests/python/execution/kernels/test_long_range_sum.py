# SPDX-License-Identifier: LGPL-3.0-or-later
"""Correctness of the operator of the latent-charge long range.

For non-periodic frames the CUDA kernel evaluates every pair in float32 from
positions relative to the first valid node of each frame, carried as float32 head
and tail, and accumulates signed pair terms with float32 compensation
before reducing the partial sums in float64. The
total-charge constraint and the per-frame reductions sum in float64 in a fixed
order. It is held to the float64 evaluation over the explicit pairs, at a
tolerance relative to the scale of each output, and to the exact invariants of
a pair sum: padding nodes and frames do not interact, the forces of a frame
cancel, and the energy, force, charge gradient and virial follow from one
another.

For periodic frames the CUDA kernels evaluate the mesh sum in float32 on
B-spline weights formed in float64, and are held to the float64 mesh
evaluation of the training path, differentiated by autograd.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.long_range import (
    COULOMB_CONSTANT,
)
from deepmd.dpmodel.long_range.latent_charge import (
    PME_SPACING_FRACTION,
)
from deepmd.dpmodel.neighbor.graph import (
    mesh_dims_of_cells,
)
from deepmd.execution.kernels.dispatch import (
    operator_available,
)
from deepmd.execution.kernels.long_range import (
    _reference,
    kernel_operator_arguments,
    latent_charge_sum,
)
from deepmd.execution.layers.radial import (
    LESKernel,
    SOGKernel,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.execution.runtime.target import (
    backend_device_type,
)

from .process import (
    run_in_process,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

_CUDA = is_nvidia(backend_device_type())
_requires_cuda = pytest.mark.skipif(
    not _CUDA or not operator_available("latent_charge_sum", device="cuda"),
    reason="Requires the CUDA latent charge operator",
)
_requires_cpu = pytest.mark.skipif(
    not operator_available("latent_charge_sum", device="cpu"),
    reason="Requires the CPU latent charge operator",
)
_requires_multipoles = pytest.mark.skipif(
    not _CUDA or not operator_available("multipole_sum", device="cuda"),
    reason="Requires the CUDA multipole operator",
)

KERNELS = {
    "les": lambda precision="default": LESKernel(alpha=0.8, precision=precision),
    "sog": lambda precision="float32": SOGKernel(
        amplitude=[0.7, -0.2, 0.1], width=[0.8, 1.7, 3.2], precision=precision
    ),
}


def _system(
    n_node: list[int],
    channels: int,
    padding: int,
    seed: int,
    offset: float,
    *,
    device: str = "cuda",
) -> tuple[torch.Tensor, ...]:
    """Random frames with an optional coordinate offset and trailing padding nodes.

    Every seventh node carries no charge, and every frame a total charge.
    """
    rng = np.random.default_rng(seed)
    total = sum(n_node) + padding
    coord = offset + rng.uniform(0.0, 4.0 * max(n_node) ** (1 / 3), (total, 3))
    charge = rng.normal(0.0, 0.5, (total, channels))
    node_mask = torch.ones(total, dtype=torch.bool, device=device)
    node_mask[::7] = False
    return (
        torch.tensor(coord, dtype=torch.float64, device=device),
        torch.tensor(charge, dtype=torch.float32, device=device),
        node_mask,
        torch.tensor(n_node, dtype=torch.int64, device=device),
        torch.tensor(
            rng.integers(-2, 3, len(n_node)), dtype=torch.float64, device=device
        ),
    )


def _reference_of(
    system: tuple[torch.Tensor, ...],
    kernel: Any,
    channel: int,
    box: torch.Tensor | None = None,
    order: int = 8,
    spacing: float = 1.0,
) -> tuple[torch.Tensor, ...]:
    """The float64 reference of the operator."""
    coord, charge, node_mask, n_node, total_charge = system
    code, coefficient = kernel_operator_arguments(kernel)
    if box is None:
        box = torch.zeros(n_node.shape[0], 9, dtype=torch.float64)
    return _reference(
        coord,
        charge.double(),
        node_mask,
        n_node,
        total_charge,
        box,
        coefficient,
        torch.zeros(1, dtype=torch.int64),
        code,
        channel,
        COULOMB_CONSTANT,
        order,
        spacing,
    )


def _evaluate(
    system: tuple[torch.Tensor, ...],
    kernel: Any,
    channel: int,
    box: torch.Tensor | None = None,
    order: int = 8,
    spacing: float = 1.0,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    actual = latent_charge_sum(
        *system,
        kernel,
        channel,
        COULOMB_CONSTANT,
        box=box,
        order=order,
        spacing=spacing,
    )
    return actual, _reference_of(system, kernel, channel, box, order, spacing)


NAMES = ("atom_energy", "charge_gradient", "force", "atom_virial", "virial")


@pytest.mark.cuda_ci
@pytest.mark.parametrize(
    ("kernel_name", "n_node", "channels", "padding", "channel"),
    [
        ("les", [37, 1, 0, 300], 1, 5, 0),
        ("sog", [37, 1, 0, 300], 1, 5, -1),
        ("les", [2048], 3, 0, -1),
        ("sog", [5, 129], 8, 3, 2),
        # The frame occupies 47 owner blocks of 12 chunks, reaching the
        # wide pair tiles on devices of up to 3384 resident block slots.
        ("les", [6000], 2, 4, 1),
        ("sog", [6000], 2, 4, 1),
    ],
)
@_requires_cuda
def test_matches_float64_pair_sum(
    kernel_name: str, n_node: list[int], channels: int, padding: int, channel: int
) -> None:
    """Every output agrees with the float64 pair sum."""
    system = _system(n_node, channels, padding, 7, 1.0e3)
    if channels == 1:
        # Distinct charged nodes at contact interact through the finite K(0).
        system[0][2] = system[0][1]
    actual, expected = _evaluate(system, KERNELS[kernel_name](), channel)
    _assert_close(actual, expected, padding=padding)


@pytest.mark.cuda_ci
@_requires_cuda
def test_les_preserves_far_pair_displacement() -> None:
    """The two directions of a distant pair use the same position residuals."""
    system = _system([36], 1, 0, 0, 0.0)
    coord, charge, mask, *_ = system
    mask.fill_(True)
    coord.zero_()
    coord[1, 0] = 2048.0
    coord[32:, 0] = 2052.50012
    charge.zero_()
    charge[[1, 33]] = 1
    actual, expected = _evaluate(system, LESKernel(alpha=1.0), -1)
    _assert_close(actual, expected)
    torch.testing.assert_close(actual[2][1], -actual[2][33], atol=0, rtol=0)


@pytest.mark.cuda_ci
@_requires_cuda
def test_les_cancellation_at_symmetry_center() -> None:
    """Odd reflections in x and y cancel the potential and field at the origin."""
    # Each quadrant occupies a contiguous group of rows. Originating the
    # coordinate split at the first charge gives mirrored pairs different
    # head and residual coordinates. The probe is the final charged node.
    signs = np.array([[1, 1, 1], [-1, 1, 1], [1, -1, 1], [-1, -1, 1]])
    octant = 0.3 + 0.6 * np.indices((4, 4, 4)).reshape(3, -1).T
    positions = (signs[:, None, :] * octant).reshape(-1, 3)
    charges = np.repeat(signs[:, 0] * signs[:, 1], len(octant))
    n = len(positions) + 1
    _, potential, force, _, _ = latent_charge_sum(
        torch.tensor(
            np.vstack([positions, np.zeros(3)]), device="cuda", dtype=torch.float64
        ),
        torch.tensor(
            np.append(charges, 1)[:, None], device="cuda", dtype=torch.float32
        ),
        torch.ones(n, device="cuda", dtype=torch.bool),
        torch.tensor([n], device="cuda", dtype=torch.int64),
        torch.zeros(1, device="cuda", dtype=torch.float64),
        LESKernel(alpha=0.8),
        -1,
        COULOMB_CONSTANT,
    )
    assert potential[-1].abs().item() < 1e-7
    assert force[-1].abs().max().item() < 1e-7


@pytest.mark.cuda_ci
@pytest.mark.parametrize(("alpha", "channel"), [(1e-3, 0), (0.03, -1), (0.3, 0)])
@_requires_cuda
def test_les_matches_float64_pair_sum_at_small_alpha_r(
    alpha: float, channel: int
) -> None:
    """The erf kernel keeps its precision where alpha r is small.

    The two terms of the slope of erf(x) / x agree to second order in x, so
    that the slope of an approximate erf loses precision in proportion to
    1 / x^2 at atomic distances and a small alpha.
    """
    system = _system([96], 2, 0, 5, 0.0)
    _assert_close(*_evaluate(system, LESKernel(alpha=alpha), channel))


def _assert_close(
    actual: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
    tolerance: float = 2e-5,
    *,
    padding: int = 0,
) -> None:
    """Every output agrees with the float64 reference, relative to its largest entry."""
    for name, value, reference in zip(NAMES, actual, expected, strict=True):
        assert value.dtype == (
            torch.float64 if name == "atom_energy" else torch.float32
        )
        assert value.shape == reference.shape, name
        assert torch.isfinite(value).all() and torch.isfinite(reference).all(), name
        scale = reference.abs().max().item()
        error = (value.double() - reference.double()).abs().max().item()
        assert error <= tolerance * scale, (name, error, scale)
        if padding and name != "virial":
            assert torch.all(value[-padding:] == 0), name


def _check_frames(
    system: tuple[torch.Tensor, ...],
    kernel: torch.nn.Module,
    box: torch.Tensor | None = None,
    spacing: float = 1.0,
) -> tuple[torch.Tensor, ...]:
    """Compare every frame with a separate call to the same operator."""
    coord, charge, node_mask, counts, total_charge = system
    together = latent_charge_sum(
        *system, kernel, 1, COULOMB_CONSTANT, box=box, spacing=spacing
    )
    begin = 0
    for f, n in enumerate(counts.tolist()):
        nodes = slice(begin, begin + n)
        frame = slice(f, f + 1)
        alone = latent_charge_sum(
            coord[nodes],
            charge[nodes],
            node_mask[nodes],
            counts[frame],
            total_charge[frame],
            kernel,
            1,
            COULOMB_CONSTANT,
            box=None if box is None else box[frame],
            spacing=spacing,
        )
        part = tuple(
            both[frame] if key == "virial" else both[nodes]
            for key, both in zip(NAMES, together, strict=True)
        )
        # Moving an unaligned frame changes the direct sum's reduction order.
        if box is None and begin % 32:
            _assert_close(part, alone)
        else:
            torch.testing.assert_close(part, alone, rtol=0, atol=0)
        begin += n
    return together


@pytest.mark.cuda_ci
@pytest.mark.parametrize(
    ("kernel_name", "n_node"),
    [
        ("les", [64, 200]),
        # A first frame that ends inside a block of the pair kernel, whose
        # chunks then reach past the partners of that frame. The erf kernel
        # decides its far field over the lanes of a warp, which such a block
        # shares between the frames, so that it is checked on frames of whole
        # warps.
        ("sog", [150, 200]),
    ],
)
@_requires_cuda
def test_invariants(kernel_name: str, n_node: list[int]) -> None:
    """Frames are independent, forces cancel, and the virial is the pair virial."""
    system = _system(n_node, 2, 0, 11, 0.0)
    coord = system[0]
    first = n_node[0]
    together = _check_frames(system, KERNELS[kernel_name]())
    _, _, force, atom_virial, virial = together
    # Internal forces sum to zero per frame, and the virial of a frame is
    # sum_i r_i (x) f_i.
    for frame, (begin, end) in enumerate(((0, first), (first, sum(n_node)))):
        frame_force = force[begin:end].double()
        assert frame_force.sum(0).abs().max() <= 1e-5 * frame_force.abs().max()
        position = coord[begin:end] - coord[begin]
        expected = torch.einsum("ni,nj->ij", position, frame_force)
        scale = expected.abs().max().item()
        for value in (
            atom_virial[begin:end].double().sum(0).reshape(3, 3),
            virial[frame].double().reshape(3, 3),
        ):
            torch.testing.assert_close(value, expected, rtol=0, atol=2e-5 * scale)


@pytest.mark.cpu_ci
@pytest.mark.parametrize(("kernel_name", "channel"), [("les", -1), ("sog", 1)])
def test_reference_outputs_are_energy_derivatives(
    kernel_name: str, channel: int
) -> None:
    """The float64 force and charge gradient differentiate the energy."""
    coord, charge, node_mask, n_node, total_charge = _system(
        [9, 6], 2, 2, 3, 0.0, device="cpu"
    )
    # Near contact the derivative must follow the same smooth potential as
    # the energy. A valid site with zero charge can have a nonzero potential.
    coord[1:4] = 0.0
    coord[3, 0] = 5e-7
    charge[4] = 0.0
    coord = coord.requires_grad_(True)
    charge = charge.double().requires_grad_(True)
    atom_energy, charge_gradient, force, _, _ = _reference_of(
        (coord, charge, node_mask, n_node, total_charge),
        KERNELS[kernel_name]().cpu(),
        channel,
    )
    grad_coord, grad_charge = torch.autograd.grad(atom_energy.sum(), (coord, charge))
    torch.testing.assert_close(force, -grad_coord, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(
        charge_gradient.detach(), grad_charge, rtol=1e-9, atol=1e-9
    )


@pytest.mark.cuda_ci
@_requires_cuda
def test_bitwise_reproducible() -> None:
    """Two evaluations of the same input agree bit for bit, with or without cells."""
    system = _system([3000], 1, 0, 5, 0.0)
    for box in (None, _cells(1, 40.0)):
        first = latent_charge_sum(
            *system, KERNELS["les"](), 0, COULOMB_CONSTANT, box=box
        )
        second = latent_charge_sum(
            *system, KERNELS["les"](), 0, COULOMB_CONSTANT, box=box
        )
        for a, b in zip(first, second, strict=True):
            assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# Periodic frames
# ---------------------------------------------------------------------------


def _cells(frame_count: int, length: float, seed: int = 3) -> torch.Tensor:
    """Triclinic cells of about ``length`` per side, row-major, one row per frame."""
    rng = np.random.default_rng(seed)
    cells = []
    for _ in range(frame_count):
        cell = np.diag(length * rng.uniform(0.8, 1.2, 3))
        cell[1, 0], cell[2, 0], cell[2, 1] = length * rng.uniform(-0.2, 0.2, 3)
        cells.append(cell.reshape(9))
    return torch.tensor(np.asarray(cells), dtype=torch.float64)


@pytest.mark.cuda_ci
@pytest.mark.parametrize(
    ("kernel_name", "n_node", "channels", "padding", "channel", "order"),
    [
        ("les", [37, 1, 300], 1, 5, 0, 8),
        ("sog", [37, 1, 300], 1, 5, -1, 4),
        ("les", [500], 3, 0, -1, 6),
        ("sog", [5, 129], 8, 3, 2, 8),
    ],
)
@_requires_cuda
def test_mesh_matches_float64_reference(
    kernel_name: str,
    n_node: list[int],
    channels: int,
    padding: int,
    channel: int,
    order: int,
) -> None:
    """Every output of a periodic frame agrees with the mesh evaluation of training.

    The positions extend beyond the cell, so that the fractional coordinates
    wrap.
    """
    system = _system(n_node, channels, padding, 7, -5.0)
    box = _cells(len(n_node), 12.0)
    actual, expected = _evaluate(
        system, KERNELS[kernel_name](), channel, box, order, 0.6
    )
    _assert_close(actual, expected, 1e-6, padding=padding)


@pytest.mark.cuda_ci
@pytest.mark.parametrize("kernel_name", ["les", "sog"])
@_requires_cuda
def test_mesh_virial_is_the_strain_derivative(kernel_name: str) -> None:
    """The virial of a periodic frame is the strain derivative of its energy.

    Straining the positions and the cell together by ``I + eps`` changes the
    energy by ``-W : eps``; the atomic virial of the charged nodes sums to W.
    The central difference takes the float64 mesh energy, whose rounding stays
    far below that of the float32 outputs of the operator.
    """
    system = _system([60], 2, 0, 13, 0.0)
    coord, charge, node_mask, n_node, total_charge = system
    box = _cells(1, 10.0)
    kernel = KERNELS[kernel_name]()
    _, _, _, atom_virial, virial = latent_charge_sum(
        *system, kernel, 0, COULOMB_CONSTANT, box=box, spacing=0.5
    )
    h = 1e-5
    finite = np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            energies = []
            for sign in (1.0, -1.0):
                strain = torch.eye(3, dtype=torch.float64)
                strain[a, b] += sign * h
                strained = (
                    coord @ strain.T.to(coord.device),
                    charge,
                    node_mask,
                    n_node,
                    total_charge,
                )
                cell = box.reshape(3, 3) @ strain.T
                # Both strained cells keep the mesh of the cell.
                assert mesh_dims_of_cells(cell.reshape(1, 9).numpy(), 0.5) == (
                    mesh_dims_of_cells(box.numpy(), 0.5)
                )
                energies.append(
                    _reference_of(strained, kernel, 0, cell.reshape(1, 9), 8, 0.5)[
                        0
                    ].sum()
                )
            finite[a, b] = -(energies[0] - energies[1]).item() / (2 * h)
    scale = np.abs(finite).max()
    np.testing.assert_allclose(
        virial[0].double().cpu().numpy().reshape(3, 3), finite, atol=2e-6 * scale
    )
    np.testing.assert_allclose(
        atom_virial.double().sum(0).cpu().numpy().reshape(3, 3),
        finite,
        atol=2e-6 * scale,
    )


@pytest.mark.cuda_ci
@pytest.mark.parametrize("order", [2, 3, 5, 7, 9, 10, 11, 12])
@_requires_cuda
def test_mesh_orders(order: int) -> None:
    """Every B-spline order agrees with the mesh evaluation of training.

    The atomic energies of these small cells are a fraction of the self
    energy, to a few 1e-7 of which the float32 mesh resolves them.
    """
    system = _system([40, 23], 2, 3, 5, -5.0)
    box = _cells(2, 9.0)
    system[0][1].zero_()
    kernel = KERNELS["sog"]()
    actual, expected = _evaluate(system, kernel, 1, box, order, 0.7)
    _assert_close(actual, expected, 1e-5)
    if order == 2:
        # The linear spline uses the derivative of the interval to the right.
        step = 1e-7
        moved = system[0].clone()
        moved[1, 0] += step
        shifted = _reference_of((moved, *system[1:]), kernel, 1, box, order, 0.7)
        derivative = (shifted[0] - expected[0]).sum() / step
        torch.testing.assert_close(
            -expected[2][1, 0].double(), derivative, rtol=2e-6, atol=1e-6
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
    from deepmd.dpmodel.neighbor.graph import (
        ALL_PAIRS,
        PME_MESH,
        build_topologies,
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


@pytest.mark.native_cpu_ci
@_requires_cpu
def test_cpu_mesh_self_energy_derivatives() -> None:
    """A periodic mesh without spectral modes retains only the charge derivative."""
    alpha = 0.03
    kernel = LESKernel(alpha=alpha, precision="float64").cpu()
    coord = torch.tensor([[0.4, 0.8, 1.2], [2.0, 1.0, 0.0]], dtype=torch.float64)
    charge = torch.tensor([[1.0], [-1.0]], dtype=torch.float32)
    box = 9 * torch.eye(3, dtype=torch.float64).reshape(1, 9)
    energy, gradient, force, atom_virial, virial = latent_charge_sum(
        coord,
        charge,
        torch.ones(2, dtype=torch.bool),
        torch.tensor([2]),
        torch.zeros(1, dtype=torch.float64),
        kernel,
        -1,
        COULOMB_CONSTANT,
        box=box,
        spacing=PME_SPACING_FRACTION * np.pi / kernel.kspace_cutoff(),
    )
    contact = 2 * COULOMB_CONSTANT * alpha / np.sqrt(np.pi)
    torch.testing.assert_close(energy, -0.5 * contact * charge.double().square())
    torch.testing.assert_close(gradient, -contact * charge)
    for value in (force, atom_virial, virial):
        assert torch.count_nonzero(value) == 0


@pytest.mark.cuda_ci
@pytest.mark.parametrize("kernel_name", ["les", "sog"])
@_requires_cuda
def test_mesh_stencil_wider_than_the_axis(kernel_name: str) -> None:
    """A stencil wider than an axis of the mesh wraps around it more than once."""
    system = _system([12], 1, 0, 9, 0.0)
    box = _cells(1, 3.0)
    # Four points per axis, against eight of the stencil.
    assert mesh_dims_of_cells(box.numpy(), 1.0) == ((4, 4, 4),)
    actual, expected = _evaluate(system, KERNELS[kernel_name](), 0, box, 8, 1.0)
    _assert_close(actual, expected, 1e-6)


@pytest.mark.cuda_ci
@pytest.mark.parametrize("periodic", [False, True])
@_requires_cuda
def test_frame_without_charged_nodes(periodic: bool) -> None:
    """A frame whose nodes carry no charge contributes zeros, the others are unaffected."""
    n_node = [40, 6, 50]
    coord, charge, node_mask, n_node_t, total_charge = _system(n_node, 2, 0, 5, 0.0)
    node_mask[40:46] = False
    coord[~node_mask] = torch.nan
    charge[~node_mask] = torch.nan
    system = (coord, charge, node_mask, n_node_t, total_charge)
    box = _cells(3, 10.0) if periodic else None
    actual, expected = _evaluate(system, KERNELS["les"](), 0, box, 8, 0.6)
    _assert_close(actual, expected, 1e-6)
    for value in actual[:4]:
        assert torch.all(value[40:46] == 0)
    assert torch.all(actual[4][1] == 0)


@pytest.mark.cuda_ci
@_requires_cuda
def test_mesh_frames_are_independent() -> None:
    """Every periodic frame is evaluated on its own mesh, bit for bit."""
    n_node = [64, 200]
    system = _system(n_node, 2, 0, 11, 0.0)
    _check_frames(system, KERNELS["sog"](), _cells(2, 9.0), spacing=0.5)


def _mesh_evaluator(
    counts: list[int],
) -> Callable[[torch.Tensor], tuple[torch.Tensor, ...]]:
    system = _system(counts, 2, 0, 11, 0.0)
    kernel = KERNELS["sog"]().to("cuda")

    def evaluate(box: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return latent_charge_sum(
            *system, kernel, 1, COULOMB_CONSTANT, box=box, spacing=0.5
        )

    return evaluate


@pytest.mark.cuda_ci
@_requires_cuda
def test_captured_meshes_read_the_cells_at_replay() -> None:
    """A CUDA graph of periodic frames evaluates the cells of its box at every replay.

    The graph reads the cells where they lie in pinned memory, so that a
    replay after a strain that keeps the sizes of the meshes agrees bit for
    bit with an eager evaluation of the strained cells. Capture requires
    pinned memory.
    """
    cells = _cells(2, 9.0)
    evaluate = _mesh_evaluator([64, 200])
    strained = cells * 1.005
    assert mesh_dims_of_cells(strained, 0.5) == mesh_dims_of_cells(cells, 0.5)
    expected = {"first": evaluate(cells), "strained": evaluate(strained)}
    with pytest.raises(RuntimeError, match="pinned"):
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            evaluate(cells)
    box = cells.pin_memory()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = evaluate(box)
    for name, cell in (("strained", strained), ("first", cells)):
        box.copy_(cell)
        graph.replay()
        torch.cuda.synchronize()
        for value, reference in zip(captured, expected[name], strict=True):
            torch.testing.assert_close(
                value, reference, rtol=0, atol=0, msg=lambda m, n=name: f"{n}: {m}"
            )


@pytest.mark.cuda_ci
@_requires_cuda
def test_captured_meshes_outlive_other_shapes() -> None:
    """A batch exceeding the 16-plan cache survives warm-up and later eviction."""
    lengths = [(4 + i % 5, 4 + i // 5, 4) for i in range(17)]
    cells = torch.diag_embed(torch.tensor(lengths, dtype=torch.float64))
    box = cells.reshape(-1, 9).pin_memory()
    evaluate = _mesh_evaluator([3] * len(box))
    assert len(set(mesh_dims_of_cells(box, 0.5))) == 17
    expected = evaluate(box)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = evaluate(box)
    cells[:, 2, 2] = 6
    evaluate(cells.reshape(-1, 9))
    graph.replay()
    for value, reference in zip(captured, expected, strict=True):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)


@pytest.mark.cuda_ci
@_requires_cuda
def test_a_capture_needs_an_eager_call_for_its_meshes() -> None:
    """A CUDA graph captures only meshes that an eager call has evaluated."""
    run_in_process(_capture_without_warmup)


def _capture_without_warmup() -> None:
    system = _system([12], 1, 0, 9, 0.0)
    kernel = KERNELS["les"]().to("cuda")
    box = torch.tensor(
        [[4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 60.0]], dtype=torch.float64
    ).pin_memory()
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match=r"no cached FFT plan.*mesh 16 x 16 x 240"):
        with torch.cuda.graph(graph):
            latent_charge_sum(
                *system, kernel, 0, COULOMB_CONSTANT, box=box, spacing=0.25
            )


@pytest.mark.cuda_ci
@_requires_cuda
def test_mixed_frames_are_rejected() -> None:
    """A call holds periodic frames or non-periodic ones, not both."""
    system = _system([10, 10], 1, 0, 1, 0.0)
    box = _cells(2, 9.0)
    box[1] = 0.0
    with pytest.raises(RuntimeError, match="periodic"):
        latent_charge_sum(*system, KERNELS["les"](), 0, COULOMB_CONSTANT, box=box)
