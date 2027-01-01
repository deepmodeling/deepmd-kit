# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reciprocal energies, batching and gradient flow across grid modes."""

from typing import (
    Any,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.long_range import (
    COULOMB_CONSTANT,
    LESKernel,
)
from deepmd.dpmodel.long_range.reciprocal import (
    kspace_energy,
)
from deepmd.dpmodel.neighbor.graph import (
    ALL_PAIRS,
    K_GRID,
    PME_MESH,
    build_fixed_k_grid,
    build_k_grid,
)
from deepmd.execution.programs.graph import (
    forward_graph,
)
from deepmd.execution.runtime import (
    env,
)

from ....cases.data.long_range import (
    _periodic_case,
)
from ....cases.data.water import (
    six_atom_inputs,
)
from ...support.long_range import (
    _batch,
    _interaction_gradients,
    _model,
    _periodic_model,
    _set_constant_charges,
    _tensor,
)
from .reference import (
    CHARGES,
    _kspace_reference,
)


@pytest.mark.parametrize(
    ("kernel", "mode", "descriptor", "tolerance"),
    [
        ("les", "ragged", "dpa4", 1e-4),
        ("sog", "ragged", "dpa4c", None),
        ("les", "pme", "dpa4c", None),
        ("sog", "pme", "dpa4c", None),
    ],
)
def test_periodic_energy_matches_kspace_reference(
    kernel: str, mode: str, descriptor: str, tolerance: float | None
) -> None:
    """A fixed charge distribution recovers the reciprocal sum on a skew cell."""
    options = {} if tolerance is None else {"kspace_tolerance": tolerance}
    model = _periodic_model(
        kernel, mode, constraint=None, descriptor=descriptor, **options
    )
    _set_constant_charges(model.atomic_model, CHARGES[kernel])
    coord, atype, box = _periodic_case()
    out = forward_graph(
        model, _tensor(coord), _tensor(atype, torch.int64), box=_tensor(box)
    )
    charge = CHARGES[kernel][atype[0]]
    expected = _kspace_reference(coord[0], charge, box[0], kernel, tolerance or 1e-8)
    if tolerance is not None:
        # The configured truncation differs measurably from the default one.
        default = _kspace_reference(coord[0], charge, box[0], kernel)
        assert abs(expected.sum() - default.sum()) > 1e-6, (expected, default)
    # The default mesh approximates the explicit sum to a few parts per million.
    rtol, atol = (1e-5, 0.0) if mode == "pme" else (1e-9, 1e-9)
    np.testing.assert_allclose(
        out["energy"].item(), expected.sum(), rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        out["atom_energy"][0, :, 0].detach().cpu().numpy(),
        expected,
        rtol=rtol,
        atol=atol,
    )


def _mixed_cells(scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two frames with a translated cluster in a scaled second cell."""
    coord, atype, box = _periodic_case()
    return (
        np.concatenate([coord, coord + 0.1]),
        np.concatenate([atype, atype]),
        np.concatenate([box, scale * box]),
    )


@pytest.mark.parametrize(
    ("kernel", "mode", "scale", "options"),
    [
        ("sog", "ragged", 1.1, {}),
        ("les", "fixed", 1.1, {}),
        ("sog", "pme", 1.1, {"pme_spacing": 2.0}),
        ("sog", "pme", 1.0, {}),
        ("sog", "pme", 1.3, {}),
    ],
)
def test_periodic_frames_are_independent(
    kernel: str, mode: str, scale: float, options: dict
) -> None:
    """Changing a neighboring frame never changes the mesh of a physical cell."""
    positions, atype, cells = _mixed_cells(scale)
    atype[1, 0] = 1  # The two frames must induce different latent charges.
    model = _periodic_model(kernel, mode, boxes=cells, **options)
    coord, types, box = _tensor(positions), _tensor(atype, torch.int64), _tensor(cells)
    batched = forward_graph(model, coord, types, box=box)
    for index in range(len(types)):
        frame = slice(index, index + 1)
        alone = forward_graph(model, coord[frame], types[frame], box=box[frame])
        for key in ("energy", "force", "virial"):
            torch.testing.assert_close(
                alone[key][0], batched[key][index], rtol=1e-10, atol=1e-10
            )


@pytest.mark.parametrize(
    ("kernel", "mode"),
    [("sog", "ragged"), ("les", "fixed"), ("sog", "pme")],
)
def test_empty_frame_gradients(kernel: str, mode: str) -> None:
    """Empty frames contribute neither physical outputs nor parameter gradients."""
    coord, atype, box = _mixed_cells(1.1)
    options = {"pme_spacing": 2.0} if mode == "pme" else {}
    model = _periodic_model(kernel, mode, boxes=box, **options)
    positions, types, cells = _tensor(coord), _tensor(atype, torch.int64), _tensor(box)

    model.train()
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    empty = torch.full_like(types, -1)
    mixed = torch.cat((types[:1], empty[1:]))
    for cell in (None, cells):
        for batch in (mixed, empty):
            out = forward_graph(model, positions, batch, box=cell)
            fields = [out[k] for k in ("energy", "atom_energy", "force", "virial")]
            for value in fields:
                assert not value[1].count_nonzero()
            # Keep the mesh fixed and avoid cancellation of the total force.
            values = torch.cat([value.flatten(1) for value in fields], dim=1)
            loss = values @ torch.linspace(
                -1, 1, values.shape[1], device=values.device, dtype=values.dtype
            )
            grads = torch.autograd.grad(
                loss.sum(), parameters, allow_unused=True, retain_graph=batch is mixed
            )
            active = [g for g in grads if g is not None]
            assert active and all(g.isfinite().all() for g in active)
            if batch is empty:
                assert all(not t.count_nonzero() for t in (*fields, *active))
            else:
                expected = torch.autograd.grad(loss[0], parameters, allow_unused=True)
                assert any(g.count_nonzero() for g in active)
                torch.testing.assert_close(grads, expected)


@pytest.mark.parametrize(
    ("kernel", "mode"), [("les", "ragged"), ("sog", "fixed"), ("les", "pme")]
)
def test_periodic_serialization_round_trip(kernel: str, mode: str) -> None:
    """The portable record preserves the topology and the energy of each grid mode."""
    coord, atype, box = _periodic_case()
    options = {"pme_order": 6, "pme_spacing": 1.2} if mode == "pme" else {}
    if mode == "pme":
        # Changing the coordinate precision must not change the mesh.
        box[0, 2, 2] = 9.6
        coord = coord.astype(np.float32)
    model = _periodic_model(kernel, mode, boxes=box, **options)
    topologies = (ALL_PAIRS, PME_MESH if mode == "pme" else K_GRID)
    assert model.atomic_model.required_topologies() == topologies
    record = model.serialize()
    assert record["long_range"]["periodic"] is True
    assert record["long_range"]["k_grid_mode"] == mode
    if mode == "fixed":
        assert "k_grid_bounds" in record["long_range"]
    if mode == "pme":
        assert record["long_range"]["pme_order"] == 6
    reference = type(model).deserialize(record).to(env.DEVICE).eval()
    assert reference.atomic_model.required_topologies() == topologies
    assert reference.atomic_model.long_range.k_grid_mode == mode
    args = (_tensor(coord), _tensor(atype, torch.int64))
    cell = _tensor(box)
    expected = forward_graph(model, *args, box=cell)
    if mode == "pme":
        mixed = forward_graph(model, args[0].float(), args[1], box=cell)
        torch.testing.assert_close(mixed["energy"], expected["energy"])
    if mode == "fixed":
        # Loading the state dict sizes a fresh grid without input statistics.
        restored = _periodic_model(kernel, mode)
        with pytest.raises(ValueError, match="compute_input_stats"):
            forward_graph(restored, *args, box=cell)
        restored.load_state_dict(model.state_dict())
        got = forward_graph(restored, *args, box=cell)
        for key in ("energy", "force", "virial"):
            torch.testing.assert_close(got[key], expected[key], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        forward_graph(reference, *args, box=cell), expected, rtol=1e-9, atol=1e-9
    )


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_periodic_fixed_grid_matches_ragged(kernel: str) -> None:
    """A masked shared grid reproduces per-cell sums and finite force-loss gradients."""
    coord, atype, box = _mixed_cells(1.4)
    ragged = _periodic_model(kernel).train()
    fixed = _periodic_model(kernel, "fixed", boxes=box).train()
    # The bounds of the fixed grid are the only extra buffer.
    missing, unexpected = fixed.load_state_dict(ragged.state_dict(), strict=False)
    assert not unexpected and missing == ["atomic_model.long_range.k_grid_bounds"]
    coord_t, atype_t, box_t = (
        _tensor(coord),
        _tensor(atype, torch.int64),
        _tensor(box),
    )
    expected = forward_graph(ragged, coord_t, atype_t, box=box_t)
    got = forward_graph(fixed, coord_t, atype_t, box=box_t)
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(got[key], expected[key], rtol=1e-9, atol=1e-12)
    # Masked modes must not propagate the singular transform at k = 0.
    torch.testing.assert_close(
        _interaction_gradients(fixed, got),
        _interaction_gradients(ragged, expected),
        rtol=1e-9,
        atol=1e-12,
    )


def test_periodic_fixed_grid_truncates_oversized_cells() -> None:
    """An oversized cell retains only the modes inside the integer grid bounds."""
    coord, atype, box = _periodic_case()
    model = _periodic_model("les", "fixed", boxes=box, constraint=None)
    _set_constant_charges(model.atomic_model, CHARGES["les"])
    big_box = box * 3.0
    with pytest.warns(UserWarning, match="truncated"):
        out = forward_graph(
            model, _tensor(coord), _tensor(atype, torch.int64), box=_tensor(big_box)
        )
    bounds = model.atomic_model.long_range.k_grid_bounds.detach().cpu().numpy()
    charge = CHARGES["les"][atype[0]]
    expected = _kspace_reference(coord[0], charge, big_box[0], "les", bounds=bounds)
    np.testing.assert_allclose(
        out["energy"].item(), expected.sum(), rtol=1e-9, atol=1e-9
    )


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_periodic_decoupled_grid_ignores_kernel_drift(kernel: str) -> None:
    """A decoupled model selects the k points with the initial kernel but
    evaluates them with the live one: the drift moves the energy, not the grid.
    """
    model = _periodic_model(kernel, decouple_k_grid=True).train()
    coord, atype, box = _periodic_case()
    coord_t, atype_t, box_t = (
        _tensor(coord),
        _tensor(atype, torch.int64),
        _tensor(box),
    )
    long_range = model.atomic_model.long_range
    grid_args = (
        coord_t.reshape(-1, 3),
        torch.tensor([6], dtype=torch.int64, device=env.DEVICE),
        box_t,
    )
    build = model.atomic_model.build_topologies
    before = build(*grid_args, atype=atype_t.reshape(-1))["k_grid"]
    energy_before = forward_graph(model, coord_t, atype_t, box=box_t)["energy"]
    # The parameter change is large enough to move a coupled grid.
    with torch.no_grad():
        if kernel == "les":
            long_range.kernel.log_alpha.add_(1.0)
        else:
            long_range.kernel.log_width.sub_(1.0)
    after = build(*grid_args, atype=atype_t.reshape(-1))["k_grid"]
    torch.testing.assert_close(after.vec, before.vec)
    torch.testing.assert_close(after.mask, before.mask)
    out = forward_graph(model, coord_t, atype_t, box=box_t)
    assert not torch.allclose(out["energy"], energy_before)
    _interaction_gradients(model, out)


def test_periodic_pme_serves_non_periodic_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A minimal mesh skips interpolation but retains real cells' self terms."""
    from deepmd.dpmodel.long_range import (
        reciprocal,
    )

    def unexpected_stencil(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("A mesh without spectral modes needs no stencil")

    model = _periodic_model("les", "pme")
    plain = _model("les")
    plain.load_state_dict(model.state_dict())
    coord, atype = _batch()
    monkeypatch.setattr(reciprocal, "_stencil", unexpected_stencil)
    mesh_out = forward_graph(model, coord, atype)
    plain_out = forward_graph(plain, coord, atype)
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(mesh_out[key], plain_out[key])

    # A wide Gaussian leaves only the self correction in this cell.
    with torch.no_grad():
        model.atomic_model.long_range.kernel.log_alpha.fill_(np.log(0.03))
    explicit = _periodic_model("les")
    explicit.load_state_dict(model.state_dict())
    coord, atype, box = _periodic_case()
    inputs = (_tensor(coord), _tensor(atype, torch.int64))
    expected = forward_graph(explicit, *inputs, box=_tensor(box))
    periodic = forward_graph(model, *inputs, box=_tensor(box))
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(periodic[key], expected[key])

    # A real 2x2x2 mesh retains the self-energy gradients through all three terms.
    def gradients(
        candidate: torch.nn.Module, energy: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        atomic = candidate.atomic_model
        return torch.autograd.grad(
            energy.sum(),
            (
                next(atomic.long_range.charge_net.parameters()),
                next(atomic.long_range.kernel.parameters()),
                next(atomic.descriptor.parameters()),
            ),
        )

    pme_grads = gradients(model, periodic["energy"])
    torch.testing.assert_close(pme_grads, gradients(explicit, expected["energy"]))
    for grad in pme_grads[:2]:
        assert torch.count_nonzero(grad) > 0


@pytest.mark.parametrize("mode", ["fixed", "ragged"])
def test_explicit_periodic_images(mode: str) -> None:
    """Changing a site's lattice image leaves energies and physical responses fixed."""
    cells = torch.tensor(
        [[[13, 0, 0], [0, 13, 0], [0, 0, 13]], [[8, 1, 0], [0, 9, 1], [1, 0, 10]]],
        device=env.DEVICE,
        dtype=torch.float32,
    )
    xyz = cells.new_tensor(
        [[1.25, 2.5, 3.75], [4, 5, 6], [1, 1, 1], [2, 3, 2], [1, 5, 1]]
    )
    shifts = cells.new_tensor([[1000, 1000, 1000], [-500, 100, 250]])
    images = xyz.clone()
    images[[0, 4]] += torch.einsum("fi,fij->fj", shifts, cells)
    counts = torch.tensor([2, 3], device=env.DEVICE)
    charge = xyz.new_tensor([[1], [-1], [1], [1], [-2]]).requires_grad_()
    kernel = LESKernel(alpha=2.0, precision="float32").to(env.DEVICE)

    def evaluate(positions: torch.Tensor) -> tuple[torch.Tensor, ...]:
        positions.requires_grad_()
        if mode == "fixed":
            grid = build_fixed_k_grid(cells, [3, 3, 3], 1.75, positions, counts)
        else:
            grid = build_k_grid(cells, 1.75, positions, counts)
        grid.strain.requires_grad_()
        energy = kspace_energy(charge, grid, kernel)
        gradients = torch.autograd.grad(
            energy.sum(), (positions, grid.strain, charge, *kernel.parameters())
        )
        return energy, *gradients

    # All coordinates and lattice shifts here are exactly representable in FP32.
    torch.testing.assert_close(evaluate(images), evaluate(xyz), atol=2e-6, rtol=2e-6)


def test_water_reciprocal_response() -> None:
    """Compare with the independent Ewald sum on the 5 x 5 x 5 integer grid."""
    points, box, species = six_atom_inputs()
    positions = _tensor(points.reshape(-1, 3)).requires_grad_()
    charge = positions.new_tensor([-2.0, 1.0])[species][:, None]
    kernel = LESKernel(alpha=2.0, precision="float64").to(env.DEVICE)
    with pytest.warns(UserWarning, match="truncated"):
        grid = build_fixed_k_grid(
            _tensor(box[None]),
            [2, 2, 2],
            2.0,
            positions,
            charge.new_tensor([6], dtype=torch.long),
        )
    grid.strain.requires_grad_()
    energy = kspace_energy(charge, grid, kernel).sum()
    # The Ewald reference uses 14.39964535475697 eV Å/e² and excludes
    # the LES self-energy correction, -alpha/sqrt(pi) times sum(q²).
    reciprocal = (energy / COULOMB_CONSTANT + 24 / np.sqrt(np.pi)) * 14.39964535475697
    force, virial = torch.autograd.grad(-reciprocal, (positions, grid.strain))
    expected_force = positions.new_tensor(
        [
            [-5.493702571587445, 5.665981700630842, 0.3805942602830131],
            [2.521096279191594, -2.6383552457553545, -0.48998411247787405],
            [2.7390037416771147, -3.2890571945143514, 0.3805762025845032],
            [6.756183284357835, -1.370728768111192, 2.7733203842981604],
            [-3.3297964389679557, 1.040496723812084, -1.8035649784287722],
            [-3.1927842946711418, 0.5916627839379712, -1.2409417562590299],
        ]
    )
    expected_virial = positions.new_tensor(
        [
            [0.650880811574189, 1.9076542856278367, -0.9801007702695539],
            [1.9076542856278367, 1.3101841366497322, 0.19794445391572657],
            [-0.9801007702695539, 0.19794445391572657, 1.9232614011636004],
        ]
    )
    torch.testing.assert_close(
        (reciprocal, force, virial[0]),
        (energy.new_tensor(4.721580834039223), expected_force, expected_virial),
        rtol=0,
        atol=1e-10,
    )
