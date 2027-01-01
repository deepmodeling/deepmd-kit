# SPDX-License-Identifier: LGPL-3.0-or-later
"""Geometry and parameter derivatives of an energy model and its exported outputs."""

from pathlib import (
    Path,
)

import torch

from deepmd import (
    deploy,
    execution,
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.dpmodel.descriptor.se.se_a import (
    DescrptSeA,
)
from deepmd.dpmodel.fitting.heads.energy import (
    EnergyFittingNet,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.periodic import (
    periodic_geometry,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.support.deployment.artifacts.responses import (
    ENERGY_OUTPUTS,
    assert_energy_response,
)


def _model(numb_fparam: int = 0, numb_aparam: int = 0) -> EnergyModel:
    descriptor = DescrptSeA(4.0, 0.5, [8, 6], seed=GLOBAL_SEED)
    fitting = EnergyFittingNet(
        2,
        descriptor.get_dim_out(),
        numb_fparam=numb_fparam,
        numb_aparam=numb_aparam,
        mixed_types=descriptor.mixed_types(),
        seed=GLOBAL_SEED,
    )
    return EnergyModel(descriptor, fitting, type_map=["O", "H"]).eval()


def test_coordinate_and_strain_gradients() -> None:
    """Both coordinate and cell derivatives contribute to the periodic virial."""
    model = _model()
    coord, types, cell = periodic_geometry([0, 0, 0, 1, 1], default_device())
    coord.requires_grad_()
    cell.requires_grad_()

    def evaluate(positions: torch.Tensor, box: torch.Tensor) -> dict[str, torch.Tensor]:
        return forward_graph(
            model, positions, types, box.reshape(1, 9), do_atomic_virial=True
        )

    output = evaluate(coord, cell)
    natoms = types.shape[1]
    assert output["energy"].shape == (1, 1)
    assert output["atom_energy"].shape == (1, natoms, 1)
    assert output["force"].shape == (1, natoms, 3)
    assert output["virial"].shape == (1, 9)
    assert output["atom_virial"].shape == (1, natoms, 9)
    dx, grad_cell = torch.autograd.grad(
        output["energy"].sum(), (coord, cell), retain_graph=True
    )
    torch.testing.assert_close(-dx, output["force"])
    strain = -dx.mT @ coord - grad_cell.mT @ cell
    torch.testing.assert_close(strain.reshape(1, 9), output["virial"])
    total = output["atom_virial"].sum(dim=1)
    torch.testing.assert_close(total, output["virial"])

    # Nonuniform weights distinguish individual site and Cartesian responses.
    sites = torch.arange(1, natoms + 1, device=coord.device)[None, :, None]
    components = torch.arange(1, 10, device=coord.device)[None, :]
    weights = {
        "force": sites,
        "virial": components,
        "atom_virial": sites * components[:, None, :],
    }
    gradients = {
        key: torch.autograd.grad(
            (output[key] * weight).sum(), (coord, cell), retain_graph=True
        )
        for key, weight in weights.items()
    }
    summed = torch.autograd.grad((total * components).sum(), (coord, cell))
    torch.testing.assert_close(summed, gradients["virial"])
    site_grad = gradients["atom_virial"][0]
    torch.testing.assert_close(
        site_grad.sum(dim=1), torch.zeros_like(site_grad[:, 0]), atol=1e-12, rtol=0
    )

    # Rebuild the graph independently on both sides of each perturbation.
    generator = torch.Generator(device=coord.device).manual_seed(GLOBAL_SEED)
    dc = torch.randn_like(coord, generator=generator)
    dh = torch.randn_like(cell, generator=generator)
    eps = 1e-5
    with torch.no_grad():
        cp = evaluate(coord + eps * dc, cell)
        cm = evaluate(coord - eps * dc, cell)
        hp = evaluate(coord, cell + eps * dh)
        hm = evaluate(coord, cell - eps * dh)
    for key, weight in weights.items():
        gc, gh = gradients[key]
        fd_c = ((cp[key] - cm[key]) * weight).sum() / (2 * eps)
        fd_h = ((hp[key] - hm[key]) * weight).sum() / (2 * eps)
        torch.testing.assert_close((gc * dc).sum(), fd_c, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close((gh * dh).sum(), fd_h, rtol=1e-6, atol=1e-7)


def test_atomic_virial_origin_and_parameter_gradients() -> None:
    """A free-space translation preserves site virials and their derivatives."""
    model = _model()
    coord, types, _ = periodic_geometry([0, 0, 0, 1, 1], default_device())
    shifted = coord + coord.new_tensor([100, -50, 25])
    sites = torch.arange(1, types.shape[1] + 1, device=coord.device)[None, :, None]
    weight = sites * torch.arange(1, 10, device=coord.device)

    def virial(positions: torch.Tensor) -> torch.Tensor:
        return forward_graph(model, positions, types, do_atomic_virial=True)[
            "atom_virial"
        ]

    first = virial(coord.requires_grad_())
    second = virial(shifted.requires_grad_())
    torch.testing.assert_close(second, first)
    (grad,) = torch.autograd.grad((first * weight).sum(), coord)
    (translated,) = torch.autograd.grad((second * weight).sum(), shifted)
    torch.testing.assert_close(translated, grad)
    torch.testing.assert_close(
        grad.sum(dim=1), torch.zeros_like(grad[:, 0]), atol=1e-12, rtol=0
    )

    model.train()
    params = tuple(p for p in model.parameters() if p.requires_grad)

    def parameter_gradients(positions: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        return torch.autograd.grad(
            (virial(positions) * weight).sum(), params, allow_unused=True
        )

    coord = coord.detach()
    gradients = parameter_gradients(coord)
    torch.testing.assert_close(parameter_gradients(shifted.detach()), gradients)

    # Choose a direction independently of the parameter derivative under test.
    parameter, gradient = max(
        ((p, g) for p, g in zip(params, gradients, strict=True) if g is not None),
        key=lambda pair: pair[0].numel(),
    )
    generator = torch.Generator(device=coord.device).manual_seed(GLOBAL_SEED)
    direction = torch.randn_like(parameter, generator=generator)
    direction = direction / direction.norm()
    projected = (gradient * direction).sum()
    assert projected.abs() > 1e-7
    eps = 1e-5
    with torch.no_grad():
        original = parameter.clone()
        parameter.copy_(original + eps * direction)
        plus = virial(coord)
        parameter.copy_(original - eps * direction)
        minus = virial(coord)
        parameter.copy_(original)
    derivative = ((plus - minus) * weight).sum() / (2 * eps)
    torch.testing.assert_close(projected, derivative, rtol=1e-6, atol=1e-7)


def test_graph_export(tmp_path: Path) -> None:
    """Frame and atom parameters vary independently on identical geometries."""
    model = _model(numb_fparam=2, numb_aparam=3)
    coord, types, cell = periodic_geometry([0, 0, 0, 1, 1], default_device())
    frame = coord.new_zeros((4, 2))
    site = coord.new_zeros((4, types.shape[1], 3))
    frame[1::2] = 1.0
    site[2:] = 1.0
    frames = AtomicFrames(
        coord.repeat(4, 1, 1),
        types.repeat(4, 1),
        pbc=True,
        cell=cell.repeat(4, 1, 1),
        conditions={"fparam": frame, "aparam": site},
    )
    path = tmp_path / "conditioned.pt2"
    request = execution.Request(outputs=ENERGY_OUTPUTS)
    deploy.freeze(model, path, entries=((request, execution.Target(default_device())),))
    with infer.open_session(path) as session:
        result = session.prepare(outputs=ENERGY_OUTPUTS)(frames)
    expected = forward_graph(
        model,
        frames.positions,
        frames.atom_types,
        frames.cell,
        fparam=frame,
        aparam=site,
        do_atomic_virial=True,
    )
    assert_energy_response(result, expected)
    atom_energy = result["atom_energy"]
    energy = result["energy"]
    torch.testing.assert_close(energy, atom_energy.sum(dim=1), rtol=1e-10, atol=1e-10)
    for index in range(4):
        single = forward_graph(
            model,
            coord,
            types,
            cell,
            fparam=frame[index : index + 1],
            aparam=site[index : index + 1],
            request=frozenset({"atom_energy"}),
        )
        torch.testing.assert_close(
            atom_energy[index], single["atom_energy"][0, :, 0], rtol=1e-10, atol=1e-10
        )
    for first, second in ((0, 1), (0, 2), (0, 3), (1, 3), (2, 3)):
        assert not torch.allclose(energy[first], energy[second])
