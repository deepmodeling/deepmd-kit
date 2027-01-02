# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical coordinates, strain and moments in magnetic energy models."""

from copy import (
    deepcopy,
)
from dataclasses import (
    replace,
)

import numpy as np
import pytest
import torch

from deepmd import (
    execution,
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.execution.geometry.candidates import (
    build_candidates,
    with_candidates,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from tests.cases.compositions.native_spin import (
    build_response_model,
)
from tests.cases.compositions.virtual_spin import (
    SPIN_DPA3_DATA,
)
from tests.cases.data.spin import (
    four_atom_spin_inputs,
)
from tests.support.numerics.derivatives import (
    _finite_difference,
    assert_derivative,
)


def _virtual_model() -> torch.nn.Module:
    config = deepcopy(SPIN_DPA3_DATA)
    config["spin"]["virtual_scale"] = [-0.314]
    return build(config).cpu().eval()


@pytest.mark.parametrize("native", [True, False])
def test_spin_and_strain_derivatives(native: bool) -> None:
    """Differentiate frame energies at fixed positions and fixed moments."""
    model = build_response_model(seed=517) if native else _virtual_model()
    coord, types, moments, _ = four_atom_spin_inputs()
    cell = np.array([[[6.6, 0.1, 0.3], [0.21, 5.2, 0.1], [0.12, 0.3, 5.9]]])
    coord[0, 2] += cell[0, 2]
    frames = AtomicFrames(
        coord, types[0], pbc=True, cell=cell, conditions={"spin": moments}
    )
    with infer.open_session(model) as session:
        result = session.predict(frames, outputs=("force_mag", "virial", "atom_virial"))

        def magnetic_energy(spin: np.ndarray) -> np.ndarray:
            batch = AtomicFrames(
                np.broadcast_to(coord, spin.shape),
                types[0],
                pbc=True,
                cell=cell[0],
                conditions={"spin": spin},
            )
            return session.predict(batch, outputs=("energy",))["energy"]

        def deformed_energy(transform: np.ndarray) -> np.ndarray:
            strain = transform.swapaxes(1, 2)
            batch = AtomicFrames(
                coord @ strain,
                types[0],
                pbc=True,
                cell=cell @ strain,
                conditions={"spin": moments[0]},
            )
            return session.predict(batch, outputs=("energy",))["energy"]

        magnetic = -_finite_difference(magnetic_energy, moments, 5e-6)
        virial = -_finite_difference(deformed_energy, np.eye(3)[None], 5e-6)
        assert_derivative("force_mag", result["force_mag"], magnetic, atol=1e-7)
        assert_derivative("virial", result["virial"], virial, atol=1e-7)
        assert_derivative(
            "virial", result["atom_virial"].sum(axis=1), virial, atol=1e-7
        )
        np.testing.assert_array_equal(result.valid("force_mag"), types == 0)


def test_coincident_sites_and_shared_moments() -> None:
    """Cancel partner forces before adding the much smaller interatomic forces."""
    model = _virtual_model().train()
    coord, types, spin, _ = map(torch.from_numpy, four_atom_spin_inputs())
    coord = torch.cat((coord, coord * 1.1))
    spin = torch.zeros_like(spin[0])
    frames = AtomicFrames(coord, types[0], conditions={"spin": spin})
    request = execution.Request(
        ("force", "force_mag"), parameter_gradients=("force_mag",)
    )
    evaluate = execution.bind(model, request, execution.Target(coord.device))
    with pytest.raises(ValueError, match="spin"):
        evaluate(AtomicFrames(coord, types[0]))
    output = evaluate(frames)
    assert not spin.requires_grad
    torch.testing.assert_close(output.valid("force_mag"), (types == 0).expand(2, -1))
    assert output["force_mag"].abs().max() > 1e6 * output["force"].abs().max()
    total = output["force"].sum(dim=1)
    torch.testing.assert_close(total, torch.zeros_like(total), rtol=0, atol=1e-9)
    assert not output["force"].requires_grad
    assert output["force_mag"].requires_grad
    reference = forward_graph(
        model, coord, types.expand(2, -1), spin=spin.expand_as(coord)
    )
    for name in ("force", "force_mag"):
        torch.testing.assert_close(output[name], reference[name], atol=1e-9, rtol=1e-12)

    def gradients(force_mag: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        return torch.autograd.grad(
            force_mag.square().mean(), tuple(model.parameters()), allow_unused=True
        )

    expected = gradients(reference["force_mag"])
    assert any(g is not None and g.count_nonzero() for g in expected)
    torch.testing.assert_close(gradients(output["force_mag"]), expected)


def test_candidates_cover_both_displaced_sites() -> None:
    """A periodic image 4.4 Å away has a virtual partner only 3.9 Å away."""
    positions = torch.tensor([[[0.0, 0.0, 0.0], [-5.2, 0.0, 0.0]]], dtype=torch.float64)
    moments = positions.new_tensor([[-0.25, 0.0, 0.0], [0.25, 0.0, 0.0]]) / 0.314
    frames = AtomicFrames(
        positions,
        torch.tensor([0, 0]),
        pbc=True,
        cell=torch.diag(positions.new_tensor([9.6, 8.3, 8.7])),
        conditions={"spin": moments},
    )
    model = _virtual_model()
    evaluate = execution.bind(
        model,
        execution.Request(("energy", "force", "force_mag", "virial")),
        execution.Target(positions.device),
    )
    direct = evaluate(frames)
    short = with_candidates(evaluate, *build_candidates(frames, 4.0))(frames)
    assert (short["force_mag"] - direct["force_mag"]).abs().max() > 1e-7
    expanded = with_candidates(evaluate, *build_candidates(frames, 4.5))(frames)
    # A change in the moments alone brings the image into the physical cutoff.
    with infer.open_session(model, device="cpu", neighbor_skin=0.2) as session:
        predict = session.prepare(outputs=tuple(direct))
        predict(replace(frames, conditions={"spin": 0.2 * moments}))
        reused = predict(frames)
    for name in direct:
        torch.testing.assert_close(expanded[name], direct[name], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(reused[name], direct[name], rtol=1e-12, atol=1e-12)
