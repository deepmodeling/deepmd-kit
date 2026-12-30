# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reciprocal energies, batching and gradient flow across grid modes."""

from typing import (
    Any,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.model import BaseModel as BaseModelDP
from deepmd.dpmodel.neighbor.graph import (
    ALL_PAIRS,
    K_GRID,
    PME_MESH,
)
from deepmd.execution.runtime import (
    env,
)

from ....cases.models.long_range import (
    CHANNELS,
    _periodic_model,
)
from ...support.long_range import (
    _batch,
    _model,
    _set_constant_charges,
    _tensor,
)
from .reference import (
    _kspace_reference,
    _periodic_case,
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
    _set_constant_charges(model.atomic_model, [1.0, -0.5])
    coord, atype, box = _periodic_case()
    out = model(_tensor(coord), _tensor(atype, torch.int64), box=_tensor(box))
    charge = np.zeros((6, CHANNELS[kernel]))
    charge[:, 0] = [1.0, -0.5, 1.0, -0.5, -0.5, 1.0]
    expected = _kspace_reference(coord[0], charge, box[0], kernel, tolerance or 1e-8)
    if tolerance is not None:
        # The configured truncation differs measurably from the default one.
        default = _kspace_reference(coord[0], charge, box[0], kernel)
        assert abs(expected - default) > 1e-6, (expected, default)
    # The default mesh approximates the explicit sum to a few parts per million.
    rtol, atol = (1e-5, 0.0) if mode == "pme" else (1e-9, 1e-9)
    np.testing.assert_allclose(out["energy"].item(), expected, rtol=rtol, atol=atol)
    np.testing.assert_allclose(
        out["atom_energy"].sum().item(), expected, rtol=rtol, atol=atol
    )


def _mixed_cells(scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two frames with a translated cluster in a scaled second cell."""
    coord, atype, box = _periodic_case()
    return (
        np.concatenate([coord, coord + 0.1]),
        np.concatenate([atype, atype]),
        np.concatenate([box, scale * box]),
    )


def _assert_frame_energies(
    model: torch.nn.Module,
    coord: torch.Tensor,
    types: torch.Tensor,
    box: torch.Tensor,
    rtol: float,
) -> None:
    batched = model(coord, types, box=box)
    for index in range(len(types)):
        frame = slice(index, index + 1)
        alone = model(coord[frame], types[frame], box=box[frame])
        torch.testing.assert_close(
            alone["energy"][0], batched["energy"][index], rtol=rtol, atol=1e-10
        )


@pytest.mark.parametrize(
    ("kernel", "mode"),
    [("sog", "ragged"), ("les", "fixed"), ("sog", "pme")],
)
def test_periodic_frames_are_independent(kernel: str, mode: str) -> None:
    """Empty frames contribute neither physical outputs nor parameter gradients."""
    coord, atype, box = _mixed_cells(1.1)
    options = {"pme_spacing": 2.0} if mode == "pme" else {}
    model = _periodic_model(kernel, mode, boxes=box, **options)
    positions, types, cells = _tensor(coord), _tensor(atype, torch.int64), _tensor(box)
    _assert_frame_energies(model, positions, types, cells, rtol=1e-10)

    model.train()
    empty = torch.full_like(types, -1)
    mixed = torch.cat((types[:1], empty[1:]))
    for cell in (None, cells):
        for batch in (mixed, empty):
            model.zero_grad(set_to_none=True)
            out = model(positions, batch, box=cell)
            fields = [out[k] for k in ("energy", "atom_energy", "force", "virial")]
            for value in fields:
                assert not value[1].count_nonzero()
            sum(value.sum() for value in fields).backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            assert grads and all(g.isfinite().all() for g in grads)
            if batch is empty:
                assert all(not t.count_nonzero() for t in (*fields, *grads))


@pytest.mark.parametrize(
    ("kernel", "mode"), [("les", "ragged"), ("sog", "fixed"), ("les", "pme")]
)
def test_periodic_serialization_round_trip(kernel: str, mode: str) -> None:
    """The portable record preserves the topology and the energy of each grid mode."""
    coord, atype, box = _periodic_case()
    options = {"pme_order": 6} if mode == "pme" else {}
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
    reference = BaseModelDP.deserialize(record)
    assert reference.atomic_model.required_topologies() == topologies
    assert reference.atomic_model.long_range.k_grid_mode == mode
    args = (_tensor(coord), _tensor(atype, torch.int64))
    cell = _tensor(box)
    expected = model(*args, box=cell)
    if mode == "fixed":
        # Loading the state dict sizes a fresh grid without input statistics.
        restored = _periodic_model(kernel, mode)
        with pytest.raises(ValueError, match="not sized yet"):
            restored(*args, box=cell)
        restored.load_state_dict(model.state_dict())
        got = restored(*args, box=cell)
        for key in ("energy", "force", "virial"):
            torch.testing.assert_close(got[key], expected[key], rtol=1e-12, atol=1e-12)
    ret = reference.call_common(coord, atype, box, neighbor_graph_method="dense")
    np.testing.assert_allclose(
        ret["energy_redu"].reshape(-1),
        expected["energy"].detach().cpu().numpy().reshape(-1),
        rtol=1e-9,
        atol=1e-9,
    )


def _interaction_gradients(
    model: torch.nn.Module, outputs: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, ...]:
    """Differentiate an energy and force loss through every charge and kernel weight."""
    loss = outputs["energy"].square().sum() + outputs["force"].square().sum()
    grads = torch.autograd.grad(loss, tuple(model.atomic_model.long_range.parameters()))
    assert grads and all(torch.isfinite(grad).all() for grad in grads)
    return grads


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
    expected = ragged(coord_t, atype_t, box=box_t)
    got = fixed(coord_t, atype_t, box=box_t)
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
    _set_constant_charges(model.atomic_model, [1.0, -0.5])
    big_box = box * 3.0
    with pytest.warns(UserWarning, match="truncated"):
        out = model(_tensor(coord), _tensor(atype, torch.int64), box=_tensor(big_box))
    bounds = model.atomic_model.long_range.k_grid_bounds.detach().cpu().numpy()
    charge = np.array([1.0, -0.5, 1.0, -0.5, -0.5, 1.0])[:, None]
    expected = _kspace_reference(coord[0], charge, big_box[0], "les", bounds=bounds)
    np.testing.assert_allclose(out["energy"].item(), expected, rtol=1e-9, atol=1e-9)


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
    energy_before = model(coord_t, atype_t, box=box_t)["energy"]
    # The parameter change is large enough to move a coupled grid.
    with torch.no_grad():
        if kernel == "les":
            long_range.kernel.log_alpha.add_(1.0)
        else:
            long_range.kernel.log_width.sub_(1.0)
    after = build(*grid_args, atype=atype_t.reshape(-1))["k_grid"]
    torch.testing.assert_close(after.vec, before.vec)
    torch.testing.assert_close(after.mask, before.mask)
    out = model(coord_t, atype_t, box=box_t)
    assert not torch.allclose(out["energy"], energy_before)
    _interaction_gradients(model, out)


def test_periodic_pme_frames_are_independent() -> None:
    """The larger cell refines the shared mesh within the PME accuracy."""
    model = _periodic_model("sog", "pme")
    for scale, rtol in ((1.0, 1e-10), (1.3, 1e-6)):
        coord, atype, box = _mixed_cells(scale)
        _assert_frame_energies(
            model, _tensor(coord), _tensor(atype, torch.int64), _tensor(box), rtol
        )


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
    mesh_out = model(coord, atype)
    plain_out = plain(coord, atype)
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(mesh_out[key], plain_out[key])

    # A wide Gaussian leaves only the self correction in this cell.
    with torch.no_grad():
        model.atomic_model.long_range.kernel.log_alpha.fill_(np.log(0.03))
    explicit = _periodic_model("les")
    explicit.load_state_dict(model.state_dict())
    coord, atype, box = _periodic_case()
    inputs = (_tensor(coord), _tensor(atype, torch.int64))
    expected = explicit(*inputs, box=_tensor(box))
    periodic = model(*inputs, box=_tensor(box))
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

    # Missing declared reciprocal topology must raise instead of silently
    # dropping the periodic contribution.
    flat_c = inputs[0].reshape(-1, 3)
    flat_a = inputs[1].reshape(-1)
    n_node = torch.tensor([flat_a.shape[0]], dtype=torch.int64, device=env.DEVICE)
    full_topos = model.atomic_model.build_topologies(
        flat_c, n_node, _tensor(box), atype=flat_a
    )
    assert set(full_topos) == {ALL_PAIRS, PME_MESH}
    lr = model.atomic_model.long_range
    dummy_d = torch.zeros(
        (flat_a.shape[0], lr.charge_net.dim_descrpt),
        dtype=torch.float64,
        device=env.DEVICE,
    )
    with pytest.raises(KeyError, match=PME_MESH):
        lr.call_graph(
            dummy_d,
            flat_a,
            flat_a >= 0,
            n_node,
            {ALL_PAIRS: full_topos[ALL_PAIRS]},
        )
