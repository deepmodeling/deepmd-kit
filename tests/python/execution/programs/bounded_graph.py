# SPDX-License-Identifier: LGPL-3.0-or-later
import dataclasses
from typing import (
    TypeVar,
)

import numpy as np
import torch

from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.model.ener_model import EnergyModel as DPEnergyModel
from deepmd.dpmodel.neighbor.default import (
    DefaultNeighborList,
)
from deepmd.dpmodel.neighbor.nlist import (
    format_nlist,
    nlist_distinguish_types,
)
from deepmd.execution.bindings.models import (
    EnergyModel,
)
from deepmd.execution.geometry.batch import (
    BatchGraph,
    build_batch_graph,
)
from deepmd.execution.graph import (
    GraphInputs,
    forward_graph,
)
from deepmd.execution.heads import (
    InvarFitting,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.precision import (
    hvp_scope,
)

from ....cases.seed import (
    GLOBAL_SEED,
)

_Array = TypeVar("_Array", np.ndarray, torch.Tensor)


def _energy_model(
    descriptor: torch.nn.Module,
    type_map: list[str],
    model_pairs: list[list[int]],
) -> EnergyModel:
    fitting = InvarFitting(
        "energy",
        len(type_map),
        descriptor.get_dim_out(),
        1,
        neuron=[8, 8],
        mixed_types=descriptor.mixed_types(),
        precision=descriptor.precision,
        seed=GLOBAL_SEED,
    )
    model = EnergyModel(
        descriptor, fitting, type_map=type_map, pair_exclude_types=model_pairs
    ).to(env.DEVICE)
    model.atomic_model.out_bias.fill_(0.25)
    assert model_uses_bounded_neighbors(model)
    return model


def _energy_derivatives(
    model: EnergyModel,
    batch: BatchGraph,
    shape: torch.Size,
    charge_spin: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    """Differentiate atomic energies with one Cartesian point per source image."""
    graph = batch.graph
    assert graph.selection is not None
    centers = graph.selection.centers
    src, dst = graph.edge_index
    points = torch.cat((centers, centers[dst] + graph.edge_vec))
    delta = torch.zeros_like(points, requires_grad=True)
    count = len(centers)
    owners = torch.cat((torch.arange(count, device=src.device), src))
    geometry = dataclasses.replace(
        graph, edge_vec=graph.edge_vec + delta[count:] - delta[dst]
    )
    inputs = GraphInputs.from_graph(
        geometry, batch.atype, n_local=None, charge_spin=charge_spin
    )
    # Exact derivatives use the differentiable spline on the stored
    # coefficients independently of native point interpolation.
    with hvp_scope("exact"):
        atomic = inputs.evaluate(model, {}, request=frozenset({"atom_energy"}))[
            "atom_energy"
        ]
    return _image_derivatives(atomic, centers, points, delta, owners, shape)


def _slot_inputs(
    reference: DPEnergyModel | EnergyModel,
    positions: _Array,
    types: _Array,
    cell: _Array | None = None,
) -> tuple[_Array, _Array, _Array, _Array]:
    """Build explicit periodic images and apply the mixed cap before species quotas."""
    image, species, neighbors, mapping = DefaultNeighborList().build(
        positions,
        types,
        cell,
        reference.get_rcut(),
        reference.get_sel(),
        pair_excl=reference.atomic_model.pair_excl,
    )
    image = image.reshape(len(types), -1, 3)
    neighbors = format_nlist(
        image,
        neighbors,
        sum(reference.get_sel()),
        reference.get_rcut(),
        extra_nlist_sort=reference.need_sorted_nlist_for_lower(),
    )
    if not reference.mixed_types():
        neighbors = nlist_distinguish_types(neighbors, species, reference.get_sel())
    return image, species.clip(min=0), neighbors, mapping


def _slot_prediction(
    model: EnergyModel,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Differentiate the descriptor and fitting on explicit image slots."""
    image, species, neighbors, owners = _slot_inputs(model, coord, atype, box)
    nf, nloc = atype.shape
    points = image.reshape(-1, 3)
    delta = torch.zeros_like(points, requires_grad=True)
    invariant, rotation, *_ = model.get_descriptor()(
        (points + delta).reshape_as(image), species, neighbors, owners
    )
    types = species[:, :nloc]
    values = model.get_fitting_net()(invariant, types, gr=rotation)
    energy = values["energy"] + model.atomic_model.get_out_bias()[0, types]
    atomic = energy * (atype[..., None] >= 0)
    centers = image[:, :nloc].reshape(-1, 3)
    owners = owners + torch.arange(nf, device=owners.device)[:, None] * nloc
    return _image_derivatives(
        atomic.reshape(-1, 1), centers, points, delta, owners.flatten(), atype.shape
    )


def _image_derivatives(
    atomic: torch.Tensor,
    centers: torch.Tensor,
    points: torch.Tensor,
    delta: torch.Tensor,
    owners: torch.Tensor,
    shape: torch.Size,
) -> dict[str, torch.Tensor]:
    """Fold image forces and site-centered virials onto the physical atoms."""
    count = len(atomic)
    force = -torch.autograd.grad(atomic.sum(), delta, create_graph=True)[0]

    # Each image contributes its force times its position relative to the
    # center of each differentiated atomic energy. The first energy moment
    # redistributes virial between sites and is constant for parameter VJPs.
    moment = (atomic * centers).sum(dim=0)
    correction = torch.stack(
        [torch.autograd.grad(x, delta, retain_graph=True)[0] for x in moment],
        dim=-1,
    )
    virial = force[:, :, None] * points[:, None, :] + correction

    def fold(values: torch.Tensor) -> torch.Tensor:
        result = torch.zeros_like(values[:count]).index_add(0, owners, values)
        return result.reshape(*shape, -1)

    atom_virial = fold(virial)
    atomic = atomic.reshape(*shape, 1)
    return {
        "atom_energy": atomic,
        "energy": atomic.sum(dim=1),
        "force": fold(force),
        "atom_virial": atom_virial,
        "virial": atom_virial.sum(dim=1),
    }


def _prediction_with_features(
    model: EnergyModel,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None = None,
    charge_spin: torch.Tensor | None = None,
    *,
    prepared_batch: BatchGraph | None = None,
) -> tuple[dict[str, torch.Tensor], tuple[torch.Tensor, torch.Tensor | None]]:
    """Read the physical descriptor rows and rotations passed to the fitting."""
    physical = atype.flatten() >= 0
    features = []

    def capture(
        module: torch.nn.Module,
        args: tuple[torch.Tensor, ...],
        kwargs: dict[str, torch.Tensor | None],
    ) -> None:
        rotation = kwargs["gr"]
        if rotation is not None:
            rotation = rotation.flatten(0, 1)[physical]
        features.append((args[0].flatten(0, 1)[physical], rotation))

    with model.get_fitting_net().register_forward_pre_hook(capture, with_kwargs=True):
        prediction = forward_graph(
            model,
            coord,
            atype,
            box=box,
            charge_spin=charge_spin,
            do_atomic_virial=True,
            prepared_batch=prepared_batch,
        )
    (rows,) = features
    return prediction, rows


def _assert_bounded_physics(
    model: EnergyModel,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None = None,
    charge_spin: torch.Tensor | None = None,
    *,
    prepared_batch: BatchGraph | None = None,
) -> None:
    """Check selected features and energies against NumPy and derivatives by image."""
    assert model_uses_bounded_neighbors(model)
    tol = {"rtol": 1e-12, "atol": 1e-12}
    positions, types = coord.cpu().numpy(), atype.cpu().numpy()
    cell = None if box is None else box.cpu().numpy()
    conditions = None if charge_spin is None else charge_spin.cpu().numpy()
    reference = DPEnergyModel.deserialize(model.serialize())
    slots = _slot_inputs(reference, positions, types, cell)
    expected_features = reference.get_descriptor()(*slots, charge_spin=conditions)[:2]
    prediction, features = _prediction_with_features(
        model, coord, atype, box, charge_spin, prepared_batch=prepared_batch
    )
    for actual, values in zip(features, expected_features, strict=True):
        if values is None:
            assert actual is None
            continue
        expected = torch.as_tensor(values, device=coord.device)[atype >= 0]
        torch.testing.assert_close(actual, expected, **tol)
    result = reference(positions, types, box=cell, charge_spin=conditions)
    for key, values in result.items():
        expected = torch.as_tensor(values, device=coord.device)
        torch.testing.assert_close(prediction[key], expected, **tol)
    _assert_derivatives(model, prediction, coord, atype, box, charge_spin)


def _weighted_virial(atom_virial: torch.Tensor) -> torch.Tensor:
    """Weight sites differently so redistribution within a frame cannot cancel."""
    weights = torch.arange(
        1, atom_virial.shape[1] + 1, dtype=atom_virial.dtype, device=atom_virial.device
    )[:, None]
    return (atom_virial * weights).mean()


def _assert_derivatives(
    model: EnergyModel,
    prediction: dict[str, torch.Tensor],
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None = None,
    charge_spin: torch.Tensor | None = None,
) -> None:
    """Check image forces and virials, their parameter gradients and table use."""
    tol = {"rtol": 1e-12, "atol": 1e-12}
    batch = build_batch_graph(model, "dense", coord, atype, box, None)

    def check(output: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        reference = _energy_derivatives(model, batch, atype.shape, charge_spin)
        for key, value in reference.items():
            torch.testing.assert_close(output[key], value, **tol)
        return reference

    parameters = tuple(p for p in model.parameters() if p.requires_grad)

    def gradients(
        output: dict[str, torch.Tensor],
    ) -> dict[str, tuple[torch.Tensor | None, ...]]:
        return {
            "force": torch.autograd.grad(
                output["force"].square().mean(),
                parameters,
                allow_unused=True,
                retain_graph=True,
            ),
            "atom_virial": torch.autograd.grad(
                _weighted_virial(output["atom_virial"]), parameters, allow_unused=True
            ),
        }

    expected = gradients(check(prediction))
    for field, grads in expected.items():
        assert any(g is not None and g.any() for g in grads), field
    torch.testing.assert_close(gradients(prediction), expected, **tol)

    # Interpolation can agree with the original network even if a table
    # is bypassed. Vary each geometry and type table independently.
    descriptor = model.atomic_model.descriptor
    if not getattr(descriptor, "compress", False):
        return
    for key, target in _slot_prediction(model, coord, atype, box).items():
        torch.testing.assert_close(prediction[key], target, **tol)
    tables = [t for t in getattr(descriptor, "compress_data", ()) if t.numel()]
    if getattr(descriptor, "type_embd_data", None) is not None:
        tables.append(descriptor.type_embd_data)
    assert tables
    for table in tables:
        saved = table.clone()
        table.add_(0.25)
        changed = model(
            coord, atype, box=box, charge_spin=charge_spin, do_atomic_virial=True
        )
        check(changed)
        table.copy_(saved)
        assert not torch.allclose(changed["energy"], prediction["energy"], **tol)
