# SPDX-License-Identifier: LGPL-3.0-or-later
"""Features, energies and image derivatives for finite neighbor selections."""

import dataclasses
from typing import (
    TypeVar,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa3 import (
    RepFlowArgs,
)
from deepmd.dpmodel.loss import (
    EnergyLoss,
)
from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.model.ener_model import EnergyModel as DPEnergyModel
from deepmd.dpmodel.neighbor.default import (
    DefaultNeighborList,
)
from deepmd.dpmodel.neighbor.graph import (
    attach_edge_csr,
)
from deepmd.dpmodel.neighbor.nlist import (
    format_nlist,
    nlist_distinguish_types,
)
from deepmd.execution.graph import (
    GraphInputs,
    forward_graph,
)
from deepmd.execution.model import (
    ModelExecutor,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.cxx_op import (
    ENABLE_CUSTOMIZED_OP,
)
from deepmd.execution.runtime.precision import (
    hvp_scope,
)
from deepmd.model import (
    EnergyModel,
)
from deepmd.model.batch_graph import (
    BatchGraph,
    build_batch_graph,
)
from deepmd.model.descriptor import (
    DescrptDPA3,
    DescrptSeA,
    DescrptSeR,
    DescrptSeT,
    DescrptSeTTebd,
)
from deepmd.model.fitting import (
    InvarFitting,
)

from ...seed import (
    GLOBAL_SEED,
)
from ..compile_utils import (
    REQUIRES_SUPPORTED_COMPILE,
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


_COMPRESSIBLE_SE = [
    pytest.param(DescrptSeA, {}, id="se-a"),
    pytest.param(DescrptSeA, {"type_one_side": False}, id="se-a-two-sided"),
    pytest.param(DescrptSeR, {}, id="se-r"),
    pytest.param(DescrptSeT, {}, id="se-t"),
    pytest.param(
        DescrptSeTTebd,
        {"tebd_input_mode": "strip", "concat_output_tebd": False},
        id="se-t-tebd-strip",
    ),
]


def _se_system(
    descriptor_cls: type[torch.nn.Module],
    options: dict,
    sel: list[int],
    model_pairs: list[list[int]],
    descriptor_pairs: list[list[int]],
) -> tuple[EnergyModel, torch.Tensor, torch.Tensor]:
    # The neighbors of site 1 are A, A, B and B, B, A in distance order.
    # A mixed cap of two leaves the other species absent even after exclusions.
    # Site 3 loses its first neighbor but retains the second in its original
    # slot for SE-T-Tebd.
    # Site 0 is isolated in one frame and padding in the other. Its type
    # determines the embedding of vacant slots in SE-T-Tebd.
    coord = torch.tensor(
        [[5, 0, 0], [0, 0, 0], [0.9, 0.1, 0.2], [0, 1.2, 0.3], [-1.3, 1.2, 0.3]],
        dtype=torch.float64,
        device=env.DEVICE,
    ).repeat(2, 1, 1)
    atype = torch.tensor([[1, 0, 0, 0, 1], [-1, 1, 1, 1, 0]], device=env.DEVICE)
    descriptor = descriptor_cls(
        3.0,
        0.5,
        sum(sel) if descriptor_cls is DescrptSeTTebd else sel,
        ntypes=2,
        neuron=[6, 12],
        set_davg_zero=False,
        exclude_types=descriptor_pairs,
        precision="float64",
        seed=GLOBAL_SEED,
        **options,
    )
    # Ordinary vacancies are normalized with their own slot statistics.
    template, _ = descriptor.get_stat_mean_and_stddev()
    mean = torch.linspace(
        0.05, 0.35, template.numel(), dtype=torch.float64, device=env.DEVICE
    ).reshape_as(template)
    descriptor.set_stat_mean_and_stddev(mean, 1 + mean)
    model = _energy_model(descriptor, ["A", "B"], model_pairs)
    return model, coord, atype


def _reversed_center_blocks(
    model: EnergyModel, coord: torch.Tensor, atype: torch.Tensor
) -> BatchGraph:
    """Supply center blocks in reverse order while preserving neighbor ranks."""
    batch = build_batch_graph(model, "dense", coord, atype, None, None)
    graph = batch.graph
    order = graph.edge_index[1].argsort(descending=True, stable=True)
    shuffled = dataclasses.replace(
        graph,
        edge_index=graph.edge_index[:, order],
        edge_vec=graph.edge_vec[order],
        edge_mask=graph.edge_mask[order],
        destination_sorted=False,
    )
    # A supplied CSR can group the surviving edges without recording the
    # slot positions of masked neighbors in the original center blocks.
    return batch._replace(graph=attach_edge_csr(shuffled, atype.numel()))


@REQUIRES_SUPPORTED_COMPILE
def test_se_r_compiled_force_training() -> None:
    """Reuse one trace for force and atomic virial losses at different edge counts."""
    model, coord, atype = _se_system(DescrptSeR, {}, [1, 1], [[0, 0]], [[1, 1]])
    executor = ModelExecutor(model.train())
    objective = EnergyLoss(
        1.0, start_pref_e=0, limit_pref_e=0, start_pref_f=1, limit_pref_f=1
    )
    request = objective.required_outputs | {"atom_virial"}
    labels = {"force": torch.zeros_like(coord), "find_force": True}
    tol = {"rtol": 1e-10, "atol": 1e-12}

    parameters = tuple(p for p in model.parameters() if p.requires_grad)

    def gradients(
        prediction: dict[str, torch.Tensor], field: str
    ) -> tuple[torch.Tensor | None, ...]:
        if field == "force":
            loss, _ = objective(1.0, atype.shape[1], prediction, labels)
        else:
            loss = _weighted_virial(prediction["atom_virial"])
        return torch.autograd.grad(loss, parameters, allow_unused=True)

    stretched = 1.8 * coord
    for positions, batch in (
        (coord, None),
        (stretched, _reversed_center_blocks(model, stretched, atype)),
    ):
        # Each training step uses one backward pass on the same compiled graph.
        for field in ("force", "atom_virial"):
            expected = model(positions, atype, request=request, do_atomic_virial=True)
            actual = executor(
                positions,
                atype,
                request=request,
                do_atomic_virial=True,
                prepared_batch=batch,
            )
            torch.testing.assert_close(actual, expected, **tol)
            reference = gradients(expected, field)
            assert any(g is not None and g.any() for g in reference), field
            torch.testing.assert_close(gradients(actual, field), reference, **tol)
    assert [key.path for key in executor._graphs] == ["neighbor-graph"]


@pytest.mark.skipif(not ENABLE_CUSTOMIZED_OP, reason="Custom OP library not built")
def test_compressed_vacancy_statistics() -> None:
    """Equal first and last vacancies do not imply a constant suffix."""
    descriptor = DescrptSeA(
        4.0, 3.0, [4], ntypes=1, neuron=[4, 8], axis_neuron=2, seed=GLOBAL_SEED
    )
    model = _energy_model(descriptor, ["O"], [])
    mean, _ = descriptor.get_stat_mean_and_stddev()
    mean[:, 2, 0] = 0.25
    coord = mean.new_tensor([[[0, 0, 0], [1, 0, 0]]])
    atype = torch.zeros((1, 2), device=env.DEVICE, dtype=torch.int64)
    expected = model(coord, atype)
    model.min_nbor_dist = 0.5
    model.enable_compression(2, 0.01, 0.1)
    actual = model(coord, atype)
    for key in ("atom_energy", "force", "virial"):
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not ENABLE_CUSTOMIZED_OP, reason="Custom OP library not built")
@pytest.mark.parametrize(("descriptor_cls", "options"), _COMPRESSIBLE_SE)
def test_se_compressed_graph_energy(
    descriptor_cls: type[torch.nn.Module], options: dict
) -> None:
    """Preserve the tabulated response of occupied and vacant neighbor slots."""
    model, coord, atype = _se_system(descriptor_cls, options, [2, 2], [], [])
    model.min_nbor_dist = 0.5
    model.enable_compression(2, 0.02, 0.2)
    assert model.atomic_model.descriptor.compress
    _assert_bounded_physics(model, coord, atype)


@pytest.mark.parametrize(
    ("descriptor_cls", "options"),
    [*_COMPRESSIBLE_SE, pytest.param(DescrptSeTTebd, {}, id="se-t-tebd-concat")],
)
@pytest.mark.parametrize(
    ("sel", "model_pairs", "descriptor_pairs"),
    [
        pytest.param([1, 1], [[0, 0]], [[1, 1]], id="mixed-cap-excluded"),
        pytest.param([4, 2], [], [], id="unfilled"),
    ],
)
def test_se_graph_energy(
    descriptor_cls: type[torch.nn.Module],
    options: dict,
    sel: list[int],
    model_pairs: list[list[int]],
    descriptor_pairs: list[list[int]],
) -> None:
    """Preserve mixed selection, species slots and the two exclusion stages."""
    model, coord, atype = _se_system(
        descriptor_cls, options, sel, model_pairs, descriptor_pairs
    )
    if not model_pairs:
        _assert_bounded_physics(model, coord, atype)
        return

    # A pair exclusion restricts center-neighbor interactions. It does
    # not invalidate a network for a pair of neighbors of another center.
    expected = model(coord, atype)
    model = EnergyModel.deserialize(model.serialize()).to(env.DEVICE)
    torch.testing.assert_close(model(coord, atype), expected, rtol=1e-12, atol=1e-12)

    batch = _reversed_center_blocks(model, coord, atype)
    _assert_bounded_physics(model, coord, atype, prepared_batch=batch)


@pytest.mark.parametrize(
    ("dynamic", "periodic", "update_angle", "a_sel"),
    [
        pytest.param(False, False, True, 2, id="static"),
        pytest.param(True, True, True, 2, id="dynamic-periodic"),
        pytest.param(False, True, False, 2, id="edges-periodic"),
        pytest.param(False, False, True, 0, id="empty-static-angle-prefix"),
        pytest.param(True, False, True, 0, id="empty-dynamic-angle-prefix"),
    ],
)
@pytest.mark.usefixtures("deterministic_reductions")
def test_dpa3_graph_energy(
    dynamic: bool, periodic: bool, update_angle: bool, a_sel: int
) -> None:
    """Preserve edge and angle prefixes across multiple message-passing layers."""
    # Without images, center zero selects B, A, C, C. Removing A at the
    # model level shifts both C neighbors forward. Excluding B inside the
    # descriptor leaves just the first C in the two-slot angle prefix.
    # The second frame has a pair exactly at the angle cutoff and, under
    # periodic boundaries, a closer image of the same neighbor.
    coord = torch.tensor(
        [
            [0, 0, 0],
            [1.75, 0, 0],
            [0.6, 0.2, 0.1],
            [0.15, 0.9, 0.2],
            [1.1, 0.35, 0.2],
            [0.4, 1.25, 0.1],
            [0, 4.6, 0],
        ],
        dtype=torch.float64,
        device=env.DEVICE,
    ).repeat(2, 1, 1)
    atype = torch.tensor(
        [[0, 2, 1, 0, 2, 2, 2], [0, 2, -1, -1, -1, -1, -1]], device=env.DEVICE
    )
    box = None
    if periodic:
        box = torch.diag(coord.new_tensor([2.5, 9.0, 9.0])).repeat(2, 1, 1)
        # Atomic virials use the center coordinates in the primary cell.
        coord[0, 4] -= box[0, 0]
    charge_spin = coord.new_tensor([[-1, 2], [1, 3]])
    repflow = RepFlowArgs(
        n_dim=8,
        e_dim=6,
        a_dim=4,
        nlayers=3,
        e_rcut=2.75,
        e_rcut_smth=1.0,
        e_sel=4,
        a_rcut=1.75,
        a_rcut_smth=0.75,
        a_sel=a_sel,
        update_angle=update_angle,
        use_dynamic_sel=dynamic,
        smooth_edge_update=dynamic or a_sel == 0,
        sequential_update=dynamic,
        sel_reduce_factor=2.5,
    )
    descriptor = DescrptDPA3(
        3,
        repflow=repflow,
        exclude_types=[(0, 1)],
        use_loc_mapping=not dynamic,
        add_chg_spin_ebd=True,
        concat_output_tebd=True,
        precision="float64",
        seed=GLOBAL_SEED,
    )
    # Distinct scales expose any reindexing after descriptor exclusions.
    mean, stddev = descriptor.get_stat_mean_and_stddev()
    scale = coord.new_tensor([1.0, 1.25, 1.5, 1.75])
    descriptor.set_stat_mean_and_stddev(mean, [stddev[0] * scale[:, None]])
    model = _energy_model(descriptor, ["A", "B", "C"], [[0, 0]])
    _assert_bounded_physics(model, coord, atype, box, charge_spin)


def test_dpa3_angle_cutoff_precision() -> None:
    """Select angles in descriptor precision and use physical distances for virial."""
    repflow = RepFlowArgs(
        n_dim=8,
        e_dim=6,
        a_dim=4,
        nlayers=3,
        e_rcut=3.0,
        e_rcut_smth=2.5,
        e_sel=4,
        a_rcut=2.0,
        a_rcut_smth=1.0,
        a_sel=2,
    )
    descriptor = DescrptDPA3(1, repflow=repflow, precision="float32", seed=GLOBAL_SEED)
    model = _energy_model(descriptor, ["A"], []).eval()
    # The FP32 endpoints are exactly 4 and 6. Casting the difference
    # instead would admit the neighbor at a distance of 2 - 2**-23.
    coord = torch.tensor(
        [[[4 + 2**-23, 0, 0], [6, 0, 0]]], dtype=torch.float64, device=env.DEVICE
    )
    atype = torch.zeros((1, 2), dtype=torch.long, device=env.DEVICE)
    graph = model(coord, atype)
    exact = model(coord.float().double(), atype)
    torch.testing.assert_close(graph["force"], exact["force"], rtol=0, atol=0)
    assert graph["force"].abs().max() > 0
    virial = graph["force"].transpose(1, 2) @ coord
    torch.testing.assert_close(
        graph["virial"], virial.flatten(1), rtol=1e-12, atol=1e-12
    )


def test_dpa3_exponential_cutoff_force() -> None:
    """A distant edge inside the cutoff has zero weight and finite derivatives."""
    repflow = RepFlowArgs(
        n_dim=8,
        e_dim=6,
        a_dim=4,
        nlayers=2,
        e_rcut=4.0,
        e_rcut_smth=0.5,
        e_sel=2,
        a_rcut=2.0,
        a_rcut_smth=1.0,
        a_sel=1,
        use_exp_switch=True,
    )
    descriptor = DescrptDPA3(1, repflow=repflow, precision="float32", seed=GLOBAL_SEED)
    model = _energy_model(descriptor, ["A"], [])
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]],
        dtype=torch.float64,
        device=env.DEVICE,
    )
    atype = torch.zeros((1, 2), dtype=torch.long, device=env.DEVICE)
    result = model(coord, atype)
    torch.testing.assert_close(result["force"], torch.zeros_like(coord))
    result["force"].square().sum().backward()
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
