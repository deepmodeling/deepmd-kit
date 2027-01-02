# SPDX-License-Identifier: LGPL-3.0-or-later
import dataclasses

import pytest
import torch

from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.dpmodel.descriptor.se.angles import (
    angular_rows,
    has_angular_mean,
)
from deepmd.dpmodel.descriptor.se.moments import (
    project_edges,
)
from deepmd.dpmodel.descriptor.se.se_a import (
    DescrptSeA,
)
from deepmd.dpmodel.descriptor.se.se_r import (
    DescrptSeR,
)
from deepmd.dpmodel.descriptor.se.se_t import (
    DescrptSeT,
)
from deepmd.dpmodel.descriptor.se.se_t_tebd import (
    DescrptSeTTebd,
)
from deepmd.execution.binding.executor import (
    ModelExecutor,
)
from deepmd.execution.geometry.batch import (
    BatchGraph,
    build_batch_graph,
)
from deepmd.execution.geometry.csr import (
    attach_edge_csr,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.loss.potential.energy import (
    EnergyLoss,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.python.execution.graph_inputs.slots import (
    _assert_bounded_physics,
    _assert_compressed_physics,
    _energy_model,
    _weighted_virial,
)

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
    # Site 0 is isolated in the first frame and padding in the second.
    # SE-T-Tebd vacancies therefore read distinct types in the two frames.
    coord = torch.tensor(
        [[5, 0, 0], [0, 0, 0], [0.9, 0.1, 0.2], [0, 1.2, 0.3], [-1.3, 1.2, 0.3]],
        dtype=torch.float64,
        device=default_device(),
    ).repeat(2, 1, 1)
    atype = torch.tensor([[1, 0, 0, 0, 1], [-1, 1, 1, 1, 0]], device=default_device())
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
        0.05, 0.35, template.numel(), dtype=torch.float64, device=default_device()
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


def test_compiled_species_moments() -> None:
    """Compact occupied edges and vacant angular runs with data-dependent lengths."""

    def moments(
        mask: torch.Tensor,
        env: torch.Tensor,
        embedding: torch.Tensor,
        mean: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dst, slot = mask.nonzero(as_tuple=True)
        count = mask.sum(1)
        occupied = env[dst, slot]
        projected = project_edges(dst, count, occupied, embedding[dst, slot])
        rows = angular_rows(
            dst,
            count,
            occupied,
            -mean if has_angular_mean(mean) else None,
            torch.zeros_like(count),
            slot=slot,
        )
        vector = rows.vector
        if rows.multiplicity is not None:
            vector = vector * rows.multiplicity[:, None]
        return projected, vector.sum(0)

    compiled = torch.compile(moments, backend="eager", fullgraph=True, dynamic=True)
    env = torch.arange(80, dtype=torch.float64).reshape(2, 10, 4).requires_grad_()
    embedding = torch.arange(160, dtype=env.dtype).reshape(2, 10, 8).requires_grad_()
    for edges in (0, 13, 20):
        mask = torch.arange(20).reshape(2, 10) < edges
        mean = torch.full_like(env[:1], float(edges))
        projected, angular = compiled(mask, env, embedding, mean)
        expected = (env * mask[..., None]).mT @ embedding
        torch.testing.assert_close(projected, expected)
        vectors = torch.where(mask[..., None], env, -mean)[..., 1:]
        torch.testing.assert_close(angular, vectors.sum((0, 1)))
        grad = torch.autograd.grad(projected.sum(), env, create_graph=True)[0]
        mixed = torch.autograd.grad(grad.sum(), embedding)[0]
        torch.testing.assert_close(
            mixed, mask[..., None] * torch.full_like(embedding, 4)
        )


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
            expected = forward_graph(
                model, positions, atype, request=request, do_atomic_virial=True
            )
            actual = forward_graph(
                model,
                positions,
                atype,
                executor=executor,
                request=request,
                do_atomic_virial=True,
                prepared_batch=batch,
            )
            torch.testing.assert_close(actual, expected, **tol)
            reference = gradients(expected, field)
            assert any(g is not None and g.any() for g in reference), field
            torch.testing.assert_close(gradients(actual, field), reference, **tol)
    assert [key.path for key in executor._graphs] == ["neighbor-graph"]


def test_compressed_vacancy_statistics() -> None:
    """Equal first and last vacancies do not imply a constant suffix."""
    descriptor = DescrptSeA(
        4.0, 3.0, [4], ntypes=1, neuron=[4, 8], axis_neuron=2, seed=GLOBAL_SEED
    )
    model = _energy_model(descriptor, ["O"], [])
    mean, _ = descriptor.get_stat_mean_and_stddev()
    mean[:, 2, 0] = 0.25
    coord = mean.new_tensor([[[0, 0, 0], [1, 0, 0]]])
    atype = torch.zeros((1, 2), device=default_device(), dtype=torch.int64)
    expected = forward_graph(model, coord, atype)
    model.min_nbor_dist = 0.5
    model.enable_compression(2, 0.01, 0.1)
    actual = forward_graph(model, coord, atype)
    for key in ("atom_energy", "force", "virial"):
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(("descriptor_cls", "options"), _COMPRESSIBLE_SE)
def test_se_compressed_graph_energy(
    descriptor_cls: type[torch.nn.Module], options: dict
) -> None:
    """Preserve the tabulated response of occupied and vacant neighbor slots."""
    model, coord, atype = _se_system(descriptor_cls, options, [2, 2], [], [])
    model.min_nbor_dist = 0.5
    model.enable_compression(2, 0.02, 0.2)
    _assert_compressed_physics(model, coord, atype)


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
    expected = forward_graph(model, coord, atype)
    model = EnergyModel.deserialize(model.serialize()).to(default_device())
    torch.testing.assert_close(
        forward_graph(model, coord, atype), expected, rtol=1e-12, atol=1e-12
    )

    batch = _reversed_center_blocks(model, coord, atype)
    _assert_bounded_physics(model, coord, atype, prepared_batch=batch)
