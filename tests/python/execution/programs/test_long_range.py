# SPDX-License-Identifier: LGPL-3.0-or-later
"""Ownership, graph inputs and compiled derivatives for long-range interactions."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.neighbor.graph import (
    ALL_PAIRS,
    K_GRID,
    build_neighbor_graph,
    build_pair_graph,
)
from deepmd.execution.bindings.forward import (
    evaluate_graph_outputs,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
)
from deepmd.execution.programs.executor import (
    ModelExecutor,
)
from deepmd.execution.programs.graph import (
    GraphInputs,
    forward_graph,
)
from deepmd.execution.programs.samples import (
    build_synthetic_topologies,
)
from deepmd.execution.runtime import (
    env,
)

from ....cases.data.long_range import (
    _periodic_case,
)
from ....cases.models.long_range import (
    _config,
)
from ...support.long_range import (
    _batch,
    _model,
    _periodic_model,
    _tensor,
    _vacuum_model,
)


def test_owned_frames_across_domains() -> None:
    """Halo nodes are rejected on a single domain and kept across domains."""
    from deepmd.execution.geometry.batch import (
        check_owned_frames,
    )

    n_node = torch.tensor([5, 3], dtype=torch.int64)
    n_local = torch.tensor([4, 3], dtype=torch.int64)
    check_owned_frames(n_node, n_node.clone())
    check_owned_frames(n_node, n_local, torch.ones(1, dtype=torch.int64))
    for communicator in (None, torch.zeros(1, dtype=torch.int64)):
        with pytest.raises(ValueError, match="n_local == n_node"):
            check_owned_frames(n_node, n_local, communicator)


def test_node_capacity_outside_frames() -> None:
    """Unused rows affect neither the charge constraint nor the embeddings."""
    model = _model("les")
    coord = _tensor(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    types = coord.new_tensor([0, 1, 1], dtype=torch.long)
    graph = build_neighbor_graph(coord[None], types[None], None, model.get_rcut())
    topologies = model.atomic_model.build_topologies(
        coord, graph.n_node, None, atype=types
    )

    def predict(atype: torch.Tensor) -> dict[str, torch.Tensor]:
        values = evaluate_graph_outputs(
            model,
            GraphInputs(graph, atype),
            topologies=topologies,
            do_atomic_virial=True,
        )
        return values | model.atomic_model.forward_common_embedding_graph(graph, atype)

    reference = predict(types)
    padded = predict(torch.cat((types, types.new_tensor([1, -1]))))
    for key, expected in reference.items():
        actual = padded[key]
        if key not in ("energy_redu", "energy_derv_c_redu", "structural_feature"):
            assert not actual[3:].count_nonzero(), key
            actual = actual[:3]
        torch.testing.assert_close(actual, expected)


def test_direct_sum_ownership_and_periodic_virial() -> None:
    """Direct sums reject halo nodes. Periodic virials exclude halo and padding rows."""
    import dataclasses

    from deepmd.execution.neighbor.graph_builder import (
        build_neighbor_graph_for_method,
    )

    model = _periodic_model("les", constraint=None, kspace_tolerance=0.9)
    coord = _tensor(np.array([[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [8.0, 0.0, 0.0]]]))
    atype = _tensor(np.array([[0, 0, 1]]), torch.int64)
    graph = build_neighbor_graph_for_method(
        "dense", coord, atype, None, model.get_rcut(), None
    )

    def lower(
        model: torch.nn.Module,
        positions: torch.Tensor,
        types: torch.Tensor,
        n_local: torch.Tensor,
        box: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        n_node = types.new_tensor([types.numel()])
        return evaluate_graph_outputs(
            model,
            GraphInputs(
                dataclasses.replace(graph, n_node=n_node, n_local=n_local), types
            ),
            topologies=model.atomic_model.build_topologies(
                positions, n_node, box, atype=types
            ),
            do_atomic_virial=True,
        )

    lower(model, coord[0], atype[0], graph.n_node)
    with pytest.raises(ValueError, match="n_local == n_node"):
        lower(model, coord[0], atype[0], graph.n_node - 1)

    # The atom at x = 8 Å is an image of atom 0. The first reciprocal
    # lattice vector (π/4 Å⁻¹) exceeds the LES cutoff (0.52 Å⁻¹).
    box = _tensor(8.0 * np.eye(3)[None])
    owned = graph.n_node - 1
    reference = lower(model, coord[0, :2], atype[0, :2], owned, box)
    halo = lower(model, coord[0], atype[0, [0, 1, 0]], owned, box)
    torch.testing.assert_close(halo["energy_redu"], reference["energy_redu"])

    # The same isolated atoms with a virtual owned node and a halo image.
    pme = _periodic_model("les", "pme", constraint=None, pme_spacing=1.0)
    box = _tensor(16.0 * np.eye(3)[None])
    reference = lower(pme, coord[0], atype[0], graph.n_node, box)
    padded = lower(
        pme,
        torch.cat((coord[0], coord.new_full((2, 3), torch.nan))),
        torch.cat((atype[0], atype.new_tensor([-1, 0]))),
        graph.n_node + 1,
        box,
    )
    atomic = padded["energy_derv_c"]
    assert not atomic[-2:].count_nonzero()
    torch.testing.assert_close(atomic[:-2], reference["energy_derv_c"])
    torch.testing.assert_close(atomic.sum(0), reference["energy_derv_c_redu"][0])


@pytest.mark.native_ci
@pytest.mark.parametrize(
    ("kernel", "source", "dtype"),
    [
        ("les", None, torch.float64),
        ("les", "neutral", torch.float32),
        ("sog", "charge_spin", torch.float32),
    ],
)
def test_coordinate_evaluation_matches_pair_graph(
    kernel: str, source: str | None, dtype: torch.dtype
) -> None:
    """The evaluation from node positions matches the pair-graph evaluation.

    It returns the atomic energy, the derivative of the energy with respect to
    the descriptor through the constrained charges, and the force at a fixed
    descriptor, all of which the pair graph yields by automatic
    differentiation. Two frames, an uncharged node and trailing padding nodes
    exercise the frame sums of the constraint.
    """
    from deepmd.execution.kernels.long_range import (
        latent_charge_response,
        op_available,
    )

    if not op_available():
        pytest.skip("the long-range operator is not available")
    config = _config(kernel, constraint=None if source is None else {"source": source})
    if source == "charge_spin":
        config["descriptor"]["add_chg_spin_ebd"] = True
    long_range = build(config).atomic_model.long_range.eval()
    if source == "charge_spin":
        long_range.fold_charge_state([2.0, 1.0])
    rng = np.random.default_rng(7)
    n_node = torch.tensor([9, 6], device=env.DEVICE)
    node_mask = torch.ones(17, dtype=torch.bool, device=env.DEVICE)
    node_mask[4] = False
    node_mask[15:] = False
    coord = _tensor(rng.uniform(0.0, 6.0, (17, 3)))
    # The compact descriptor supplies float32 features even to a float64 head.
    descriptor = _tensor(
        rng.normal(size=(17, long_range.charge_net.dim_descrpt)), dtype
    )
    atype = _tensor(rng.integers(0, 2, 17), torch.int64)

    with torch.no_grad():
        result = latent_charge_response(
            long_range, descriptor, atype, node_mask, n_node, coord
        )
    atom_energy, descriptor_gradient, force, _, _ = result
    assert descriptor_gradient.dtype == descriptor.dtype

    leaf_descriptor = descriptor.clone().requires_grad_(True)
    leaf_coord = coord.clone().requires_grad_(True)
    pairs = build_pair_graph(leaf_coord, n_node, atype, node_mask)
    expected = long_range(leaf_descriptor, atype, node_mask, n_node, {ALL_PAIRS: pairs})
    expected_descriptor_gradient, expected_coord_gradient = torch.autograd.grad(
        expected.sum(), (leaf_descriptor, leaf_coord)
    )
    for actual, target in (
        (atom_energy, expected),
        (descriptor_gradient, expected_descriptor_gradient),
        (force, -expected_coord_gradient),
    ):
        target = target.detach()
        scale = target.abs().max().item()
        assert scale > 0.0
        np.testing.assert_allclose(
            actual.detach().to(torch.float64).cpu().numpy(),
            target.cpu().numpy(),
            rtol=0.0,
            atol=2e-5 * scale,
        )


@pytest.mark.parametrize("grid_mode", ["ragged", "pme"])
def test_trace_samples_give_every_axis_its_own_length(grid_mode: str) -> None:
    """No two dynamic axes of the trace-time topologies share a length, nor take 2 or 3."""
    model = _periodic_model("les", grid_mode)
    nframes, n_node, n_pair = 5, 7, 11
    topologies = build_synthetic_topologies(
        tuple(model.atomic_model.required_topologies()),
        n_node,
        n_pair,
        dtype=torch.float64,
        device=env.DEVICE,
        nframes=nframes,
    )
    lengths = {("", "frame"): nframes, ("", "node"): n_node}
    for name, topology in topologies.items():
        for field, axes in type(topology).AXES.items():
            for axis, label in axes.items():
                key = ("", label) if label in ("frame", "node") else (name, label)
                size = getattr(topology, field).shape[axis]
                assert lengths.setdefault(key, size) == size, (name, field, label)
    sizes = list(lengths.values())
    assert len(set(sizes)) == len(sizes), lengths
    assert not {2, 3} & set(sizes), lengths


def test_compiled_matches_eager() -> None:
    """The compiled graph lower evaluates the complete model, train and eval.

    In training the gradient of an energy and force loss, whose force part is
    a second-order derivative of the energy, reaches the long-range
    parameters as in eager execution.
    """
    # Vacuum rows join the descriptor but never the physical pair graph.
    model = _vacuum_model()
    coord, atype = _batch()
    parameters = list(model.atomic_model.long_range.parameters())

    def loss(out: dict) -> torch.Tensor:
        return out["energy"].square().sum() + out["force"].square().sum()

    compiled = ModelExecutor(model)
    for training in (True, False):
        model.train(training)
        reference = forward_graph(model, coord, atype)
        result = forward_graph(model, coord, atype, executor=compiled)
        assert result["energy"].requires_grad == training
        torch.testing.assert_close(result["energy"], reference["energy"])
        torch.testing.assert_close(result["force"], reference["force"])
        torch.testing.assert_close(result["virial"], reference["virial"])
        if training:
            expected = torch.autograd.grad(loss(reference), parameters)
            actual = torch.autograd.grad(loss(result), parameters)
            for expected_grad, actual_grad in zip(expected, actual, strict=True):
                torch.testing.assert_close(actual_grad, expected_grad)

    # A bias replacement must reach the retained evaluation graph immediately.
    compiled.discard_training_graph()
    assert len(compiled._graphs) == 1
    model.atomic_model.set_out_bias(model.atomic_model.out_bias + 1.0)
    shifted = forward_graph(model, coord, atype, executor=compiled)
    delta = (atype >= 0).sum(dim=1, keepdim=True)
    torch.testing.assert_close(shifted["energy"], result["energy"] + delta)
    torch.testing.assert_close(shifted["force"], result["force"])


def test_compiled_long_range_partial_derivatives() -> None:
    """One graph differentiates the live parameters and all node features across sizes."""
    from deepmd.execution.geometry.topology import (
        releaf_topologies,
    )
    from deepmd.execution.programs.compiler import (
        CompiledRegion,
    )
    from deepmd.execution.programs.long_range import (
        LongRangeBatch,
        prepare_long_range,
    )

    def evaluate(
        batch: LongRangeBatch, features: torch.Tensor
    ) -> tuple[tuple, tuple[torch.Tensor, ...]]:
        leaves = (
            features.detach().requires_grad_(),
            *(p.detach().requires_grad_() for p in batch.parameters),
        )
        return batch.evaluate(leaves[0], None, *leaves[1:]), leaves

    model = _model("sog").train()
    learned = model.atomic_model
    kernel = learned.long_range.kernel
    compiler = CompiledRegion()
    coord, atype = _batch()
    for step, positions in enumerate((coord[:1], coord)):
        if step:
            kernel.amplitude = torch.nn.Parameter(kernel.amplitude.detach() + 0.1)
        size = positions.shape[0]
        graph, types, index = build_batch_graph(
            model, "dense", positions, atype[:size], None, None
        )
        topology = learned.build_topologies(
            positions.reshape(-1, 3)[index], graph.n_node, None, atype=types
        )
        conditions = (
            learned,
            graph,
            types,
            types >= 0,
            None,
            None,
            None,
            releaf_topologies(topology),
        )
        eager = prepare_long_range(*conditions)
        compiled = prepare_long_range(*conditions, compiler=compiler)
        for batch in (eager, compiled):
            for name, value in zip(batch.active, batch.parameters, strict=True):
                assert value is learned.long_range.get_parameter(name)
        rng = np.random.default_rng(size)
        descriptor = learned.descriptor
        features = _tensor(rng.normal(size=(types.numel(), descriptor.get_dim_out())))
        expected, reference = evaluate(eager, features)
        actual, leaves = evaluate(compiled, features)
        torch.testing.assert_close(actual, expected)
        assert expected.l1 is None
        outputs = tuple(x for x in expected if x is not None)
        predictions = tuple(x for x in actual if x is not None)
        seeds = tuple(_tensor(rng.normal(size=x.shape)) for x in outputs)
        gradients = torch.autograd.grad(outputs, reference, seeds)
        assert gradients[1 + eager.active.index("kernel.amplitude")].any()
        torch.testing.assert_close(
            torch.autograd.grad(predictions, leaves, seeds), gradients
        )
    assert len(compiler._graphs) == 1


def test_reciprocal_readout_without_pair_inputs() -> None:
    """A grid-only program keeps its geometry and feature pullbacks independent."""
    from deepmd.dpmodel.long_range import (
        BaseLongRange,
    )
    from deepmd.execution.programs.compiler import (
        CompiledRegion,
    )
    from deepmd.execution.programs.long_range import (
        prepare_long_range,
    )

    class GridEnergy(BaseLongRange):
        def required_topologies(self) -> tuple[str, ...]:
            return (K_GRID,)

        def uses_charge_spin(self) -> bool:
            return False

        def serialize(self) -> dict:
            return {"type": "grid_energy"}

        def forward(
            self,
            descriptor: torch.Tensor,
            atype: torch.Tensor,
            node_mask: torch.Tensor,
            n_node: torch.Tensor,
            topologies: dict,
            **kwargs: object,
        ) -> torch.Tensor:
            radius = topologies[K_GRID].coord.square().sum(dim=1, keepdim=True)
            return descriptor * (1 + descriptor.detach()) * radius

    model = _model("les").train()
    learned = model.atomic_model
    learned.long_range = GridEnergy()
    coord, atype = _batch()
    graph, types, _ = build_batch_graph(model, "dense", coord, atype, None, None)
    topology = build_synthetic_topologies(
        (K_GRID,),
        types.numel(),
        11,
        dtype=coord.dtype,
        device=coord.device,
        nframes=len(coord),
    )
    batch = prepare_long_range(
        learned,
        graph,
        types,
        types >= 0,
        None,
        None,
        None,
        topology,
        virial=False,
        compiler=CompiledRegion(lambda graph, **kwargs: graph),
    )
    x = coord.new_ones((types.numel(), 1), requires_grad=True)
    result = batch.evaluate(x, None)
    positions = topology[K_GRID].coord
    torch.testing.assert_close(result.force, -4 * positions)
    (gradient,) = torch.autograd.grad(result.force.sum(), x)
    torch.testing.assert_close(gradient, -4 * positions.sum(dim=1, keepdim=True))


def _assert_periodic_training(
    model: torch.nn.Module,
    runner: ModelExecutor,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
) -> None:
    """Compare periodic predictions and long-range gradients of a joint loss."""
    reference = forward_graph(model, coord, atype, box=box)
    out = forward_graph(model, coord, atype, box=box, executor=runner)
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(out[key], reference[key], rtol=1e-6, atol=1e-8)

    def gradients(result: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        loss = (
            result["energy"].square().sum()
            + result["force"].square().sum()
            + result["virial"].square().sum()
        )
        parameters = tuple(model.atomic_model.long_range.parameters())
        return torch.autograd.grad(loss, parameters)

    torch.testing.assert_close(
        gradients(out), gradients(reference), rtol=1e-5, atol=1e-7
    )


@pytest.mark.parametrize(("kernel", "mode"), [("les", "fixed"), ("sog", "ragged")])
def test_periodic_compiled_matches_eager(kernel: str, mode: str) -> None:
    """The compiled graph lower evaluates the explicit grid like eager execution."""
    coord, atype, box = _periodic_case()
    model = _periodic_model(kernel, mode, boxes=box).train()
    _assert_periodic_training(
        model,
        ModelExecutor(model),
        _tensor(coord),
        _tensor(atype, torch.int64),
        _tensor(box),
    )


def test_periodic_pme_compiled_matches_eager() -> None:
    """PME training preserves the energy derivatives and force-loss gradients."""
    model = _periodic_model("sog", "pme", pme_spacing=4.5).train()
    coord, atype, _ = _periodic_case()
    coord_t = _tensor(coord)
    atype_t = _tensor(atype, torch.int64)
    box_normal = _tensor(np.diag([24.0, 24.0, 24.0])[None])
    box_2x2x2 = _tensor(np.diag([7.2, 7.2, 7.2])[None])
    box_4x4x2 = _tensor(np.diag([15.0, 15.0, 7.2])[None])
    runner = ModelExecutor(model)

    # A final axis of two occurs in both self-only and spectral meshes.
    for cell in (None, box_normal, box_2x2x2, box_4x4x2, None):
        _assert_periodic_training(model, runner, coord_t, atype_t, cell)
    # Noncontiguous frames with the same mesh share their FFT. Changing
    # the group order and membership must not specialize the trace.
    cells = torch.cat((box_4x4x2, box_2x2x2, box_4x4x2))
    positions = coord_t.repeat(3, 1, 1)
    types = atype_t.repeat(3, 1)
    types[2, -2:] = -1
    for order in ([0, 1, 2], [1, 2, 0]):
        _assert_periodic_training(
            model, runner, positions[order], types[order], cells[order]
        )
    assert len(runner._graphs) == 4
    runner.discard_training_graph()
    assert not runner._graphs


def test_compiled_pme_hessian() -> None:
    """Full Cartesian directions retain the reciprocal charge response and its gradients."""
    from deepmd.execution.runtime.precision import (
        MatmulPrecisionPolicy,
    )

    model = _periodic_model("les", "pme", pme_spacing=4.5).train()
    runner = ModelExecutor(model)
    coord, atype, box = _periodic_case()
    inputs = (
        _tensor(coord[:, :3]),
        _tensor(atype[:, :3], torch.long),
        _tensor(box * 1.5),
    )
    parameters = tuple(model.atomic_model.long_range.parameters())
    with MatmulPrecisionPolicy(False, device=env.DEVICE).projected("exact"):
        reference = forward_graph(model, *inputs, compute_hessian=True)["hessian"]
        actual = forward_graph(model, *inputs, compute_hessian=True, executor=runner)[
            "hessian"
        ]
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(
        torch.autograd.grad(actual.square().sum(), parameters),
        torch.autograd.grad(reference.square().sum(), parameters),
    )


@pytest.mark.parametrize(
    ("energy_seed", "force_seed", "frozen"),
    [
        (2.0, None, False),
        (None, 3.0, False),
        (0.0, 3.0, False),
        (2.0, 3.0, True),
        (2.0, 3.0, False),
    ],
)
def test_coupled_step_gradients(
    monkeypatch: pytest.MonkeyPatch,
    energy_seed: float | None,
    force_seed: float | None,
    frozen: bool,
) -> None:
    """Check the mixed feature VJP and the distinction between zero and absent seeds."""
    from types import (
        SimpleNamespace,
    )
    from typing import (
        Any,
    )

    from deepmd.execution.kernels.train.gpu.nv.model import (
        Batch,
        CudaModelFunction,
        Derivative,
        Head,
        Layout,
        Outputs,
        Terms,
    )

    # One coordinate x, short energy u + b and long energy c (uv + x²),
    # with scalar feature u = ax and one vector component v = x².
    x = torch.tensor(0.7, dtype=torch.float64)
    a, b, c = (x.new_tensor(t, requires_grad=True) for t in (1.1, 0.3, 0.8))
    if frozen:
        a.requires_grad_(False)
        b.requires_grad_(False)
    descriptor = SimpleNamespace(ntypes=1, rcut=1.0, add_chg_spin_ebd=False)
    outputs = Outputs(Head.ENERGY, False, True, Derivative.FORCE, True)
    layout = Layout(descriptor, None, 0, False, 0.0, outputs)
    layout.weight(a)
    layout.weight(b, derivatives=Derivative.NONE)
    graph = Batch(*([x] * 8))
    terms = Terms(x, x, None, None, None, False, False)

    def evaluate(u: torch.Tensor, v: torch.Tensor, weight: torch.Tensor) -> tuple:
        return (
            weight * (u * v + x.square()),
            weight * v,
            weight * u,
            -2 * weight * x,
            None,
        )

    def forward(*args: Any) -> tuple:
        u, v = a * x, x.square()

        def physical(du: torch.Tensor, dv: torch.Tensor) -> tuple:
            return u + b, -a * (1 + du) - 2 * x * dv, None, None, du, None

        return u, v, SimpleNamespace(physical=physical)

    def backward(*args: Any) -> tuple:
        du, _, energy, force, _, _ = args[-6:]
        f = 0 if force is None else force

        def pullback(gu: torch.Tensor, gv: torch.Tensor) -> list[torch.Tensor]:
            da = x * gu - f * (1 + du)
            return [da] if energy is None else [da + x * energy, energy]

        tangents = (None, None) if force is None else (-a * f, -2 * x * f)
        return *tangents, SimpleNamespace(pullback=pullback)

    def assemble(*args: Any) -> tuple:
        return None, args[1] + args[-5], None

    def output_seed(*args: Any) -> tuple:
        return args[2], args[2]

    monkeypatch.setattr(torch.ops.deepmd_train, "assemble", assemble, raising=False)
    monkeypatch.setattr(
        torch.ops.deepmd_train, "output_seed", output_seed, raising=False
    )
    ops = SimpleNamespace(coupled_fwd=forward, coupled_bwd=backward)
    _, energy, force, _, _ = CudaModelFunction.apply(
        ops, graph, terms, layout, SimpleNamespace(evaluate=evaluate), a, b, c
    )
    coord = x.clone().requires_grad_()
    reference = a * coord + b + c * (a * coord**3 + coord**2)
    (derivative,) = torch.autograd.grad(reference, coord, create_graph=True)
    torch.testing.assert_close((energy, force), (reference, -derivative))

    def gradients(e: torch.Tensor, f: torch.Tensor) -> tuple:
        loss = sum(
            seed * value
            for seed, value in ((energy_seed, e), (force_seed, f))
            if seed is not None
        )
        weights = (c,) if frozen else (a, b, c)
        return torch.autograd.grad(loss, weights, allow_unused=True)

    torch.testing.assert_close(
        gradients(energy, force), gradients(reference, -derivative)
    )


def test_coupled_step_frozen_short_range_magnetic_only_gradient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A frozen short-range backbone still routes pure magnetic seeds to long range."""
    from types import (
        SimpleNamespace,
    )
    from typing import (
        Any,
    )

    from deepmd.execution.kernels.train.gpu.nv.model import (
        Batch,
        CudaModelFunction,
        Derivative,
        Head,
        Layout,
        Outputs,
        Terms,
    )

    x = torch.tensor(0.7, dtype=torch.float64)
    s = torch.tensor(0.4, dtype=torch.float64)
    a = x.new_tensor(1.1, requires_grad=False)
    c = x.new_tensor(0.8, requires_grad=True)
    descriptor = SimpleNamespace(ntypes=1, rcut=1.0, add_chg_spin_ebd=False)
    outputs = Outputs(
        Head.ENERGY, False, True, Derivative.FORCE | Derivative.MAGNETIC, True
    )
    layout = Layout(descriptor, None, 0, True, 0.0, outputs)
    layout.weight(a)
    graph = Batch(*([x] * 8))
    terms = Terms(x, x, None, None, None, False, False)

    def evaluate(u: torch.Tensor, v: torch.Tensor, weight: torch.Tensor) -> tuple:
        return weight * (u * v), weight * v, weight * u, torch.zeros_like(x), None

    def forward(*args: Any) -> tuple:
        u, v = a * s, x.square()

        def physical(du: torch.Tensor, dv: torch.Tensor) -> tuple:
            return u, -2 * x * dv, None, -a * (1 + du), du, None

        return u, v, SimpleNamespace(physical=physical)

    def backward(*args: Any) -> tuple:
        _, _, force_mag = args[-3:]
        fm = 0 if force_mag is None else force_mag
        return (
            -a * fm,
            torch.zeros_like(x),
            SimpleNamespace(pullback=lambda gu, gv: []),
        )

    monkeypatch.setattr(
        torch.ops.deepmd_train,
        "assemble",
        lambda *args: (None, args[1] + args[-5], None),
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.deepmd_train,
        "output_seed",
        lambda *args: (args[2], args[2]),
        raising=False,
    )
    ops = SimpleNamespace(coupled_fwd=forward, coupled_bwd=backward)
    _, _, _, _, force_mag = CudaModelFunction.apply(
        ops, graph, terms, layout, SimpleNamespace(evaluate=evaluate), a, c
    )
    (grad_c,) = torch.autograd.grad(3.0 * force_mag, (c,), allow_unused=True)
    assert grad_c is not None
    torch.testing.assert_close(grad_c, x.new_tensor(-3.0 * 1.1 * (0.7**2)))


def test_supports_invariant_head_rejects_zero_ref_exclude_and_non_fp32() -> None:
    """Invariant CUDA training head checks zero reference, exclusions and tensor dtype."""
    import copy

    from deepmd.dpmodel.fitting.dpa4_ener import (
        SeZMEnergyFittingNet,
    )
    from deepmd.dpmodel.fitting.ener_fitting import (
        EnergyFittingNet,
    )
    from deepmd.execution.kernels.train.gpu.nv.model import (
        supports_invariant_head,
    )

    mlp_ok = EnergyFittingNet(
        ntypes=2,
        dim_descrpt=8,
        neuron=[8, 8],
        precision="float32",
        mixed_types=True,
        resnet_dt=False,
    )
    assert supports_invariant_head(mlp_ok, gated=False)
    mlp_atom_ener = EnergyFittingNet(
        ntypes=2,
        dim_descrpt=8,
        neuron=[8, 8],
        precision="float32",
        mixed_types=True,
        resnet_dt=False,
        atom_ener=[0.0, None],
    )
    assert not supports_invariant_head(mlp_atom_ener, gated=False)
    mlp_case_f64 = EnergyFittingNet(
        ntypes=2,
        dim_descrpt=8,
        neuron=[8, 8],
        precision="float32",
        mixed_types=True,
        resnet_dt=False,
        dim_case_embd=2,
    )
    mlp_case_f64.case_embd.data = mlp_case_f64.case_embd.data.double()
    assert not supports_invariant_head(mlp_case_f64, gated=False)

    glu_ok = SeZMEnergyFittingNet(
        ntypes=2, dim_descrpt=8, neuron=[8], precision="float32", mixed_types=True
    )
    assert supports_invariant_head(glu_ok, gated=True)
    glu_atom_ener = SeZMEnergyFittingNet(
        ntypes=2,
        dim_descrpt=8,
        neuron=[8],
        precision="float32",
        mixed_types=True,
        atom_ener=[0.0, None],
    )
    assert not supports_invariant_head(glu_atom_ener, gated=True)
    glu_exclude = SeZMEnergyFittingNet(
        ntypes=2,
        dim_descrpt=8,
        neuron=[8],
        precision="float32",
        mixed_types=True,
        exclude_types=[0],
    )
    assert not supports_invariant_head(glu_exclude, gated=True)
    assert not supports_invariant_head(copy.deepcopy(glu_ok).double(), gated=True)
