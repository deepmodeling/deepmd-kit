# SPDX-License-Identifier: LGPL-3.0-or-later
"""Ownership, graph inputs and compiled derivatives for long-range interactions."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.graph import (
    ALL_PAIRS,
    build_pair_graph,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
)
from deepmd.execution.graph import (
    GraphInputs,
)
from deepmd.execution.programs import (
    capabilities,
)
from deepmd.execution.programs.executor import (
    ModelExecutor,
)
from deepmd.execution.programs.samples import (
    build_synthetic_topologies,
)
from deepmd.execution.runtime import (
    env,
)

from ....cases.models.long_range import (
    _config,
    _periodic_model,
)
from ...models.long_range.reference import (
    _periodic_case,
)
from ...support.long_range import (
    _batch,
    _model,
    _tensor,
    _vacuum_model,
)
from .compile_utils import (
    REQUIRES_SUPPORTED_COMPILE,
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


def test_graph_lower_rejects_halo_nodes() -> None:
    """Halo nodes invalidate a direct sum and receive no periodic cell virial."""
    import dataclasses

    from deepmd.execution.neighbor.graph_builder import (
        build_neighbor_graph_for_method,
    )

    model = _periodic_model("les", "pme", constraint=None, pme_spacing=1.0)
    coord = _tensor(np.array([[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [8.0, 0.0, 0.0]]]))
    atype = _tensor(np.array([[0, 0, 1]]), torch.int64)
    graph = build_neighbor_graph_for_method(
        "dense", coord, atype, None, model.get_rcut(), None
    )

    def lower(
        positions: torch.Tensor,
        types: torch.Tensor,
        n_local: torch.Tensor,
        box: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        n_node = types.new_tensor([types.numel()])
        return model.forward_common_lower_graph(
            GraphInputs(
                dataclasses.replace(graph, n_node=n_node, n_local=n_local), types
            ),
            topologies=model.atomic_model.build_topologies(
                positions, n_node, box, atype=types
            ),
            do_atomic_virial=True,
        )

    lower(coord[0], atype[0], graph.n_node)
    with pytest.raises(ValueError, match="n_local == n_node"):
        lower(coord[0], atype[0], graph.n_node - 1)

    # The same isolated atoms with a virtual owned node and a halo image.
    box = _tensor(16.0 * np.eye(3)[None])
    reference = lower(coord[0], atype[0], graph.n_node, box)
    padded = lower(
        torch.cat((coord[0], coord.new_full((2, 3), torch.nan))),
        torch.cat((atype[0], atype.new_tensor([-1, 0]))),
        graph.n_node + 1,
        box,
    )
    atomic = padded["energy_derv_c"]
    assert not atomic[-2:].count_nonzero()
    torch.testing.assert_close(atomic[:-2], reference["energy_derv_c"])
    torch.testing.assert_close(atomic.sum(0), reference["energy_derv_c_redu"][0])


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
        op_available,
    )

    if not op_available():
        pytest.skip("the long-range operator is not available")
    config = _config(kernel, constraint=None if source is None else {"source": source})
    if source == "charge_spin":
        config["descriptor"]["add_chg_spin_ebd"] = True
    long_range = get_model(config).atomic_model.long_range.eval()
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
        result = long_range.energy_force_from_coord(
            descriptor, atype, node_mask, n_node, coord
        )
    atom_energy, descriptor_gradient, force, _, _ = result
    assert descriptor_gradient.dtype == descriptor.dtype

    leaf_descriptor = descriptor.clone().requires_grad_(True)
    leaf_coord = coord.clone().requires_grad_(True)
    pairs = build_pair_graph(leaf_coord, n_node, atype, node_mask)
    expected = long_range.call_graph(
        leaf_descriptor, atype, node_mask, n_node, {ALL_PAIRS: pairs}
    )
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


@REQUIRES_SUPPORTED_COMPILE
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

    compiled = ModelExecutor(model, compile_eval=True)
    for training in (True, False):
        model.train(training)
        reference = model(coord, atype)
        result = compiled(coord, atype)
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
    shifted = compiled(coord, atype)
    delta = (atype >= 0).sum(dim=1, keepdim=True)
    torch.testing.assert_close(shifted["energy"], result["energy"] + delta)
    torch.testing.assert_close(shifted["force"], result["force"])


@REQUIRES_SUPPORTED_COMPILE
def test_compiled_long_range_partial_derivatives() -> None:
    """One graph differentiates the live parameters and all node features across sizes."""
    from deepmd.execution.geometry.topology import (
        releaf_topologies,
    )
    from deepmd.execution.programs.compiler import (
        CompiledRegion,
    )
    from deepmd.execution.programs.long_range import (
        prepare_long_range,
    )

    model = _model("sog").train()
    learned = model.atomic_model
    parameters = tuple(learned.long_range.parameters())
    compiler = CompiledRegion(model)
    coord, atype = _batch()
    for positions in (coord[:1], coord):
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
        batch = prepare_long_range(*conditions)
        rng = np.random.default_rng(size)
        descriptor = learned.descriptor
        invariant = _tensor(
            rng.normal(size=(types.numel(), descriptor.get_dim_out()))
        ).requires_grad_()
        args = (
            invariant,
            None,
            *(p.detach().requires_grad_() for p in batch.parameters),
        )
        expected = batch.evaluate(*args)
        actual = prepare_long_range(*conditions, compiler=compiler).evaluate(*args)
        torch.testing.assert_close(actual, expected)
        assert expected.l1 is None
        leaves = tuple(x for x in args if x is not None)
        outputs = tuple(x for x in expected if x is not None)
        compiled = tuple(x for x in actual if x is not None)
        seeds = tuple(_tensor(rng.normal(size=x.shape)) for x in outputs)
        torch.testing.assert_close(
            torch.autograd.grad(compiled, leaves, seeds),
            torch.autograd.grad(outputs, leaves, seeds),
        )
        assert all(
            p is q
            for p, q in zip(parameters, learned.long_range.parameters(), strict=True)
        )
        with torch.no_grad():
            parameters[0].add_(0.1)
    assert len(compiler._graphs) == 1


def _assert_periodic_training(
    model: torch.nn.Module,
    runner: ModelExecutor,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
) -> None:
    """Compare periodic predictions and long-range gradients of a joint loss."""
    reference = model(coord, atype, box=box)
    out = runner(coord, atype, box=box)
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
@REQUIRES_SUPPORTED_COMPILE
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


@REQUIRES_SUPPORTED_COMPILE
def test_periodic_pme_compiled_matches_eager() -> None:
    """PME training preserves the energy derivatives and force-loss gradients."""
    if not capabilities.mesh_compile_supported(env.DEVICE):
        pytest.skip(f"torch {torch.__version__} miscompiles the mesh virial here")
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
    assert len(runner._graphs) == 3
    runner.discard_training_graph()
    assert not runner._graphs


@REQUIRES_SUPPORTED_COMPILE
def test_compiled_pme_hessian() -> None:
    """Full Cartesian directions retain the reciprocal charge response and its gradients."""
    from deepmd.execution.graph import (
        forward_graph,
    )
    from deepmd.execution.runtime.precision import (
        MatmulPrecisionPolicy,
    )

    if not capabilities.mesh_compile_supported(env.DEVICE):
        pytest.skip(f"torch {torch.__version__} does not support compiled PME here")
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
        actual = runner(*inputs, compute_hessian=True)["hessian"]
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(
        torch.autograd.grad(actual.square().sum(), parameters),
        torch.autograd.grad(reference.square().sum(), parameters),
    )


def test_mesh_compile_version_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """The CPU mesh strain derivative requires torch 2.13 for compiled training."""
    model = _periodic_model("les", "pme").cpu().train()
    direct = _periodic_model("les").cpu()
    cpu = torch.device("cpu")
    check = capabilities.check_mesh_compile_torch_version
    monkeypatch.setattr(torch, "__version__", "2.11.0")
    check(model, torch.device("cuda"))
    monkeypatch.setattr(torch, "__version__", "2.12.0")
    check(direct, cpu)
    coord, atype, box = _periodic_case()
    with pytest.raises(RuntimeError, match=r"torch >= 2\.13"):
        ModelExecutor(model)(
            torch.from_numpy(coord), torch.from_numpy(atype), torch.from_numpy(box)
        )
    monkeypatch.setattr(torch, "__version__", "2.13.0")
    check(model, cpu)
