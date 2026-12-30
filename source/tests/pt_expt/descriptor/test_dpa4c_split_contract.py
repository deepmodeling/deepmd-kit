# SPDX-License-Identifier: LGPL-3.0-or-later
"""Precision selection and physical invariants of compressed DPA4C inference."""

from dataclasses import (
    replace,
)

import pytest
import torch

from deepmd.config.presets import (
    expand_model_preset,
)
from deepmd.dpmodel.neighbor.graph import (
    build_neighbor_graph,
)
from deepmd.pt_expt.fitting.dpa4_ener import (
    SeZMEnergyFittingNet,
)
from deepmd.pt_expt.kernels.dpa4c import (
    canonical,
)
from deepmd.pt_expt.kernels.dpa4c.canonical import (
    dpa4c_canonical_compress_energy_force as evaluate,
)
from deepmd.pt_expt.kernels.graph_fitting import (
    energy_and_input_gradient,
    op_available,
)
from deepmd.pt_expt.kernels.utils import (
    backend_device_type,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.model.graph_lower import (
    resolve_canonical_lower,
)
from deepmd.pt_expt.neighbor.canonical_graph import (
    canonical_graph_from_neighbor_graph,
)

from .test_dpa4c_cuda import (
    _GPU,
    _SPLIT,
    _activate_blocks,
    _assert_close_at_scale,
    _fused_arguments,
    _route_case,
    _to_cpu,
)


@pytest.mark.skipif(not op_available(), reason="compiled fitting operators required")
@pytest.mark.parametrize("exponent", [20, 100])
def test_split_projection_dynamic_range(exponent: int) -> None:
    """Decline a fold only when balancing erases a coefficient."""
    weight = torch.zeros(70, 16)
    weight[0, 0] = 2.0**100
    weight[1, 0] = 2.0**exponent
    weight[1, 1] = 2.0**-exponent
    packed = torch.ops.deepmd.dpa4c_fold_readout(
        torch.eye(4).repeat(8, 1, 1),
        torch.zeros(70),
        torch.ones(70),
        torch.zeros(2, 8),
        weight,
        torch.empty(0),
    )
    if exponent == 100:
        assert packed.numel() == 0
        return
    # First-layer rows, two species biases, then the per-row gains.
    gains = packed[(62 + 2) * 16 :][:2]
    assert torch.equal(packed[:32].view(2, 16) * gains[:, None], weight[:2])


@pytest.mark.skipif(not op_available(), reason="compiled fitting operators required")
@pytest.mark.parametrize("activation", ["gelu", "silu", "swiglu"])
def test_fitting_seeded_pullback(activation: str) -> None:
    """Check scaled residuals and gated layers against the actual unfused net."""
    from deepmd.pt_expt.fitting.ener_fitting import (
        EnergyFittingNet,
    )

    device = backend_device_type()
    options = {"ntypes": 2, "dim_descrpt": 32, "neuron": [96, 96], "seed": 3}
    if activation == "swiglu":
        fit = SeZMEnergyFittingNet(**options, bias_out=True)
    else:
        fit = EnergyFittingNet(
            **options,
            resnet_dt=True,
            activation_function=activation,
            precision="float32",
            mixed_types=True,
        )
    fit.to(device).eval()
    x = torch.linspace(-0.5, 0.5, 19 * 32, device=device, dtype=torch.float32)
    x = x.view(19, 32).requires_grad_()
    types = torch.arange(len(x), device=device) % 2
    seed = torch.linspace(-1.0, 1.0, len(x), device=device, dtype=torch.float64)
    bias = fit.bias_atom_e[:, 0]
    expected = fit.nets[0](x).double() + bias[types, None]
    (gradient,) = torch.autograd.grad(expected[:, 0], x, seed)
    for products in (0, *_SPLIT) if x.is_cuda else (0,):
        energy, dx = energy_and_input_gradient(
            fit, x.detach().clone(), types, seed, bias, products
        )
        torch.testing.assert_close(energy, expected, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(dx, gradient, atol=2e-5, rtol=2e-5)


@_GPU
@pytest.mark.parametrize("layers", [[96, 96], [48] * 3, [40] * 3])
def test_swiglu_energy_only(layers: list[int]) -> None:
    """Select only energies through the native graph session."""
    from deepmd.infer.deep_pot import (
        DeepPot,
    )
    from deepmd.pt_expt.infer.graph_session import (
        GraphRequest,
        graph_inputs,
    )

    desc, graph, types = _route_case(35)
    request = GraphRequest.select(
        ("energy", "atom_energy"), DeepPot._energy_output_def().translated("ener")
    )
    fit = (
        SeZMEnergyFittingNet(
            desc.get_ntypes(), desc.get_dim_out(), neuron=layers, seed=17
        )
        .cuda()
        .eval()
    )
    args = desc, fit, graph, types, fit.bias_atom_e[:, 0]
    inputs = graph_inputs(
        graph,
        types=types,
        spin=None,
        fparam=None,
        aparam=None,
        charge_spin=None,
        tail=(),
    )
    for p in (0, *_SPLIT):

        def program(*_, products=p):
            energy, atoms, *_ = evaluate(*args, products=products)
            return {"energy": energy, "atom_energy": atoms}

        actual = request.evaluate(program, inputs, eager=False, bind_tally=True)
        torch.testing.assert_close(actual, program(), rtol=2e-5, atol=2e-5)


def _preset(grade, products=()):
    config = {
        "preset": f"dpa4c-{grade}-v20261111",
        "descriptor": {"seed": 17},
        "fitting_net": {"seed": 29},
    }
    model = get_model(expand_model_preset(config)).cpu().eval()
    descriptor = model.get_descriptor()
    assert descriptor.get_ntypes() == 118
    if descriptor.attentions:
        _activate_blocks(descriptor)
    descriptor.enable_compression(min_nbor_dist=0.5)
    route = resolve_canonical_lower(model, device=torch.device("cuda"))
    assert route.evaluator == "dpa4c"
    packs = []
    for p in products:
        pack = canonical.prepare_split_fitting(route, p).packed_weights
        assert pack.products == p and pack.weights.numel()
        assert pack.readout is not None and pack.readout.numel()
        packs.append(
            replace(pack, weights=pack.weights.cuda(), readout=pack.readout.cuda())
        )
    assert route.packed_weights is None
    learned, _ = model.cuda().atomic_model.fused_decomposition()
    return learned.descriptor, learned.fitting_net, packs


def _graph(x, types, cell, cutoff):
    graph = build_neighbor_graph(
        x[None], types[None], cell[None], cutoff, canonicalize=True
    )
    return canonical_graph_from_neighbor_graph(replace(graph, n_local=graph.n_node))


@_GPU
@pytest.mark.parametrize(
    "grade",
    [
        "nano",
        "mini",
        "neo",
        "air",
        "plus",
        "mini-duo",
        "neo-duo",
        "air-duo",
        "plus-duo",
    ],
)
@torch.no_grad()
def test_preset_products(grade: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Evaluate all 118 elements, including a partial tile of a multi-block graph."""
    descriptor, fit, packs = _preset(grade, _SPLIT)
    types = torch.arange(118, device="cuda")
    cell = torch.tensor(
        [[17.1, 0, 0], [2.7, 19.3, 0], [-1.3, 1.4, 18.1]],
        dtype=torch.float64,
        device="cuda",
    )
    grid = torch.cartesian_prod(*[torch.arange(5, device="cuda")] * 3)[: len(types)]
    graph = _graph((grid.double() + 0.5) @ cell / 5, types, cell, descriptor.rcut)
    monkeypatch.setenv("DP_NODE_TILE", "32")
    args = descriptor, fit, graph, types, fit.bias_atom_e[:, 0]
    inputs = _fused_arguments(monkeypatch, *args)
    reference = torch.ops.deepmd.dpa4c_canonical_compress_energy_force(*_to_cpu(inputs))
    strict = evaluate(*args, products=0)
    for got, want in zip(strict, reference, strict=True):
        _assert_close_at_scale(got.cpu(), want, atol=2e-5, rtol=2e-5)
    for pack in packs:
        actual = evaluate(
            *args,
            products=pack.products,
            packed_weights=pack.weights,
            folded_readout=pack.readout,
        )
        for got, want in zip(actual, reference, strict=True):
            _assert_close_at_scale(got.cpu(), want, atol=4e-5, rtol=5e-5)
        assert not torch.equal(actual[1], strict[1])


@_GPU
@pytest.mark.parametrize("products", [0, 3, 6])
@torch.no_grad()
def test_triclinic_energy_derivatives(products: int) -> None:
    """Rigid motions, periodic wrapping and force/virial signs on one frame."""
    if products and not _SPLIT:
        pytest.skip("split products require CUDA SM70+")
    descriptor, fit, _ = _preset("nano")
    types = torch.tensor([0, 5, 7, 28, 117], device="cuda")
    cell = torch.tensor(
        [[8.0, 0, 0], [1.7, 9.0, 0], [-1.2, 0.8, 7.5]],
        dtype=torch.float64,
        device="cuda",
    )
    fractional = [
        [0.04, 0.18, 0.88],
        [0.91, 0.28, 0.93],
        [0.22, 0.3, 0.71],
        [0.2, 0.04, 0.05],
        [0.39, 0.91, 0.12],
    ]
    x = cell.new_tensor(fractional) @ cell

    def frame(coord, box):
        graph = _graph(coord, types, box, descriptor.rcut)
        args = descriptor, fit, graph, types, fit.bias_atom_e[:, 0]
        return evaluate(*args, products=products)[:4]

    energy, atoms, force, virial = frame(x, cell)
    torch.testing.assert_close(energy.sum(), atoms.sum(), atol=1e-10, rtol=1e-12)
    torch.testing.assert_close(force.sum(0), force.new_zeros(3), atol=2e-6, rtol=0)
    torch.testing.assert_close(virial, virial.mT, atol=2e-5, rtol=2e-5)
    wrapped = x + cell.new_tensor([1.2, -3.1, 0.8])
    wrapped[2] += cell[1]
    rotation = cell.new_tensor([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]])
    for q in (torch.eye(3, dtype=cell.dtype, device=cell.device), rotation):
        result = frame(wrapped @ q, cell @ q)
        expected = energy, atoms, force @ q, q.T @ virial @ q
        for got, want in zip(result, expected, strict=True):
            _assert_close_at_scale(got, want, atol=2e-5, rtol=2e-5)

    # Displace the atom with the largest force. A shear of both coordinates
    # and lattice probes an independent off-diagonal virial component.
    h = 0.02
    direction = torch.zeros_like(x)
    direction.view(-1)[force.abs().argmax()] = 1
    shear = torch.zeros_like(cell)
    shear[1, 0] = 1
    for dx, db, expected in (
        (direction, torch.zeros_like(cell), (force * direction).sum()),
        (x @ shear, cell @ shear, virial[0, 0, 1]),
    ):
        minus = frame(x - h * dx, cell - h * db)[0]
        plus = frame(x + h * dx, cell + h * db)[0]
        derivative = (minus - plus).squeeze() / (2 * h)
        torch.testing.assert_close(derivative, expected, atol=1e-4, rtol=0.01)


@_GPU
@pytest.mark.skipif(not _SPLIT, reason="split products require CUDA SM70+")
@pytest.mark.parametrize(
    ("grade", "products", "uncached"),
    [("nano", 3, False), ("nano", 6, False), ("air", 6, True), ("plus", 3, False)],
)
@torch.no_grad()
def test_reciprocal_rows(
    grade: str, products: int, uncached: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare packed full and force-only steps with explicit FP32 bond vectors."""
    from deepmd.pt_expt.neighbor.canonical_graph import (
        canonical_graph_from_rows,
    )

    # Each retained row needs 96 source slots and a degree. Repeated isolated
    # triangles cross the mode cache limit without a quadratic neighbor search.
    l2 = torch.cuda.get_device_properties("cuda").L2_cache_size
    n = 3 * (1 + l2 // (3 * 97 * 4)) if uncached else 33
    monkeypatch.setenv("DP_NODE_TILE", "0" if uncached else "16")
    i = torch.arange(n, device="cuda")
    types = i % 118
    xyz = torch.stack((16 * (i // 3), 4 * (i % 3), i % 2), dim=1)
    images = torch.cat((xyz, i[:, None]), dim=1).int()
    src = (3 * (i[:, None] // 3) + (i[:, None] + i.new_tensor([2, 1])) % 3).flatten()
    vectors = (xyz[src] - xyz.repeat_interleave(2, dim=0)) * 0.5
    graph = canonical_graph_from_rows(
        src,
        vectors,
        2 * torch.arange(n + 1, device=i.device),
        i.new_tensor([n]),
        with_source_csr=False,
    )
    descriptor, fit, (pack,) = _preset(grade, [products])
    args = descriptor, fit, graph, types, fit.bias_atom_e[:, 0]
    expected = evaluate(*args)[:4]
    assert expected[2].abs().max() > 0
    graph.edge_vec.fill_(float("nan"))  # Packed steps must use the image positions.
    weights = pack.weights

    def run(force_only=False, inputs=args):
        return evaluate(
            *inputs,
            products=products,
            packed_weights=weights,
            folded_readout=pack.readout,
            packed_images=images,
            image_scale=0.5,
            force_only=force_only,
        )[:4]

    full = run()
    for value, ref in zip(full, expected, strict=True):
        _assert_close_at_scale(value, ref, atol=4e-5, rtol=5e-5)
    energy, atoms, force, virial = run(True)
    assert all(torch.count_nonzero(v) == 0 for v in (energy, atoms, virial))
    torch.testing.assert_close(force, full[2], atol=2e-6, rtol=2e-5)
    if grade == "nano":
        from deepmd.infer.deep_pot import (
            DeepPot,
        )
        from deepmd.pt_expt.infer.graph_session import (
            GraphRequest,
            graph_inputs,
        )

        request = GraphRequest.select(
            ("energy",), DeepPot._energy_output_def().translated("ener")
        )
        inputs = graph_inputs(
            graph,
            types=types,
            spin=None,
            fparam=None,
            aparam=None,
            charge_spin=None,
            tail=(),
        )

        def energy_only(*_):
            return {"energy": run(True)[0]}

        with pytest.raises(
            RuntimeError, match="packed images require force evaluation"
        ):
            request.evaluate(energy_only, inputs, eager=False, bind_tally=True)

        # Corrupt split weights must retry with the original projection.
        saved = weights.clone()
        weights.fill_(float("nan"))
        retried = run()
        assert not torch.equal(retried[1], full[1])
        for value, ref in zip(retried, expected, strict=True):
            _assert_close_at_scale(value, ref, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(run(True)[2], expected[2], atol=2e-6, rtol=2e-5)
        weights.copy_(saved)
        assert torch.equal(run()[1], full[1])
        # A nonfinite bias must invalidate forces only for a contributing row.
        rows = replace(graph, n_local=graph.n_node - 1)
        masked = descriptor, fit, rows, types, fit.bias_atom_e[:, 0]
        reference = run(True, masked)[2]
        fit.bias_atom_e[n - 1, 0] = float("nan")
        torch.testing.assert_close(run(True, masked)[2], reference)
        assert run(True)[2].isnan().all()
