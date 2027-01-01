# SPDX-License-Identifier: LGPL-3.0-or-later
"""Per-block cutoff semantics of the DPA4 descriptor in PyTorch and dpmodel."""

from __future__ import (
    annotations,
)

import copy
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4 import DescrptDPA4 as DPDescriptor
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.execution.descriptors.dpa4 import DescrptDPA4 as ExportDescriptor
from deepmd.execution.kernels.dispatch import (
    triton_available,
)
from deepmd.execution.kernels.dpa4.gpu.nv.cuda import (
    so2_conv,
    so2_conv_train,
    wigner_runs,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)

from .....cases.models.dpa4 import (
    four_atom_spin_inputs,
    jitter_zero_arrays,
)
from ....support.dpa4_kernels import portable_baseline  # noqa: F401
from ....support.dpa4_kernels import (
    assert_gradients_close,
    disable_kernel_levels,
    parameter_gradients,
    trace_so2,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )


def descriptor_config(rcut: float | list[float]) -> dict:
    """Return a small geometry-sensitive descriptor configuration."""
    return {
        "ntypes": 2,
        "sel": 8,
        "rcut": rcut,
        "channels": 8,
        "n_radial": 4,
        "lmax": 2,
        "l_schedule": [1, 2],
        "n_blocks": 2,
        "mixing_layers": 2,
        "random_gamma": False,
        "precision": "float64",
        "edge_norm": False,
        "density_floor": 8.0,
        "seed": 7,
    }


def system(scale: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return four atoms whose edge lengths straddle the smaller cutoff."""
    coord = scale * torch.tensor(
        [[[0.0, 0.0, 0.0], [1.2, 0.3, 0.2], [3.2, 0.2, 0.4], [5.1, 0.3, 0.5]]],
        dtype=torch.float64,
        device=env.DEVICE,
    )
    atype = torch.tensor([[0, 1, 0, 1]], device=env.DEVICE)
    nlist = torch.tensor(
        [[[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]], device=env.DEVICE
    )
    return coord, atype, nlist


def sensitive_data(config: dict, jitter_seed: int = 31) -> dict:
    """Return serialized weights whose zero residual projections are jittered.

    The residual output projections of a fresh descriptor start at zero, which
    hides every interaction path from the output.
    """
    descriptor = ExportDescriptor(**config)
    return jitter_zero_arrays(
        descriptor.serialize(), np.random.default_rng(jitter_seed)
    )


def sensitive_descriptor(rcut: float | list[float]) -> ExportDescriptor:
    """Return an evaluation-mode PyTorch descriptor with jittered weights."""
    data = sensitive_data(descriptor_config(rcut))
    return ExportDescriptor.deserialize(data).to(env.DEVICE).eval()


def capture_block_caches(model: ExportDescriptor, *inputs: torch.Tensor) -> list:
    """Run ``model`` and return the edge cache handed to each interaction block."""
    seen = []

    def capture(module: torch.nn.Module, args: tuple) -> None:
        seen.append(args[1])

    handles = [block.register_forward_pre_hook(capture) for block in model.blocks]
    try:
        model(*inputs)
    finally:
        for handle in handles:
            handle.remove()
    return seen


def finite_difference_gradient(
    function: Callable[[np.ndarray], float], point: np.ndarray, step: float = 1e-5
) -> np.ndarray:
    """Return the central-difference gradient of a scalar ``function`` at ``point``."""
    gradient = np.zeros_like(point)
    for index in np.ndindex(point.shape):
        shift = np.zeros_like(point)
        shift[index] = step
        upper = function(point + shift)
        lower = function(point - shift)
        gradient[index] = (upper - lower) / (2.0 * step)
    return gradient


def test_constant_cutoffs_preserve_scalar() -> None:
    """A constant list preserves the scalar state and output bit for bit."""
    data = sensitive_data(descriptor_config(4.0))
    constant_data = copy.deepcopy(data)
    constant_data["config"]["rcut"] = [4.0, 4.0]
    model = ExportDescriptor.deserialize(data).to(env.DEVICE).eval()
    constant = ExportDescriptor.deserialize(constant_data).to(env.DEVICE).eval()
    assert model.state_dict().keys() == constant.state_dict().keys()
    for name, value in model.state_dict().items():
        assert torch.equal(value, constant.state_dict()[name])
    coord, atype, nlist = system()
    coord.requires_grad_(True)
    expected = model(coord, atype, nlist)[0]
    actual = constant(coord, atype, nlist)[0]
    assert torch.equal(expected, actual)
    expected_force = torch.autograd.grad(expected.sum(), coord)[0]
    actual_force = torch.autograd.grad(actual.sum(), coord)[0]
    assert torch.equal(expected_force, actual_force)
    assert constant.serialize()["config"]["rcut"] == 4.0


@pytest.mark.parametrize("rcut", [[2.5, 4.0], [4.0, 2.5]])
def test_cutoff_backend_parity(rcut: list[float]) -> None:
    """Compact cutoff schedules agree in PyTorch and dpmodel, values and forces."""
    data = sensitive_data(descriptor_config(rcut))
    model = ExportDescriptor.deserialize(data).to(env.DEVICE).eval()
    assert model.serialize()["config"]["rcut"] == rcut
    assert model.get_rcut() == max(rcut)
    portable = DPDescriptor.deserialize(data)
    assert portable.get_rcut() == max(rcut)
    coord, atype, nlist = system()
    coord.requires_grad_(True)
    actual = model(coord, atype, nlist)[0]
    actual_grad = torch.autograd.grad(actual.square().sum(), coord)[0]
    coord_np, atype_np, nlist_np = (
        value.detach().cpu().numpy() for value in (coord, atype, nlist)
    )
    expected = portable(coord_np, atype_np, nlist_np)[0]
    np.testing.assert_allclose(
        actual.detach().cpu().numpy(), expected, rtol=1e-10, atol=1e-11
    )

    def squared_norm(position: np.ndarray) -> float:
        return np.sum(portable(position, atype_np, nlist_np)[0] ** 2)

    # Richardson extrapolation cancels the leading quadratic truncation error.
    fine = finite_difference_gradient(squared_norm, coord_np, step=1e-3)
    coarse = finite_difference_gradient(squared_norm, coord_np, step=2e-3)
    expected_grad = (4 * fine - coarse) / 3
    np.testing.assert_allclose(
        actual_grad.cpu().numpy(), expected_grad, rtol=1e-9, atol=1e-10
    )
    assert actual_grad.abs().max() > 1e-7


@pytest.mark.parametrize(
    ("spin_mode", "rcut"), [("exchange", [1.6, 4.0]), ("orbit", [4.0, 1.6])]
)
def test_spin_cutoff_backend_parity(spin_mode: str, rcut: list[float]) -> None:
    """Cutoff-local spin conditioning preserves coordinate and moment gradients."""
    config = descriptor_config(rcut)
    config.update(type_map=["O", "H"], use_spin=[True, False], spin_mode=spin_mode)
    data = sensitive_data(config, jitter_seed=51)
    coord_np, atype_np, spin_np, nlist_np = four_atom_spin_inputs()
    coord = torch.tensor(coord_np, device=env.DEVICE, requires_grad=True)
    spin = torch.tensor(spin_np, device=env.DEVICE, requires_grad=True)
    atype = torch.tensor(atype_np, device=env.DEVICE)
    nlist = torch.tensor(nlist_np, device=env.DEVICE)
    exported = ExportDescriptor.deserialize(data).to(env.DEVICE).eval()
    actual = exported(coord, atype, nlist, spin=spin)[0]
    actual_grad = torch.autograd.grad(actual.square().sum(), (coord, spin))
    portable = DPDescriptor.deserialize(data)
    expected = portable(coord_np, atype_np, nlist_np, spin=spin_np)[0]
    np.testing.assert_allclose(
        actual.detach().cpu().numpy(), expected, rtol=1e-10, atol=1e-11
    )
    expected_grad = (
        finite_difference_gradient(
            lambda position: np.sum(
                portable(position, atype_np, nlist_np, spin=spin_np)[0] ** 2
            ),
            coord_np,
        ),
        finite_difference_gradient(
            lambda moment: np.sum(
                portable(coord_np, atype_np, nlist_np, spin=moment)[0] ** 2
            ),
            spin_np,
        ),
    )
    for observed, target in zip(actual_grad, expected_grad, strict=True):
        np.testing.assert_allclose(observed.cpu().numpy(), target, rtol=1e-6, atol=2e-9)
    assert actual_grad[1].abs().max() > 1e-8


def test_blocks_receive_compact_edges() -> None:
    """The smaller block receives fewer edges and the floor of its own mass."""
    model = sensitive_descriptor([2.5, 4.0])
    with torch.no_grad():
        model.envelope_mass.copy_(model.envelope_mass.new_tensor([0.7, 3.0]))
    coord, atype, nlist = system()
    small, large = capture_block_caches(model, coord, atype, nlist)
    assert small.src.shape[0] < large.src.shape[0]
    assert small.csr_cache is not large.csr_cache
    radius = torch.cdist(coord[0], coord[0])
    for cache, cutoff, mass in ((small, 2.5, 0.7), (large, 4.0, 3.0)):
        dst, src = torch.where((radius > 0) & (radius < cutoff))
        valid = cache.edge_env[:, 0] != 0
        torch.testing.assert_close(cache.src[valid], src, check_dtype=False)
        torch.testing.assert_close(cache.dst[valid], dst, check_dtype=False)
        torch.testing.assert_close(
            cache.inv_sqrt_deg[:, 0, 0], (cache.deg + 8.0 * mass).rsqrt()
        )
    assert not small.edge_env[-2:].any()
    assert not small.edge_rbf[-2:].any()


@pytest.mark.parametrize("rcut", [[2.5, 4.0], [4.0, 2.5]])
@pytest.mark.parametrize("n_nodes", [0, 1])
def test_empty_graph_cutoffs(rcut: list[float], n_nodes: int) -> None:
    """Zero-node and isolated-node graphs stay in bounds across cutoff schedules."""
    data = sensitive_data(descriptor_config(rcut))
    model = ExportDescriptor.deserialize(data).to(env.DEVICE).eval()
    portable = DPDescriptor.deserialize(data)
    counts = torch.tensor([n_nodes], dtype=torch.int64, device=env.DEVICE)
    empty = counts.new_empty(0)
    edge_vec = torch.empty(
        (0, 3), dtype=torch.float64, device=env.DEVICE, requires_grad=True
    )
    graph = NeighborGraph(
        n_node=counts,
        n_local=counts,
        edge_index=empty.view(2, 0),
        edge_vec=edge_vec,
        edge_mask=empty.bool(),
    )
    atype = torch.arange(n_nodes, dtype=torch.int64, device=env.DEVICE) % 2
    out = model.call_graph(graph, atype, return_l1=True)
    assert out.invariant.shape == (n_nodes, 8)
    assert out.l1.shape == (n_nodes, 3, 8)
    grad = torch.autograd.grad(out.invariant.sum(), edge_vec)[0]
    assert grad.shape == (0, 3)

    np_graph = NeighborGraph(
        n_node=np.array([n_nodes], dtype=np.int64),
        n_local=np.array([n_nodes], dtype=np.int64),
        edge_index=np.empty((2, 0), dtype=np.int64),
        edge_vec=np.empty((0, 3), dtype=np.float64),
        edge_mask=np.empty((0,), dtype=bool),
    )
    ref = portable.call_graph(np_graph, atype.cpu().numpy(), return_l1=True)
    np.testing.assert_allclose(
        out.invariant.detach().cpu().numpy(), ref.invariant, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        out.l1.detach().cpu().numpy(), ref.l1, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("rcut", [[2.5, 4.0], [4.0, 2.5]])
def test_empty_compact_neighborhood(rcut: list[float]) -> None:
    """An empty smaller edge set has finite first and parameter derivatives."""
    model = sensitive_descriptor(rcut).train()
    # Exactly one bond survives the large cutoff. The smaller block has
    # no valid edges in either ordering.
    coord, atype, nlist = system(scale=2.5)
    coord.requires_grad_(True)
    output = model(coord, atype, nlist)[0]
    force = torch.autograd.grad(output.sum(), coord, create_graph=True)[0]
    (output.square().sum() + force.square().sum()).backward()
    assert torch.isfinite(output).all()
    assert torch.isfinite(force).all()
    assert torch.count_nonzero(force)
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.grad is not None
    )


@pytest.mark.parametrize(
    "rcut",
    [[4.0], [], [0.0, 4.0], [-1.0, 4.0], [float("nan"), 4.0], [float("inf"), 4.0]],
)
def test_invalid_block_cutoffs(rcut: list[float]) -> None:
    """Cutoff sequences must match the block count and contain positive radii."""
    for backend in (DPDescriptor, ExportDescriptor):
        with pytest.raises(ValueError, match="rcut"):
            backend(**descriptor_config(rcut))


def test_repeated_cutoffs_share_cache() -> None:
    """Repeated radii share one compact edge cache across separated blocks."""
    config = descriptor_config([2.5, 4.0, 2.5])
    config.update(l_schedule=[1, 2, 1], n_blocks=3)
    model = ExportDescriptor(**config).to(env.DEVICE).eval()
    seen = capture_block_caches(model, *system())
    assert seen[0] is seen[2]
    assert seen[0] is not seen[1]


@pytest.mark.parametrize(
    "backend", [DPDescriptor, ExportDescriptor], ids=["dpmodel", "torch"]
)
def test_zero_block_cutoff_contract(backend: type) -> None:
    """An interaction-free descriptor keeps a scalar radius for its seeds."""
    config = descriptor_config(4.0)
    config.update(n_blocks=0, l_schedule=[])
    assert backend(**config).get_rcut() == 4.0
    config["rcut"] = [4.0]
    with pytest.raises(ValueError, match="zero-block"):
        backend(**config)


def test_smaller_cutoff_force_continuity() -> None:
    """Analytic coordinate derivatives cross a compact-set boundary smoothly."""
    model = sensitive_descriptor([2.5, 4.0])
    atype = torch.tensor([[0, 1]], device=env.DEVICE)
    nlist = torch.tensor([[[1], [0]]], device=env.DEVICE)

    def energy(distance: float) -> tuple[torch.Tensor, torch.Tensor]:
        coord = torch.tensor(
            [[[0, 0, 0], [distance, 0.2, 0.1]]],
            dtype=torch.float64,
            device=env.DEVICE,
            requires_grad=True,
        )
        value = model(coord, atype, nlist)[0].square().sum()
        gradient = torch.autograd.grad(value, coord)[0][0, 1, 0]
        return value.detach(), gradient.detach()

    boundary = np.sqrt(2.5**2 - 0.2**2 - 0.1**2)
    center, derivative = energy(boundary)
    left, left_derivative = energy(boundary - 1e-5)
    right, right_derivative = energy(boundary + 1e-5)
    torch.testing.assert_close((right - left) / 2e-5, derivative, rtol=2e-6, atol=1e-8)
    torch.testing.assert_close(left_derivative, right_derivative, rtol=2e-4, atol=1e-7)
    assert torch.isfinite(center)


@pytest.mark.parametrize(
    "backend", [DPDescriptor, ExportDescriptor], ids=["dpmodel", "torch"]
)
def test_contact_edge_inside_every_cutoff(backend: type) -> None:
    """A contact clamp cannot read separations beyond a smaller block cutoff."""
    config = descriptor_config([1.2, 4.0])
    config.update(type_map=["O", "H"], contact_clamp=0.75)
    with pytest.raises(ValueError, match="contact edge"):
        backend(**config)


def test_analytical_end_inside_every_cutoff() -> None:
    """The ZBL end radius must lie inside the smallest interaction cutoff."""
    from deepmd.execution.bindings.factory import (
        get_model,
    )

    config = descriptor_config([1.3, 4.0])
    config.pop("ntypes")
    with pytest.raises(ValueError, match="strictly inside the cutoff"):
        get_model(
            {
                "type": "dpa4",
                "type_map": ["O", "H"],
                "bridging_method": "zbl",
                "descriptor": {"type": "dpa4", **config},
                "fitting_net": {
                    "type": "dpa4_ener",
                    "neuron": [8],
                    "precision": "float64",
                },
            }
        )


def _assert_compiled_cutoff_model(rcut: list[float], *, fused: bool = False) -> None:
    """Compare compiled force training across batch and compact-edge counts."""
    from deepmd.execution.bindings.factory import (
        get_model,
    )
    from deepmd.execution.programs.executor import (
        ModelExecutor,
    )
    from deepmd.execution.programs.graph import (
        forward_graph,
    )

    config = {
        "type": "dpa4",
        "type_map": ["O", "H"],
        "descriptor": {"type": "dpa4", **descriptor_config(rcut)},
        "fitting_net": {
            "type": "dpa4_ener",
            "neuron": [8],
            "precision": "float64",
            "seed": 11,
        },
    }
    config["descriptor"].pop("ntypes")
    if fused:
        config["descriptor"].update(
            precision="float32",
            channels=32,
            focus_dim=32,
        )
        config["fitting_net"]["precision"] = "float32"
    with pytest.MonkeyPatch.context() as baseline:
        disable_kernel_levels(baseline)
        reference = get_model(copy.deepcopy(config)).to(env.DEVICE).train()
    generator = torch.Generator(device=env.DEVICE).manual_seed(15)
    with torch.no_grad():
        for parameter in reference.parameters():
            parameter.add_(
                0.03
                * torch.randn(
                    parameter.shape,
                    dtype=parameter.dtype,
                    device=env.DEVICE,
                    generator=generator,
                )
            )
    model = get_model(config).to(env.DEVICE).train()
    model.load_state_dict(reference.state_dict())
    compiled = ModelExecutor(model)
    cases = [([1.0], 1), ([1.3] * 2, 1), ([4.0] * 3, 1)]
    compact_edge_counts = []
    if fused:
        # Distinct compact edge counts and geometries straddle the int16 limit.
        cases.append(([0.75, 1.0, 1.28], 2000))

        def capture_edges(module: torch.nn.Module, args: tuple) -> None:
            compact_edge_counts.append(args[1].src.shape[0] - 2)

        reference.get_descriptor().blocks[-1].register_forward_pre_hook(capture_edges)
    for scales, repeats in cases:
        frames = [system(scale) for scale in scales]
        coord = torch.cat([frame[0] for frame in frames])
        atype = torch.cat([frame[1] for frame in frames])
        outputs = []
        gradients = []
        for owner, executor, copies in (
            (reference, None, 1),
            (model, compiled, repeats),
        ):
            owner.zero_grad(set_to_none=True)
            output = forward_graph(
                owner,
                coord.repeat(copies, 1, 1),
                atype.repeat(copies, 1),
                executor=executor,
            )
            # A mean over frames has the same gradient for any repetition count.
            loss = (
                output["energy"].square().sum() + output["force"].square().sum()
            ) / (copies * len(scales))
            loss.backward()
            outputs.append(output)
            gradients.append(parameter_gradients(owner))
        for key in ("energy", "force", "virial"):
            torch.testing.assert_close(
                outputs[0][key].repeat((repeats,) + (1,) * (outputs[0][key].ndim - 1)),
                outputs[1][key],
                rtol=2e-4 if fused else 1e-8,
                atol=2e-5 if fused else 1e-9,
            )
        assert_gradients_close(
            *gradients, rtol=2e-3 if fused else 1e-7, atol=1e-4 if fused else 1e-8
        )
    if fused:
        assert compact_edge_counts[-1] * repeats > 32_766


def test_compiled_cutoff_model() -> None:
    """Compiled FP64 force training supports a growing cutoff schedule."""
    _assert_compiled_cutoff_model([2.5, 4.0])


requires_nvidia = pytest.mark.skipif(
    not is_nvidia(env.DEVICE) or not torch.cuda.is_available(),
    reason="Requires an NVIDIA GPU",
)


def _require_kernels(path: str, training: bool) -> None:
    if "triton" in path and not triton_available(env.DEVICE):
        pytest.skip("Requires Triton on the selected device")
    if "cuda" in path:
        if training and not so2_conv_train.op_available():
            pytest.skip("Requires the CUDA SO(2) value training operators")
        if not training and not (
            so2_conv.op_available() and wigner_runs.op_available()
        ):
            pytest.skip("Requires CUDA convolution and Wigner runs operators")


@requires_nvidia
def test_compiled_large_cutoff_axis(monkeypatch: pytest.MonkeyPatch) -> None:
    """A compact training graph grows past the int16 sorting boundary."""
    from deepmd.execution.programs import (
        inductor,
    )

    _require_kernels("cuda-triton", training=True)
    monkeypatch.setenv("DP_CUDA_TRAIN", "1")
    monkeypatch.setenv("DP_TRITON_TRAIN", "1")
    compile_lower = inductor.compile_inductor
    batch_sizes = []

    def compile_fused(graph: torch.fx.GraphModule, **options: Any) -> Callable:
        targets = [node.target for node in graph.graph.nodes]
        assert targets.count(torch.ops.deepmd.sezm_so2_value_fwd.default) == 2
        assert targets.count(torch.ops.sezm_triton.segment_softmax.default) == 2
        compiled = compile_lower(graph, **options)

        def run(*inputs: torch.Tensor | None) -> dict[str, torch.Tensor]:
            result = compiled(*inputs)
            batch_sizes.append(result["energy"].shape[0])
            return result

        return run

    monkeypatch.setattr(inductor, "compile_inductor", compile_fused)
    _assert_compiled_cutoff_model([4.0, 2.5], fused=True)
    assert batch_sizes[-1] == 6000


@requires_nvidia
@pytest.mark.usefixtures("calibrated_so2_device", "portable_baseline")
@pytest.mark.parametrize(
    ("training", "path", "rcut"),
    [
        (False, "cuda", [4.0, 2.5]),
        (False, "triton", [2.5, 4.0]),
        (False, "cuda-triton", 4.0),
        (False, "cuda-triton", [2.5, 4.0]),
        (True, "cuda", [2.5, 4.0]),
        (True, "triton", [4.0, 2.5]),
        (True, "cuda-triton", 4.0),
        (True, "cuda-triton", [2.5, 4.0]),
    ],
)
def test_compact_fused_paths(
    monkeypatch: pytest.MonkeyPatch,
    training: bool,
    path: str,
    rcut: float | list[float],
) -> None:
    """Actual accelerated dispatch preserves compact-edge force derivatives."""
    _require_kernels(path, training)
    config = descriptor_config(rcut)
    config.update(precision="float32", channels=32, focus_dim=32)
    data = sensitive_data(config, jitter_seed=41)
    reference = ExportDescriptor.deserialize(data).to(env.DEVICE).train(training)
    suffix = "TRAIN" if training else "INFER"
    if "cuda" in path:
        monkeypatch.setenv(f"DP_CUDA_{suffix}", "1" if training else "2")
    if "triton" in path:
        monkeypatch.setenv(f"DP_TRITON_{suffix}", "1")
    fused = ExportDescriptor.deserialize(data).to(env.DEVICE).train(training)
    calls = trace_so2(monkeypatch, fused)
    outputs, forces, gradients = [], [], []
    for descriptor in (reference, fused):
        coord, atype, nlist = system()
        coord = coord.to(torch.float32).detach().requires_grad_(True)
        output = descriptor(coord, atype, nlist)[0]
        force = torch.autograd.grad(
            output.square().sum(), coord, create_graph=training
        )[0]
        outputs.append(output)
        forces.append(force)
        if training:
            (output.square().sum() + force.square().sum()).backward()
            gradients.append(parameter_gradients(descriptor))
    torch.testing.assert_close(outputs[1], outputs[0], rtol=5e-4, atol=2e-5)
    torch.testing.assert_close(forces[1], forces[0], rtol=5e-4, atol=2e-5)
    blocks = set(range(len(fused.blocks)))
    if training:
        assert_gradients_close(*gradients, rtol=2e-3, atol=1e-4)
        cuda = blocks if "cuda" in path else set()
        triton = blocks if "triton" in path else set()
        assert calls.get("_cuda_value_train", set()) == cuda
        assert calls.get("_segment_softmax_fn", set()) == triton
        assert calls.get("_flash_atten_train_fn", set()) == triton
    elif "cuda" in path:
        assert calls["_cuda_conv_fn"] == blocks
        assert "_flash_atten_fn" not in calls
    else:
        assert calls["_flash_atten_fn"] == calls["_segment_softmax_fn"] == blocks
