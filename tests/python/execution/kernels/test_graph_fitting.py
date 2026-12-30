# SPDX-License-Identifier: LGPL-3.0-or-later
"""Energy fitting, descriptor gradients and native network eligibility."""

import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel.fitting.ener_fitting import EnergyFittingNet as ReferenceFitting
from deepmd.execution.heads.ener_fitting import (
    EnergyFittingNet,
)
from deepmd.execution.kernels.dispatch import (
    backend_device_type,
)
from deepmd.execution.kernels.fitting.graph import (
    fitting_operator_arguments,
    op_available,
)
from deepmd.execution.runtime.cxx_op import (
    has_op,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)


def _fitting(
    inputs: int = 64,
    width: int = 48,
    depth: int = 3,
    activation: str = "tanh",
    *,
    resnet_dt: bool = False,
    numb_fparam: int = 0,
    precision: str = "float32",
) -> EnergyFittingNet:
    fit = EnergyFittingNet(
        ntypes=2,
        dim_descrpt=inputs,
        neuron=[width] * depth,
        resnet_dt=resnet_dt,
        activation_function=activation,
        numb_fparam=numb_fparam,
        precision=precision,
        mixed_types=True,
        seed=2,
    ).to(DEVICE)
    fit.bias_atom_e = torch.tensor([[1.5], [-2.5]], dtype=torch.float64, device=DEVICE)
    return fit.eval()


@pytest.mark.skipif(not op_available(), reason="Requires native graph fitting")
@pytest.mark.usefixtures("tf32_disabled")
@pytest.mark.parametrize(
    ("activation", "width", "depth"),
    [("tanh", 48, 3), ("silu", 64, 1), ("silu", 32, 3)],
)
def test_energy_and_descriptor_gradient(
    activation: str, width: int, depth: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check the selected operator and its autograd rule against the unfused MLP."""
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    fit = _fitting(width=width, depth=depth, activation=activation)
    generator = torch.Generator(device=DEVICE).manual_seed(5)
    x = torch.randn(
        37, 64, generator=generator, device=DEVICE, dtype=torch.float32
    ).requires_grad_()
    atype = torch.arange(37, device=DEVICE) % 2
    traced = make_fx(lambda x: fit.call_graph(x, atype)["energy"])(x)
    assert any(
        node.target == torch.ops.deepmd.graph_fitting.default
        for node in traced.graph.nodes
    )
    energy = traced(x)
    expected = ReferenceFitting.call_graph(fit, x, atype)["energy"]
    seed = torch.linspace(-1, 1, len(x), device=DEVICE, dtype=torch.float64)[:, None]
    (gradient,) = torch.autograd.grad(energy, x, seed)
    (reference,) = torch.autograd.grad(expected, x, seed)
    assert energy.dtype == torch.float64
    torch.testing.assert_close(energy, expected.double(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(gradient, reference, atol=1e-5, rtol=1e-5)


def test_unsupported_networks_reject_conversion() -> None:
    """Argument conversion must preserve all network terms and parameter precision."""
    for fit in (
        _fitting(resnet_dt=True),
        _fitting(numb_fparam=2),
        _fitting(inputs=32, width=64),
        _fitting(precision="float64"),
    ):
        with pytest.raises(ValueError, match="cannot reproduce"):
            fitting_operator_arguments(fit)


@pytest.mark.skipif(
    not is_nvidia(DEVICE) or not has_op("graph_fitting_route_rule", DEVICE),
    reason="Requires CUDA fitting routes",
)
@pytest.mark.parametrize(
    ("width", "activation", "inputs", "depth", "biased"),
    [
        (64, "tanh", 64, 1, False),
        (96, "silu", 70, 3, True),
        (192, "silu", 70, 8, True),
        (256, "tanh", 520, 3, True),
        (384, "tanh", 70, 8, True),
    ],
)
@torch.no_grad()
def test_joint_energy_gradient_matches_layer_kernels(
    width: int, activation: str, inputs: int, depth: int, biased: bool
) -> None:
    """Cover panel transitions and a short final tile with a nonuniform seed."""
    from deepmd.execution.kernels.fitting.gpu.nv.fitting_routes import (
        PER_LAYER,
    )

    fit = _fitting(inputs, width, depth, activation)
    network = fitting_operator_arguments(fit)
    empty = network.head_weight.new_empty(0)
    biases = network.biases if biased else [empty] * depth
    head_bias = network.head_bias if biased else empty
    weights = network.weights
    layers = (weights, biases, network.residuals, network.head_weight)
    generator = torch.Generator(device=DEVICE).manual_seed(11)
    sms = torch.cuda.get_device_properties(DEVICE).multi_processor_count
    # The 96-wide projection switches between 32- and 64-row panels. The
    # one-panel-per-SM boundary also separates latency and throughput routes.
    runs = (32 * sms - 1, 48 * sms + 17, 96 * sms + 17)
    fused = False
    for tile in runs:
        route = torch.ops.deepmd.graph_fitting_route_rule(
            weights, tile, network.activation
        )
        if route == PER_LAYER:
            continue
        fused = True
        nodes = tile + 37
        x = torch.randn(
            nodes, inputs, generator=generator, device=DEVICE, dtype=torch.float32
        )
        atype = torch.randint(0, 2, (nodes,), generator=generator, device=DEVICE)
        seed = torch.rand(
            nodes, generator=generator, device=DEVICE, dtype=torch.float64
        )
        args = (atype, *layers, head_bias, fit.bias_atom_e[:, 0], network.activation)
        energy, saved = torch.ops.deepmd.graph_fitting(x, *args)
        gradient = torch.ops.deepmd.graph_fitting_backward(
            seed[:, None], saved, *layers, network.activation
        )
        joint = torch.ops.deepmd.graph_fitting_energy_gradient(x, *args, seed, tile)
        torch.testing.assert_close(joint, energy, atol=0, rtol=0)
        torch.testing.assert_close(x, gradient, atol=0, rtol=0)
    if not fused:
        pytest.skip("The selected device serves this network with layer kernels")


@pytest.mark.skipif(
    backend_device_type() != "cpu" or not op_available(),
    reason="Requires the native CPU fitting operator",
)
def test_cpu_fitting_input_contract() -> None:
    """Check input shapes, type bounds, empty rows and tanh saturation."""
    network = fitting_operator_arguments(_fitting(inputs=24, width=32))
    descriptor = torch.full((4, 24), 1e8, dtype=torch.float32)
    atype = torch.arange(4) % 2
    bias = torch.zeros(2, dtype=torch.float64)

    def evaluate(
        x: torch.Tensor,
        types: torch.Tensor,
        offsets: torch.Tensor,
        hidden_bias: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.deepmd.graph_fitting(
            x,
            types,
            network.weights,
            network.biases if hidden_bias is None else hidden_bias,
            network.residuals,
            network.head_weight,
            network.head_bias,
            offsets,
            network.activation,
        )

    with pytest.raises(RuntimeError, match="atype must be contiguous CPU int64"):
        evaluate(descriptor, atype[:-1], bias)
    with pytest.raises(RuntimeError, match="bias_atom_e must be contiguous CPU fp64"):
        evaluate(descriptor, atype, bias.reshape(1, -1))
    for invalid in (-1, len(bias)):
        with pytest.raises(
            IndexError, match=r"atype values must satisfy 0 <= atype < 2"
        ):
            evaluate(descriptor[:1], torch.tensor([invalid]), bias)
    empty_energy, empty_saved = evaluate(descriptor[:0], atype[:0], bias)
    assert empty_energy.shape == (0, 1)
    assert empty_saved.numel() == 0
    descriptor[0, 0] = torch.nan
    energy, saved = evaluate(descriptor, atype, bias)
    assert torch.isnan(energy[0]).all() and torch.isfinite(energy[1:]).all()
    gradient = torch.ops.deepmd.graph_fitting_backward(
        torch.ones_like(energy),
        saved,
        network.weights,
        network.biases,
        network.residuals,
        network.head_weight,
        network.activation,
    )
    assert torch.isnan(gradient[0]).all() and torch.isfinite(gradient[1:]).all()

    # The first layer projects the input, while later layers have skips.
    values = torch.ones_like(descriptor)
    absent = [values.new_empty(0) for _ in network.weights]
    zero = [values.new_zeros(weight.shape[1]) for weight in network.weights]
    torch.testing.assert_close(
        evaluate(values, atype, bias, absent),
        evaluate(values, atype, bias, zero),
        atol=0,
        rtol=0,
    )
