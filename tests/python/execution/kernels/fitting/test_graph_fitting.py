# SPDX-License-Identifier: LGPL-3.0-or-later
"""Energy fitting, descriptor gradients and native network eligibility."""

import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel.fitting.heads.energy import (
    EnergyFittingNet,
)
from deepmd.execution.kernels.matching.registration import (
    has_op,
)
from deepmd.execution.kernels.readout.fitting import (
    ACT_CODES,
    FittingArguments,
    evaluate_fitting,
    fitting_energy_and_gradient,
    fitting_operator_arguments,
    op_available,
)
from deepmd.execution.runtime.target import (
    backend_device_type,
    is_nvidia,
    kernel_target,
)
from deepmd.tensors.device import (
    default_device,
)

pytestmark = pytest.mark.usefixtures("kernel_device")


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
    ).to(default_device())
    fit.bias_atom_e = torch.tensor(
        [[1.5], [-2.5]], dtype=torch.float64, device=default_device()
    )
    return fit.eval()


@pytest.mark.native_ci
@pytest.mark.skipif(not op_available(), reason="Requires native graph fitting")
@pytest.mark.usefixtures("tf32_disabled")
@pytest.mark.parametrize(
    ("activation", "width", "depth", "sliced"),
    [
        ("tanh", 48, 3, False),
        ("silu", 64, 1, False),
        ("silu", 32, 3, False),
        ("silu", 32, 3, True),
    ],
)
def test_energy_and_descriptor_gradient(
    activation: str,
    width: int,
    depth: int,
    sliced: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the selected operator and its autograd rule against the unfused MLP."""
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    fit = _fitting(width=width, depth=depth, activation=activation)
    generator = torch.Generator(device=default_device()).manual_seed(5)
    x = torch.randn(
        37, 64, generator=generator, device=default_device(), dtype=torch.float32
    ).requires_grad_()
    atype = torch.arange(37, device=default_device()) % 2
    if sliced:
        atype = atype.int().repeat_interleave(2)[::2]
        # ZeRO can bind contiguous parameters at arbitrary bucket offsets.
        with torch.no_grad():
            for parameter in fit.parameters():
                bucket = parameter.new_empty(parameter.numel() + 1)
                view = bucket[1:].view_as(parameter)
                parameter.set_(view.copy_(parameter))
    traced = make_fx(lambda x: evaluate_fitting(fit, x, atype)["energy"])(x)
    assert any(
        node.target == torch.ops.deepmd.graph_fitting.default
        for node in traced.graph.nodes
    )
    energy = traced(x)
    expected = fit.call_graph(x, atype.long())["energy"]
    seed = torch.linspace(-1, 1, len(x), device=default_device(), dtype=torch.float64)[
        :, None
    ]
    (gradient,) = torch.autograd.grad(energy, x, seed)
    (reference,) = torch.autograd.grad(expected, x, seed)
    assert energy.dtype == torch.float64
    torch.testing.assert_close(energy, expected.double(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(gradient, reference, atol=1e-5, rtol=1e-5)
    if sliced:
        joint, dx = fitting_energy_and_gradient(
            fitting_operator_arguments(fit),
            x.detach().clone(),
            atype,
            seed,
            fit.bias_atom_e[:, 0],
        )
        torch.testing.assert_close(joint, energy * seed)
        torch.testing.assert_close(dx, reference, atol=1e-5, rtol=1e-5)
        with pytest.raises(TypeError, match="atom types"):
            evaluate_fitting(fit, x, atype.float())


@pytest.mark.native_ci
@pytest.mark.skipif(not op_available(), reason="Requires native graph fitting")
def test_silu_negative_tail() -> None:
    """A small negative SiLU must survive the reduction over hidden channels."""
    x = torch.full((1, 1), -18.0, dtype=torch.float32, device=default_device())
    width = 256
    empty = x.new_empty(0)
    layers = ([x.new_ones(1, width)], [empty], [0], x.new_ones(width))
    types = torch.zeros(1, dtype=torch.long, device=default_device())
    bias = x.new_zeros(1, dtype=torch.float64)
    args = (types, *layers, empty, bias, ACT_CODES["silu"])
    ref = x.double().requires_grad_()
    expected = width * torch.nn.functional.silu(ref)
    (gradient,) = torch.autograd.grad(expected.sum(), ref)
    seed = torch.ones_like(expected)
    energy, saved = torch.ops.deepmd.graph_fitting(x, *args)
    dx = torch.ops.deepmd.graph_fitting_backward(
        seed, saved, *layers, ACT_CODES["silu"]
    )
    joint = torch.ops.deepmd.graph_fitting_energy_gradient(x, *args, seed, 0)
    for output, target in (
        (energy, expected),
        (joint, expected),
        (dx, gradient),
        (x, gradient),
    ):
        torch.testing.assert_close(output.double(), target, atol=1e-9, rtol=1e-5)


def test_swiglu_requires_linear_projections(nvidia_target: torch.device) -> None:
    from deepmd.dpmodel.fitting.heads.dpa4_energy import (
        SeZMEnergyFittingNet,
    )

    fit = SeZMEnergyFittingNet(
        ntypes=2,
        dim_descrpt=8,
        neuron=[32, 32],
        precision="float32",
        mixed_types=True,
        seed=5,
    )
    with pytest.raises(ValueError, match="NVIDIA"):
        fitting_operator_arguments(fit)
    with kernel_target(nvidia_target):
        fitting_operator_arguments(fit)
        fit.nets[0].hidden_layers[1].activation_function = "tanh"
        with pytest.raises(ValueError, match="projections must be linear"):
            fitting_operator_arguments(fit)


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


@pytest.mark.cuda_ci
@pytest.mark.skipif(
    not is_nvidia(default_device())
    or not has_op("graph_fitting_route_rule", default_device()),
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
    from tools.kernels.fitting_routes import (
        PER_LAYER,
    )

    fit = _fitting(inputs, width, depth, activation)
    network = fitting_operator_arguments(fit)
    sms = torch.cuda.get_device_properties(default_device()).multi_processor_count
    # The 96-wide projection switches between 32- and 64-row panels. The
    # one-panel-per-SM boundary also separates latency and throughput routes.
    runs = ((32 * sms - 1, 1), (48 * sms + 17, 17), (96 * sms + 17, 31))
    fused = False
    for tile, tail in runs:
        route = torch.ops.deepmd.graph_fitting_route_rule(
            network.weights, tile, network.activation
        )
        if route != PER_LAYER:
            fused = True
            _check_joint(network, fit.bias_atom_e[:, 0], tile, tail, biased=biased)
    if not fused:
        pytest.skip("The selected device serves this network with layer kernels")


def _check_joint(
    network: FittingArguments,
    bias: torch.Tensor,
    tile: int,
    tail: int,
    *,
    biased: bool,
) -> None:
    nodes = 2 * tile + tail
    inputs = network.weights[0].shape[0]
    empty = network.head_weight.new_empty(0)
    biases = network.biases if biased else [empty] * len(network.weights)
    head_bias = network.head_bias if biased else empty
    weights = network.weights
    layers = (weights, biases, network.residuals, network.head_weight)
    generator = torch.Generator(device=default_device()).manual_seed(11)
    x = torch.randn(
        nodes, inputs, generator=generator, device=default_device(), dtype=torch.float32
    )
    # A period of three distinguishes the CPU tiles starting at rows 0, 4 and 8.
    atype = (torch.arange(nodes, device=default_device()) % 3 == 0).long()
    seed = torch.rand(
        nodes, generator=generator, device=default_device(), dtype=torch.float64
    )
    args = (atype, *layers, head_bias, bias, network.activation)
    energy, saved = torch.ops.deepmd.graph_fitting(x, *args)
    gradient = torch.ops.deepmd.graph_fitting_backward(
        seed[:, None], saved, *layers, network.activation
    )
    joint = torch.ops.deepmd.graph_fitting_energy_gradient(x, *args, seed, tile)
    tolerance = 1e-6 if x.device.type == "cpu" else 0.0
    torch.testing.assert_close(joint, energy, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(x, gradient, atol=tolerance, rtol=tolerance)


@pytest.mark.native_cpu_ci
@pytest.mark.skipif(
    backend_device_type() != "cpu" or not op_available(),
    reason="Requires the native CPU fitting operator",
)
def test_cpu_fitting_input_contract() -> None:
    """Check input shapes, type bounds, empty rows and tanh saturation."""
    fit = _fitting(inputs=24, width=32)
    network = fitting_operator_arguments(fit)
    _check_joint(network, fit.bias_atom_e[:, 0], 4, 3, biased=True)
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
    network.weights[0] = network.weights[0][:16]
    network.residuals[0] = 1
    with pytest.raises(RuntimeError, match="width-doubling residual"):
        evaluate(values[:, :16].contiguous(), atype, bias)


@pytest.mark.native_ci
@pytest.mark.skipif(not op_available(), reason="Requires native graph fitting")
def test_empty_joint_fitting_contract() -> None:
    """A zero-row run still binds the layer chain and one seed per row."""
    fit = _fitting(inputs=24, width=32, depth=1)
    net = fitting_operator_arguments(fit)
    x = net.head_weight.new_empty(0, 16)
    types = x.new_empty(0, dtype=torch.long)
    bias = fit.bias_atom_e[:, 0]

    def joint(seed: torch.Tensor, residual: int) -> torch.Tensor:
        return torch.ops.deepmd.graph_fitting_energy_gradient(
            x,
            types,
            [net.weights[0][:16]],
            net.biases,
            [residual],
            net.head_weight,
            net.head_bias,
            bias,
            net.activation,
            seed,
            0,
        )

    assert joint(bias[:0], 0).shape == (0, 1)
    with pytest.raises(RuntimeError, match="seed"):
        joint(bias[:1], 0)
    with pytest.raises(RuntimeError, match="width-doubling residual"):
        joint(bias[:0], 1)
