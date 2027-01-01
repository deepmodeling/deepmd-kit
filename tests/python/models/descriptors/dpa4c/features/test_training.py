# SPDX-License-Identifier: LGPL-3.0-or-later
"""Parameter roles, force training, precision and graph capture."""

import dataclasses
from typing import (
    Any,
)

import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from deepmd.execution.runtime.precision import (
    _autocast_dtype,
    evaluation_amp,
    precision_scope,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.optimizer.hybrid_muon import (
    parameter_roles,
)
from tests.python.models.descriptors.dpa4c.features.descriptor_inputs import (
    CLAMP,
    CONFIG,
    active_descriptor,
    build_graph,
    dense_inputs,
    evaluate,
    tensor_cluster,
)

BASIS_CONFIG = {
    **CONFIG,
    "n_radial": 8,
    "precision": "float32",
    "type_map": ["O", "H"],
}

# The ordered-pair and angular paths vary with radial modes and degree.
# Two blocks exercise a clamped transition with unequal cutoffs. Three
# blocks exercise repeated transport with a uniform cutoff.
RADIAL = {"channels": 16, "lmax": 3, "radial_modes": 3}
STRUCTURES = [
    pytest.param({"channels": 16, "lmax": 2, "radial_modes": 0}, id="l2"),
    pytest.param({"channels": 32, "lmax": 4, "radial_modes": 0}, id="l4"),
    pytest.param(
        {**RADIAL, **CLAMP, "rcut": [3.0, 2.5], "n_blocks": 2}, id="duo-clamped"
    ),
    pytest.param({**RADIAL, "n_blocks": 3}, id="three-blocks"),
]


def test_fixed_basis_types_freeze_the_basis() -> None:
    """``/fix`` basis types keep the DPA4C basis parameters out of training."""
    for family in ("bessel", "gaussian"):
        fixed = DescrptDPA4C(**BASIS_CONFIG, basis_type=f"{family}/fix")
        assert fixed.radial_basis.basis_family == family
        assert not fixed.radial_basis.adam_freqs.requires_grad
        frozen = [name for name, p in fixed.named_parameters() if not p.requires_grad]
        assert frozen == ["radial_basis.adam_freqs"]
        assert fixed.serialize()["basis_type"] == f"{family}/fix"


def test_first_radial_layer_uses_adamw() -> None:
    """The descriptor routes the layer that reads the radial basis to AdamW.

    The attention of a multi-block descriptor stays on the default route.
    """
    descriptor = DescrptDPA4C(
        **{**BASIS_CONFIG, "rcut": [3.0, 2.5]}, n_blocks=2, radial_modes=2
    )
    roles = zip(descriptor.parameters(), parameter_roles(descriptor), strict=True)
    assert {p for p, role in roles if role == "adamw"} == {
        descriptor.radial_embedding.layers[0].w
    }


def test_float16_padding_preserves_edge_geometry_and_gradients() -> None:
    """Guard edges and zero-displacement slots leave physical bonds unchanged."""
    descriptor = active_descriptor(precision="float16", channels=8)
    coord, atype = tensor_cluster()
    coord = coord[:, :2].requires_grad_()
    atype = atype[:, :2]
    nlist = atype.new_tensor([[[1], [0]]])
    reference = descriptor(coord, atype, nlist)[0]
    padded = descriptor(coord, atype, torch.nn.functional.pad(nlist, (0, 1), value=-1))[
        0
    ]
    torch.testing.assert_close(padded, reference)
    (force,) = torch.autograd.grad(padded.sum(), coord)
    (expected,) = torch.autograd.grad(reference.sum(), coord)
    assert torch.count_nonzero(expected)
    torch.testing.assert_close(force, expected)


def test_soft_saturation_preserves_float16_values_and_derivatives() -> None:
    from deepmd.dpmodel.descriptor.dpa4c.network.attention import (
        soft_saturate,
    )

    value = torch.tensor(
        [-65504.0, -600.0, -2.0, -1.0, 0.0, 1.0, 2.0, 600.0, 65504.0],
        dtype=torch.float16,
        device=default_device(),
        requires_grad=True,
    )
    reference = value.detach().double().requires_grad_(True)
    expected = reference / torch.sqrt(1.0 + (reference / 2.0) ** 2)
    (expected_first,) = torch.autograd.grad(
        expected.sum(), reference, create_graph=True
    )
    (expected_second,) = torch.autograd.grad(expected_first.sum(), reference)
    result = soft_saturate(value, 2.0)
    (first,) = torch.autograd.grad(result.sum(), value, create_graph=True)
    (second,) = torch.autograd.grad(first.sum(), value)
    for actual, target in zip(
        (result, first, second),
        (expected, expected_first, expected_second),
        strict=True,
    ):
        torch.testing.assert_close(
            actual, target.to(torch.float16), rtol=3e-3, atol=5e-4
        )


@pytest.mark.parametrize(
    "structure", [*STRUCTURES, pytest.param({**RADIAL, **CLAMP}, id="single-clamped")]
)
def test_feature_and_force_losses_reach_the_parameters(
    structure: dict[str, Any],
) -> None:
    """The same graph supports feature training and differentiation through forces."""
    descriptor = active_descriptor(**structure).eval()
    coord, atype = tensor_cluster()
    coord.requires_grad_(True)
    coord_ext, atype_ext, mapping, nlist = dense_inputs(descriptor, coord, atype)
    result = descriptor(coord_ext, atype_ext, nlist, mapping=mapping)[0]
    # A feature loss reaches every parameter directly. A force loss reaches
    # those same parameters through a coordinate derivative.
    parameters = dict(descriptor.named_parameters())
    gradients = torch.autograd.grad(
        result.square().mean(), tuple(parameters.values()), retain_graph=True
    )
    for name, gradient in zip(parameters, gradients, strict=True):
        assert torch.isfinite(gradient).all(), name
    # A linear readout fixes the feature cotangent across weight perturbations
    # even when the interface rounds the descriptor output to float32.
    (force_gradient,) = torch.autograd.grad(result.sum(), coord, create_graph=True)
    assert torch.count_nonzero(force_gradient)
    for index, block in enumerate(descriptor.attentions):
        name = f"attentions.{index}.adam_field_gain"
        assert name in parameters
        assert parameters[name] is block.adam_field_gain
        assert parameters[name].requires_grad
    derivatives = torch.autograd.grad(
        force_gradient.square().mean(), tuple(parameters.values())
    )
    force_gradients = dict(zip(parameters, derivatives, strict=True))
    for name, gradient in force_gradients.items():
        assert torch.isfinite(gradient).all(), name

    if descriptor.n_blocks == 2:
        name = "attentions.0.adam_field_gain"
        gain = parameters[name]
        analytic = force_gradients[name][0, 0]
        assert analytic.abs() > 1e-5

        def force_loss(shift: float) -> torch.Tensor:
            shifted = gain.detach().clone()
            shifted[0, 0] += shift
            values = torch.func.functional_call(
                descriptor,
                {name: shifted},
                (coord_ext, atype_ext, nlist),
                {"mapping": mapping},
            )[0]
            (gradient,) = torch.autograd.grad(values.sum(), coord)
            return gradient.square().mean()

        for step in (1e-4, 1e-5):
            estimate = (force_loss(step) - force_loss(-step)) / (2 * step)
            torch.testing.assert_close(analytic, estimate, atol=1e-7, rtol=1e-7)


@pytest.mark.parametrize("structure", STRUCTURES)
def test_torch_export_matches_eager(structure: dict[str, Any]) -> None:
    descriptor = active_descriptor(**structure).eval()
    coord_ext, atype_ext, mapping, nlist = dense_inputs(descriptor, *tensor_cluster())
    exported = torch.export.export(
        descriptor,
        (coord_ext, atype_ext, nlist),
        kwargs={"mapping": mapping},
        strict=False,
    )
    torch.testing.assert_close(
        exported.module()(coord_ext, atype_ext, nlist, mapping=mapping)[0],
        descriptor(coord_ext, atype_ext, nlist, mapping=mapping)[0],
    )


def test_coordinate_gradient_matches_finite_difference() -> None:
    descriptor = active_descriptor()
    coord, atype = tensor_cluster()
    coord.requires_grad_(True)
    output = evaluate(descriptor, coord, atype)
    cotangent = torch.linspace(
        -0.8,
        1.1,
        output.numel(),
        dtype=output.dtype,
        device=output.device,
    ).reshape_as(output)
    (gradient,) = torch.autograd.grad((output * cotangent).sum(), coord)

    epsilon = 1e-6
    # Each frame perturbs one Cartesian coordinate of the same cluster.
    steps = torch.eye(coord.numel(), device=coord.device, dtype=coord.dtype) * epsilon
    delta = steps.reshape(-1, *coord.shape[1:])
    probes = torch.cat((coord.detach() + delta, coord.detach() - delta))
    # Difference the unrounded graph output with the same readout weights.
    graph, types = build_graph(descriptor, probes, atype.expand(len(probes), -1))
    perturbed = descriptor.call_graph(graph, types).invariant
    values = (perturbed.reshape(len(probes), *output.shape[1:]) * cotangent).sum(
        dim=(1, 2)
    )
    plus, minus = values.chunk(2)
    finite_difference = ((plus - minus) / (2 * epsilon)).reshape_as(coord)
    torch.testing.assert_close(
        gradient,
        finite_difference,
        atol=3e-8,
        rtol=3e-8,
    )


@pytest.mark.cuda_ci
@pytest.mark.skipif(
    default_device().type != "cuda",
    reason="autocast only engages on CUDA",
)
@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize(("amp_infer", "train_amp"), [(False, True), (True, False)])
@pytest.mark.parametrize("magnetic", [False, True])
def test_amp_spans_the_edge_stage_and_stops_at_its_boundary(
    train_amp: bool,
    magnetic: bool,
    amp_infer: bool,
    training: bool,
) -> None:
    """Training and evaluation choose autocast independently.

    The radial trunk and its mode head use autocast only without spin.
    The resulting edge features always leave the stage in single precision.
    """
    descriptor = active_descriptor(
        channels=32,
        radial_modes=4,
        precision="float32",
        use_spin=[True, False] if magnetic else None,
    )
    descriptor.train(training)
    graph, atype_local = build_graph(descriptor, *tensor_cluster())
    graph = dataclasses.replace(
        graph,
        edge_vec=graph.edge_vec.to(torch.float32),
    )

    spin = None
    if magnetic:
        moments = torch.ones((atype_local.numel(), 3), device=default_device())
        spin = descriptor.spin.conditioned_spin(moments, atype_local)
    layers = [*descriptor.radial_embedding.layers, descriptor.radial_mode_head]
    observed: dict[torch.nn.Module, list[torch.dtype]] = {layer: [] for layer in layers}

    def record(module: torch.nn.Module, args: tuple, output: torch.Tensor) -> None:
        observed[module].append(output.dtype)

    handles = [layer.register_forward_hook(record) for layer in layers]
    try:
        with (
            precision_scope(torch.bfloat16 if train_amp else None),
            evaluation_amp(amp_infer),
        ):
            features = descriptor.build_edge_features(
                graph,
                atype_local,
                descriptor.pair_film.pair_latent(descriptor.type_embedding()),
                conditioned_spin=spin,
                dtype=_autocast_dtype(descriptor.training),
            )
    finally:
        for handle in handles:
            handle.remove()

    active = (train_amp if training else amp_infer) and not magnetic
    expected = torch.bfloat16 if active else torch.float32
    for layer, dtypes in observed.items():
        assert dtypes and set(dtypes) == {expected}, layer
    for feature in features:
        if feature is not None:
            assert feature.dtype == torch.float32
            assert torch.isfinite(feature).all()
