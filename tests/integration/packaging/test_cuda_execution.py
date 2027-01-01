# SPDX-License-Identifier: LGPL-3.0-or-later
"""Verify CUDA execution and force training in an installed NVIDIA wheel."""

from collections.abc import (
    Iterator,
)
from contextlib import (
    contextmanager,
)

import pytest
import torch
from torch.profiler import (
    ProfilerActivity,
    profile,
)

from deepmd.dpmodel import (
    build,
)
from deepmd.execution.programs.graph import (
    forward_graph,
)

from ...cases.models.dpa4 import (
    dpa4_model_config,
    four_atom_spin_inputs,
)
from ...python.support.dpa4_kernels import (
    disable_kernel_levels,
    parameter_gradients,
)
from ...python.support.dpa4_parity import (
    perturb_parameters,
)


@contextmanager
def _check_launches(enabled: bool, operators: dict[str, str]) -> Iterator[None]:
    """Associate each dispatcher call with its own device kernel."""
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        yield

    device = torch.cuda.current_device()
    launched = set()
    for event in trace.events():
        if event.name not in operators:
            continue
        assert enabled, f"{event.name} executed with CUDA specialization disabled"
        # PyTorch may attach a launch to the registered autograd function
        # immediately inside the dispatcher event.
        kernels = [
            kernel.name
            for call in (event, *event.cpu_children)
            for kernel in call.kernels
            if kernel.device == device
        ]
        assert any(operators[event.name] in name for name in kernels), (
            event.name,
            kernels,
        )
        launched.add(event.name)
    if enabled:
        missing = operators.keys() - launched
        assert not missing, f"Missing CUDA launches for {sorted(missing)}"


def _force_step(
    model: torch.nn.Module, coord: torch.Tensor, types: torch.Tensor, enabled: bool
) -> dict[str, torch.Tensor]:
    """Fit a harmonic force field and predict a second geometry after the update."""
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, eps=1e-3)
    next_coord = coord * 0.9
    previous_force = (
        forward_graph(model.eval(), next_coord, types)["force"].detach().clone()
    )
    with _check_launches(
        enabled,
        {
            "deepmd::sezm_so2_value_fwd": "so2_value_fwd_kernel",
            "deepmd::sezm_so2_value_bwd": "rotate_mix_bwd_kernel",
        },
    ):
        output = forward_graph(model.train(), coord, types)
    assert output["force"].abs().max() > 0
    loss = (output["force"] + coord).square().mean()
    assert torch.isfinite(loss) and loss > 0
    with _check_launches(
        enabled, {"deepmd::sezm_so2_value_bwd2": "rotate_mix_bwd2_kernel"}
    ):
        loss.backward()

    weight = model.atomic_model.descriptor.blocks[0].so2_conv.so2_linears[0].weight_m0
    assert weight.dtype == torch.float32 and weight.is_cuda
    before = weight.detach().clone()
    optimizer.step()
    assert not torch.equal(weight, before)
    with _check_launches(
        enabled,
        {
            "deepmd::dpa4_zonal_scatter": "zonal_scatter_fwd_kernel",
            "deepmd::dpa4_zonal_scatter_backward": "zonal_scatter_bwd_kernel",
        },
    ):
        prediction = forward_graph(model.eval(), next_coord, types)
    assert not torch.allclose(prediction["force"], previous_force)
    return {
        f"{stage}/{name}": values[name].detach()
        for stage, values in (("train", output), ("predict", prediction))
        for name in ("energy", "force", "virial")
    }


@pytest.mark.cuda_default_ci
@pytest.mark.usefixtures("tf32_disabled")
def test_cuda_force_training_and_prediction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both levels of force differentiation must agree with unfused PyTorch."""
    config = dpa4_model_config()
    config["descriptor"].update(
        channels=32,
        lmax=1,
        n_blocks=1,
        mixing_layers=2,
        radial_so2_mode="degree_channel",
        radial_so2_rank=1,
        random_gamma=False,
        precision="float32",
    )
    config["fitting_net"]["precision"] = "float32"
    positions, types, _, _ = four_atom_spin_inputs()
    coord = torch.as_tensor(positions, dtype=torch.float32, device="cuda")
    atype = torch.as_tensor(types, device="cuda")

    disable_kernel_levels(monkeypatch)
    reference = build(config).cuda()
    # Activate the initially zero residual projections before copying weights.
    perturb_parameters(reference, seed=541)
    initial = {name: value.clone() for name, value in reference.state_dict().items()}
    expected = _force_step(reference, coord, atype, enabled=False)

    monkeypatch.setenv("DP_CUDA_TRAIN", "1")
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    accelerated = build(config).cuda()
    accelerated.load_state_dict(initial)
    actual = _force_step(accelerated, coord, atype, enabled=True)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(
        parameter_gradients(accelerated),
        parameter_gradients(reference),
        atol=4e-5,
        rtol=5e-4,
    )
    torch.testing.assert_close(
        dict(accelerated.named_parameters()),
        dict(reference.named_parameters()),
        atol=2e-6,
        rtol=2e-5,
    )
