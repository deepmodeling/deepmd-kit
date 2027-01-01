# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared DPA4 kernel inputs and eager dispatch checks."""

from typing import (
    Any,
)

import pytest
import torch

from deepmd.execution.descriptors.dpa4 import (
    DescrptDPA4,
)

KERNEL_LEVELS = (
    "DP_AMP_INFER",
    "DP_CUDA_INFER",
    "DP_TRITON_INFER",
    "DP_CUTILE_INFER",
    "DP_CUTE_INFER",
    "DP_CUDA_TRAIN",
    "DP_TRITON_TRAIN",
)


def disable_kernel_levels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disable accelerated kernels for the reference evaluation."""
    for name in KERNEL_LEVELS:
        monkeypatch.setenv(name, "0")


portable_baseline = pytest.fixture(name="portable_baseline")(disable_kernel_levels)


def kernel_descriptor(
    ntypes: int,
    sel: list[int],
    rcut: float,
    precision: str = "float32",
    **overrides: Any,
) -> DescrptDPA4:
    """Build a small DPA4 descriptor in the deployed layout."""
    options = {
        "ntypes": ntypes,
        "sel": sel,
        "rcut": rcut,
        "channels": 32,
        "n_radial": 8,
        "lmax": 2,
        "mmax": 1,
        "n_blocks": 2,
        "mixing_layers": 3,
        "radial_so2_mode": "degree_channel",
        "radial_so2_rank": 1,
        "n_atten_head": 1,
        "grid_branch": [1, 1, 1],
        "s2_activation": [False, True],
        "random_gamma": False,
        "precision": precision,
        "seed": 7,
    }
    return DescrptDPA4(**{**options, **overrides})


def trace_so2(
    monkeypatch: pytest.MonkeyPatch, descriptor: DescrptDPA4
) -> dict[str, set[int]]:
    """Record the blocks in which each SO(2) operator completes a forward pass."""
    calls: dict[str, set[int]] = {}

    class TracedKernel:
        """Delegate kernel attributes without retaining tensor arguments."""

        def __init__(self, index: int, name: str, kernel: Any) -> None:
            self.index = index
            self.name = name
            self.kernel = kernel

        def __getattr__(self, name: str) -> Any:
            return getattr(self.kernel, name)

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            result = self.kernel(*args, **kwargs)
            calls.setdefault(self.name, set()).add(self.index)
            return result

    for index, block in enumerate(descriptor.blocks):
        convolution = block.so2_conv
        for name in (
            "_cuda_conv_fn",
            "_cuda_value_train",
            "_flash_atten_fn",
            "_flash_atten_train_fn",
            "_segment_softmax_fn",
            "_triton_value_path",
            "_cutile_value_path",
        ):
            kernel = getattr(convolution, name)
            if kernel is not None:
                monkeypatch.setattr(
                    convolution, name, TracedKernel(index, name, kernel)
                )
    return calls


def parameter_gradients(module: torch.nn.Module) -> dict[str, torch.Tensor | None]:
    """Snapshot every gradient, including parameters outside the loss graph."""
    return {
        name: None if param.grad is None else param.grad.detach().clone()
        for name, param in module.named_parameters()
    }


def assert_gradients_close(
    expected: dict[str, torch.Tensor | None],
    actual: dict[str, torch.Tensor | None],
    *,
    rtol: float,
    atol: float,
) -> None:
    assert expected.keys() == actual.keys()
    for name, gradient in expected.items():
        assert (gradient is None) == (actual[name] is None), name
        if gradient is not None:
            torch.testing.assert_close(
                actual[name], gradient, rtol=rtol, atol=atol, msg=name
            )
