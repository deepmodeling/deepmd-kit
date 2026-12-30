# SPDX-License-Identifier: LGPL-3.0-or-later
"""Eager CPU models for vacuum reference and export checks."""

import copy

import pytest
import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.runtime import (
    env,
)

from ...cases.models.vacuum_reference import (
    CONFIG,
    PRESET,
)
from .dpa4_kernels import (
    disable_kernel_levels,
)


def reference_model(
    monkeypatch: pytest.MonkeyPatch,
    numb_fparam: int = 0,
    numb_aparam: int = 0,
    vacuum_ref: bool = True,
) -> torch.nn.Module:
    monkeypatch.setattr(env, "DEVICE", torch.device("cpu"))
    disable_kernel_levels(monkeypatch)
    monkeypatch.setenv("DP_AMP_INFER", "0")
    config = copy.deepcopy(CONFIG)
    config["descriptor"].update(precision="float32")
    config["fitting_net"].update(
        precision="float32",
        vacuum_ref=vacuum_ref,
        numb_fparam=numb_fparam,
        numb_aparam=numb_aparam,
    )
    config["preset_out_bias"] = PRESET
    return get_model(config).eval()
