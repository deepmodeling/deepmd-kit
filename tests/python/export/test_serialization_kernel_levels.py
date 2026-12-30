# SPDX-License-Identifier: LGPL-3.0-or-later
"""Kernel selection and weight preparation for deployment."""

import os
from unittest import (
    mock,
)

import pytest
import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.records import (
    serialize_model,
)
from deepmd.execution.kernels.dispatch import (
    kernel_setting,
)
from deepmd.export import (
    snapshot,
)

_INFER_LEVELS = (
    "DP_TRITON_INFER",
    "DP_CUDA_INFER",
    "DP_CUTILE_INFER",
    "DP_CUTE_INFER",
)


@pytest.mark.parametrize(
    ("suffix", "kind", "cuda", "triton", "expected"),
    [
        ("pt2", "dpa4", None, None, ("2", "2", "0", "0")),
        ("pt2", "SeZM", "1", None, ("2", "1", "0", "0")),
        ("pte", "dpa4", "0", None, ("0", "2", "0", "0")),
        ("pt2", "dpa4c", "1", None, ("0", "2", "0", "0")),
        ("pte", "se_e2_a", None, None, ("0", "0", "0", "0")),
        ("pt2", "dpa4", "0", "0", ("0", "0", "0", "0")),
        ("pt2", "dpa4c", "0", "0", ("0", "2", "0", "0")),
    ],
)
def test_export_kernel_levels(
    monkeypatch: pytest.MonkeyPatch,
    nvidia_target: torch.device,
    suffix: str,
    kind: str,
    cuda: str | None,
    triton: str | None,
    expected: tuple[str, ...],
) -> None:
    """The model constructor and trace see identical target kernel levels."""
    from ...cases.models.water_model import (
        _config,
    )

    explicit = (triton, cuda, None, None)
    for name, level in zip(_INFER_LEVELS, explicit, strict=True):
        if level is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, level)
    model = get_model(_config("dpa4" if kind == "SeZM" else kind))
    record = serialize_model(model, None)
    if kind in ("dpa4", "SeZM"):
        record["model"]["descriptor"]["type"] = kind
    deserialize = snapshot.deserialize_export_model

    def restore(data: dict) -> torch.nn.Module:
        assert tuple(kernel_setting(name) for name in _INFER_LEVELS) == expected
        return deserialize(data)

    monkeypatch.setattr(snapshot, "deserialize_export_model", restore)
    export = snapshot.resolve_export(
        f"model.{suffix}",
        record,
        "graph",
        device=nvidia_target,
    )
    with export.kernel_policy():
        assert tuple(kernel_setting(name) for name in _INFER_LEVELS) == expected
    assert tuple(os.environ.get(name) for name in _INFER_LEVELS) == explicit


@pytest.mark.parametrize("path", ["triton", "unbound", "cuda", "se_e2_a"])
def test_prepare_bound_value_path_weights(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """Only a bound Triton value path with no CUDA convolution packs weights."""
    from ...cases.models.water_model import (
        _config,
    )

    cpu = torch.device("cpu")
    kind = "se_e2_a" if path == "se_e2_a" else "dpa4"
    model = get_model(_config(kind))
    export = snapshot.resolve_export(
        "model.pte", serialize_model(model, None), "graph", device=cpu
    )
    provider = mock.Mock(spec=["prepare_inference_weights"])

    def tune(model: torch.nn.Module, target: torch.device, lower_kind: str) -> None:
        descriptor = model.get_descriptor()
        layer = descriptor if kind == "se_e2_a" else descriptor.blocks[0].so2_conv
        monkeypatch.setattr(
            layer,
            "_triton_value_path",
            None if path == "unbound" else provider,
            raising=False,
        )
        if kind == "dpa4":
            monkeypatch.setattr(
                layer, "_cuda_conv_fn", object() if path == "cuda" else None
            )

    monkeypatch.setattr("deepmd.execution.kernels.launch.autotune.run_autotune", tune)
    with export.kernel_policy():
        snapshot.prepare_model(export, do_atomic_virial=True, with_comm=False)
    if path == "triton":
        provider.prepare_inference_weights.assert_called_once_with()
    else:
        provider.prepare_inference_weights.assert_not_called()


@pytest.mark.parametrize(
    ("target", "cuda", "hip", "expected"),
    [
        ("cpu", "12.0", None, ("0", "0", "0", "0")),
        ("cuda", None, "6.0", ("0", "0", "0", "0")),
        ("cuda", "12.0", None, ("3", "0", "0", "0")),
    ],
)
def test_dpa4_export_kernel_target(
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    cuda: str | None,
    hip: str | None,
    expected: tuple[str, ...],
) -> None:
    """Honor explicit levels only for kernels compatible with the deployment."""
    monkeypatch.setattr(torch.version, "cuda", cuda)
    monkeypatch.setattr(torch.version, "hip", hip)
    explicit = ("3", "0", "1", "1")
    for name, value in zip(_INFER_LEVELS, explicit, strict=True):
        monkeypatch.setenv(name, value)

    device = torch.device(target)
    levels = snapshot.kernel_levels(dpa4=True, aoti=True, bounded=False, device=device)
    with snapshot._kernel_levels(levels, device):
        assert tuple(kernel_setting(name) for name in _INFER_LEVELS) == expected
    assert tuple(os.environ[name] for name in _INFER_LEVELS) == explicit
