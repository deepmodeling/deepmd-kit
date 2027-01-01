# SPDX-License-Identifier: LGPL-3.0-or-later
import pytest
import torch

from deepmd.execution.kernels.device.nv.launch import policy as dispatch
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.target import (
    is_nvidia,
)


def test_nvidia_target(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tracing on CPU respects the target vendor even when no GPU is visible."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.version, "cuda", "12.0")
    assert is_nvidia(torch.device("cuda:1"))
    assert not is_nvidia("cpu")
    monkeypatch.setattr(torch.version, "cuda", None)
    assert not is_nvidia("cuda")
    monkeypatch.setattr(torch.version, "hip", "6.0")
    assert not is_nvidia("cuda")


@pytest.mark.native_cpu_ci
def test_has_op_checks_device_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    from deepmd.execution.kernels.matching import registration as cxx_op

    with torch.library._scoped_library("device_probe", "DEF") as library:
        library.define("square(Tensor x) -> Tensor")
        library.impl("square", torch.square, "CPU")
        assert cxx_op.has_op("square", "cpu", namespace="device_probe")
        assert not cxx_op.has_op("square", "cuda", namespace="device_probe")
    assert not cxx_op.has_op("square", "cpu", namespace="device_probe")
    assert cxx_op.has_op("neighbor_search", "mps") is False
    monkeypatch.setattr(
        torch.ops.deepmd, "fake_py_fallback", lambda: None, raising=False
    )
    assert cxx_op.has_op("fake_py_fallback", "cpu") is False
    assert cxx_op.has_op("fake_py_fallback", "cuda") is False


def test_inference_settings(
    monkeypatch: pytest.MonkeyPatch, nvidia_target: torch.device
) -> None:
    """Validate only the effective kernel switches and allow an untiled run."""
    from deepmd.execution.kernels.device.nv.launch.policy import (
        use_cute_infer,
        use_cutile_infer,
    )
    from deepmd.execution.kernels.readout.fitting import (
        node_tile,
    )
    from deepmd.execution.runtime.target import (
        kernel_target,
    )

    for name, enabled in (
        ("DP_CUTE_INFER", use_cute_infer),
        ("DP_CUTILE_INFER", use_cutile_infer),
    ):
        monkeypatch.setenv(name, "nooo")
        with pytest.raises(ValueError, match=f"{name}.*nooo"):
            enabled()
        with kernel_target(nvidia_target, trace_levels={name: " OFF "}):
            assert not enabled()
        with kernel_target(torch.device("cpu")):
            assert not enabled()
    for value in ("-1", "small"):
        monkeypatch.setenv("DP_NODE_TILE", value)
        with pytest.raises(ValueError, match=f"DP_NODE_TILE.*{value}"):
            node_tile()
    monkeypatch.setenv("DP_NODE_TILE", "0")
    assert node_tile() == 0


@pytest.mark.usefixtures("kernel_device")
@pytest.mark.usefixtures("portable_baseline")
def test_triton_infer_level_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    """``DP_TRITON_INFER`` accepts levels 0..3 and rejects invalid values."""
    monkeypatch.setattr(env, "DEVICE", torch.device("cpu"))
    monkeypatch.delenv("DP_TRITON_INFER", raising=False)
    assert dispatch.triton_infer_level() == 0
    for raw, expected in (("0", 0), ("1", 1), ("2", 2), ("3", 3), (" 2 ", 2)):
        monkeypatch.setenv("DP_TRITON_INFER", raw)
        assert dispatch.triton_infer_level() == expected
    for raw in ("on", "off", "true", "false", "yes", "4", "-1"):
        monkeypatch.setenv("DP_TRITON_INFER", raw)
        with pytest.raises(ValueError):
            dispatch.triton_infer_level()


@pytest.mark.usefixtures("kernel_device")
@pytest.mark.usefixtures("portable_baseline")
def test_unavailable_triton_target(monkeypatch: pytest.MonkeyPatch) -> None:
    """A CUDA target without Triton uses neither training nor inference kernels."""
    monkeypatch.setenv("DP_TRITON_INFER", "2")
    monkeypatch.setenv("DP_TRITON_TRAIN", "1")
    monkeypatch.setattr(env, "DEVICE", torch.device("cuda"))
    monkeypatch.setattr(dispatch, "triton_available", lambda device: False)
    assert dispatch.triton_infer_level() == 0
    assert dispatch.triton_train_level() == 0
