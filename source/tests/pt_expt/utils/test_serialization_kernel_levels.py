# SPDX-License-Identifier: LGPL-3.0-or-later
"""Kernel-level selection for pt_expt serialization."""

import json
import os
import sys
import zipfile
from pathlib import (
    Path,
)
from types import (
    ModuleType,
)
from unittest import (
    mock,
)

import pytest
import torch

from deepmd.pt_expt.utils import (
    serialization,
)

_INFER_LEVELS = (
    "DP_TRITON_INFER",
    "DP_CUDA_INFER",
    "DP_CUTILE_INFER",
    "DP_CUTE_INFER",
)


def _clear_infer_levels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove inherited accelerator policy from an environment-sensitive test."""
    for name in _INFER_LEVELS:
        monkeypatch.delenv(name, raising=False)


def _capture_pt2_levels(monkeypatch, data, *, lower_kind="nlist"):
    captured = {}

    def capture(*args, **kwargs):
        captured["triton"] = os.environ.get("DP_TRITON_INFER")
        captured["cuda"] = os.environ.get("DP_CUDA_INFER")
        captured["cutile"] = os.environ.get("DP_CUTILE_INFER")
        captured["cute"] = os.environ.get("DP_CUTE_INFER")

    monkeypatch.setattr(serialization, "_deserialize_to_file_pt2", capture)
    serialization.deserialize_to_file("model.pt2", data, lower_kind=lower_kind)
    return captured


def test_dpa4_uses_freeze_defaults_and_restores_environment(monkeypatch) -> None:
    _clear_infer_levels(monkeypatch)

    captured = _capture_pt2_levels(
        monkeypatch,
        {
            "model": {
                "@class": "Model",
                "type": "standard",
                "descriptor": {"@class": "Descriptor", "type": "SeZM"},
            }
        },
    )

    assert captured == {
        "triton": "2",
        "cuda": "2",
        "cutile": "0",
        "cute": "0",
    }
    assert "DP_TRITON_INFER" not in os.environ
    assert "DP_CUDA_INFER" not in os.environ
    assert "DP_CUTILE_INFER" not in os.environ
    assert "DP_CUTE_INFER" not in os.environ


def test_dpa4_explicit_triton_cuda_levels_win(monkeypatch) -> None:
    monkeypatch.setenv("DP_TRITON_INFER", "3")
    monkeypatch.setenv("DP_CUDA_INFER", "0")
    monkeypatch.setenv("DP_CUTILE_INFER", "1")
    monkeypatch.setenv("DP_CUTE_INFER", "1")

    captured = _capture_pt2_levels(
        monkeypatch,
        {"model": {"type": "dpa4"}},
    )

    assert captured == {
        "triton": "3",
        "cuda": "0",
        "cutile": "0",
        "cute": "0",
    }
    assert os.environ["DP_TRITON_INFER"] == "3"
    assert os.environ["DP_CUDA_INFER"] == "0"
    assert os.environ["DP_CUTILE_INFER"] == "1"
    assert os.environ["DP_CUTE_INFER"] == "1"


def test_dpa4_pte_does_not_apply_pt2_kernel_defaults(monkeypatch) -> None:
    _clear_infer_levels(monkeypatch)
    captured = {}

    def capture(*args, **kwargs):
        captured["triton"] = os.environ.get("DP_TRITON_INFER")
        captured["cuda"] = os.environ.get("DP_CUDA_INFER")
        captured["cutile"] = os.environ.get("DP_CUTILE_INFER")
        captured["cute"] = os.environ.get("DP_CUTE_INFER")

    monkeypatch.setattr(serialization, "_deserialize_to_file_pte", capture)
    serialization.deserialize_to_file(
        "model.pte",
        {"model": {"type": "dpa4"}},
        lower_kind="nlist",
    )

    assert captured == {
        "triton": None,
        "cuda": None,
        "cutile": None,
        "cute": None,
    }


def test_dpa4_pte_graph_keeps_legacy_cuda_floor(monkeypatch) -> None:
    _clear_infer_levels(monkeypatch)
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    monkeypatch.setattr(
        "deepmd.pt_expt.kernels.utils.backend_device_type", lambda: "cuda"
    )
    captured = {}

    def capture(*args, **kwargs):
        captured["triton"] = os.environ.get("DP_TRITON_INFER")
        captured["cuda"] = os.environ.get("DP_CUDA_INFER")
        captured["cutile"] = os.environ.get("DP_CUTILE_INFER")
        captured["cute"] = os.environ.get("DP_CUTE_INFER")

    monkeypatch.setattr(serialization, "_deserialize_to_file_pte", capture)
    serialization.deserialize_to_file(
        "model.pte",
        {"model": {"type": "dpa4"}},
        lower_kind="graph",
    )

    assert captured == {
        "triton": None,
        "cuda": "2",
        "cutile": None,
        "cute": None,
    }
    assert os.environ["DP_CUDA_INFER"] == "1"


@pytest.mark.parametrize(
    "descriptor_type",
    ["dpa1", "dpa4c"],
)
def test_level_two_graph_families_keep_cuda_floor(monkeypatch, descriptor_type) -> None:
    _clear_infer_levels(monkeypatch)
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    monkeypatch.setattr(
        "deepmd.pt_expt.kernels.utils.backend_device_type", lambda: "cuda"
    )

    captured = _capture_pt2_levels(
        monkeypatch,
        {
            "model": {
                "type": "standard",
                "descriptor": {"type": descriptor_type},
            }
        },
        lower_kind="graph",
    )

    assert captured == {
        "triton": None,
        "cuda": "2",
        "cutile": None,
        "cute": None,
    }
    assert os.environ["DP_CUDA_INFER"] == "1"


def test_level_two_graph_family_takes_priority_over_dpa4() -> None:
    assert serialization._uses_dpa4_kernel_defaults(
        {"type": "ener", "descriptor": {"type": "SeZM"}}
    )
    assert not serialization._uses_dpa4_kernel_defaults(
        {"type": "dpa4c", "descriptor": {"type": "dpa4c"}}
    )
    assert not serialization._uses_dpa4_kernel_defaults(
        {
            "type": "hybrid",
            "descriptors": [{"type": "SeZM"}, {"type": "dpa1"}],
        }
    )


@pytest.mark.parametrize(
    ("model_data", "has_value_path", "expected_call"),
    [
        ({"type": "dpa4"}, True, True),
        (
            {
                "type": "standard",
                "descriptor": {"type": "SeZM"},
            },
            True,
            True,
        ),
        ({"type": "dpa1"}, True, False),
        ({"type": "dpa4c"}, True, False),
        (
            {
                "type": "hybrid",
                "descriptors": [{"type": "SeZM"}, {"type": "dpa1"}],
            },
            True,
            False,
        ),
        ({"type": "dpa4"}, False, False),
    ],
)
def test_packed_weights_only_prepare_for_bound_dpa4_value_path(
    monkeypatch,
    model_data: dict,
    has_value_path: bool,
    expected_call: bool,
) -> None:
    model = torch.nn.Module()
    conv = torch.nn.Module()
    conv._triton_value_path = object() if has_value_path else None
    model.add_module("conv", conv)

    calls = []
    module_name = "deepmd.pt_expt.kernels.triton.sezm.so2_value_path"
    value_path_module = ModuleType(module_name)
    value_path_module.prepare_triton_value_path_weights = calls.append
    monkeypatch.setitem(sys.modules, module_name, value_path_module)

    serialization._prepare_dpa4_triton_value_path_weights(model, model_data)

    assert calls == ([model] if expected_call else [])


@pytest.mark.parametrize(
    ("model", "target", "expected"),
    [
        ({"type": "dpa4"}, "cpu", ("0", "0", "0", "0")),
        ({"type": "dpa4"}, "cuda", ("1", "1", "0", "0")),
        ({"type": "dpa1"}, "cpu", ("1", "1", "1", "1")),
        ({"type": "dpa4c"}, "cpu", ("1", "1", "1", "1")),
    ],
)
def test_target_policy_only_suppresses_incompatible_dpa4_accelerators(
    monkeypatch,
    model,
    target,
    expected,
) -> None:
    for name in _INFER_LEVELS:
        monkeypatch.setenv(name, "1")

    with serialization._dpa4_kernel_levels_for_target(model, torch.device(target)):
        assert tuple(os.environ[name] for name in _INFER_LEVELS) == expected

    assert all(os.environ[name] == "1" for name in _INFER_LEVELS)


@pytest.mark.parametrize("single_process", [False, True])
def test_communication_artifact_is_optional(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, single_process: bool
) -> None:
    """The default includes communication; a single-process export omits it."""
    data = {"model": {"type": "dpa4"}}

    def trace(*args: object, **kwargs: object) -> tuple:
        return (
            None,
            {
                "has_comm_artifact": True,
                "has_chg_spin_ebd": False,
                "freeze_profile": serialization.DEFAULT_FREEZE_PROFILE,
                "autotune_gemm": False,
            },
            data,
            ["energy"],
        )

    def compile_package(exported: object, package_path: str, **kwargs: object) -> None:
        with zipfile.ZipFile(package_path, "w") as archive:
            archive.writestr("model/data.pkl", b"")

    monkeypatch.setattr(serialization, "_trace_and_export", trace)
    output = tmp_path / "model.pt2"
    kwargs = {"with_comm": False} if single_process else {}
    with mock.patch(
        "torch._inductor.aoti_compile_and_package", side_effect=compile_package
    ) as compile_mock:
        serialization.deserialize_to_file(
            str(output), data, lower_kind="graph", **kwargs
        )

    assert compile_mock.call_count == (1 if single_process else 2)
    with zipfile.ZipFile(output) as archive:
        metadata = json.loads(archive.read("model/extra/metadata.json"))
        assert metadata["has_comm_artifact"] is (not single_process)
        assert ("model/extra/forward_lower_with_comm.pt2" in archive.namelist()) is (
            not single_process
        )


def test_hybrid_freeze_profile() -> None:
    """The widest trace and the most conservative fusion policy win independently."""

    class Leaf(torch.nn.Module):
        def __init__(self, profile: tuple[int, int]) -> None:
            super().__init__()
            self.profile = profile
            self.preparations = 0

        def get_freeze_profile(self) -> tuple[int, int]:
            return self.profile

        def prepare_freeze(self) -> None:
            self.preparations += 1

    sphere, attention = Leaf((127, 30)), Leaf((7, 0))
    hybrid = Leaf((7, 0))
    hybrid.descrpt_list = torch.nn.ModuleList([sphere, attention, sphere])
    assert serialization._prepare_cuda_freeze(hybrid) == ((127, 0), False)
    assert (hybrid.preparations, sphere.preparations, attention.preparations) == (
        0,
        1,
        1,
    )
    assert serialization._prepare_cuda_freeze(Leaf((127, 0))) == ((127, 0), True)


@pytest.mark.parametrize("wrapped", [False, True])
def test_gemm_epilogue_retry(monkeypatch: pytest.MonkeyPatch, wrapped: bool) -> None:
    """A failed epilogue retries once with the same GEMM candidates."""
    from torch._inductor import (
        exc,
    )

    if wrapped:
        if not hasattr(exc, "InductorError"):
            pytest.skip("this PyTorch version reports compiler errors directly")
        failure = exc.InductorError(AssertionError("range"), None)
    else:
        monkeypatch.delattr(exc, "InductorError", raising=False)
        failure = exc.CppWrapperCodegenError("epilogue")
    compiler = mock.Mock(side_effect=[failure, None])
    monkeypatch.setattr("torch._inductor.aoti_compile_and_package", compiler)
    options = {
        "epilogue_fusion": True,
        "max_autotune_gemm": True,
        "max_autotune_gemm_backends": "ATEN,TRITON",
    }
    serialization._compile_lower_package(None, "unused.pt2", options)
    assert [call.kwargs["inductor_configs"] for call in compiler.call_args_list] == [
        options,
        {**options, "epilogue_fusion": False},
    ]
    assert options["epilogue_fusion"]


@pytest.mark.parametrize(
    "failure", [RuntimeError("invalid package"), AssertionError("inputs")]
)
def test_gemm_epilogue_does_not_retry_packaging(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    compiler = mock.Mock(side_effect=failure)
    monkeypatch.setattr("torch._inductor.aoti_compile_and_package", compiler)
    with pytest.raises(type(failure)) as caught:
        serialization._compile_lower_package(
            None, "unused.pt2", {"epilogue_fusion": True}
        )
    assert caught.value is failure
    compiler.assert_called_once()
