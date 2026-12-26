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

from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.utils import (
    aoti,
    serialization,
)

_INFER_LEVELS = (
    "DP_TRITON_INFER",
    "DP_CUDA_INFER",
    "DP_CUTILE_INFER",
    "DP_CUTE_INFER",
)


@pytest.mark.parametrize(
    ("suffix", "lower_kind", "descriptor", "explicit", "expected"),
    [
        ("pt2", "nlist", {"type": "dpa4"}, None, ("2", "2", "0", "0")),
        (
            "pt2",
            "graph",
            {"type": "SeZM", "config": {"scalar_channels": 96}},
            "1",
            ("2", "1", "0", "0"),
        ),
        (
            "pt2",
            "graph",
            {"type": "SeZM", "config": {"use_spin": [True], "scalar_channels": 96}},
            None,
            ("2", "2", "0", "0"),
        ),
        ("pte", "nlist", {"type": "dpa4"}, None, (None, None, None, None)),
        ("pte", "graph", {"type": "dpa4"}, "0", (None, "2", None, None)),
        ("pt2", "graph", {"type": "dpa1"}, "1", (None, "2", None, None)),
        ("pt2", "graph", {"type": "dpa4c"}, "1", (None, "2", None, None)),
        (
            "pt2",
            "graph",
            {"type": "hybrid", "descriptors": [{"type": "SeZM"}, {"type": "dpa1"}]},
            "1",
            (None, "2", None, None),
        ),
    ],
)
def test_export_kernel_levels(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    suffix: str,
    lower_kind: str,
    descriptor: dict,
    explicit: str | None,
    expected: tuple[str | None, ...],
) -> None:
    """Export applies the selected graph policy only while building the archive."""
    for name in _INFER_LEVELS:
        monkeypatch.delenv(name, raising=False)
    if explicit is not None:
        monkeypatch.setenv("DP_CUDA_INFER", explicit)
    monkeypatch.setattr(
        "deepmd.pt_expt.kernels.utils.backend_device_type", lambda: "cuda"
    )

    def capture(*args: object, **kwargs: object) -> None:
        assert tuple(os.environ.get(name) for name in _INFER_LEVELS) == expected

    entry = f"_deserialize_to_file_{suffix}"
    descriptor = {"@class": "Descriptor", **descriptor}
    caplog.set_level("INFO", logger=serialization.__name__)
    with mock.patch.object(serialization, entry, side_effect=capture) as export:
        serialization.deserialize_to_file(
            f"model.{suffix}",
            {"model": {"type": "standard", "descriptor": descriptor}},
            lower_kind=lower_kind,
        )
    export.assert_called_once()
    assert any(
        f"model.{suffix}" in message
        and f"descriptor={descriptor['type']}" in message
        and f"lower={lower_kind}" in message
        for message in caplog.messages
    )
    assert tuple(os.environ.get(name) for name in _INFER_LEVELS) == (
        None,
        explicit,
        None,
        None,
    )


def test_dpa4_explicit_triton_cuda_levels_win(monkeypatch: pytest.MonkeyPatch) -> None:
    explicit = ("3", "0", "1", "1")
    for name, value in zip(_INFER_LEVELS, explicit, strict=True):
        monkeypatch.setenv(name, value)
    with serialization._kernel_levels(
        serialization._export_kernel_levels({"type": "dpa4"}, aoti=True, graph=True)
    ):
        assert tuple(os.environ[name] for name in _INFER_LEVELS) == ("3", "0", "0", "0")
    assert tuple(os.environ[name] for name in _INFER_LEVELS) == explicit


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

    def trace(*args: object, **kwargs: object) -> serialization._TracedLower:
        assert kwargs["aoti"] is True
        return serialization._TracedLower(
            None,
            {
                "has_comm_artifact": True,
                "has_chg_spin_ebd": False,
                "output_keys": ["energy"],
            },
            aoti.CUDAFreezeProfile(sample_atoms=19),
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
            str(output),
            data,
            model_json_override={"model": {"compressed": True}},
            lower_kind="graph",
            **kwargs,
        )

    assert compile_mock.call_count == (1 if single_process else 2)
    for call in compile_mock.call_args_list:
        options = call.kwargs["inductor_configs"]
        assert options["realize_opcount_threshold"] == 0
        assert not options.get("max_autotune_gemm")
    with zipfile.ZipFile(output) as archive:
        assert json.loads(archive.read("model/extra/model.json")) == {
            "model": {"compressed": True}
        }
        metadata = json.loads(archive.read("model/extra/metadata.json"))
        assert metadata["freeze_profile"] == [19, 0]
        assert not metadata["autotune_gemm"]
        assert metadata["has_comm_artifact"] is (not single_process)
        assert (
            "model/data/deepmd/forward_lower_with_comm.pt2" in archive.namelist()
        ) is (not single_process)


def test_hybrid_freeze_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """The widest trace and the most conservative fusion policy win independently."""
    leaf = {
        "type": "se_e2_a",
        "sel": [4],
        "rcut": 4.0,
        "rcut_smth": 3.5,
        "neuron": [4, 8],
        "axis_neuron": 2,
    }
    model = get_model(
        {
            "type_map": ["H"],
            "descriptor": {"type": "hybrid", "list": [leaf.copy(), leaf.copy()]},
            "fitting_net": {"neuron": [4]},
        }
    )
    children = model.atomic_model.descriptor.descrpt_list
    tuned = aoti.CUDAFreezeProfile(
        sample_atoms=127, realize_opcount_threshold=30, autotune_gemm=True
    )
    prepare = mock.Mock(return_value=tuned)
    monkeypatch.setattr(children[0], "prepare_cuda_freeze", prepare, raising=False)
    assert aoti.prepare_cuda_freeze(model, graph=True) == aoti.CUDAFreezeProfile(
        sample_atoms=127
    )
    prepare.assert_called_once_with()

    children[1] = children[0]
    prepare.reset_mock()
    shared = torch.nn.ModuleList([model.atomic_model.descriptor, children[0]])
    assert aoti.prepare_cuda_freeze(shared, graph=True) == tuned
    prepare.assert_called_once_with()
    assert not aoti.prepare_cuda_freeze(model, graph=False).autotune_gemm

    # A different trace size alone does not opt the model into GEMM tuning.
    prepare.return_value = aoti.CUDAFreezeProfile(sample_atoms=19)
    assert not aoti.prepare_cuda_freeze(model, graph=True).autotune_gemm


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
    aoti.compile_lower_package(None, "unused.pt2", options)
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
        aoti.compile_lower_package(None, "unused.pt2", {"epilogue_fusion": True})
    assert caught.value is failure
    compiler.assert_called_once()


def test_triton_infer_level_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    """``DP_TRITON_INFER`` accepts levels 0..3 and rejects invalid values."""
    from deepmd.pt_expt.kernels.utils import (
        triton_infer_level,
    )

    monkeypatch.delenv("DP_TRITON_INFER", raising=False)
    assert triton_infer_level() == 0
    for raw, expected in (("0", 0), ("1", 1), ("2", 2), ("3", 3), (" 2 ", 2)):
        monkeypatch.setenv("DP_TRITON_INFER", raw)
        assert triton_infer_level() == expected
    for raw in ("on", "off", "true", "false", "yes", "4", "-1"):
        monkeypatch.setenv("DP_TRITON_INFER", raw)
        with pytest.raises(ValueError):
            triton_infer_level()
