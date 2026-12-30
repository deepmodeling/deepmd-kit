# SPDX-License-Identifier: LGPL-3.0-or-later
"""Kernel-level selection for pt_expt serialization."""

import contextlib
import dataclasses
import json
import os
import sys
import zipfile
from pathlib import (
    Path,
)
from types import (
    ModuleType,
    SimpleNamespace,
)
from unittest import (
    mock,
)

import pytest
import torch

from deepmd.pt_expt.export import (
    aoti,
    package,
    serialization,
    snapshot,
    tracing,
)
from deepmd.pt_expt.kernels.utils import (
    kernel_setting,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.runtime import (
    env,
)

_INFER_LEVELS = (
    "DP_TRITON_INFER",
    "DP_CUDA_INFER",
    "DP_CUTILE_INFER",
    "DP_CUTE_INFER",
)


@pytest.mark.parametrize(
    ("suffix", "kind", "explicit", "expected"),
    [
        ("pt2", "dpa4", None, ("2", "2", "0", "0")),
        ("pt2", "SeZM", "1", ("2", "1", "0", "0")),
        ("pte", "dpa4", "0", (None, "2", "0", "0")),
        ("pt2", "dpa1", "1", (None, "2", None, None)),
        ("pt2", "dpa4c", "1", (None, "2", None, None)),
        ("pte", "dense", None, (None, None, None, None)),
    ],
)
def test_export_kernel_levels(
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
    kind: str,
    explicit: str | None,
    expected: tuple[str | None, ...],
) -> None:
    """The model constructor and trace see identical target kernel levels."""
    from ..test_calculator import (
        _config,
    )

    for name in _INFER_LEVELS:
        monkeypatch.delenv(name, raising=False)
    if explicit is not None:
        monkeypatch.setenv("DP_CUDA_INFER", explicit)
    record = get_model(_config("dpa4" if kind == "SeZM" else kind)).serialize()
    if kind == "SeZM":
        record["descriptor"]["type"] = "SeZM"
    deserialize = snapshot.deserialize_export_model

    def restore(data: dict) -> torch.nn.Module:
        assert tuple(kernel_setting(name) for name in _INFER_LEVELS) == tuple(
            value or "0" for value in expected
        )
        return deserialize(data)

    monkeypatch.setattr(snapshot, "deserialize_export_model", restore)
    export = snapshot.resolve_export(
        f"model.{suffix}",
        {"model": record},
        "nlist" if kind == "dense" else "graph",
        device=torch.device("cuda"),
    )
    with export.kernel_policy():
        assert tuple(kernel_setting(name) for name in _INFER_LEVELS) == tuple(
            value or "0" for value in expected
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
    levels = snapshot.kernel_levels(
        dpa4=True, aoti=True, graph=True, device=torch.device("cuda")
    )
    assert levels == {"DP_CUTILE_INFER": "0", "DP_CUTE_INFER": "0"}


@pytest.mark.parametrize(
    ("dpa4", "has_value_path", "expected_call"),
    [(True, True, True), (False, True, False), (True, False, False)],
)
def test_packed_weights_only_prepare_for_bound_dpa4_value_path(
    monkeypatch: pytest.MonkeyPatch,
    dpa4: bool,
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

    snapshot._prepare_dpa4_triton_value_path_weights(model, dpa4=dpa4)

    assert calls == ([model] if expected_call else [])


@pytest.mark.parametrize(
    ("dpa4", "target", "expected"),
    [
        (True, "cpu", ("0", "0", "0", "0")),
        (True, "cuda", ("1", "1", "0", "0")),
        (False, "cpu", ("1", "1", "1", "1")),
    ],
)
def test_target_policy_only_suppresses_incompatible_dpa4_accelerators(
    monkeypatch: pytest.MonkeyPatch,
    dpa4: bool,
    target: str,
    expected: tuple[str, ...],
) -> None:
    for name in _INFER_LEVELS:
        monkeypatch.setenv(name, "1")

    levels = snapshot.kernel_levels(
        dpa4=dpa4, aoti=False, graph=False, device=torch.device(target)
    )
    effective = tuple(levels.get(name, os.environ[name]) for name in _INFER_LEVELS)
    assert effective == expected
    assert all(os.environ[name] == "1" for name in _INFER_LEVELS)


@pytest.mark.parametrize("mode", ["local", "distributed", "failed_comm"])
def test_communication_artifact_is_optional(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mode: str,
) -> None:
    """A destination changes only once all requested programs are packaged."""
    from ...dpa4_fixtures import (
        dpa4_model_config,
    )

    monkeypatch.setattr(env, "DEVICE", torch.device("cpu"))
    data = {"model": get_model(dpa4_model_config()).serialize()}
    prepare = snapshot.prepare_model

    def prepare_with_profile(
        export: snapshot.ExportSnapshot,
        *,
        do_atomic_virial: bool,
        with_comm: bool,
        fitting_precision: str,
    ) -> snapshot.PreparedModel:
        prepared = prepare(
            export,
            do_atomic_virial=do_atomic_virial,
            with_comm=with_comm,
            fitting_precision=fitting_precision,
        )
        return dataclasses.replace(
            prepared, cuda_profile=aoti.CUDAFreezeProfile(sample_atoms=19)
        )

    def trace(
        prepared: snapshot.PreparedModel, *, with_comm: bool = False
    ) -> tracing.TracedLower:
        program = mock.sentinel.communication if with_comm else mock.sentinel.main
        return tracing.TracedLower(
            program, {**prepared.metadata, "output_keys": ["energy"]}, ()
        )

    def compile_package(exported: object, package_path: str, **kwargs: object) -> None:
        if exported is mock.sentinel.communication and mode == "failed_comm":
            raise RuntimeError("communication compilation failed")
        with zipfile.ZipFile(package_path, "w") as archive:
            archive.writestr("model/data.pkl", b"")

    monkeypatch.setattr(snapshot, "prepare_model", prepare_with_profile)
    monkeypatch.setattr(tracing, "trace_lower", trace)
    monkeypatch.setattr(package, "trace_lower", trace)
    output = tmp_path / "model.pt2"
    original = b"existing model"
    output.write_bytes(original)
    single_process = mode == "local"
    kwargs = {"with_comm": False} if single_process else {}
    caplog.set_level("INFO", logger=serialization.__name__)
    compiler = mock.Mock(side_effect=compile_package)
    monkeypatch.setattr("torch._inductor.aoti_compile_and_package", compiler)
    outcome = (
        pytest.raises(RuntimeError, match="communication compilation failed")
        if mode == "failed_comm"
        else contextlib.nullcontext()
    )
    training = {"optimizer": object(), "ema": object()}
    compressed = {"model": {"compressed": True}, "training": training}
    with outcome:
        serialization.deserialize_to_file(
            str(output),
            data,
            model_json_override=compressed,
            lower_kind="graph",
            **kwargs,
        )
    assert compressed["training"] is training
    descriptor = data["model"]["descriptor"]["type"]
    assert any(
        str(output) in message
        and f"descriptor={descriptor}" in message
        and "lower=graph" in message
        for message in caplog.messages
    )
    programs = [mock.sentinel.main]
    if not single_process:
        programs.append(mock.sentinel.communication)
    assert [call.args[0] for call in compiler.call_args_list] == programs
    for call in compiler.call_args_list:
        options = call.kwargs["inductor_configs"]
        assert options["realize_opcount_threshold"] == 0
        assert not options.get("max_autotune_gemm")
    if mode == "failed_comm":
        assert output.read_bytes() == original
        assert list(tmp_path.iterdir()) == [output]
        return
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


@pytest.mark.parametrize(
    ("machine", "capability", "cpp", "override", "expected"),
    [
        ("x86_64", "AVX512", {"march": None}, None, "x86-64-v3"),
        ("AMD64", "AVX2", {"march": None}, None, "x86-64-v3"),
        ("x86_64", "DEFAULT", {"march": None}, None, None),
        ("aarch64", "NEON", {"march": None}, None, None),
        ("x86_64", "AVX512", {}, None, None),
        ("x86_64", "AVX512", {"march": "native"}, None, None),
        ("x86_64", "AVX512", {"march": None}, "native", None),
        ("x86_64", "AVX512", {"march": None}, "", None),
    ],
)
def test_cuda_wrapper_target(
    monkeypatch: pytest.MonkeyPatch,
    machine: str,
    capability: str,
    cpp: dict,
    override: str | None,
    expected: str | None,
) -> None:
    """Only CUDA exports without a host target choose a portable wrapper."""
    import torch._inductor

    monkeypatch.setattr(aoti.platform, "machine", lambda: machine)
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: capability)
    config = SimpleNamespace(cpp=SimpleNamespace(simdlen=None, **cpp))
    monkeypatch.setattr(torch._inductor, "config", config)
    if override is None:
        monkeypatch.delenv("TORCHINDUCTOR_CPP_MARCH", raising=False)
    else:
        monkeypatch.setenv("TORCHINDUCTOR_CPP_MARCH", override)
    options = aoti.CUDAFreezeProfile().inductor_options()
    assert options.get("cpp.march") == expected
    assert options.get("cpp.simdlen") == (256 if expected else None)
    assert vars(config.cpp) == {"simdlen": None, **cpp}
    assert os.environ.get("TORCHINDUCTOR_CPP_MARCH") == override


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
