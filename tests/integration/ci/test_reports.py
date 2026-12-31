# SPDX-License-Identifier: LGPL-3.0-or-later
"""Requirements for accelerator, multi-rank and host reports."""

import json
from pathlib import (
    Path,
)

import pytest

from tools.ci import (
    verify_runtime,
)
from tools.ci.check_reports import (
    check,
)


def test_required_cases(tmp_path: Path) -> None:
    report = tmp_path / "suite.xml"
    report.write_text(
        "<testsuites><testsuite><testcase/><testcase><skipped/></testcase>"
        "</testsuite></testsuites>"
    )
    check(report, count=2)
    with pytest.raises(ValueError, match="required case skipped"):
        check(report, strict=True)
    with pytest.raises(ValueError, match="expected 3"):
        check(report, count=3)
    report.write_text(
        '<testsuite disabled="1"><testcase status="run"/>'
        '<testcase status="disabled"/></testsuite>'
    )
    with pytest.raises(ValueError, match="required case skipped"):
        check(report, strict=True)
    report.write_text("<testsuite><testcase><skipped/></testcase></testsuite>")
    with pytest.raises(ValueError, match="no tests executed"):
        check(report)


def test_native_reports(tmp_path: Path) -> None:
    """A passing CTest process can hide an empty or skipped native suite."""
    report = tmp_path / "ctest.xml"
    suites = ("runUnitTests_lib", "runUnitTests_cc", "runUnitTests_c")
    cases = "".join(f'<testcase name="{name}" status="run"/>' for name in suites)
    report.write_text(
        f'<testsuite>{cases}<testcase name="test_ipi_sockets" status="run"/></testsuite>'
    )
    case = {"name": "example", "status": "RUN", "result": "COMPLETED"}
    suite = {"name": "unit", "testsuite": [case]}
    results = {"tests": 1, "failures": 0, "errors": 0, "testsuites": [suite]}
    for name in suites:
        (tmp_path / f"{name}.json").write_text(json.dumps(results))
    check(report, native="cpu")
    first = tmp_path / "runUnitTests_lib.json"
    with pytest.raises(ValueError, match=r"TestEnvMatA\.prod_gpu"):
        check(report, native="cuda")
    suite["name"] = "TestEnvMatA"
    case["name"] = "prod_gpu"
    first.write_text(json.dumps(results))
    with pytest.raises(ValueError, match="output_layouts_and_replay"):
        check(report, native="cuda")
    first.write_text(json.dumps({**results, "disabled": 1}))
    with pytest.raises(ValueError, match="disabled"):
        check(report, native="cpu")
    other = {**case, "name": "other", "status": "NOTRUN"}
    suite["testsuite"].append(other)
    results["tests"] = 2
    first.write_text(json.dumps(results))
    with pytest.raises(ValueError, match="NOTRUN"):
        check(report, native="cpu")
    other.update(status="RUN", result="SKIPPED")
    first.write_text(json.dumps(results))
    with pytest.raises(ValueError, match="SKIPPED"):
        check(report, native="cpu")
    (tmp_path / "runUnitTests_c.json").write_text(json.dumps(results))
    suite["testsuite"].pop()
    results["tests"] = 1
    first.write_text(json.dumps(results))
    check(report, native="cpu")
    with pytest.raises(ValueError, match="SKIPPED"):
        check(report, native="cuda")
    case["result"] = "SKIPPED"
    first.write_text(json.dumps(results))
    with pytest.raises(ValueError, match="SKIPPED"):
        check(report, native="cpu")
    first.write_text(json.dumps({**results, "tests": 0, "testsuites": []}))
    with pytest.raises(ValueError, match="no GoogleTest cases passed"):
        check(report, native="cpu")


def test_core_libraries(tmp_path: Path) -> None:
    """An accelerator build needs its own standalone core even with CPU PyTorch."""
    verify_runtime._check_core_library(tmp_path, "cpu")
    with pytest.raises(AssertionError):
        verify_runtime._check_core_library(tmp_path, "cuda")
    (tmp_path / "libdeepmd_op_cuda.so").touch()
    verify_runtime._check_core_library(tmp_path, "cuda")
    with pytest.raises(AssertionError):
        verify_runtime._check_core_library(tmp_path, "cpu")


def test_rocm_registrations(monkeypatch: pytest.MonkeyPatch) -> None:
    """ROCm exposes shared GPU kernels through CUDA but omits NVIDIA kernels."""

    def registered(op: str, key: str) -> bool:
        return key == "CPU" or op in {
            "deepmd::tabulate_points",
            "deepmd_export::border_op",
        }

    monkeypatch.setattr(verify_runtime, "_has_dispatch_kernel", registered)
    verify_runtime._check_registrations("rocm")
    with pytest.raises(AssertionError):
        verify_runtime._check_registrations("cpu")
    with pytest.raises(AssertionError):
        verify_runtime._check_registrations("cuda")


def test_missing_training_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing node preparation must fail before the CUDA graph test can skip."""
    monkeypatch.setattr(
        verify_runtime,
        "_has_dispatch_kernel",
        lambda op, key: (op, key) != ("deepmd_train::nodes", "CUDA"),
    )
    with pytest.raises(AssertionError, match="deepmd_train::nodes"):
        verify_runtime._check_registrations("cuda")


def test_verify_runtime_loaded_registrations() -> None:
    """Validate verify_runtime operator names against the loaded operator library."""
    from deepmd.build_info import (
        GLOBAL_CONFIG,
    )
    from deepmd.execution.runtime import (
        cxx_op,
    )

    if not cxx_op.ENABLE_CUSTOMIZED_OP:
        pytest.skip("Native PyTorch operator library not built")
    pt_device = GLOBAL_CONFIG["pt_device"]
    verify_runtime._check_registrations(pt_device)
    wrong = "cpu" if pt_device != "cpu" else "cuda"
    with pytest.raises(AssertionError):
        verify_runtime._check_registrations(wrong)
