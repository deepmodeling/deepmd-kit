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
    """A successful CTest process must run every applicable registered case."""
    report = tmp_path / "ctest.xml"
    suites = {
        "runUnitTests_lib": ["TestEnvMatA.prod_cpu"],
        "runUnitTests_cc": [
            "UniversalDeepPotTest.Inference",
            "Devices/TestEdgeTensorPack.periodic_cutoff_on_cached_images/0",
        ],
        "runUnitTests_c": ["DeepPotCTest.Inference", "Suite.Other"],
    }
    cases = "".join(f'<testcase name="{name}" status="run"/>' for name in suites)
    report.write_text(
        f'<testsuite>{cases}<testcase name="test_ipi_sockets" status="run"/></testsuite>'
    )

    def write_results(name: str, tests: list[str], **changes: object) -> None:
        completed = {"status": "RUN", "result": "COMPLETED"}
        contents = []
        for test in tests:
            suite, case = test.split(".")
            contents.append({"name": suite, "testsuite": [{"name": case, **completed}]})
        result = {
            "tests": len(tests),
            "failures": 0,
            "errors": 0,
            "testsuites": contents,
            **changes,
        }
        (tmp_path / f"{name}.json").write_text(json.dumps(result))

    for name, tests in suites.items():
        write_results(f"{name}.list", tests)
        write_results(name, tests)
    check(report, native="lsan")
    with pytest.raises(ValueError, match="dpa2_graph"):
        check(report, native="cpu")
    graph_cases = [
        *suites["runUnitTests_cc"],
        "ModelVariants/VariantDeepPotTest.Inference/dpa2_graph",
        "ModelVariants/VariantDeepPotTest.Inference/dpa4_graph",
    ]
    write_results("runUnitTests_cc.list", graph_cases)
    write_results("runUnitTests_cc", graph_cases)
    check(report, native="cpu")
    with pytest.raises(ValueError, match=r"TestEnvMatA\.prod_gpu"):
        check(report, native="cuda")

    name = "runUnitTests_c"
    tests = suites[name]
    write_results(name, tests, disabled=1)
    with pytest.raises(ValueError, match="disabled"):
        check(report, native="cpu")
    write_results(name, tests, testsuites=[])
    with pytest.raises(ValueError, match="expected 2 cases"):
        check(report, native="cpu")
    write_results(name, tests * 2)
    with pytest.raises(ValueError, match="duplicate"):
        check(report, native="cpu")
    write_results(name, tests[:1])
    with pytest.raises(ValueError, match=r"missing .*Suite\.Other"):
        check(report, native="cpu")
    write_results(name, [])
    with pytest.raises(ValueError, match=r"missing .*DeepPotCTest"):
        check(report, native="cpu")

    write_results(name, tests)
    run = tmp_path / f"{name}.json"
    results = json.loads(run.read_text())
    case = results["testsuites"][-1]["testsuite"][0]
    for status, result in (("RUN", "SKIPPED"), ("NOTRUN", "SUPPRESSED")):
        case.update(status=status, result=result)
        run.write_text(json.dumps(results))
        with pytest.raises(ValueError, match=f"{status}/{result}"):
            check(report, native="cpu")

    write_results(f"{name}.list", tests[1:])
    with pytest.raises(ValueError, match=r"missing cpu cases .*DeepPotCTest"):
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
