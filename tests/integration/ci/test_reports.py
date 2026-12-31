# SPDX-License-Identifier: LGPL-3.0-or-later
"""Requirements for accelerator, multi-rank and host reports."""

import json
from pathlib import (
    Path,
)

import pytest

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
