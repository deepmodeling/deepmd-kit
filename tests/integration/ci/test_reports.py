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
    report = tmp_path / "ctest.xml"
    inventory = tmp_path / "registration.json"

    def registered(*names: str) -> None:
        inventory.write_text(json.dumps({"tests": [{"name": name} for name in names]}))
        cases = "".join(f'<testcase name="{name}"/>' for name in names)
        report.write_text(f"<testsuite>{cases}</testsuite>")

    registered("api.deviation", "api.program")
    check(report, registration=inventory)
    with pytest.raises(ValueError, match=r"missing api\.deviation_cuda"):
        check(report, registration=inventory, cuda=True)
    with pytest.raises(ValueError, match=r"missing api\.conditions"):
        check(report, registration=inventory, programs=True)
    registered("api.deviation")
    with pytest.raises(ValueError, match=r"missing api\.program"):
        check(report, registration=inventory)
    registered("api.program")
    with pytest.raises(ValueError, match=r"missing api\.deviation"):
        check(report, registration=inventory)
    registered("api.deviation", "api.program")
    report.write_text(
        '<testsuite><testcase name="api.deviation"/><testcase name="api.deviation"/></testsuite>'
    )
    with pytest.raises(ValueError, match="differs from registration"):
        check(report, registration=inventory)
