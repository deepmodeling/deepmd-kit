# SPDX-License-Identifier: LGPL-3.0-or-later
"""Requirements for accelerator, multi-rank and host reports."""

import hashlib
import json
from pathlib import (
    Path,
)

import pytest

from tools.ci.results.receipts import (
    check_replay,
)
from tools.ci.testing.check_reports import (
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
    registered("api.deviation", "api.program", "api.conditions")
    with pytest.raises(ValueError, match=r"missing api\.density"):
        check(report, registration=inventory, programs=True)
    registered("api.deviation", "api.program", "api.deviation_cuda")
    check(report, registration=inventory, cuda=True)
    with pytest.raises(ValueError, match=r"missing runtime.replay"):
        check(report, registration=inventory, source_cuda=True)
    registered(
        "api.deviation",
        "api.program",
        "api.deviation_cuda",
        "runtime.replay",
        "training.program",
    )
    check(report, registration=inventory, source_cuda=True)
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


def test_replay_requires_same_weights_and_device(tmp_path: Path) -> None:
    target = {"torch": "2.13.0+cu126", "cuda": "12.6", "architectures": [86, 90]}
    targets = {
        "cu126": {"build": target},
        "cu130": {"build": {"torch": "2.13.0+cu130", "cuda": "13.0"}},
    }
    digest = hashlib.sha256(b"checkpoint").hexdigest()
    (tmp_path / "model.ckpt-2.pt").write_bytes(b"checkpoint")
    receipt = {
        "target": "cu126",
        "consumer": "install-ubuntu-22.04",
        "checkpoint": digest,
        "runtime": {"abi": 11},
    }
    cuda = {
        "torch": target["torch"],
        "device": "GPU",
        "capability": [8, 6],
        "driver": 13000,
        "warp": "1",
        "checkpoint": digest,
        "kernels": ["force"],
        "search": ["vesin", "nv"],
    }
    water = {"checkpoints": {"dpa4c": digest, "dpa4.5": "a" * 64}}
    for phase in ("default", "offline"):
        (tmp_path / f"cuda-{phase}.json").write_text(json.dumps(cuda))
        (tmp_path / f"water-{phase}.json").write_text(json.dumps(water))
    mismatch = {
        "rejected": "cu130",
        "required": target["torch"],
        "actual": "2.13.0+cu130",
        "abi": 11,
        "error": (
            "libdeepmd.so requires PyTorch 2.13.0+cu126 (CUDA 12.6), "
            "found 2.13.0+cu130 (CUDA 13.0)."
        ),
        "registered": [],
    }
    report = tmp_path / "mismatch.json"
    for failure in (
        {"rejected": "cu130"},
        mismatch | {"error": "No module named 'numpy'"},
        mismatch | {"actual": target["torch"]},
        mismatch | {"registered": ["deepmd::neighbor_search"]},
        mismatch | {"abi": 10},
    ):
        report.write_text(json.dumps(failure))
        with pytest.raises(ValueError, match="incompatible PyTorch"):
            check_replay(tmp_path, receipt, targets)
    report.write_text(json.dumps(mismatch))
    check_replay(tmp_path, receipt, targets)
    with pytest.raises(ValueError, match="different checkpoint"):
        check_replay(tmp_path, receipt | {"checkpoint": "b" * 64}, targets)
    other = {"build": target | {"architectures": [90]}}
    with pytest.raises(ValueError, match="accelerator"):
        check_replay(tmp_path, receipt, targets | {"cu126": other})
    (tmp_path / "cuda-offline.json").write_text(json.dumps(cuda | {"driver": 12000}))
    with pytest.raises(ValueError, match="inconsistent cuda"):
        check_replay(tmp_path, receipt, targets)
