# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reject missing tests and empty or skipped required workloads."""

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import (
    Path,
)

_CUDA_CASES = {
    "runUnitTests_lib": {"TestEnvMatA.prod_gpu"},
    "runUnitTests_c": {"C/TestInferDpa4cCanonical/Potential.output_layouts_and_replay"},
    "runUnitTests_cc": {
        "CXX/TestInferDpa4cCanonical/Potential.output_layouts_and_replay",
        "GraphReplay.ProducerRecapturesChangedOutputs",
    },
}


def _check_native(path: Path, device: str, programs: set[str]) -> None:
    """Verify the test processes and their individual GoogleTest results."""
    missing = {*_CUDA_CASES, "test_ipi_sockets"} - programs
    if missing:
        raise ValueError(f"{path}: missing native programs {sorted(missing)}")

    for name, required in _CUDA_CASES.items():
        report = path.with_name(f"{name}.json")
        data = json.loads(report.read_bytes())
        if data["failures"] or data["errors"]:
            raise ValueError(f"{report}: GoogleTest reported failures or errors")
        if data.get("disabled"):
            raise ValueError(f"{report}: disabled GoogleTest cases")
        # CPU API binaries also register tests requiring a CUDA model.
        allow_skip = device == "cpu" and name != "runUnitTests_lib"
        passed = set()
        for suite in data["testsuites"]:
            for case in suite["testsuite"]:
                test = f"{suite['name']}.{case['name']}"
                status, result = case["status"], case["result"]
                if status == "RUN" and result == "COMPLETED":
                    passed.add(test)
                elif not (allow_skip and status == "RUN" and result == "SKIPPED"):
                    raise ValueError(f"{report}: {test} was {status}/{result}")
        if not passed:
            raise ValueError(f"{report}: no GoogleTest cases passed")
        if device == "cuda" and (missing := required - passed):
            raise ValueError(f"{report}: missing CUDA cases {sorted(missing)}")
        sys.stdout.write(f"{report}: {len(passed)} passed of {data['tests']} cases\n")


def check(
    path: Path,
    *,
    count: int | None = None,
    strict: bool = False,
    native: str | None = None,
) -> None:
    """Check a pytest or CTest report and any required native test suites."""
    cases = ET.parse(path).findall(".//testcase")
    skipped = [
        case
        for case in cases
        if case.find("skipped") is not None
        or case.get("status") in {"disabled", "notrun", "skipped"}
    ]
    if not cases or len(skipped) == len(cases):
        raise ValueError(f"{path}: no tests executed")
    if count is not None and len(cases) != count:
        raise ValueError(f"{path}: expected {count} cases, got {len(cases)}")
    if (strict or native is not None) and skipped:
        raise ValueError(f"{path}: required case skipped: {skipped[0].attrib}")
    if any(
        case.find("failure") is not None or case.find("error") is not None
        for case in cases
    ):
        raise ValueError(f"{path}: test failures or errors")
    if native is not None:
        _check_native(path, native, {case.attrib["name"] for case in cases})
    sys.stdout.write(f"{path}: {len(cases)} cases, {len(skipped)} skipped\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--native", choices=("cpu", "cuda"))
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.paths:
        check(path, count=args.count, strict=args.strict, native=args.native)
