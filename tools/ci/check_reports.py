# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reject missing tests and empty or skipped required workloads."""

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import (
    Path,
)

_REQUIRED_CASES = {
    "cpu": {
        "runUnitTests_lib": {"TestEnvMatA.prod_cpu"},
        "runUnitTests_c": {"DeepPotCTest.Inference"},
        "runUnitTests_cc": {
            "UniversalDeepPotTest.Inference",
            "Devices/TestEdgeTensorPack.periodic_cutoff_on_cached_images/0",
        },
    },
    "cuda": {
        "runUnitTests_lib": {"TestEnvMatA.prod_gpu"},
        "runUnitTests_c": {
            "C/TestInferDpa4cCanonical/Potential.output_layouts_and_replay"
        },
        "runUnitTests_cc": {
            "CXX/TestInferDpa4cCanonical/Potential.output_layouts_and_replay",
            "Devices/TestEdgeTensorPack.periodic_cutoff_on_cached_images/1",
            "GraphReplay.ProducerRecapturesChangedOutputs",
        },
    },
}


def _native_cases(path: Path, *, executed: bool) -> set[str]:
    """Read all registered tests or require a complete, successful GoogleTest run."""
    data = json.loads(path.read_bytes())
    if executed:
        if data["failures"] or data["errors"]:
            raise ValueError(f"{path}: GoogleTest reported failures or errors")
        if data.get("disabled"):
            raise ValueError(f"{path}: disabled GoogleTest cases")
    names = set()
    for suite in data["testsuites"]:
        for case in suite["testsuite"]:
            test = f"{suite['name']}.{case['name']}"
            if test in names:
                raise ValueError(f"{path}: duplicate GoogleTest case {test}")
            names.add(test)
            if executed and (case["status"], case["result"]) != ("RUN", "COMPLETED"):
                raise ValueError(
                    f"{path}: {test} was {case['status']}/{case['result']}"
                )
    if len(names) != data["tests"]:
        raise ValueError(f"{path}: expected {data['tests']} cases, got {len(names)}")
    return names


def _check_native(path: Path, variant: str, programs: set[str]) -> None:
    """Check device coverage, registration and execution independently."""
    required = _REQUIRED_CASES["cpu" if variant == "lsan" else variant]
    missing = {*required, "test_ipi_sockets"} - programs
    if missing:
        raise ValueError(f"{path}: missing native programs {sorted(missing)}")

    for name, cases in required.items():
        report = path.with_name(f"{name}.json")
        registered = _native_cases(path.with_name(f"{name}.list.json"), executed=False)
        if name == "runUnitTests_cc" and variant != "lsan":
            cases = cases | {
                "ModelVariants/VariantDeepPotTest.Inference/dpa2_graph",
                "ModelVariants/VariantDeepPotTest.Inference/dpa4_graph",
            }
        if missing := cases - registered:
            raise ValueError(f"{name}: missing {variant} cases {sorted(missing)}")
        passed = _native_cases(report, executed=True)
        if passed != registered:
            raise ValueError(
                f"{report}: missing {sorted(registered - passed)}, "
                f"unexpected {sorted(passed - registered)}"
            )
        sys.stdout.write(f"{report}: all {len(passed)} registered cases passed\n")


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
    parser.add_argument("--native", choices=("cpu", "cuda", "lsan"))
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.paths:
        check(path, count=args.count, strict=args.strict, native=args.native)
