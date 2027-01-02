# SPDX-License-Identifier: LGPL-3.0-or-later
"""Require every registered native test and every selected client check to pass."""

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from collections import (
    Counter,
)
from pathlib import (
    Path,
)


def native_cases(*, cuda: bool, programs: bool) -> set[str]:
    """Return the mandatory registrations for this SDK configuration."""
    required = {"api.deviation", "api.program"}
    if cuda:
        required.add("api.deviation_cuda")
    if programs:
        required.update(
            {
                "api.frames",
                "api.density",
                "api.conditions",
                "api.spin",
                "api.tensors",
                "api.exclusions",
            }
        )
    return required


def check(
    path: Path,
    *,
    count: int | None = None,
    strict: bool = False,
    registration: Path | None = None,
    cuda: bool = False,
    programs: bool = False,
    source_cuda: bool = False,
) -> None:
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
    if (strict or registration is not None) and skipped:
        raise ValueError(f"{path}: required case skipped: {skipped[0].attrib}")
    if any(
        case.find("failure") is not None or case.find("error") is not None
        for case in cases
    ):
        raise ValueError(f"{path}: test failures or errors")
    if registration is not None:
        native = json.loads(registration.read_bytes())["tests"]
        registered = Counter(test["name"] for test in native)
        executed = Counter(test.attrib["name"] for test in cases)
        required = native_cases(cuda=cuda or source_cuda, programs=programs)
        if source_cuda:
            required.update({"runtime.replay", "training.program"})
        if missing := required - registered.keys():
            raise ValueError(f"{path}: missing {min(missing)} registration")
        if executed != registered or len(registered) != len(native):
            raise ValueError(f"{path}: native execution differs from registration")
    sys.stdout.write(f"{path}: {len(cases)} cases, {len(skipped)} skipped\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--registration", type=Path)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--source-cuda", action="store_true")
    parser.add_argument("--programs", action="store_true")
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.paths:
        check(
            path,
            count=args.count,
            strict=args.strict,
            registration=args.registration,
            cuda=args.cuda,
            programs=args.programs,
            source_cuda=args.source_cuda,
        )
