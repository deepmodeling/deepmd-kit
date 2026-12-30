# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reject missing tests and empty or skipped required workloads."""

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import (
    Path,
)


def check(path: Path, *, count: int | None = None, strict: bool = False) -> None:
    cases = ET.parse(path).findall(".//testcase")
    skipped = [case for case in cases if case.find("skipped") is not None]
    if not cases or len(skipped) == len(cases):
        raise ValueError(f"{path}: no tests executed")
    if count is not None and len(cases) != count:
        raise ValueError(f"{path}: expected {count} cases, got {len(cases)}")
    if strict and skipped:
        raise ValueError(f"{path}: required case skipped: {skipped[0].attrib}")
    if any(
        case.find("failure") is not None or case.find("error") is not None
        for case in cases
    ):
        raise ValueError(f"{path}: test failures or errors")
    sys.stdout.write(f"{path}: {len(cases)} cases, {len(skipped)} skipped\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.paths:
        check(path, count=args.count, strict=args.strict)
