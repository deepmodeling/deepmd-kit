# SPDX-License-Identifier: LGPL-3.0-or-later
"""Transfer standalone source tests from the CUDA builder to a GPU runner."""

import argparse
import json
import re
import shutil
import subprocess
from pathlib import (
    Path,
)


def export(build: Path, destination: Path) -> None:
    """Relocate every registered, argument-free test without its build tree."""
    registration = subprocess.check_output(
        ["ctest", "--test-dir", build, "--show-only=json-v1"]
    )
    binaries = destination / "bin"
    binaries.mkdir(parents=True)
    commands = []
    for case in json.loads(registration)["tests"]:
        name = case["name"]
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+", name):
            raise ValueError(f"Unexpected native test name {name}")
        if any(
            item["name"] == "DISABLED" and item["value"] for item in case["properties"]
        ):
            raise ValueError(f"Disabled native test {name}")
        (command,) = case["command"]
        binary = Path(command).resolve()
        if not binary.is_relative_to(build.resolve()) or (binaries / name).exists():
            raise ValueError(f"Invalid or duplicate native test {name}: {binary}")
        shutil.copy2(binary, binaries / name)
        commands.append(f"add_test({name} ./bin/{name})")
    (destination / "CTestTestfile.cmake").write_text("\n".join(commands) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.build, args.destination)
