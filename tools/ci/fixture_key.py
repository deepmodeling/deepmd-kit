# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fingerprint the model generators, installed native build and host ABI."""

import hashlib
import os
import platform
import subprocess
import sys
from importlib import (
    metadata,
)
from pathlib import (
    Path,
)


def source_key(root: Path) -> str:
    """Keep C++ test edits independent of model generation."""
    inputs = (
        "pyproject.toml",
        "CMakeLists.txt",
        "cmake",
        "tools/build",
        "tools/build_backend",
        "tools/ci/wheel.sh",
        "tests/CMakeLists.txt",
        "tests/cases",
        "src/python/deepmd",
        "src/cpp",
    )
    digest = hashlib.sha256()
    for entry in inputs:
        path = root / entry
        files = sorted(path.rglob("*")) if path.is_dir() else [path]
        for file in files:
            if file.is_file() and "__pycache__" not in file.parts:
                digest.update(str(file.relative_to(root)).encode())
                digest.update(hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


if __name__ == "__main__":
    dependencies = sorted(
        (dist.name, dist.version)
        for dist in metadata.distributions()
        if dist.name != "deepmd-kit"
    )
    flags = next(
        line
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith(("flags", "Features"))
    )
    inputs = (
        source_key(Path(__file__).resolve().parents[2]),
        dependencies,
        flags,
        platform.machine(),
        platform.libc_ver(),
        sys.version,
        subprocess.check_output(["c++", "--version"]),
        subprocess.check_output(["cmake", "--version"]),
        os.environ.get("CXXFLAGS"),
    )
    sys.stdout.write(hashlib.sha256(repr(inputs).encode()).hexdigest() + "\n")
