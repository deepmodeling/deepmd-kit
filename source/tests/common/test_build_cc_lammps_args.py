# SPDX-License-Identifier: LGPL-3.0-or-later
"""Native build options in a reused CMake build directory."""

import os
import shutil
import subprocess
import sys
from pathlib import (
    Path,
)

import pytest


@pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("cmake"),
    reason="Requires GNU/Linux and CMake",
)
def test_source_build_selection(tmp_path: Path) -> None:
    source = tmp_path / "source"
    install = source / "install"
    install.mkdir(parents=True)
    scripts = Path(__file__).parents[2] / "install"
    script = shutil.copy2(scripts / "build_cc.sh", install)
    for helper in ("build_native.sh", "build_parallel.sh"):
        shutil.copy2(scripts / helper, install)
    # A language-free project exercises the wrapper without compiling DeePMD.
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.20)\nproject(selectors NONE)\n"
    )
    build = source / "build"
    subprocess.run(
        [
            "cmake",
            "-S",
            source,
            "-B",
            build,
            "-DDEEPMD_C_ROOT=/opt/prebuilt",
            "-DENABLE_PYTORCH=OFF",
        ],
        check=True,
        capture_output=True,
    )
    env = {
        **os.environ,
        "CMAKE_ARGS": "",
        "INSTALL_PREFIX": str(tmp_path / "install"),
    }
    builds = (("cuda", ""), ("rocm", "/opt/lammps source"), ("cpu", ""))
    for variant, override in builds:
        subprocess.run(
            ["bash", script],
            cwd=tmp_path,
            env={**env, "DP_VARIANT": variant, "LAMMPS_SOURCE_ROOT": override},
            check=True,
            capture_output=True,
        )
        cache = {
            line.split(":", 1)[0]: line.split("=", 1)[1]
            for line in (build / "CMakeCache.txt").read_text().splitlines()
            if line and not line.startswith(("#", "//"))
        }
        assert not cache.get("DEEPMD_C_ROOT")
        assert cache["ENABLE_PYTORCH"] in {"TRUE", "ON", "1"}
        for device in ("cuda", "rocm"):
            flag = cache.get(f"USE_{device.upper()}_TOOLKIT")
            assert (flag in {"TRUE", "ON", "1"}) == (variant == device)
        if override:
            assert cache["LAMMPS_SOURCE_ROOT"] == override
            assert "LAMMPS_VERSION" not in cache
        else:
            assert "LAMMPS_SOURCE_ROOT" not in cache
            assert cache["LAMMPS_VERSION"]
