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

from ...cases.paths import (
    REPO_ROOT,
)


@pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("cmake"),
    reason="Requires GNU/Linux and CMake",
)
def test_source_build_selection(tmp_path: Path) -> None:
    source = tmp_path / "project"
    scripts = REPO_ROOT / "tools" / "build"
    install = shutil.copytree(scripts, source / "tools" / "build")
    # A language-free project exercises CMake option selection without compilers.
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.20)\nproject(selectors NONE)\n"
    )
    build = tmp_path / "native build"
    env = {
        **os.environ,
        "CMAKE_ARGS": "",
        "BUILD_TMP_DIR": str(build),
        "INSTALL_PREFIX": str(tmp_path / "install"),
        "DEEPMD_C_ROOT": "",
        "DP_ENABLE_PYTORCH": "",
    }

    def configure(*args: str, **variables: str) -> dict[str, str]:
        subprocess.run(
            [install / "build_cc.sh", *args],
            cwd=tmp_path,
            env={**env, **variables},
            check=True,
            capture_output=True,
        )
        return {
            line.split(":", 1)[0]: line.split("=", 1)[1]
            for line in (build / "CMakeCache.txt").read_text().splitlines()
            if line and not line.startswith(("#", "//"))
        }

    imported = configure(
        "-DENABLE_PYTORCH=OFF", "-DLAMMPS_DIR=/host", DEEPMD_C_ROOT="/opt/prebuilt"
    )
    assert imported["DEEPMD_C_ROOT"] == "/opt/prebuilt"
    assert imported["ENABLE_PYTORCH"] == "OFF"
    builds = (
        ("cuda", "", ""),
        ("rocm", "/opt/lammps source", "custom-tag"),
        ("cpu", "", "custom-tag"),
    )
    for variant, override, version in builds:
        cache = configure(
            DP_VARIANT=variant, LAMMPS_SOURCE_ROOT=override, LAMMPS_VERSION=version
        )
        assert not cache.get("DEEPMD_C_ROOT")
        assert not cache.get("LAMMPS_DIR")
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
            if version:
                assert cache["LAMMPS_VERSION"] == version

    configure("-DBUILD_NODEJS_IF=ON", "-DDEEPMD_LAMMPS_KOKKOS=ON", "-DKokkos_DIR=/host")
    package = configure("--package-c", DP_VARIANT="cpu", DP_ENABLE_PYTORCH="0")
    assert not package.get("BUILD_NODEJS_IF")
    assert not package.get("DEEPMD_LAMMPS_KOKKOS")
    assert not package.get("Kokkos_DIR")
    assert package["ENABLE_PYTORCH"] == "0"
    assert not package.get("LAMMPS_VERSION")
    assert not package.get("LAMMPS_SOURCE_ROOT")
