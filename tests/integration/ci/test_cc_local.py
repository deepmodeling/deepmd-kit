# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise native model generation, reuse and CTest with a minimal project."""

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

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("cmake"),
    reason="Requires Linux and CMake",
)


def test_models_and_ctest(tmp_path: Path) -> None:
    script = REPO_ROOT / "tools/ci/test_cc_local.sh"
    build = tmp_path / "build"
    libs = tmp_path / "prefix/lib"
    libs.mkdir(parents=True)
    for name in ("deepmd_c", "deepmd_op_pt", "deepmd_runtime"):
        (libs / f"lib{name}.so").touch()
    (tmp_path / "CMakeLists.txt").write_text(
        """
        cmake_minimum_required(VERSION 3.21)
        project(fixtures NONE)
        enable_testing()
        file(WRITE "${CMAKE_BINARY_DIR}/tests/models.txt" "sample.pt2\\n")
        add_custom_target(deepmd_test_models
            COMMAND "${CMAKE_COMMAND}" -E copy input.pt2 tests/models/sample.pt2)
        add_test(NAME read_model COMMAND "${CMAKE_COMMAND}" -E compare_files
                 tests/models/sample.pt2 expected.pt2)
        """
    )
    subprocess.run(["cmake", "-S", tmp_path, "-B", build], check=True)
    env = {
        **os.environ,
        "BUILD_TMP_DIR": str(build),
        "INSTALL_PREFIX": str(libs.parent),
        "DEEPMD_TEST_MODEL_DIR": str(build / "tests/models"),
    }

    def run(reuse: bool) -> int:
        return subprocess.run(
            [script, "--installed"],
            cwd=tmp_path,
            env={**env, "DP_REUSE_GENERATED_PT_MODELS": str(int(reuse))},
            check=False,
        ).returncode

    (build / "expected.pt2").write_bytes(b"weights")
    assert run(reuse=False) != 0
    assert run(reuse=True) != 0
    (build / "input.pt2").write_bytes(b"weights")
    assert run(reuse=False) == 0
    (build / "input.pt2").unlink()
    assert run(reuse=True) == 0
    (build / "expected.pt2").write_bytes(b"other")
    assert run(reuse=True) != 0
    assert len(list((build / "reports").glob("run.*/ctest.xml"))) == 3
