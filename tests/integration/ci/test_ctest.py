# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare CTest registration against execution in an independent build tree."""

import subprocess
from pathlib import (
    Path,
)

from tests.cases.data.paths import (
    REPO_ROOT,
)


def test_registered_native_cases(tmp_path: Path) -> None:
    (tmp_path / "CMakeLists.txt").write_text(
        """
        cmake_minimum_required(VERSION 3.21)
        project(test_registration NONE)
        enable_testing()
        add_test(NAME api.deviation COMMAND "${CMAKE_COMMAND}" -E true)
        add_test(NAME api.program COMMAND "${CMAKE_COMMAND}" -E true)
        add_test(NAME api.extra COMMAND "${CMAKE_COMMAND}" -E true)
        """
    )
    build = tmp_path / "build"
    subprocess.run(["cmake", "-S", tmp_path, "-B", build], check=True)
    command = [REPO_ROOT / "tools/ci/testing/check_ctest.sh", build]
    subprocess.run(command, cwd=tmp_path, check=True)
    # A disabled case leaves CTest's exit status successful.
    with (tmp_path / "CMakeLists.txt").open("a") as stream:
        stream.write("set_tests_properties(api.extra PROPERTIES DISABLED TRUE)\n")
    subprocess.run(["cmake", "-S", tmp_path, "-B", build], check=True)
    result = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert result.returncode != 0
    assert "required case skipped" in result.stderr
