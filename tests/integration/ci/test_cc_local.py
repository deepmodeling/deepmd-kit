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
        set(model_dir "${CMAKE_BINARY_DIR}/generated/fixtures")
        file(MAKE_DIRECTORY "${model_dir}")
        file(WRITE "${CMAKE_BINARY_DIR}/tests/model_dir.txt" "${model_dir}\\n")
        add_custom_target(deepmd_test_models
            COMMAND "${CMAKE_COMMAND}" -E copy input.pt2 "${model_dir}/sample.pt2")
        add_test(NAME read_model COMMAND "${CMAKE_COMMAND}" -E compare_files
                 "${model_dir}/sample.pt2" expected.pt2)
        """
    )
    subprocess.run(["cmake", "-S", tmp_path, "-B", build], check=True)
    env = {
        **os.environ,
        "BUILD_TMP_DIR": str(build),
        "INSTALL_PREFIX": str(libs.parent),
        "DEEPMD_TEST_MODEL_DIR": str(tmp_path / "other-models"),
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


def test_lsan_default_model_dir_and_explicit_override(tmp_path: Path) -> None:
    """Isolate default LSAN fixtures while preserving explicit user directories."""
    source = tmp_path / "project"
    source.mkdir()
    (source / "CMakeLists.txt").write_text(
        f"""
        cmake_minimum_required(VERSION 3.25.2)
        project(test_models NONE)
        set(BUILD_CPP_IF OFF)
        add_subdirectory("{REPO_ROOT.as_posix()}/tests" tests)
        get_directory_property(
          resolved_dir DIRECTORY "{REPO_ROOT.as_posix()}/tests"
          DEFINITION DEEPMD_TEST_MODEL_DIR)
        get_directory_property(
          resolved_lsan DIRECTORY "{REPO_ROOT.as_posix()}/tests"
          DEFINITION DEEPMD_TEST_LSAN)
        file(WRITE "${{CMAKE_BINARY_DIR}}/state.txt"
             "${{resolved_lsan}}\\n${{resolved_dir}}\\n")
        """,
        encoding="utf-8",
    )
    base_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"DEEPMD_TEST_MODEL_DIR", "CXXFLAGS"}
    }

    def configure(
        build_dir: Path, *args: str, env_overrides: dict[str, str] | None = None
    ) -> tuple[str, Path]:
        env = {**base_env, **(env_overrides or {})}
        subprocess.run(
            ["cmake", "-S", source, "-B", build_dir, *args],
            cwd=tmp_path,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        lsan, directory = (build_dir / "state.txt").read_text().splitlines()
        return lsan, Path(directory)

    reused = tmp_path / "build-default"
    assert configure(reused) == ("FALSE", (reused / "tests/models").resolve())
    assert configure(reused, "-DCMAKE_CXX_FLAGS=-fsanitize=leak") == (
        "TRUE",
        (reused / "tests/models-lsan").resolve(),
    )
    assert configure(reused, "-DCMAKE_CXX_FLAGS=") == (
        "FALSE",
        (reused / "tests/models").resolve(),
    )

    explicit = (tmp_path / "explicit-models").resolve()
    assert configure(
        reused,
        "-DCMAKE_CXX_FLAGS=-fsanitize=leak",
        f"-DDEEPMD_TEST_MODEL_DIR={explicit}",
    ) == ("TRUE", explicit)

    env_explicit = (tmp_path / "env-models").resolve()
    assert configure(
        tmp_path / "build-env",
        "-DCMAKE_CXX_FLAGS=-fsanitize=leak",
        env_overrides={"DEEPMD_TEST_MODEL_DIR": str(env_explicit)},
    ) == ("TRUE", env_explicit)


def test_lammps_citations_python_selection(tmp_path: Path) -> None:
    """Forward explicit FindPython selectors and preserve external host discovery."""
    source = tmp_path / "host"
    source.mkdir()
    (source / "CMakeLists.txt").write_text(
        f"""
        cmake_minimum_required(VERSION 3.25.2)
        project(lammps_host NONE)
        include("{REPO_ROOT.as_posix()}/cmake/Sources.cmake")
        include("{REPO_ROOT.as_posix()}/src/integrations/lammps/lammps.cmake")
        """,
        encoding="utf-8",
    )
    trace = tmp_path / "python-trace.log"
    wrapped = tmp_path / "wrapped_python"
    wrapped.write_text(
        f'#!/bin/sh\nprintf "%s\\n" "$*" >> "{trace}"\nexec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    wrapped.chmod(0o755)
    bad = tmp_path / "bad_python"
    bad.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    bad.chmod(0o755)

    cmake_bin = shutil.which("cmake")
    assert cmake_bin is not None
    narrow_path = os.pathsep.join(
        dict.fromkeys([str(Path(cmake_bin).parent), "/usr/bin", "/bin"])
    )
    narrow_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"CONDA_PREFIX", "CONDA_DEFAULT_ENV", "VIRTUAL_ENV"}
    }
    narrow_env["PATH"] = narrow_path

    def configure_and_build(
        build_dir: Path, *cmake_args: str, build: bool = True
    ) -> int:
        subprocess.run(
            ["cmake", "-S", source, "-B", build_dir, *cmake_args],
            cwd=tmp_path,
            env=narrow_env,
            check=True,
            capture_output=True,
            text=True,
        )
        if not build:
            return 0
        return subprocess.run(
            ["cmake", "--build", build_dir, "--target", "deepmd_lmp_citations"],
            cwd=tmp_path,
            env=narrow_env,
            check=False,
            capture_output=True,
            text=True,
        ).returncode

    # Pure C++ / external host configuration stays deferred until target build.
    assert configure_and_build(tmp_path / "b-deferred", build=False) == 0

    b_explicit = tmp_path / "b-explicit"
    assert configure_and_build(b_explicit, f"-DPython_EXECUTABLE={wrapped}") == 0
    header = (b_explicit / "deepmd_citations.h").read_text(encoding="utf-8")
    assert "software_key" in header
    assert "generate_citations.py" in trace.read_text(encoding="utf-8")

    trace.unlink()
    b_host_py3 = tmp_path / "b-host-py3"
    assert configure_and_build(b_host_py3, f"-DPython3_EXECUTABLE={wrapped}") == 0
    assert (b_host_py3 / "deepmd_citations.h").read_text(encoding="utf-8") == header
    assert "generate_citations.py" in trace.read_text(encoding="utf-8")

    b_fallback = tmp_path / "b-fallback"
    assert (
        configure_and_build(
            b_fallback,
            f"-DPython3_EXECUTABLE={bad}",
            f"-DPython_ROOT_DIR={sys.prefix}",
        )
        == 0
    )
    assert (b_fallback / "deepmd_citations.h").read_text(encoding="utf-8") == header

    assert configure_and_build(tmp_path / "b-bad", f"-DPython_EXECUTABLE={bad}") != 0
