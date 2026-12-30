# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for the PEP 517 build backend, dynamic metadata, and package specs."""

from __future__ import (
    annotations,
)

import importlib
import os
import sys
from typing import (
    TYPE_CHECKING,
)

import pytest
from packaging.requirements import (
    Requirement,
)

from tools import build_backend as backend
from tools.build_backend import (
    config,
)
from tools.build_backend.dynamic_metadata import (
    dynamic_metadata,
    dynamic_wheel,
)

from ...cases.paths import (
    REPO_ROOT,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )


@pytest.fixture(autouse=True)
def build_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run frontend hooks from the project root with explicit build options."""
    monkeypatch.chdir(REPO_ROOT)
    for key in (
        "CMAKE_ARGS",
        "SKBUILD_CMAKE_ARGS",
        "SKBUILD_CMAKE_DEFINE",
        "SKBUILD_WHEEL_PLATLIB",
        "DP_VARIANT",
        "DP_ENABLE_IPI",
        "DP_LAMMPS_VERSION",
        "DP_ENABLE_LAMMPS_KOKKOS",
        "DP_ENABLE_PYTORCH",
        "DP_BUILD_TESTING",
        "DP_ENABLE_NATIVE_OPTIMIZATION",
        "CIBUILDWHEEL",
        "CUDA_VERSION",
        "PYTORCH_ROOT",
        "PYTORCH_VERSION",
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.mark.parametrize("interface", ["python", "ipi", "lammps"])
def test_python_build_interfaces(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    interface: str,
) -> None:
    (tmp_path / "version.py").write_text('__version__ = "2.11.0+cpu"\n')
    monkeypatch.setenv("PYTORCH_ROOT", str(tmp_path))
    if interface == "ipi":
        monkeypatch.setenv("DP_ENABLE_IPI", "1")
    elif interface == "lammps":
        monkeypatch.setenv("DP_LAMMPS_VERSION", "test-version")

    resolved = config.resolve_build_config()
    defines = resolved.settings
    assert defines["cmake.define.ENABLE_PYTORCH"] == "1"
    assert defines["cmake.define.PYTORCH_ROOT"] == str(tmp_path)
    assert resolved.build_requires == ()
    assert resolved.runtime_requires == ("torch==2.11.0.*",)
    assert defines["cmake.define.BUILD_PY_IF"] == "1"
    assert defines["cmake.define.BUILD_CPP_IF"] == (
        "0" if interface == "python" else "1"
    )
    assert defines["cmake.define.DEEPMD_INSTALL_SDK"] == "0"
    assert defines["cmake.define.ENABLE_IPI"] == ("1" if interface == "ipi" else "0")
    assert defines["cmake.define.LAMMPS_VERSION"] == (
        "test-version" if interface == "lammps" else ""
    )
    with config.wheel_settings():
        scripts = dynamic_metadata({"field": "scripts"}, {})["scripts"]
    assert scripts["dp"] == "deepmd.cli.main:main"
    assert ("dp_ipi" in scripts) == (interface == "ipi")


def test_lammps_kokkos_build_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DP_ENABLE_PYTORCH", "0")
    monkeypatch.setenv("DP_ENABLE_LAMMPS_KOKKOS", "1")
    with pytest.raises(RuntimeError, match="requires DP_LAMMPS_VERSION"):
        config.resolve_build_config()

    monkeypatch.setenv("DP_LAMMPS_VERSION", "stable_22Jul2025_update4")
    defines = config.resolve_build_config().settings
    assert defines["cmake.define.DEEPMD_LAMMPS_KOKKOS"] == "1"

    for disabled in (None, "0"):
        if disabled is None:
            monkeypatch.delenv("DP_ENABLE_LAMMPS_KOKKOS", raising=False)
        else:
            monkeypatch.setenv("DP_ENABLE_LAMMPS_KOKKOS", disabled)
        defines = config.resolve_build_config().settings
        assert defines["cmake.define.DEEPMD_LAMMPS_KOKKOS"] == "0"


def test_no_none_paths_and_strict_booleans(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "find_torch", lambda _: None)
    defines = config.resolve_build_config().settings
    assert defines["cmake.define.PYTORCH_ROOT"] == ""

    monkeypatch.setenv("DP_ENABLE_PYTORCH", "maybe")
    with pytest.raises(ValueError, match="DP_ENABLE_PYTORCH"):
        config.resolve_build_config()


@pytest.mark.parametrize(
    ("cuda_version", "supported"),
    [
        ("", True),
        ("12.2", True),
        ("13.0", True),
        ("11.8", False),
        ("14.0", False),
    ],
)
def test_cuda_version_validation(
    monkeypatch: pytest.MonkeyPatch,
    cuda_version: str,
    supported: bool,
) -> None:
    monkeypatch.setenv("DP_ENABLE_PYTORCH", "0")
    monkeypatch.setenv("CIBUILDWHEEL", "1")
    monkeypatch.setenv("CUDA_VERSION", cuda_version)
    if supported:
        config.resolve_build_config()
    else:
        with pytest.raises(RuntimeError, match="Unsupported CUDA version"):
            config.resolve_build_config()


@pytest.mark.parametrize(
    "version", ["2.0.1", "2.1.0", "2.2.0", "2.3.0", "2.5.1", "2.11.0", ""]
)
def test_torch_build_and_runtime_versions(
    monkeypatch: pytest.MonkeyPatch,
    version: str,
) -> None:
    monkeypatch.setattr(config, "find_torch", lambda _: None)
    monkeypatch.setenv("PYTORCH_VERSION", version)
    if version == "2.0.1":
        with pytest.raises(RuntimeError, match=r"torch>=2\.1\.0"):
            config.resolve_build_config()
        return

    expected = f"torch=={version}.*" if version else "torch>=2.1.0"
    for requires in (
        backend.get_requires_for_build_wheel(),
        backend.get_requires_for_build_editable(),
    ):
        assert expected in requires
        bindings = [s for s in requires if Requirement(s).name == "vesin-torch"]
        assert bool(bindings) == (not version)
    with config.wheel_settings():
        runtime = dynamic_metadata({"field": "dependencies"}, {})["dependencies"]
    assert [s for s in runtime if Requirement(s).name == "torch"] == [expected]
    requirements = {Requirement(s).name: Requirement(s) for s in runtime}
    if version in ("2.1.0", "2.2.0"):
        assert "vesin" not in requirements
        assert "vesin-torch" not in requirements
        return

    assert requirements["vesin"].extras == {"torch"}
    for name in ("vesin", "vesin-torch"):
        assert "0.5.9" not in requirements[name].specifier
        assert "0.6" in requirements[name].specifier
        for system, machine, supported in (
            ("Darwin", "x86_64", False),
            ("Darwin", "arm64", True),
            ("Linux", "x86_64", True),
            ("Windows", "AMD64", True),
        ):
            assert (
                requirements[name].marker.evaluate(
                    {"platform_system": system, "platform_machine": machine}
                )
                is supported
            )


def test_python_only_build_and_optional_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("DP_ENABLE_PYTORCH", "0")
    monkeypatch.setenv("PYTORCH_ROOT", str(tmp_path / "missing"))
    monkeypatch.setenv("PYTORCH_VERSION", "2.11.0")
    for requires in (
        backend.get_requires_for_build_wheel(),
        backend.get_requires_for_build_editable(),
    ):
        assert all(Requirement(s).name != "torch" for s in requires)
    defines = config.resolve_build_config().settings
    assert defines["cmake.define.ENABLE_PYTORCH"] == "0"
    assert defines["cmake.define.BUILD_CPP_IF"] == "0"
    assert defines["cmake.define.PYTORCH_ROOT"] == ""
    with config.wheel_settings():
        runtime = dynamic_metadata({"field": "dependencies"}, {})["dependencies"]
    assert "torch>=2.1.0" in runtime
    required = {Requirement(s).name: Requirement(s) for s in runtime}
    assert {"torch", "vesin", "vesin-torch", "nvalchemi-toolkit-ops"} <= required.keys()
    ops = required["nvalchemi-toolkit-ops"]
    for python, system, machine, expected in (
        ("3.10", "Linux", "x86_64", False),
        ("3.11", "Linux", "x86_64", True),
        ("3.14", "Darwin", "arm64", True),
        ("3.15", "Linux", "x86_64", False),
        ("3.13", "Darwin", "x86_64", False),
        ("3.12", "Windows", "AMD64", False),
    ):
        assert (
            ops.marker.evaluate(
                {
                    "python_version": python,
                    "platform_system": system,
                    "platform_machine": machine,
                }
            )
            is expected
        )
    pyproject = config.read_pyproject()
    extras = pyproject["project"]["optional-dependencies"]
    assert set(extras) == {
        "cu12",
        "cu13",
        "nvalchemi",
        "lmp",
        "ipi",
        "mpi",
        "dpa-adapt",
        "gui",
        "test",
    }
    assert {Requirement(s).name for s in extras["nvalchemi"]} == {"nvalchemi-toolkit"}
    assert "nvalchemi-toolkit" not in required
    assert "warp-lang" not in required
    for requirements in extras.values():
        assert requirements
        assert {Requirement(s).name for s in requirements}.isdisjoint(
            {*required, "warp-lang"}
        )

    # CUDA 12 and CUDA 13 runtime extras are complete and declared conflicting for uv.
    assert "nvidia-nvjitlink-cu12" in extras["cu12"]
    assert {
        "nvidia-cuda-runtime",
        "nvidia-cublas",
        "nvidia-nvjitlink",
        "nvidia-cudnn-cu13",
    } <= set(extras["cu13"])
    conflicts = pyproject["tool"]["uv"]["conflicts"]
    assert [{"extra": "cu12"}, {"extra": "cu13"}] in conflicts
    assert [{"group": "pin_pytorch_cpu"}, {"group": "pin_pytorch_gpu"}] in conflicts
    assert any(
        Requirement(s).name == "warp-lang"
        for s in pyproject["dependency-groups"]["pin_pytorch_gpu"]
    )


def test_cibuildwheel_pins_stay_build_time_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("CIBUILDWHEEL", "1")
    monkeypatch.setenv("CUDA_VERSION", "13.0")
    monkeypatch.setenv("DP_ENABLE_IPI", "1")
    with monkeypatch.context() as context:
        context.setattr(config, "find_torch", lambda _: None)
        build_reqs = backend.get_requires_for_build_wheel()
        pins = config.read_pyproject()["dependency-groups"]["pin_pytorch_cpu"]
        assert set(pins) <= set(build_reqs)
        monkeypatch.setenv("PYTORCH_VERSION", "2.10.0")
        explicit = backend.get_requires_for_build_wheel()
        assert [s for s in explicit if Requirement(s).name == "torch"] == [
            "torch==2.10.0.*"
        ]

    # The actual package takes precedence over the fallback build dependency.
    monkeypatch.setenv("PYTORCH_ROOT", str(tmp_path))
    (tmp_path / "version.py").write_text('__version__ = "2.11.0+cpu"\n')
    with config.wheel_settings():
        runtime = dynamic_metadata({"field": "dependencies"}, {})["dependencies"]
    assert "torch==2.11.0.*" in runtime
    assert ("mpich" in runtime) == (sys.platform in {"linux", "darwin"})

    # A source distribution carries host-independent defaults.
    assert dynamic_wheel({"field": "dependencies"}) == {"dependencies": True}
    assert dynamic_wheel({"field": "scripts"}) == {"scripts": True}
    defaults = dynamic_metadata({"field": "dependencies"}, {})["dependencies"]
    assert "torch>=2.1.0" in defaults
    assert "mpich" not in defaults
    scripts = dynamic_metadata({"field": "scripts"}, {})["scripts"]
    assert "dp_ipi" not in scripts


def test_explicit_torch_root_and_version(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    (tmp_path / "torch").mkdir()
    selected = tmp_path / "alternate"
    monkeypatch.setenv("PYTORCH_ROOT", str(selected))
    with pytest.raises(RuntimeError, match="PYTORCH_ROOT"):
        config.resolve_build_config()

    selected.mkdir()
    for version in ("2.10.0", "2.11.0"):
        (selected / "version.py").write_text(f"__version__ = {version!r}\n")
        build = config.resolve_build_config()
        assert build.settings["cmake.define.PYTORCH_ROOT"] == str(selected)
        assert build.runtime_requires == (f"torch=={version}.*",)

    # CMake's explicit Torch package takes precedence over the environment.
    package = tmp_path / "torch"
    (package / "version.py").write_text('__version__ = "2.12.0+cu130"\n')
    directory = package / "share" / "cmake" / "Torch"
    directory.mkdir(parents=True)
    for name, path in (("Torch_DIR", directory), ("Torch_ROOT", package)):
        build = config.resolve_build_config({f"cmake.define.{name}": str(path)})
        assert build.settings["cmake.define.DEEPMD_TORCH_VERSION"] == "2.12.0"
        assert build.runtime_requires == ("torch==2.12.0.*",)

    # pip isolates imports while retaining the target interpreter's platlib.
    monkeypatch.delenv("PYTORCH_ROOT")
    monkeypatch.setattr(config, "find_spec", lambda _: None)
    monkeypatch.setattr(config, "get_path", lambda _: str(tmp_path))
    build = config.resolve_build_config(state="editable")
    assert build.runtime_requires == ("torch==2.12.0.*",)
    assert not build.build_requires


def test_joint_build_respects_explicit_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DP_ENABLE_PYTORCH", "0")
    monkeypatch.setenv("SKBUILD_CMAKE_ARGS", "-DDEEPMD_ENABLE_DPA4_FP64=ON")
    monkeypatch.setenv("SKBUILD_CMAKE_VERSION", ">=3.26")
    user = {
        "cmake.define.BUILD_CPP_IF": "ON",
        "cmake.define.DEEPMD_INSTALL_SDK": "ON",
        "cmake.define.CMAKE_PREFIX_PATH": "/custom;/other",
        "cmake.define.Torch_DIR": "/custom/torch",
        "install.components": "python",
    }
    settings = config.resolve_build_config(user).settings
    assert settings.items() >= user.items()
    assert "wheel.platlib" not in settings
    assert settings["cmake.define.BUILD_PY_IF"] == "1"
    assert settings["cmake.define.ENABLE_IPI"] == "0"
    assert os.environ["SKBUILD_CMAKE_ARGS"] == "-DDEEPMD_ENABLE_DPA4_FP64=ON"
    assert os.environ["SKBUILD_CMAKE_VERSION"] == ">=3.26"

    wheel = config.resolve_build_config().settings
    assert wheel["wheel.platlib"] == "false"
    assert wheel["cmake.define.DEEPMD_INSTALL_SDK"] == "0"
    assert wheel["cmake.define.BUILD_CPP_IF"] == "0"


def test_wheel_tag_follows_cmake_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DP_ENABLE_PYTORCH", "0")
    monkeypatch.setenv("SKBUILD_CMAKE_DEFINE", "BUILD_CPP_IF=ON")
    assert "wheel.platlib" not in config.resolve_build_config().settings

    # cmake.args follows definitions. SKBUILD_CMAKE_ARGS replaces that list,
    # and CMAKE_ARGS appends to the effective arguments.
    user = {"cmake.args": ["-D", "BUILD_CPP_IF:BOOL=OFF"]}
    assert config.resolve_build_config(user).settings["wheel.platlib"] == "false"
    monkeypatch.setenv("SKBUILD_CMAKE_ARGS", "-DBUILD_CPP_IF=ON")
    assert "wheel.platlib" not in config.resolve_build_config(user).settings
    monkeypatch.setenv("CMAKE_ARGS", "-DBUILD_CPP_IF=OFF")
    assert config.resolve_build_config(user).settings["wheel.platlib"] == "false"
    monkeypatch.setattr(config, "find_torch", lambda _: None)
    monkeypatch.setenv("PYTORCH_VERSION", "2.11.0")
    monkeypatch.setenv("CMAKE_ARGS", "-DBUILD_CPP_IF=OFF -DENABLE_PYTORCH=ON")
    assert "wheel.platlib" not in config.resolve_build_config(user).settings
    for requirements in (
        backend.get_requires_for_build_wheel,
        backend.get_requires_for_build_editable,
    ):
        assert "torch==2.11.0.*" in requirements(user)

    monkeypatch.setenv("DP_ENABLE_PYTORCH", "1")
    monkeypatch.setenv("CMAKE_ARGS", "-DENABLE_PYTORCH=OFF -DENABLE_IPI=ON")
    monkeypatch.setenv("PYTORCH_ROOT", "/unused")
    assert all(
        Requirement(spec).name != "torch"
        for spec in backend.get_requires_for_build_wheel(user)
    )
    with config.wheel_settings(user):
        scripts = dynamic_metadata({"field": "scripts"}, {})["scripts"]
        assert scripts["dp_ipi"] == "deepmd.cli.ipi:dp_ipi"


def test_backend_import_and_idempotent_rocm_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SKBUILD_CMAKE_ARGS", raising=False)
    monkeypatch.delenv("SKBUILD_CMAKE_VERSION", raising=False)
    importlib.reload(backend)
    assert "SKBUILD_CMAKE_ARGS" not in os.environ
    assert "SKBUILD_CMAKE_VERSION" not in os.environ

    monkeypatch.setenv("DP_ENABLE_PYTORCH", "0")
    monkeypatch.setenv("DP_VARIANT", "rocm")
    monkeypatch.setenv("HIPFLAGS", "-O2")
    monkeypatch.setenv("HIP_HIPCC_FLAGS", "--offload-arch=gfx90a")
    for _ in range(2):
        with config.wheel_settings():
            assert os.environ["HIPFLAGS"] == "-O2 --offload-arch=gfx90a"
        assert os.environ["HIPFLAGS"] == "-O2"


@pytest.mark.parametrize(
    ("variant", "enabled", "home", "expected"),
    [
        ("cuda", "1", None, True),
        ("cuda", "1", "/opt/cuda", False),
        ("cuda", "0", None, False),
        ("cpu", "1", None, False),
    ],
)
def test_pytorch_cuda_home_warning(
    monkeypatch: pytest.MonkeyPatch,
    recwarn: pytest.WarningsRecorder,
    variant: str,
    enabled: str,
    home: str | None,
    expected: bool,
) -> None:
    monkeypatch.setenv("DP_ENABLE_PYTORCH", enabled)
    monkeypatch.setenv("DP_VARIANT", variant)
    monkeypatch.setenv("CUDAToolkit_ROOT", "/opt/cuda")
    if home is None:
        monkeypatch.delenv("CUDA_HOME", raising=False)
    else:
        monkeypatch.setenv("CUDA_HOME", home)
    monkeypatch.setattr(config, "find_torch", lambda _: None)
    config.resolve_build_config()
    assert any("CUDA_HOME is unset" in str(w.message) for w in recwarn) == expected
