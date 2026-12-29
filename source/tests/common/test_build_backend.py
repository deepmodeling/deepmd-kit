# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for the PEP 517 build backend, dynamic metadata, and package specs."""

from __future__ import (
    annotations,
)

import importlib
import os
import sys
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import pytest
from packaging.requirements import (
    Requirement,
)

if TYPE_CHECKING:
    from types import (
        ModuleType,
    )

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def backend_modules(monkeypatch: pytest.MonkeyPatch):
    """Import checkout-only ``backend`` modules with clean environment and caches."""
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    monkeypatch.chdir(REPO_ROOT)
    for key in (
        "DP_VARIANT",
        "DP_ENABLE_IPI",
        "DP_LAMMPS_VERSION",
        "DP_ENABLE_LAMMPS_KOKKOS",
        "DP_ENABLE_TENSORFLOW",
        "DP_ENABLE_PYTORCH",
        "DP_BUILD_TESTING",
        "DP_ENABLE_NATIVE_OPTIMIZATION",
        "CIBUILDWHEEL",
        "CUDA_VERSION",
        "TENSORFLOW_ROOT",
        "PYTORCH_ROOT",
        "TENSORFLOW_VERSION",
        "PYTORCH_VERSION",
    ):
        monkeypatch.delenv(key, raising=False)

    from backend import (
        config,
        dp_backend,
        dynamic_metadata,
        frameworks,
    )

    config.resolve_build_config.cache_clear()
    dynamic_metadata.build_state("wheel")
    yield config, frameworks, dynamic_metadata, dp_backend
    config.resolve_build_config.cache_clear()
    dynamic_metadata.build_state("wheel")


def _disable_ml_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DP_ENABLE_TENSORFLOW", "0")
    monkeypatch.setenv("DP_ENABLE_PYTORCH", "0")


@pytest.mark.parametrize("interface", ["python", "ipi", "lammps"])
@pytest.mark.parametrize("tensorflow", ["0", "1", None])
def test_cpp_interface_respects_tensorflow_selection(
    monkeypatch: pytest.MonkeyPatch,
    backend_modules,
    interface: str,
    tensorflow: str | None,
) -> None:
    config, frameworks, _, _ = backend_modules
    monkeypatch.setenv("DP_ENABLE_PYTORCH", "1")
    if tensorflow is not None:
        monkeypatch.setenv("DP_ENABLE_TENSORFLOW", tensorflow)
    if interface == "ipi":
        monkeypatch.setenv("DP_ENABLE_IPI", "1")
    elif interface == "lammps":
        monkeypatch.setenv("DP_LAMMPS_VERSION", "test-version")
    tf_enabled = tensorflow != "0"

    def fake_discover(module_name: str, root_env: str) -> str:
        if module_name == "tensorflow":
            assert tf_enabled, "Disabled TensorFlow must not be discovered"
            return "/mock/tensorflow"
        if module_name == "torch":
            return "/mock/torch"
        raise AssertionError(module_name)

    monkeypatch.setattr(config, "discover_package", fake_discover)
    monkeypatch.setattr(frameworks, "read_tf_version", lambda path: "2.20.0")
    monkeypatch.setattr(frameworks, "read_pt_version", lambda path: "2.11.0")
    config.resolve_build_config.cache_clear()

    resolved = config.resolve_build_config()
    defines = dict(resolved.cmake_defines)
    assert defines["ENABLE_TENSORFLOW"] == ("1" if tf_enabled else "0")
    assert defines["TENSORFLOW_ROOT"] == ("/mock/tensorflow" if tf_enabled else "")
    assert defines["TENSORFLOW_VERSION"] == resolved.tf_version
    assert resolved.tf_version == ("2.20.0" if tf_enabled else "")
    assert defines["ENABLE_PYTORCH"] == "1"
    assert defines["PYTORCH_ROOT"] == "/mock/torch"
    assert resolved.pt_version == "2.11.0"
    assert defines["BUILD_PY_IF"] == "1"
    assert defines["BUILD_CPP_IF"] == ("0" if interface == "python" else "1")
    assert defines["DEEPMD_INSTALL_SDK"] == "0"
    assert defines["ENABLE_IPI"] == ("1" if interface == "ipi" else "0")
    assert defines["LAMMPS_VERSION"] == (
        "test-version" if interface == "lammps" else ""
    )
    assert ("dp_ipi" in dict(resolved.extra_scripts)) == (interface == "ipi")


def test_lammps_kokkos_build_flags(
    monkeypatch: pytest.MonkeyPatch, backend_modules
) -> None:
    config, _, _, _ = backend_modules
    _disable_ml_backends(monkeypatch)
    monkeypatch.setenv("DP_ENABLE_LAMMPS_KOKKOS", "1")
    with pytest.raises(RuntimeError, match="requires DP_LAMMPS_VERSION"):
        config.resolve_build_config()

    monkeypatch.setenv("DP_LAMMPS_VERSION", "stable_22Jul2025_update4")
    config.resolve_build_config.cache_clear()
    defines = dict(config.resolve_build_config().cmake_defines)
    assert defines["DEEPMD_LAMMPS_KOKKOS"] == "1"

    for disabled in (None, "0"):
        if disabled is None:
            monkeypatch.delenv("DP_ENABLE_LAMMPS_KOKKOS", raising=False)
        else:
            monkeypatch.setenv("DP_ENABLE_LAMMPS_KOKKOS", disabled)
        config.resolve_build_config.cache_clear()
        defines = dict(config.resolve_build_config().cmake_defines)
        assert defines["DEEPMD_LAMMPS_KOKKOS"] == "0"


def test_no_none_paths_and_strict_booleans(
    monkeypatch: pytest.MonkeyPatch, backend_modules
) -> None:
    config, _, _, _ = backend_modules
    monkeypatch.setattr(config, "discover_package", lambda name, env: None)
    config.resolve_build_config.cache_clear()
    defines = dict(config.resolve_build_config().cmake_defines)
    assert defines["PYTORCH_ROOT"] == defines["TENSORFLOW_ROOT"] == ""

    monkeypatch.setenv("DP_ENABLE_PYTORCH", "maybe")
    config.resolve_build_config.cache_clear()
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
    monkeypatch: pytest.MonkeyPatch, backend_modules, cuda_version: str, supported: bool
) -> None:
    config, _, _, _ = backend_modules
    _disable_ml_backends(monkeypatch)
    monkeypatch.setenv("CIBUILDWHEEL", "1")
    monkeypatch.setenv("CUDA_VERSION", cuda_version)
    config.resolve_build_config.cache_clear()
    if supported:
        assert config.resolve_build_config().cuda_version == cuda_version
    else:
        with pytest.raises(RuntimeError, match="Unsupported CUDA version"):
            config.resolve_build_config()


@pytest.mark.parametrize("version", ["2.1.0", "2.2.0", "2.3.0", ""])
def test_vesin_and_pytorch_extra_overlay(
    monkeypatch: pytest.MonkeyPatch, backend_modules, version: str
) -> None:
    config, frameworks, dynamic_metadata, _ = backend_modules
    monkeypatch.setattr(config, "discover_package", lambda name, env: None)
    monkeypatch.setenv("DP_ENABLE_TENSORFLOW", "0")
    monkeypatch.setenv("DP_ENABLE_PYTORCH", "1")
    if version:
        monkeypatch.setenv("PYTORCH_VERSION", version)
    config.resolve_build_config.cache_clear()

    extras = dynamic_metadata.dynamic_metadata({"field": "optional-dependencies"}, {})[
        "optional-dependencies"
    ]
    requirements = {
        Requirement(spec).name.lower(): Requirement(spec) for spec in extras["torch"]
    }

    assert "warp-lang" not in requirements
    assert "nvalchemi-toolkit-ops" in requirements
    if version:
        assert str(requirements["torch"].specifier) == f"=={version}.*"
    else:
        assert str(requirements["torch"].specifier) == ">=2.1.0"

    if version in ("2.1.0", "2.2.0"):
        assert "vesin" not in requirements
        assert "vesin-torch" not in requirements
        return

    assert requirements["vesin"].extras == {"torch"}
    for name in ("vesin", "vesin-torch"):
        requirement = requirements[name]
        assert "0.5.9" not in requirement.specifier
        assert "0.6" in requirement.specifier
        for system, machine, supported in (
            ("Darwin", "x86_64", False),
            ("Darwin", "arm64", True),
            ("Linux", "x86_64", True),
            ("Windows", "AMD64", True),
        ):
            assert (
                requirement.marker.evaluate(
                    {"platform_system": system, "platform_machine": machine}
                )
                is supported
            )


def test_dynamic_metadata_shared_extras_and_orthogonal_cuda(
    monkeypatch: pytest.MonkeyPatch, backend_modules
) -> None:
    config, _, dynamic_metadata, _ = backend_modules
    _disable_ml_backends(monkeypatch)
    config.resolve_build_config.cache_clear()

    extras = dynamic_metadata.dynamic_metadata({"field": "optional-dependencies"}, {})[
        "optional-dependencies"
    ]

    # Disabling C++ framework compilation must keep pure-Python runtime extras intact.
    for required_extra in (
        "cpu",
        "gpu",
        "torch",
        "jax",
        "cu12",
        "cu13",
        "nvalchemi",
        "lmp",
        "ipi",
        "mpi",
        "dpa-adapt",
        "gui",
        "docs",
        "test",
    ):
        assert extras[required_extra], f"Extra {required_extra!r} must not be empty"

    # Generic tests use the graph operators, not the toolkit's dynamics stack.
    assert any(Requirement(s).name == "nvalchemi-toolkit-ops" for s in extras["torch"])
    assert {Requirement(s).name for s in extras["nvalchemi"]} == {
        "nvalchemi-toolkit",
        "nvalchemi-toolkit-ops",
    }
    test_requirements = {Requirement(s).name for s in extras["test"]}
    assert "nvalchemi-toolkit-ops" in test_requirements
    assert "nvalchemi-toolkit" not in test_requirements
    for extra_name in ("torch", "nvalchemi", "cu12", "cu13", "test"):
        assert all(Requirement(s).name != "warp-lang" for s in extras[extra_name])

    # CUDA 12 and CUDA 13 runtime extras are complete and declared conflicting for uv.
    assert "nvidia-nvjitlink-cu12" in extras["cu12"]
    assert {
        "nvidia-cuda-runtime",
        "nvidia-cublas",
        "nvidia-nvjitlink",
        "nvidia-cudnn-cu13",
    } <= set(extras["cu13"])
    pyproject = config.read_pyproject()
    assert [[{"extra": "cu12"}, {"extra": "cu13"}]] == pyproject["tool"]["uv"][
        "conflicts"
    ]
    assert any(
        Requirement(s).name == "warp-lang"
        for s in pyproject["dependency-groups"]["pin_pytorch_gpu"]
    )


def test_cibuildwheel_pins_stay_build_time_only(
    monkeypatch: pytest.MonkeyPatch, backend_modules
) -> None:
    config, frameworks, dynamic_metadata, _ = backend_modules
    monkeypatch.setenv("CIBUILDWHEEL", "1")
    monkeypatch.setenv("CUDA_VERSION", "13.0")
    monkeypatch.setattr(config, "discover_package", lambda name, env: None)
    config.resolve_build_config.cache_clear()

    cfg = config.resolve_build_config()
    build_reqs = frameworks.pt_build_requires(cfg)
    assert set(config.read_dependency_group("pin_pytorch_cpu")) <= set(build_reqs)

    # Explicit PYTORCH_VERSION must not conflict with pin_pytorch_cpu.
    monkeypatch.setenv("PYTORCH_VERSION", "2.10.0")
    explicit_reqs = frameworks.pt_build_requires(cfg)
    assert explicit_reqs == ["torch==2.10.0.*"]
    monkeypatch.delenv("PYTORCH_VERSION")

    # Published wheel metadata must not embed pin_pytorch_cpu's exact pin.
    monkeypatch.setattr(
        config,
        "discover_package",
        lambda name, env: "/mock/torch" if name == "torch" else None,
    )
    monkeypatch.setattr(frameworks, "read_pt_version", lambda path: "2.11.0+cpu")
    config.resolve_build_config.cache_clear()
    extras = dynamic_metadata.dynamic_metadata({"field": "optional-dependencies"}, {})[
        "optional-dependencies"
    ]
    torch_specs = [
        Requirement(s) for s in extras["torch"] if Requirement(s).name == "torch"
    ]
    assert len(torch_specs) == 1
    assert str(torch_specs[0].specifier) == "==2.11.0.*"
    assert "mpich" in extras["torch"]

    # PEP 643 dynamic_wheel declares optional-dependencies/scripts dynamic, and
    # sdist metadata skips host framework ABI overlays.
    assert dynamic_metadata.dynamic_wheel({"field": "optional-dependencies"}) == {
        "optional-dependencies": True
    }
    assert dynamic_metadata.dynamic_wheel({"field": "scripts"}) == {"scripts": True}
    dynamic_metadata.build_state("sdist")
    sdist_extras = dynamic_metadata.dynamic_metadata(
        {"field": "optional-dependencies"}, {}
    )["optional-dependencies"]
    assert "torch>=2.1.0" in sdist_extras["torch"]
    assert "mpich" not in sdist_extras["torch"]


def test_tensorflow_compat_overlay(
    monkeypatch: pytest.MonkeyPatch, backend_modules
) -> None:
    config, frameworks, dynamic_metadata, _ = backend_modules
    monkeypatch.setenv("DP_ENABLE_PYTORCH", "0")
    monkeypatch.setattr(
        config,
        "discover_package",
        lambda name, env: "/mock/tf" if name == "tensorflow" else None,
    )

    monkeypatch.setattr(frameworks, "read_tf_version", lambda path: "2.11.0")
    config.resolve_build_config.cache_clear()
    old_extras = dynamic_metadata.dynamic_metadata(
        {"field": "optional-dependencies"}, {}
    )["optional-dependencies"]
    assert "protobuf<3.20" in old_extras["cpu"]
    assert "find_libpython" in old_extras["lmp"]
    assert "find_libpython" in old_extras["ipi"]

    monkeypatch.setattr(frameworks, "read_tf_version", lambda path: "2.20.0")
    config.resolve_build_config.cache_clear()
    new_extras = dynamic_metadata.dynamic_metadata(
        {"field": "optional-dependencies"}, {}
    )["optional-dependencies"]
    assert "protobuf<3.20" not in new_extras["cpu"]
    assert "find_libpython" not in new_extras["lmp"]
    assert any(spec.startswith("tensorflow==2.20.0") for spec in new_extras["gpu"])


def test_explicit_framework_root_and_version(
    monkeypatch: pytest.MonkeyPatch,
    backend_modules: tuple[ModuleType, ...],
    tmp_path: Path,
) -> None:
    config, _, _, _ = backend_modules
    monkeypatch.setenv("DP_ENABLE_TENSORFLOW", "0")
    (tmp_path / "torch").mkdir()
    selected = tmp_path / "alternate"
    monkeypatch.setenv("PYTORCH_ROOT", str(selected))
    with pytest.raises(RuntimeError, match="PYTORCH_ROOT"):
        config.scikit_build_settings()

    selected.mkdir()
    for version in ("2.10.0", "2.11.0"):
        (selected / "version.py").write_text(f"__version__ = {version!r}\n")
        settings = config.scikit_build_settings()
        assert settings["cmake.define.PYTORCH_ROOT"] == str(selected)
        assert config.resolve_build_config().pt_version == version


def test_joint_build_respects_explicit_settings(
    monkeypatch: pytest.MonkeyPatch, backend_modules: tuple[ModuleType, ...]
) -> None:
    config, _, _, _ = backend_modules
    _disable_ml_backends(monkeypatch)
    monkeypatch.setenv("SKBUILD_CMAKE_ARGS", "-DDEEPMD_ENABLE_DPA4_FP64=ON")
    monkeypatch.setenv("SKBUILD_CMAKE_VERSION", ">=3.26")
    user = {
        "cmake.define.BUILD_CPP_IF": "ON",
        "cmake.define.DEEPMD_INSTALL_SDK": "ON",
        "cmake.define.CMAKE_PREFIX_PATH": "/custom;/other",
        "cmake.define.Torch_DIR": "/custom/torch",
        "install.components": "python",
    }
    settings = config.scikit_build_settings(user)
    assert settings.items() >= user.items()
    assert settings["cmake.define.BUILD_PY_IF"] == "1"
    assert settings["cmake.define.ENABLE_IPI"] == "0"
    assert os.environ["SKBUILD_CMAKE_ARGS"] == "-DDEEPMD_ENABLE_DPA4_FP64=ON"
    assert os.environ["SKBUILD_CMAKE_VERSION"] == ">=3.26"

    wheel = config.scikit_build_settings()
    assert wheel["cmake.define.DEEPMD_INSTALL_SDK"] == "0"
    assert wheel["cmake.define.BUILD_CPP_IF"] == "0"


def test_dp_backend_import_and_idempotent_rocm_flags(
    monkeypatch: pytest.MonkeyPatch, backend_modules
) -> None:
    config, _, _, _ = backend_modules
    monkeypatch.delenv("SKBUILD_CMAKE_ARGS", raising=False)
    monkeypatch.delenv("SKBUILD_CMAKE_VERSION", raising=False)
    sys.modules.pop("backend.dp_backend", None)
    importlib.import_module("backend.dp_backend")
    assert "SKBUILD_CMAKE_ARGS" not in os.environ
    assert "SKBUILD_CMAKE_VERSION" not in os.environ

    _disable_ml_backends(monkeypatch)
    monkeypatch.setenv("DP_VARIANT", "rocm")
    monkeypatch.setenv("HIPFLAGS", "-O2")
    monkeypatch.setenv("HIP_HIPCC_FLAGS", "--offload-arch=gfx90a")
    config.scikit_build_settings()
    config.scikit_build_settings()
    assert os.environ["HIPFLAGS"] == "-O2 --offload-arch=gfx90a"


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
    backend_modules: tuple[ModuleType, ...],
    recwarn: pytest.WarningsRecorder,
    variant: str,
    enabled: str,
    home: str | None,
    expected: bool,
) -> None:
    config, frameworks, _, _ = backend_modules
    monkeypatch.setenv("DP_ENABLE_TENSORFLOW", "0")
    monkeypatch.setenv("DP_ENABLE_PYTORCH", enabled)
    monkeypatch.setenv("DP_VARIANT", variant)
    monkeypatch.setenv("CUDAToolkit_ROOT", "/opt/cuda")
    if home is None:
        monkeypatch.delenv("CUDA_HOME", raising=False)
    else:
        monkeypatch.setenv("CUDA_HOME", home)
    monkeypatch.setattr(config, "discover_package", lambda name, env: "/opt/torch")
    monkeypatch.setattr(frameworks, "read_pt_version", lambda path: "2.11.0")
    config.resolve_build_config()
    assert any("CUDA_HOME is unset" in str(w.message) for w in recwarn) == expected
