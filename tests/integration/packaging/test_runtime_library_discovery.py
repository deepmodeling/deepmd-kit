# SPDX-License-Identifier: LGPL-3.0-or-later
"""Library discovery for the LAMMPS plugin and the i-PI client."""

import os
import platform
from collections.abc import (
    Iterator,
)
from pathlib import (
    Path,
    PurePosixPath,
)
from types import (
    SimpleNamespace,
)

import pytest

from deepmd import (
    build_info,
)
from deepmd.integrations import (
    lammps,
    runtime,
)

pytestmark = pytest.mark.skipif(
    platform.system() not in {"Linux", "Darwin"},
    reason="The LAMMPS plugin supports Linux and macOS",
)


@pytest.fixture
def library_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """Isolate the lookup paths and first-use cache of one native installation."""
    monkeypatch.setattr(runtime, "SHARED_LIB_DIR", tmp_path)
    monkeypatch.setenv(runtime.lib_env, "/existing/lib")
    monkeypatch.setenv(runtime.preload_env, "/existing/preload")
    monkeypatch.setitem(runtime.GLOBAL_CONFIG, "dp_variant", "cpu")
    monkeypatch.setitem(runtime.GLOBAL_CONFIG, "lammps_version", "20250722")
    monkeypatch.setitem(runtime.GLOBAL_CONFIG, "cibuildwheel", "0")
    runtime.get_op_dir.cache_clear()
    build_info.load_mpi_library.cache_clear()
    yield tmp_path
    runtime.get_op_dir.cache_clear()
    build_info.load_mpi_library.cache_clear()


def test_no_lammps_plugin(monkeypatch: pytest.MonkeyPatch, library_dir: Path) -> None:
    """A separate i-PI installation remains discoverable without LAMMPS."""
    monkeypatch.setitem(runtime.GLOBAL_CONFIG, "lammps_version", "")
    monkeypatch.setattr(runtime, "import_module", lambda name: pytest.fail(name))
    assert lammps.get_plugin_dir() == ""
    assert os.environ[runtime.lib_env] == "/existing/lib"
    assert runtime.get_op_dir() == str(library_dir)
    assert os.environ[runtime.lib_env] == f"{library_dir}:/existing/lib"
    assert os.environ[runtime.preload_env] == "/existing/preload"


@pytest.mark.parametrize("missing", ["torch", "triton"])
def test_torch_import_error(
    monkeypatch: pytest.MonkeyPatch, library_dir: Path, missing: str
) -> None:
    """Only absence of the optional library permits skipping its path."""
    (library_dir / f"libdeepmd_runtime{runtime.library_suffix}").touch()

    def unavailable(name: str) -> None:
        assert name == "torch"
        raise ModuleNotFoundError(f"No module named {missing!r}", name=missing)

    monkeypatch.setattr(runtime, "import_module", unavailable)
    if missing == "torch":
        assert lammps.get_plugin_dir() == str(library_dir)
        assert os.environ[runtime.lib_env] == f"{library_dir}:/existing/lib"
    else:
        with pytest.raises(ModuleNotFoundError, match="triton"):
            lammps.get_plugin_dir()


@pytest.mark.parametrize(
    ("variant", "cuda_version", "torch_cuda", "toolkit"),
    [
        ("cuda", "12.9", None, 12),
        ("cuda", "13.3", None, 13),
        ("cuda", "", None, 12),
        ("cpu", "13.3", "12.9", 12),
        ("cpu", "13.3", None, None),
        ("rocm", "13.3", None, None),
    ],
)
def test_runtime_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    library_dir: Path,
    variant: str,
    cuda_version: str,
    torch_cuda: str | None,
    toolkit: int | None,
) -> None:
    """Select one CUDA ABI and preload nvJitLink before its consumers."""
    (library_dir / f"libdeepmd_runtime{runtime.library_suffix}").touch()
    monkeypatch.setitem(runtime.GLOBAL_CONFIG, "dp_variant", variant)
    monkeypatch.setitem(runtime.GLOBAL_CONFIG, "cuda_version", cuda_version)
    torch = SimpleNamespace(
        __path__=["/opt/torch"], version=SimpleNamespace(cuda=torch_cuda)
    )
    monkeypatch.setattr(runtime, "import_module", lambda name: torch)
    modules = {
        "libcudart": "cuda_runtime",
        "libnvJitLink": "nvjitlink",
        "libcusparse": "cusparse",
        "libcusolver": "cusolver",
    }

    def lookup(module: str, pattern: str) -> list[str]:
        assert toolkit is not None
        if module == "nvidia.cudnn.lib":
            return ["/cudnn/libcudnn.so.9"]
        name = pattern.removesuffix(".so*")
        if name not in modules:
            return []
        if module == "nvidia.cu13.lib":
            return [f"/cu13/{name}"] if cuda_version else []
        assert module == f"nvidia.{modules[name]}.lib"
        return [f"/cu12/{name}"]

    monkeypatch.setattr(runtime, "_library_paths", lookup)
    assert lammps.get_plugin_dir() == runtime.get_op_dir() == str(library_dir)
    assert os.environ[runtime.lib_env] == f"{library_dir}:/opt/torch/lib:/existing/lib"
    expected = ["/existing/preload"]
    if platform.system() == "Linux" and toolkit is not None:
        expected.extend(f"/cu{toolkit}/{name}" for name in modules)
        expected.append("/cudnn/libcudnn.so.9")
    assert os.environ[runtime.preload_env].split(":") == expected


def test_namespace_libraries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    libraries = [tmp_path / "a/libcudart.so.13", tmp_path / "b/libcublas.so.13"]
    for path in libraries:
        path.parent.mkdir()
        path.touch()
    roots = [str(path.parent) for path in libraries]
    package = SimpleNamespace(__path__=[*roots, roots[0]])
    monkeypatch.setattr(runtime, "import_module", lambda name: package)
    assert runtime._library_paths("nvidia.cu13.lib", "*.so.*") == list(
        map(str, libraries)
    )


def test_repaired_wheel_mpi_runtime(
    monkeypatch: pytest.MonkeyPatch, library_dir: Path
) -> None:
    """Prefer a loaded ABI and expose a wheel-only MPI directory to i-PI."""
    system = platform.system()
    name = "libmpi.so.12" if system == "Linux" else "libmpi.12.dylib"
    mpi = library_dir.parent / "mpich"
    mpi.mkdir()
    (mpi / name).touch()
    (library_dir / f"libdeepmd_runtime{runtime.library_suffix}").touch()
    monkeypatch.setitem(build_info.GLOBAL_CONFIG, "cibuildwheel", "1")
    monkeypatch.setattr(runtime, "_torch_runtime", lambda: (None, None))
    loaded = []

    def load(path: str, mode: int) -> None:
        assert mode == build_info.RTLD_GLOBAL
        loaded.append(path)
        if path == name and len(loaded) > 1:
            raise OSError(name)

    class Entry(PurePosixPath):
        def locate(self) -> Path:
            return library_dir / self

    monkeypatch.setattr(build_info, "CDLL", load)
    monkeypatch.setattr(
        build_info.metadata, "files", lambda package: [Entry("../mpich") / name]
    )
    assert build_info.load_mpi_library(system) is None
    assert loaded == [name]
    build_info.load_mpi_library.cache_clear()
    assert build_info.load_mpi_library(system) == mpi
    assert runtime.get_op_dir() == str(library_dir)
    assert loaded == [name, name, str(mpi / name)]
    assert os.environ[runtime.lib_env].split(os.pathsep) == [
        str(library_dir),
        str(mpi),
        "/existing/lib",
    ]
    build_info.load_mpi_library.cache_clear()
    monkeypatch.setattr(build_info.metadata, "files", lambda package: [])
    with pytest.raises(RuntimeError, match="mpich"):
        build_info.load_mpi_library(system)
