# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import platform
from types import (
    SimpleNamespace,
)

import pytest

if platform.system() not in {"Linux", "Darwin"}:
    pytest.skip("deepmd.lmp supports Linux and Darwin", allow_module_level=True)

from deepmd import (
    lmp,
)


def _missing_module(name: str) -> ModuleNotFoundError:
    return ModuleNotFoundError(f"No module named {name!r}", name=name)


def test_tensorflow_library_paths_skip_missing_tensorflow(monkeypatch):
    def fake_import_module(module_name):
        if module_name == "deepmd.tf.env":
            raise _missing_module("tensorflow")
        raise AssertionError(module_name)

    monkeypatch.setattr(lmp, "import_module", fake_import_module)

    assert lmp._get_tensorflow_library_paths() == ([], [])


def test_tensorflow_library_paths_include_libpython_for_old_tensorflow(monkeypatch):
    tf_env = SimpleNamespace(
        TF_VERSION="2.11.0",
        tf=SimpleNamespace(
            sysconfig=SimpleNamespace(get_lib=lambda: "/opt/tensorflow")
        ),
    )
    find_libpython = SimpleNamespace(find_libpython=lambda: "/opt/libpython.so")

    def fake_import_module(module_name):
        if module_name == "deepmd.tf.env":
            return tf_env
        if module_name == "find_libpython":
            return find_libpython
        raise AssertionError(module_name)

    monkeypatch.setattr(lmp, "import_module", fake_import_module)

    assert lmp._get_tensorflow_library_paths() == (
        ["/opt/tensorflow", "/opt/tensorflow/python"],
        ["/opt/libpython.so"],
    )


def test_tensorflow_library_paths_skip_missing_libpython_for_old_tensorflow(
    monkeypatch,
):
    tf_env = SimpleNamespace(
        TF_VERSION="2.11.0",
        tf=SimpleNamespace(
            sysconfig=SimpleNamespace(get_lib=lambda: "/opt/tensorflow")
        ),
    )
    find_libpython = SimpleNamespace(find_libpython=lambda: None)

    def fake_import_module(module_name):
        if module_name == "deepmd.tf.env":
            return tf_env
        if module_name == "find_libpython":
            return find_libpython
        raise AssertionError(module_name)

    monkeypatch.setattr(lmp, "import_module", fake_import_module)

    assert lmp._get_tensorflow_library_paths() == (
        ["/opt/tensorflow", "/opt/tensorflow/python"],
        [],
    )


def test_tensorflow_library_paths_skip_libpython_for_new_tensorflow(monkeypatch):
    tf_env = SimpleNamespace(
        TF_VERSION="2.12.0",
        tf=SimpleNamespace(
            sysconfig=SimpleNamespace(get_lib=lambda: "/opt/tensorflow")
        ),
    )

    def fake_import_module(module_name):
        if module_name == "deepmd.tf.env":
            return tf_env
        raise AssertionError(module_name)

    monkeypatch.setattr(lmp, "import_module", fake_import_module)

    assert lmp._get_tensorflow_library_paths() == (
        ["/opt/tensorflow", "/opt/tensorflow/python"],
        [],
    )


def test_tensorflow_library_paths_reraises_unrelated_import_error(monkeypatch):
    def fake_import_module(module_name):
        if module_name == "deepmd.tf.env":
            raise _missing_module("tensorflow_probability")
        raise AssertionError(module_name)

    monkeypatch.setattr(lmp, "import_module", fake_import_module)

    with pytest.raises(ModuleNotFoundError) as exc_info:
        lmp._get_tensorflow_library_paths()

    assert exc_info.value.name == "tensorflow_probability"


def test_pytorch_library_paths_skip_missing_torch(monkeypatch):
    def fake_import_module(module_name):
        if module_name == "torch":
            raise _missing_module("torch")
        raise AssertionError(module_name)

    monkeypatch.setattr(lmp, "import_module", fake_import_module)

    assert lmp._get_pytorch_library_paths() == []


def test_pytorch_library_paths_include_installed_torch(monkeypatch):
    torch = SimpleNamespace(__path__=["/opt/torch"])

    def fake_import_module(module_name):
        if module_name == "torch":
            return torch
        raise AssertionError(module_name)

    monkeypatch.setattr(lmp, "import_module", fake_import_module)

    assert lmp._get_pytorch_library_paths() == ["/opt/torch/lib"]


def test_pytorch_library_paths_reraises_unrelated_import_error(monkeypatch):
    def fake_import_module(module_name):
        if module_name == "torch":
            raise _missing_module("triton")
        raise AssertionError(module_name)

    monkeypatch.setattr(lmp, "import_module", fake_import_module)

    with pytest.raises(ModuleNotFoundError) as exc_info:
        lmp._get_pytorch_library_paths()

    assert exc_info.value.name == "triton"


def test_configure_lammps_environment_keeps_op_dir_without_backends(monkeypatch):
    monkeypatch.delenv(lmp.lib_env, raising=False)
    monkeypatch.delenv(lmp.preload_env, raising=False)
    monkeypatch.setitem(lmp.GLOBAL_CONFIG, "backend_plugins", "")
    monkeypatch.setitem(lmp.GLOBAL_CONFIG, "dp_variant", "cpu")
    monkeypatch.setattr(lmp, "import_module", lambda name: pytest.fail(name))

    lmp._configure_lammps_environment()

    assert os.environ[lmp.lib_env] == lmp.op_dir
    assert os.environ[lmp.preload_env] == ""


@pytest.mark.parametrize(
    ("plugins", "paths", "preload"),
    [
        ("deepmd_backend_tf", "/tensorflow:/tensorflow/python", ":/libpython.so"),
        ("deepmd_backend_pt;deepmd_backend_ptexpt", "/torch/lib", ""),
        (
            "deepmd_backend_tf;deepmd_backend_pt;deepmd_backend_ptexpt",
            "/tensorflow:/tensorflow/python:/torch/lib",
            ":/libpython.so",
        ),
    ],
)
def test_configure_lammps_environment_adds_installed_backend_paths(
    monkeypatch: pytest.MonkeyPatch, plugins: str, paths: str, preload: str
) -> None:
    monkeypatch.setitem(lmp.GLOBAL_CONFIG, "backend_plugins", plugins)
    monkeypatch.setenv(lmp.lib_env, "/existing/lib")
    monkeypatch.setenv(lmp.preload_env, "/existing/preload")
    monkeypatch.setattr(
        lmp,
        "_get_tensorflow_library_paths",
        lambda: (["/tensorflow", "/tensorflow/python"], ["/libpython.so"]),
    )
    monkeypatch.setattr(lmp, "_get_pytorch_library_paths", lambda: ["/torch/lib"])
    monkeypatch.setattr(lmp, "get_library_path", lambda module, filename: [])

    lmp._configure_lammps_environment()

    assert os.environ[lmp.lib_env] == f"/existing/lib:{paths}:{lmp.op_dir}"
    assert os.environ[lmp.preload_env] == f"/existing/preload{preload}"


@pytest.mark.skipif(platform.system() != "Linux", reason="Linux CUDA wheel libraries")
@pytest.mark.parametrize(
    ("dp_variant", "cuda_version", "libraries"),
    [
        (
            "cuda",
            "12.9",
            {
                "nvidia.nvjitlink.lib": "/cuda12/libnvJitLink.so.12",
                "nvidia.cusparse.lib": "/cuda12/libcusparse.so.12",
                "nvidia.cusolver.lib": "/cuda12/libcusolver.so.11",
                "nvidia.cudnn.lib": "/cuda12/libcudnn.so.9",
            },
        ),
        (
            "cuda",
            "13.3",
            {
                ("nvidia.cu13.lib", "libnvJitLink.so*"): "/cuda13/libnvJitLink.so.13",
                ("nvidia.cu13.lib", "libcusparse.so*"): "/cuda13/libcusparse.so.12",
                ("nvidia.cu13.lib", "libcusolver.so*"): "/cuda13/libcusolver.so.12",
                ("nvidia.cudnn.lib", "libcudnn.so*"): "/cuda13/libcudnn.so.9",
            },
        ),
        (
            "cuda",
            "",
            {
                "nvidia.cuda_runtime.lib": "/cuda12/libcudart.so.12",
                "nvidia.nvjitlink.lib": "/cuda12/libnvJitLink.so.12",
                "nvidia.cusparse.lib": "/cuda12/libcusparse.so.12",
                "nvidia.cusolver.lib": "/cuda12/libcusolver.so.11",
                "nvidia.cudnn.lib": "/cuda12/libcudnn.so.9",
            },
        ),
        (
            "cpu",
            "13.3",
            {
                "nvidia.cuda_runtime.lib": "/cuda12/libcudart.so.12",
                "nvidia.nvjitlink.lib": "/cuda12/libnvJitLink.so.12",
                "nvidia.cusparse.lib": "/cuda12/libcusparse.so.12",
                "nvidia.cusolver.lib": "/cuda12/libcusolver.so.11",
                "nvidia.cudnn.lib": "/cuda12/libcudnn.so.9",
            },
        ),
    ],
)
def test_preload_nvjitlink_before_cuda_consumers(
    monkeypatch, dp_variant, cuda_version, libraries
):
    monkeypatch.setenv(lmp.lib_env, "")
    monkeypatch.setenv(lmp.preload_env, "")
    monkeypatch.setitem(lmp.GLOBAL_CONFIG, "dp_variant", dp_variant)
    monkeypatch.setitem(lmp.GLOBAL_CONFIG, "cuda_version", cuda_version)
    monkeypatch.setitem(lmp.GLOBAL_CONFIG, "backend_plugins", "deepmd_backend_pt")
    monkeypatch.setattr(lmp, "_get_tensorflow_library_paths", lambda: ([], []))
    monkeypatch.setattr(lmp, "_get_pytorch_library_paths", lambda: [])

    def fake_get_library_path(module: str, filename: str) -> list[str]:
        if (module, filename) in libraries:
            return [libraries[(module, filename)]]
        if module in libraries:
            return [libraries[module]]
        return []

    monkeypatch.setattr(lmp, "get_library_path", fake_get_library_path)
    lmp._configure_lammps_environment()
    preload = os.environ[lmp.preload_env].split(":")
    nvjitlink = next(p for p in preload if "libnvJitLink" in p)
    cusparse = next(p for p in preload if "libcusparse" in p)
    cusolver = next(p for p in preload if "libcusolver" in p)
    assert preload.index(nvjitlink) < preload.index(cusparse) < preload.index(cusolver)
    assert any("libcudnn" in p for p in preload)
    if dp_variant == "cpu" or cuda_version == "":
        assert any("libcudart.so.12" in p for p in preload)


def test_get_library_path_reads_all_namespace_paths(monkeypatch, tmp_path):
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    lib_a = dir_a / "libcudart.so.13"
    lib_b = dir_b / "libcublas.so.13"
    lib_a.write_text("")
    lib_b.write_text("")
    monkeypatch.setattr(
        lmp,
        "import_module",
        lambda name: SimpleNamespace(__path__=[str(dir_a), str(dir_b)]),
    )
    assert lmp.get_library_path("nvidia.cu13.lib", "*.so.*") == [
        str(lib_a),
        str(lib_b),
    ]
