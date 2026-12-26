# SPDX-License-Identifier: LGPL-3.0-or-later
"""Build-option regressions that do not require either neural-network backend."""

import os
import subprocess
import sys
from pathlib import (
    Path,
)

import pytest


@pytest.mark.parametrize("interface", ["python", "ipi", "lammps"])
@pytest.mark.parametrize("tensorflow", ["0", "1", None])
def test_cpp_interface_respects_tensorflow_selection(
    monkeypatch, interface, tensorflow
):
    # The build backend belongs to the source checkout, not the installed wheel.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from backend import (
        read_env,
    )

    for key in (
        "DP_VARIANT",
        "DP_ENABLE_IPI",
        "DP_LAMMPS_VERSION",
        "DP_ENABLE_TENSORFLOW",
        "DP_ENABLE_PYTORCH",
        "DP_BUILD_TESTING",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DP_ENABLE_PYTORCH", "1")
    if tensorflow is not None:
        monkeypatch.setenv("DP_ENABLE_TENSORFLOW", tensorflow)
    if interface == "ipi":
        monkeypatch.setenv("DP_ENABLE_IPI", "1")
    elif interface == "lammps":
        monkeypatch.setenv("DP_LAMMPS_VERSION", "test-version")
    tf_enabled = tensorflow != "0"

    def find_tensorflow():
        assert tf_enabled, "Disabled TensorFlow must not be discovered"
        return "/mock/tensorflow", []

    monkeypatch.setattr(read_env, "find_tensorflow", find_tensorflow)
    monkeypatch.setattr(read_env, "get_tf_version", lambda path: "2.20.0")
    monkeypatch.setattr(read_env, "find_pytorch", lambda: ("/mock/torch", []))
    monkeypatch.setattr(read_env, "get_pt_version", lambda path: "2.11.0")
    read_env.get_argument_from_env.cache_clear()
    try:
        _, args, _, scripts, tf_version, pt_version = read_env.get_argument_from_env()
    finally:
        read_env.get_argument_from_env.cache_clear()
    assert (
        "-DENABLE_TENSORFLOW=ON" if tf_enabled else "-DENABLE_TENSORFLOW=OFF"
    ) in args
    if tf_enabled:
        assert "-DTENSORFLOW_VERSION=2.20.0" in args
        assert "-DTENSORFLOW_ROOT:PATH=/mock/tensorflow" in args
        assert tf_version == "2.20.0"
    else:
        assert not any(arg.startswith("-DTENSORFLOW_VERSION=") for arg in args)
        assert not any(arg.startswith("-DTENSORFLOW_ROOT:PATH=") for arg in args)
        assert tf_version is None
    assert "-DENABLE_PYTORCH=ON" in args
    assert "-DCMAKE_PREFIX_PATH=/mock/torch" in args
    assert pt_version == "2.11.0"
    if interface != "python":
        selected = "TRUE" if tf_enabled else "FALSE"
        assert f"-DUSE_TF_PYTHON_LIBS:BOOL={selected}" in args
        assert "-DBUILD_CPP_IF:BOOL=TRUE" in args
    else:
        assert "-DBUILD_CPP_IF:BOOL=FALSE" in args
        assert "-DUSE_TF_PYTHON_LIBS:BOOL=TRUE" not in args
    assert ("dp_ipi" in scripts) == (interface == "ipi")


@pytest.mark.skipif(os.name == "nt", reason="The CUDA installer targets Linux")
@pytest.mark.parametrize(
    ("toolkit", "version", "cuda", "error"),
    [
        ("12.8", "2.11.0", "12.8", None),
        ("12.8", "2.11.0+cu128", "12.8", None),
        ("12.6", "2.11.0+cu128", "12.8", "matching PyTorch"),
        (None, "2.11.0+cu128", "12.8", "CUDA compiler"),
        ("12.8", "2.11.0+cpu", "", "CUDA support"),
    ],
)
def test_cuda_installer(tmp_path, toolkit, version, cuda, error):
    binary = tmp_path / "bin"
    binary.mkdir()
    nvcc = binary / "nvcc"
    if toolkit:
        nvcc.write_text(f"#!/bin/sh\necho 'release {toolkit},'\n")
        nvcc.chmod(0o755)
    toolkit_python = binary / "python"
    toolkit_python.write_text("#!/bin/sh\nexit 99\n")
    toolkit_python.chmod(0o755)
    caller = tmp_path / ".venv" / "bin"
    caller.mkdir(parents=True)
    (caller / "python").symlink_to(sys.executable)
    (tmp_path / "torch.py").write_text(
        f"from types import SimpleNamespace\nversion = SimpleNamespace(cuda={cuda or None!r})\n__path__ = ['/opt/torch']\n"
    )
    metadata = tmp_path / f"torch-{version}.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(f"Name: torch\nVersion: {version}\n")
    (tmp_path / "pip.py").write_text("import sys\nprint(*sys.argv[1:])\n")
    script = Path(__file__).parents[1] / "install" / "build_pytorch_cuda.sh"
    result = subprocess.run(
        ["sh", str(script), "--force-reinstall"],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f".venv/bin{os.pathsep}{os.environ['PATH']}",
            "CUDA_HOME": str(tmp_path),
            "PYTHONPATH": str(tmp_path),
        },
        text=True,
        capture_output=True,
        check=False,
    )
    if error is None:
        assert result.returncode == 0, result.stderr
        assert f"torch==={version}" in result.stdout.split()
        assert "--force-reinstall" in result.stdout.split()
    else:
        assert result.returncode != 0
        assert error in result.stderr
        assert not result.stdout
