# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check the artifacts selected by the Python build frontend."""

import json
import subprocess
import sys
import sysconfig
from email.parser import (
    BytesParser,
)
from pathlib import (
    Path,
)
from zipfile import (
    ZipFile,
)

import pytest
from packaging.requirements import (
    Requirement,
)

from tests.cases.data.paths import (
    REPO_ROOT,
)
from tools.build import backend as build
from tools.build import (
    metadata,
)
from tools.release.check_artifacts import (
    check,
)

pytestmark = pytest.mark.cpu_ci


def test_portable_metadata_and_editable_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Generic builds need neither a Torch installation nor a compiler."""
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(metadata, "distribution", lambda name: pytest.fail(name))
    monkeypatch.setenv("PATH", "")
    assert not build.get_requires_for_build_wheel()
    assert not build.get_requires_for_build_editable()
    # A warm interpreter can satisfy an accidental torch import from sys.modules.
    # Use the backend declared to frontends with a failing torch package first.
    _torch_installation(tmp_path, "2.14.1")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import importlib
import sys
import tomllib
from pathlib import Path

root = Path(sys.argv[1])
system = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["build-system"]
sys.path[:0] = [str(root), *system["backend-path"]]
backend = importlib.import_module(system["build-backend"])
backend.prepare_metadata_for_build_wheel(str(root))
assert "torch" not in sys.modules
""",
            str(tmp_path),
        ],
        check=True,
    )
    (preview,) = tmp_path.glob("deepmd_kit-*.dist-info")
    editable = tmp_path / "editable"
    editable.mkdir()
    info = build.prepare_metadata_for_build_editable(str(editable))
    wheel = editable / build.build_editable(
        str(editable), metadata_directory=str(editable / info)
    )
    assert wheel.name.endswith("-py3-none-any.whl")
    with ZipFile(wheel) as archive:
        for name in ("METADATA", "entry_points.txt"):
            assert archive.read(f"{info}/{name}") == (preview / name).read_bytes()
        index = json.loads(archive.read("deepmd/_skills/index.json"))
        assert "SKILL.md" in index["guides"]["deepmd-train"]["files"]
        assert "quickstart/check_predictions.py" in index["examples"]["water"]
        for name in index["examples"]["water"]:
            assert (
                archive.read(f"deepmd/_examples/{name}")
                == (REPO_ROOT / "examples" / name).read_bytes()
            )
        assert (
            archive.read("deepmd/CITATIONS.bib")
            == (REPO_ROOT / "CITATIONS.bib").read_bytes()
        )
        assert "deepmd/__init__.py" not in archive.namelist()

    message = BytesParser().parsebytes((preview / "METADATA").read_bytes())
    assert message["Version"] == (REPO_ROOT / "VERSION").read_text().strip()
    assert message["Requires-Python"] == ">=3.13"
    default = {
        req.name: req
        for req in map(Requirement, message.get_all("Requires-Dist"))
        if "extra ==" not in str(req.marker)
    }
    assert default["torch"] == Requirement("torch>=2.13,<2.15")
    assert default["dpdata"] == Requirement("dpdata>=1.0.2")
    assert default.keys().isdisjoint({"e3nn", "pyyaml", "mpi4py", "rdkit", "ase"})
    ops = default["nvalchemi-toolkit-ops"].marker
    assert not ops.evaluate({"platform_system": "Windows", "python_version": "3.13"})
    assert not ops.evaluate({"platform_system": "Linux", "python_version": "3.15"})
    for machine in ("x86_64", "arm64"):
        platform = {
            "platform_system": "Darwin",
            "platform_machine": machine,
            "python_version": "3.13",
        }
        assert ops.evaluate(platform) == (machine == "arm64")
        assert default["vesin-torch"].marker.evaluate(platform) == (machine == "arm64")


def test_portable_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unrecorded file invalidates a wheel even when its metadata still matches."""
    monkeypatch.chdir(REPO_ROOT)
    wheel = tmp_path / build.build_wheel(str(tmp_path))
    report = check(wheel, "portable", "test")
    assert report["filename"] == wheel.name
    with ZipFile(wheel, "a") as archive:
        archive.writestr("deepmd/lib/native.json", "{}")
    with pytest.raises(ValueError, match="RECORD"):
        check(wheel, "portable", "test")


def _torch_installation(path: Path, version: str) -> Path:
    """Create only the files inspected during metadata preparation."""
    root = path / "torch"
    config = root / "share/cmake/Torch"
    config.mkdir(parents=True)
    (config / "TorchConfig.cmake").touch()
    (root / "__init__.py").write_text("raise AssertionError('Unexpected torch import')")
    dist = path / f"torch-{version}.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(f"Name: torch\nVersion: {version}\n")
    return config


@pytest.mark.parametrize(("target", "other"), [("cu126", "cu130"), ("cu130", "cu126")])
def test_release_pairing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str, other: str
) -> None:
    """A release wheel requires the exact Torch distribution before compilation."""
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(sysconfig, "get_platform", lambda: "linux-x86_64")
    monkeypatch.setattr(sysconfig, "get_python_version", lambda: "3.13")
    monkeypatch.setitem(sysconfig.get_config_vars(), "Py_GIL_DISABLED", 0)
    version = f"2.13.0+{target}"
    expected = _torch_installation(tmp_path, version)
    monkeypatch.syspath_prepend(str(tmp_path))
    resolved = metadata.resolve(release=target)
    assert resolved.version == f"{metadata.base_version()}+{target}"
    assert f"torch=={version}" in resolved.dependencies
    assert resolved.defines["Torch_DIR"] == str(expected.resolve())
    assert resolved.defines["DEEPMD_NATIVE"] == "nv"
    with pytest.raises(ValueError, match=f"{other} requires torch"):
        build.prepare_metadata_for_build_wheel(str(tmp_path), {"deepmd.release": other})
    with pytest.raises(ValueError, match="direct wheel"):
        build.get_requires_for_build_sdist({"deepmd.release": target})


def test_local_native_pairing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    directory = _torch_installation(tmp_path, "2.14.1")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTORCH_ROOT", str(tmp_path / "unrelated"))
    resolved = metadata.resolve(native="cpu")
    assert resolved.version == metadata.base_version()
    assert "torch==2.14.1" in resolved.dependencies
    assert resolved.defines == {
        "Torch_DIR": str(directory.resolve()),
        "DEEPMD_NATIVE": "cpu",
    }
    with pytest.raises(ValueError, match="Torch_DIR"):
        build.get_requires_for_build_wheel(
            {"deepmd.native": "cpu", "cmake.args": "-DTorch_DIR=/another"}
        )
    monkeypatch.setattr(sys, "path", [str(tmp_path / "isolated")])
    with pytest.raises(RuntimeError, match="--no-build-isolation"):
        metadata.resolve(native="cpu")
