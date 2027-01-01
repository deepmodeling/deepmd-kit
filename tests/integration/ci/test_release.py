# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise release approval and retries without publishing any files."""

import hashlib
import io
import json
import urllib.request
from pathlib import (
    Path,
)
from zipfile import (
    ZipFile,
)

import pytest
import yaml

from tools.ci.packages.install import (
    _other_requirements,
    checked_torch,
)
from tools.release.check_batch import (
    check_files,
    release_files,
)


def test_qualified_files_and_partial_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    filenames = {
        "sdist": "deepmd_kit-4.0.0.tar.gz",
        "portable": "deepmd_kit-4.0.0-py3-none-any.whl",
        "cu126": "deepmd_kit-4.0.0+cu126-cp313-cp313-linux_x86_64.whl",
        "cu130": "deepmd_kit-4.0.0+cu130-cp313-cp313-manylinux_2_28_x86_64.whl",
    }
    packages = tmp_path / "packages"
    packages.mkdir()
    for target, filename in filenames.items():
        folder = packages / f"package-21-1-{target}"
        folder.mkdir()
        cuda = target.startswith("cu")
        (folder / filename).write_bytes(target.encode())
        (folder / "artifact.json").write_text(
            json.dumps(
                {
                    "revision": "abc",
                    "source_sha256": "a" * 64,
                    "target": target,
                    "version": "4.0.0" + (f"+{target}" if cuda else ""),
                    "channel": "github" if cuda else "pypi",
                    "filename": filename,
                    "sha256": hashlib.sha256(target.encode()).hexdigest(),
                }
            )
        )

    def inspect() -> dict[str, dict[str, str]]:
        return release_files(
            check_files(packages, "21-1", "4.0.0", "abc", set(filenames))
        )

    approved = inspect()
    published = {"sdist": b"sdist", "cu130": b"cu130"}
    torch = {key: f"{key}.whl#sha256={key}" for key in ("cu126", "cu130")}
    body = "Release notes"

    def download(url: str, *, timeout: int) -> io.BytesIO:
        if url.startswith("https://pypi.org/"):
            return io.BytesIO(
                json.dumps(
                    {"urls": [{"filename": filenames["sdist"], "url": "sdist"}]}
                ).encode()
            )
        if url.startswith("https://api.github.com/"):
            return io.BytesIO(
                json.dumps(
                    {
                        "body": body,
                        "assets": [
                            {"name": filenames[key], "browser_download_url": key}
                            for key in published
                            if key.startswith("cu")
                        ],
                    }
                ).encode()
            )
        return io.BytesIO(published[url])

    monkeypatch.setattr(urllib.request, "urlopen", download)
    workflow = Path(__file__).parents[3] / ".github/workflows/publish.yml"
    jobs = yaml.safe_load(workflow.read_text())["jobs"]
    output = tmp_path / "outputs"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("APPROVAL", json.dumps({"files": approved, "torch": torch}))
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))

    def missing_files(channel: str) -> list[str]:
        monkeypatch.setenv("CHANNEL", channel)
        job = "publish_pypi" if channel == "pypi" else "publish_cuda"
        exec(jobs[job]["steps"][0]["run"], {})
        return json.loads(output.read_text().splitlines()[-1].removeprefix("missing="))

    assert missing_files("pypi") == ["portable"]
    assert missing_files("github") == ["cu126"]
    published["cu126"] = b"cu126"
    assert missing_files("github") == []
    body += "\n<!-- deepmd-wheel-checksums -->\nstale"
    with pytest.raises(ValueError, match="release notes"):
        missing_files("github")
    body = "Release notes\n" + (tmp_path / "checksums.md").read_text()
    assert all(link in body for link in torch.values())
    assert missing_files("github") == []
    with monkeypatch.context() as check:
        check.setenv("CHECK_DOWNLOADS", "1")
        body = body.rstrip() + "0"
        with pytest.raises(ValueError, match="release notes"):
            exec(jobs["check_cuda"]["steps"][0]["run"], {})
        body = body[:-1]
    published["cu130"] = b"wrong"
    with pytest.raises(ValueError, match="different bytes"):
        missing_files("github")

    with pytest.raises(ValueError, match="revision"):
        check_files(packages, "21-1", "4.0.0", "def", set(filenames))
    with pytest.raises(ValueError, match="Expected exactly"):
        check_files(packages, "21-2", "4.0.0", "abc", set(filenames))
    manifest = packages / "package-21-1-cu126" / "artifact.json"
    original = manifest.read_bytes()
    manifest.write_text(json.dumps({**json.loads(original), "source_sha256": "b" * 64}))
    with pytest.raises(ValueError, match="source snapshot"):
        inspect()
    manifest.write_bytes(original)
    (packages / "package-21-1-cu126" / filenames["cu126"]).write_bytes(b"cu130")
    with pytest.raises(ValueError, match="digest"):
        inspect()


def test_mismatch_dependencies(tmp_path: Path) -> None:
    candidate = tmp_path / "candidate.whl"
    requirements = [
        "numpy>=2.3.5",
        "array-api-compat>=1.15.0",
        'vesin[torch]>=0.7.0; platform_system == "Linux"',
        'pytest>=9.1.1; extra == "test"',
    ]
    with ZipFile(candidate, "w") as archive:
        archive.writestr(
            "deepmd_kit.dist-info/METADATA",
            "Requires-Dist: torch==2.13.0+cu126\n"
            + "".join(f"Requires-Dist: {item}\n" for item in requirements),
        )
    assert _other_requirements(candidate, "2.13.0+cu126") == requirements
    with pytest.raises(ValueError):
        _other_requirements(candidate, "2.13.0+cu130")


def test_build_torch_identity(tmp_path: Path) -> None:
    """The same filename and version cannot substitute different wheel bytes."""
    wheel = tmp_path / "torch-2.13.0+cu126-cp313-cp313-linux_x86_64.whl"
    wheel.write_bytes(b"build")
    checksum = hashlib.sha256(wheel.read_bytes()).hexdigest()
    record = {
        "target": "cu126",
        "native": {"torch_version": "2.13.0+cu126"},
        "torch": f"https://download.pytorch.org/whl/cu126/{wheel.name}#sha256={checksum}",
    }
    assert checked_torch(record, tmp_path) == wheel
    wheel.write_bytes(b"different")
    with pytest.raises(ValueError, match="differs from the build"):
        checked_torch(record, tmp_path)
