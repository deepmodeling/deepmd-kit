# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check one final distribution against the source snapshot and release target."""

from __future__ import (
    annotations,
)

import argparse
import base64
import csv
import hashlib
import io
import json
import mmap
import re
import subprocess
import sys
import tarfile
import tomllib
from configparser import (
    ConfigParser,
)
from email.parser import (
    BytesParser,
)
from pathlib import (
    Path,
)
from tempfile import (
    TemporaryDirectory,
)
from typing import (
    Any,
)
from zipfile import (
    ZipFile,
)

from packaging.markers import (
    Marker,
)
from packaging.requirements import (
    Requirement,
)
from packaging.tags import (
    parse_tag,
)
from packaging.utils import (
    parse_wheel_filename,
)
from pathspec import (
    GitIgnoreSpec,
)

from tools.build import (
    resources,
)
from tools.build.metadata import (
    ROOT,
    base_version,
    release_targets,
)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sources(config: dict[str, Any]) -> dict[str, str]:
    """Fingerprint build inputs shared by all targets, including native sources."""
    sdist = config["tool"]["scikit-build"]["sdist"]
    excluded = GitIgnoreSpec.from_lines(sdist["exclude"])
    files = set(resources.select(ROOT))
    for pattern in sdist["include"]:
        for source in ROOT.glob(pattern.removeprefix("/")):
            relative = source.relative_to(ROOT)
            if source.is_file() and not excluded.match_file(relative):
                files.add(relative)
    return {name.as_posix(): _digest(ROOT / name) for name in sorted(files)}


def _requirements(config: dict[str, Any], target: dict[str, Any]) -> list[Requirement]:
    requirements = list(map(Requirement, config["tool"]["deepmd"]["dependencies"]))
    if "torch" in target:
        torch = next(item for item in requirements if item.name == "torch")
        requirements[requirements.index(torch)] = Requirement(
            f"torch=={target['torch']}"
        )
    for extra, deps in config["project"]["optional-dependencies"].items():
        for dep in map(Requirement, deps):
            marker = f"{dep.marker} and " if dep.marker else ""
            dep.marker = Marker(f'{marker}extra == "{extra}"')
            requirements.append(dep)
    return requirements


def _sdist(path: Path, prefix: str, sources: dict[str, str]) -> bytes:
    if path.name != f"{prefix}.tar.gz":
        raise ValueError(f"Expected {prefix}.tar.gz, got {path.name}")
    with tarfile.open(path) as archive:
        names = archive.getnames()
        expected = {f"{prefix}/{name}" for name in (*sources, "PKG-INFO")}
        if len(names) != len(expected) or set(names) != expected:
            raise ValueError(f"Unexpected sdist contents: {set(names) ^ expected}")
        if not all(entry.isfile() for entry in archive):
            raise ValueError("The sdist must contain only regular files")
        for name, digest in sources.items():
            with archive.extractfile(f"{prefix}/{name}") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Source mismatch in {name}")
        return archive.extractfile(f"{prefix}/PKG-INFO").read()


def _record(wheel: ZipFile, record: str) -> dict[str, str]:
    """Check the membership, length and SHA-256 of every installed file."""
    names = [entry.filename for entry in wheel.infolist() if not entry.is_dir()]
    rows = list(csv.reader(io.StringIO(wheel.read(record).decode())))
    if len(set(names)) != len(names) or sorted(names) != sorted(row[0] for row in rows):
        raise ValueError("Duplicate or missing wheel files in RECORD")
    digests = {}
    for name, checksum, size in rows:
        if name == record:
            if checksum or size:
                raise ValueError("RECORD must not hash itself")
            continue
        with wheel.open(name) as stream:
            digest = hashlib.file_digest(stream, "sha256").digest()
        encoded = base64.urlsafe_b64encode(digest).decode().rstrip("=")
        if (
            checksum != f"sha256={encoded}"
            or str(wheel.getinfo(name).file_size) != size
        ):
            raise ValueError(f"RECORD mismatch for {name}")
        digests[name] = digest.hex()
    return digests


def _native(wheel: ZipFile, target: dict[str, Any], directory: Path) -> dict[str, Any]:
    native = json.loads(wheel.read("deepmd/lib/native.json"))
    for key, expected in {
        "library": "libdeepmd.so",
        "torch_version": target["torch"],
        "torch_cuda": target["cuda"],
        "cuda_architectures": list(map(str, target["architectures"])),
    }.items():
        if native[key] != expected:
            raise ValueError(f"Expected native {key}={expected}, got {native[key]}")
    if ".".join(native["cuda_toolkit"].split(".")[:2]) != target["cuda"]:
        raise ValueError(f"CUDA Toolkit mismatch: {native['cuda_toolkit']}")
    library = Path(wheel.extract("deepmd/lib/libdeepmd.so", directory))
    with (
        library.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as image,
    ):
        if (
            image.find(bytes(ROOT)) >= 0
            or image.find(b"/site-packages/torch/include/") >= 0
        ):
            raise ValueError(
                "The shared library embeds absolute build or Torch header paths"
            )
    elf = subprocess.check_output(["readelf", "-W", "-d", "-n", library], text=True)
    if re.findall(r"Build ID: ([0-9a-f]+)", elf) != [native["build_id"]]:
        raise ValueError("The shared library build ID differs from native.json")
    needed = re.findall(r"\(NEEDED\).*?\[(.*?)\]", elf)
    for paths in re.findall(r"\((?:RPATH|RUNPATH)\).*?\[(.*?)\]", elf):
        if not all(path.startswith("$ORIGIN/") for path in paths.split(":")):
            raise ValueError(f"Non-relocatable library search path: {paths}")
    if any("/" in name for name in needed):
        raise ValueError(f"Non-relocatable library dependency: {needed}")
    if not any("torch" in item for item in needed):
        raise ValueError("Missing LibTorch dependency")
    images = {}
    for kind in ("elf", "ptx"):
        listing = subprocess.check_output(
            ["cuobjdump", f"--list-{kind}", library], text=True
        )
        images[kind] = sorted({int(sm) for sm in re.findall(r"sm_(\d+)", listing)})
    if images["elf"] != target["architectures"]:
        raise ValueError(f"Unexpected CUDA device images: {images}")
    return {**native, "needed": needed, "images": images, "sha256": _digest(library)}


def _wheel(
    path: Path,
    prefix: str,
    target: dict[str, Any],
    sources: dict[str, str],
    project: dict[str, Any],
    report: dict[str, Any],
) -> bytes:
    _, _, build, tags = parse_wheel_filename(path.name)
    native = "cuda" in target
    tag_pattern = "py3-none-any"
    if native:
        abi = "cp" + target["python"].replace(".", "")
        arch = target["platform"].removeprefix("linux_")
        tag_pattern = rf"{abi}-{abi}-(?:manylinux_\d+_\d+|linux)_{arch}"
    if (
        build
        or not path.name.startswith(prefix + "-")
        or not all(re.fullmatch(tag_pattern, str(tag)) for tag in tags)
    ):
        raise ValueError(f"Unexpected filename or wheel tags for {prefix}: {path.name}")
    info = f"{prefix}.dist-info"
    with ZipFile(path) as wheel, TemporaryDirectory() as temporary:
        directory = Path(temporary)
        contents = _record(wheel, f"{info}/RECORD")
        headers = BytesParser().parsebytes(wheel.read(f"{info}/WHEEL"))
        declared = {tag for value in headers.get_all("Tag") for tag in parse_tag(value)}
        if (
            declared != tags
            or headers["Root-Is-Purelib"].lower() != str(not native).lower()
        ):
            raise ValueError("Inconsistent WHEEL platform or ABI")
        entries = ConfigParser(interpolation=None)
        entries.optionxform = str
        entries.read_string(wheel.read(f"{info}/entry_points.txt").decode())
        if {key: dict(entries[key]) for key in entries.sections()} != {
            "console_scripts": project["scripts"],
            **project["entry-points"],
        }:
            raise ValueError("Unexpected scripts or plugins")
        expected = {
            name.removeprefix("src/python/"): digest
            for name, digest in sources.items()
            if name.startswith("src/python/")
        }
        for license_file in project["license-files"]:
            expected[f"{info}/licenses/{license_file}"] = sources[license_file]
        resources.stage(ROOT, directory)
        for resource in directory.rglob("*"):
            if resource.is_file():
                expected[resource.relative_to(directory).as_posix()] = _digest(resource)
        for name, digest in expected.items():
            if contents.get(name) != digest:
                raise ValueError(f"Wheel source mismatch in {name}")
        version_module = wheel.read("deepmd/files/_version.py").decode().strip()
        if version_module != f'version = "{report["version"]}"':
            raise ValueError(f"Unexpected generated version: {version_module}")
        allowed = set(expected) | {"deepmd/files/_version.py"}
        if native:
            allowed.update({"deepmd/lib/native.json", "deepmd/lib/libdeepmd.so"})
            report["native"] = _native(wheel, target, directory)
        allowed.update(
            f"{info}/{name}"
            for name in ("METADATA", "WHEEL", "RECORD", "entry_points.txt")
        )
        extras = {name for name in wheel.namelist() if not name.endswith("/")} - allowed
        if extras:
            raise ValueError(f"Unexpected wheel files: {sorted(extras)}")
        return wheel.read(f"{info}/METADATA")


def check(path: Path, target: str, revision: str) -> dict[str, Any]:
    """Validate one distribution and return the identity of the verified bytes."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = config["project"]
    settings = release_targets()["portable" if target == "sdist" else target]
    version = base_version() + (f"+{target}" if "cuda" in settings else "")
    prefix = f"deepmd_kit-{version}"
    sources = _sources(config)
    report = {
        "target": target,
        "revision": revision,
        "filename": path.name,
        "version": version,
        "channel": settings["channel"],
        "source_sha256": hashlib.sha256(
            json.dumps(sources, sort_keys=True).encode()
        ).hexdigest(),
        "sha256": _digest(path),
    }
    if target == "sdist":
        raw = _sdist(path, prefix, sources)
    else:
        raw = _wheel(path, prefix, settings, sources, project, report)
    metadata = BytesParser().parsebytes(raw)
    for key, expected in {
        "Name": project["name"],
        "Version": version,
        "Requires-Python": project["requires-python"],
        "License-Expression": project["license"],
    }.items():
        if metadata.get_all(key) != [expected]:
            raise ValueError(f"Expected {key}={expected}, got {metadata.get_all(key)}")
    if metadata.get_all("Dynamic", []) != (
        ["Requires-Dist"] if target == "sdist" else []
    ):
        raise ValueError("Unexpected dynamic metadata")
    if sorted(metadata.get_all("Provides-Extra", [])) != sorted(
        project["optional-dependencies"]
    ):
        raise ValueError(f"Unexpected optional dependencies in {path.name}")
    if sorted(metadata.get_all("License-File", [])) != sorted(project["license-files"]):
        raise ValueError(f"Unexpected license files in {path.name}")
    dependencies = metadata.get_all("Requires-Dist", [])
    required = _requirements(config, settings)
    if len(dependencies) != len(required) or set(map(Requirement, dependencies)) != set(
        required
    ):
        raise ValueError(f"Unexpected dependencies in {path.name}")
    report["requires_dist"] = dependencies
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target", choices=["sdist", *release_targets()], required=True
    )
    parser.add_argument("--revision", required=True)
    parser.add_argument("path", type=Path)
    options = parser.parse_args()
    json.dump(
        check(options.path, options.target, options.revision), sys.stdout, indent=2
    )
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
