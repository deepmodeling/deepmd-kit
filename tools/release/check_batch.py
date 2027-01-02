# SPDX-License-Identifier: LGPL-3.0-or-later
"""Validate a qualified batch and reconcile its files with both release channels."""

import hashlib
import json
import os
import re
import tomllib
from pathlib import (
    Path,
)
from typing import (
    Any,
)
from urllib.parse import (
    unquote,
)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_torch_url(url: str, version: str) -> None:
    """Check the resolved Linux binary before installing or linking it."""
    if (
        not url.startswith(
            ("https://download.pytorch.org/", "https://download-r2.pytorch.org/")
        )
        or not unquote(url).split("/")[-1].startswith(f"torch-{version}-cp313-cp313-")
        or not url.endswith("_x86_64.whl")
    ):
        raise ValueError(f"Invalid Torch download for {version}")


def check_files(
    directory: Path, batch: str, version: str, revision: str, targets: set[str]
) -> dict[str, dict[str, Any]]:
    """Bind each file to its build record before installation or publication."""
    result = {}
    expected = {f"package-{batch}-{name}" for name in targets}
    if {entry.name for entry in directory.iterdir()} != expected:
        raise ValueError(f"Expected exactly {sorted(expected)} in {directory}")
    for name in sorted(targets):
        folder = directory / f"package-{batch}-{name}"
        record = json.loads((folder / "artifact.json").read_bytes())
        cuda = name in ("cu126", "cu130")
        expected_version = f"{version}+{name}" if cuda else version
        channel = "github" if cuda else "pypi"
        for key, value in {
            "target": name,
            "revision": revision,
            "version": expected_version,
            "channel": channel,
        }.items():
            if record[key] != value:
                raise ValueError(f"{folder}: expected {key}={value}, got {record[key]}")
        suffix = r"-py3-none-any\.whl"
        if name == "sdist":
            suffix = r"\.tar\.gz"
        elif cuda:
            suffix = r"-cp313-cp313-(?:linux|manylinux_\d+_\d+)_x86_64\.whl"
        filename = record["filename"]
        prefix = re.escape(f"deepmd_kit-{expected_version}")
        if not re.fullmatch(prefix + suffix, filename):
            raise ValueError(f"{folder}: invalid filename or tags {filename}")
        path = folder / filename
        if {entry.name for entry in folder.iterdir()} != {"artifact.json", filename}:
            raise ValueError(f"{folder}: expected one distribution and its record")
        if path.is_symlink() or not path.is_file() or sha256(path) != record["sha256"]:
            raise ValueError(f"Content does not match the recorded digest for {path}")
        result[name] = record
    sources = {record["source_sha256"] for record in result.values()}
    if len(sources) != 1 or not re.fullmatch("[0-9a-f]{64}", sources.pop()):
        raise ValueError("The distributions must share one source snapshot")
    return result


def release_files(records: dict[str, dict[str, Any]]) -> dict[str, dict[str, str]]:
    """Keep upload inputs independent of the model, installer and build tools."""
    return {
        name: {key: record[key] for key in ("filename", "sha256", "channel", "version")}
        for name, record in records.items()
    }


def main() -> None:
    approval = json.loads(os.environ["APPROVAL"])
    version = Path("VERSION").read_text().strip()
    batch = approval["batch"]
    if (
        os.environ["GITHUB_REF"] != f"refs/tags/v{version}"
        or os.environ["GITHUB_SHA"] != approval["revision"]
        or not re.fullmatch(os.environ["GITHUB_RUN_ID"] + r"-[1-9]\d*", batch)
    ):
        raise ValueError(
            "The tag, source revision or workflow run differs from the approved batch"
        )
    records = check_files(
        Path("packages"),
        batch,
        version,
        approval["revision"],
        {"sdist", "portable", "cu126", "cu130"},
    )
    targets = tomllib.loads(Path("tools/release/targets.toml").read_text())
    for name in ("cu126", "cu130"):
        if approval["torch"][name] != records[name]["torch"]:
            raise ValueError(f"{name}: PyTorch differs from the approved batch")
        url, _, checksum = records[name]["torch"].partition("#sha256=")
        verify_torch_url(url, targets[name]["torch"])
        if not re.fullmatch("[a-f0-9]{64}", checksum):
            raise ValueError(f"Missing Torch download digest for {name}")
    if release_files(records) != approval["files"]:
        raise ValueError("The downloaded distributions differ from the approved batch")


if __name__ == "__main__":
    main()
