# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare an installed program with the model before deployment transforms."""

import json
from collections.abc import (
    Callable,
)
from pathlib import (
    Path,
)
from zipfile import (
    ZipFile,
)

import torch

from deepmd import (
    deploy,
    execution,
)
from deepmd.deploy.loader import (
    Evaluator,
)
from tests.support.deployment.artifacts.responses import ENERGY_OUTPUTS as ENERGY


def rewrite_manifest(source: Path, path: Path, change: Callable[[dict], None]) -> Path:
    """Copy the executable members unchanged under an altered declaration."""
    with ZipFile(source) as archive, ZipFile(path, "x") as output:
        for name in archive.namelist():
            data = archive.read(name)
            if name.endswith("/extra/deepmd.json"):
                manifest = json.loads(data)
                change(manifest)
                data = json.dumps(manifest).encode()
            output.writestr(name, data)
    return path


def declare_local_geometry(source: Path) -> Path:
    """Keep the reciprocal program but declare a consistent local signature."""

    def change(manifest: dict) -> None:
        del manifest["periodic"]
        for entry in manifest["entries"]:
            if entry["boundary"] == "periodic":
                slots = entry["inputs"]
                slots[2]["dtype"] = slots[0]["dtype"]

    return rewrite_manifest(source, source.with_name("local.pt2"), change)


def freeze_frames(
    source: Path | torch.nn.Module,
    path: Path,
    outputs: tuple[str, ...] = ENERGY,
    *,
    compression: str = "off",
    periodic: str = "source",
) -> Evaluator:
    """Build and reopen only whole-frame entries for the requested quantities."""
    target = execution.Target(torch.device("cpu"))
    request = execution.Request(outputs)
    artifact = deploy.freeze(
        source,
        path,
        entries=((request, target),),
        compression=compression,
        periodic=periodic,
    )
    return deploy.load(path, request=request, target=target, expected=artifact.identity)
