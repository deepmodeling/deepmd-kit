# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind a packaged AOTInductor program to its execution device."""

from __future__ import (
    annotations,
)

import shutil
import tempfile
from contextlib import (
    contextmanager,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

from deepmd.execution.kernels.dispatch import (
    cuda_device,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Mapping,
    )
    from typing import (
        Any,
    )

    import torch
    from torch._inductor.package import (
        AOTICompiledModel,
    )

    from deepmd.execution.programs.archive import (
        ArchiveMember,
    )


@contextmanager
def _program_file(source: str | ArchiveMember) -> Iterator[str]:
    """Stage nested programs with bounded memory for PyTorch's path-based loader."""
    if isinstance(source, str):
        yield source
        return
    with tempfile.TemporaryDirectory() as directory:
        package = Path(directory) / "model.pt2"
        with source.open() as stream, package.open("wb") as output:
            shutil.copyfileobj(stream, output, length=1 << 20)
        yield str(package)


def load_package(
    source: str | ArchiveMember,
    device: torch.device,
    layout: Mapping[str, Any],
    output_keys: tuple[str, ...] | None,
) -> AOTICompiledModel:
    """Load only the selected executable, without decoding the archive extras."""
    from torch.export.pt2_archive import (
        PT2ArchiveReader,
        constants,
    )
    from torch.export.pt2_archive._package import (
        _load_aoti,
    )

    with _program_file(source) as path, cuda_device(device):
        with open(path, "rb") as stream, PT2ArchiveReader(stream) as archive:
            version = archive.read_string(constants.ARCHIVE_VERSION_PATH)
            if version != constants.ARCHIVE_VERSION_VALUE:
                raise ValueError(
                    f"Expected PT2 archive version {constants.ARCHIVE_VERSION_VALUE}, "
                    f"got {version}"
                )
        index = device.index if device.index is not None else -1
        package = _load_aoti(path, "model", True, 1, index)
        target = package.get_metadata()["AOTI_DEVICE_KEY"]
        if target != device.type:
            raise ValueError(
                f"The program targets {target!r}, expected {device.type!r}."
            )
        _check_signature(package, layout, output_keys)
        return package


def _check_signature(
    package: AOTICompiledModel,
    layout: Mapping[str, Any],
    output_keys: tuple[str, ...] | None,
) -> None:
    """Match flat argument slots and named physical quantities to the executable."""
    from torch.utils._pytree import (
        treespec_loads,
    )

    inputs, outputs = map(treespec_loads, package.loader.get_call_spec())
    # The positional tuple includes optional arguments fixed to None.
    if inputs.child(0).num_children != len(layout["inputs"]):
        raise ValueError("AOTInductor program input count differs from its layout.")
    if outputs.num_leaves != len(layout["outputs"]):
        raise ValueError("AOTInductor program output count differs from its layout.")
    if output_keys is not None:
        fields = outputs.unflatten(range(outputs.num_leaves))
        if not isinstance(fields, dict) or tuple(fields) != output_keys:
            raise ValueError("AOTInductor program outputs differ from output_keys.")
