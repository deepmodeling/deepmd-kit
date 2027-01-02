# SPDX-License-Identifier: LGPL-3.0-or-later
"""The deployment declaration and executable members of one immutable archive."""

from __future__ import (
    annotations,
)

import json
import shutil
import tempfile
from contextlib import (
    ExitStack,
)
from dataclasses import (
    dataclass,
    field,
)
from pathlib import (
    Path,
)
from threading import (
    Lock,
)
from typing import (
    TYPE_CHECKING,
    Self,
)
from zipfile import (
    ZipFile,
)

from deepmd.deploy.manifest import (
    Manifest,
    as_record,
    decode,
)
from deepmd.files.identity import (
    InputFile,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
    )
    from typing import (
        BinaryIO,
    )

    import torch

    from deepmd.deploy.c_api import (
        Program,
    )


_MANIFEST = "extra/deepmd.json"


@dataclass(slots=True)
class Package:
    """Pin an archive generation and share runners between compatible requests."""

    info: Manifest
    _archive: ZipFile
    _root: str
    source_file: InputFile | None
    _resources: ExitStack
    bindings: dict[tuple[str, torch.device], Callable[..., dict[str, torch.Tensor]]] = (
        field(default_factory=dict)
    )

    native: Program | None = field(default=None, init=False)
    binding_lock: Lock = field(default_factory=Lock, init=False)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        with self.binding_lock:
            self.bindings.clear()
            self.native = None
            self._resources.close()

    def native_program(self) -> Program:
        """Open the pinned generation once under the binding lock."""
        from deepmd.deploy.c_api import (
            Program,
        )

        if self.native is None:
            if self._archive.fp is None:
                raise ValueError("Cannot open a closed deployment archive")
            self.native = Program(self._archive.fp, self.info)
        return self.native

    def program_path(self, name: str) -> Path:
        """Hold an extracted executable until its last binding is released."""
        with self.open_member(name) as source:
            directory = self._resources.enter_context(tempfile.TemporaryDirectory())
            path = Path(directory) / "program.pt2"
            with path.open("wb") as output:
                shutil.copyfileobj(source, output, length=1 << 20)
        return path

    def open_member(self, name: str) -> BinaryIO:
        return self._archive.open(self._root + name)


def write(
    path: Path,
    info: Manifest,
    programs: tuple[bytes | None, ...],
    *,
    constants: Mapping[bytes, str] | None = None,
) -> None:
    """Write an unpublished archive, preserving the generator's bytes exactly."""
    from torch.export.pt2_archive import (
        PT2ArchiveWriter,
    )

    with PT2ArchiveWriter(str(path)) as archive:
        archive.write_string(_MANIFEST, json.dumps(as_record(info), allow_nan=False))
        for entry, program in zip(info.entries, programs, strict=True):
            if program is not None:
                archive.write_bytes(entry.program, program)
        if constants:
            for data, member in constants.items():
                archive.write_bytes(member, data)


def open_package(path: str | Path, *, expected: str | None = None) -> Package:
    """Pin a single file for inspection and all subsequent program reads."""
    with ExitStack() as resources:
        archive = resources.enter_context(ZipFile(path))
        source_file = InputFile.from_stream(archive.fp)
        records = archive.infolist()
        if not records:
            raise ValueError("Empty deployment archive")
        prefix, sep, _ = records[0].filename.partition("/")
        if not sep or prefix in ("", ".", "..") or "\\" in prefix:
            raise ValueError("Invalid deployment archive root")
        root = prefix + "/"
        members = {}
        for item in records:
            name = item.filename.removeprefix(root)
            if (
                not item.filename.startswith(root)
                or name in members
                or "\\" in name
                or any(part in ("", ".", "..") for part in name.split("/"))
            ):
                raise ValueError(
                    f"Invalid or duplicate archive member {item.filename!r}"
                )
            members[name] = item.file_size
        if _MANIFEST not in members:
            raise ValueError(f"Expected a deployment archive with {_MANIFEST}")
        info = decode(archive.read(root + _MANIFEST), members)
        if expected is not None and info.identity != expected:
            raise ValueError(f"Expected deployment {expected!r}, got {info.identity!r}")
        return Package(info, archive, root, source_file, resources.pop_all())


def inspect(path: str | Path) -> Manifest:
    """Read a deployment declaration without loading a model or a runtime."""
    with open_package(path) as package:
        return package.info
