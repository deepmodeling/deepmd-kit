# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read guides, examples and references from the installed distribution."""

import errno
import json
import os
import shutil
import stat
from collections.abc import (
    Iterator,
)
from contextlib import (
    ExitStack,
)
from importlib.metadata import (
    Distribution,
    PackageNotFoundError,
    distribution,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)


def _installation() -> Distribution:
    try:
        return distribution("deepmd-kit")
    except PackageNotFoundError as exc:
        raise ValueError("Install deepmd-kit to access packaged resources.") from exc


def _file(package: Distribution, directory: str, name: str) -> Path:
    root = Path(package.locate_file("deepmd")).resolve() / directory
    if any(part in ("", ".", "..") for part in name.split("/")) or any(
        char in name for char in "\\:\0"
    ):
        raise ValueError(f"Invalid resource path: {name!r}")
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(
            f"Missing or invalid resource in deepmd-kit {package.version}: {root / name}"
        )
    return path


def resource(name: str) -> Path:
    """Locate an installed file relative to the package root."""
    return _file(_installation(), "", name)


def _index(package: Distribution) -> dict[str, Any]:
    return json.loads(
        _file(package, "_skills", "index.json").read_text(encoding="utf-8")
    )


def list_skills() -> Iterator[tuple[str, str]]:
    """Yield guide names and descriptions from the offline index."""
    guides = _index(_installation())["guides"]
    for name in sorted(guides):
        yield name, guides[name]["description"]


def read_skill(name: str, path: str = "SKILL.md") -> str:
    """Read a UTF-8 page listed under the given guide."""
    package = _installation()
    guides = _index(package)["guides"]
    if name not in guides:
        raise ValueError(f"Unknown skill: {name!r}. Run 'dp skills list'.")
    if path not in guides[name]["files"]:
        raise ValueError(f"Unknown page for {name}: {path!r}")
    return _file(package, f"_skills/{name}", path).read_bytes().decode("utf-8")


def _remove_created(path: Path, created: os.stat_result) -> None:
    """Leave replacement files and directories containing other entries intact."""
    try:
        if not os.path.samestat(path.lstat(), created):
            return
        if stat.S_ISDIR(created.st_mode):
            path.rmdir()
        else:
            path.unlink()
    except FileNotFoundError:
        return
    except OSError as exc:
        if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
            raise


def copy_example(name: str, parent: Path) -> Path:
    """Copy an indexed example into an exclusively created subdirectory."""
    package = _installation()
    examples = _index(package)["examples"]
    if name not in examples:
        raise ValueError(f"Unknown example: {name!r}")
    files = {Path(path): _file(package, "_examples", path) for path in examples[name]}
    destination = parent / name
    directories = {directory for path in files for directory in path.parents}
    with ExitStack() as rollback:
        for directory in sorted(directories):
            target = destination / directory
            target.mkdir()
            rollback.callback(_remove_created, target, target.lstat())
        for path, source in files.items():
            target = destination / path
            try:
                with source.open("rb") as reader, target.open("xb") as writer:
                    rollback.callback(
                        _remove_created, target, os.fstat(writer.fileno())
                    )
                    shutil.copyfileobj(reader, writer)
            except OSError as exc:
                raise OSError(f"Could not complete {target}: {exc}") from exc
        rollback.pop_all()
    return destination
