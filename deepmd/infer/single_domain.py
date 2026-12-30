# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared single-domain export and artifact lifetime for simulation clients."""

import logging
import weakref
from collections.abc import (
    Callable,
)
from contextlib import (
    ExitStack,
)
from pathlib import (
    Path,
)
from shutil import (
    copyfile,
)
from tempfile import (
    TemporaryDirectory,
)
from typing import (
    Any,
    TypeVar,
)

from deepmd.utils.bibliography import (
    log_citations,
)

_LoadedT = TypeVar("_LoadedT")


def load_single_model(
    source: Any,
    loader: Callable[..., _LoadedT],
    select_freezer: Callable[[_LoadedT], Callable[[str], list[str]] | None],
    *,
    head: str | int | None,
    freeze: bool,
    interface: str,
    hint: str,
    logger: logging.Logger,
    owner: Callable[[_LoadedT], object] | None = None,
    source_path: Path | None = None,
    report_citations: bool = True,
) -> _LoadedT:
    """Load one model head and optionally publish its single-domain export.

    The eager load determines the resolved head and export capability. Each
    frozen evaluator owns a private file until its final reference expires.
    The published copy is replaced atomically only after a successful load.
    A portable source can supply its original path alongside live weights.
    """
    loaded = loader(source, head=head)
    if isinstance(source, str) and not source.endswith(".pt"):
        return loaded
    freezer = select_freezer(loaded)
    if freezer is None:
        return loaded
    if not freeze:
        if isinstance(source, str):
            warn_unfrozen_checkpoint(logger, interface, hint)
        return loaded

    loaded.close()
    del loaded
    if isinstance(source, str):
        source_path = Path(source).resolve()
    suffix = interface.lower()
    publish_path = None
    prefix = f".dp-{suffix}-"
    if source_path is not None:
        publish_path = source_path.with_name(f"{source_path.stem}-{suffix}_single.pt2")
        prefix = f".{source_path.stem}-{suffix}-"
        logger.info(
            "Freezing %s checkpoint %s to %s", interface, source_path, publish_path
        )
    with ExitStack() as cleanup:
        if publish_path is not None:
            temporary = TemporaryDirectory(prefix=prefix, dir=publish_path.parent)
            name = publish_path.name
        else:
            temporary = TemporaryDirectory(prefix=prefix)
            name = "model.pt2"
        cleanup.callback(temporary.cleanup)
        private = Path(temporary.name) / name
        keys = freezer(str(private))
        loaded = loader(str(private))
        if publish_path is not None:
            # A separate inode protects the evaluator's private archive
            # from later writes to the published file.
            publication = Path(temporary.name) / "publish.pt2"
            copyfile(private, publication)
            publication.replace(publish_path)
        target = loaded if owner is None else owner(loaded)
        weakref.finalize(target, temporary.cleanup)
        cleanup.pop_all()
        if report_citations:
            log_citations(keys)
        return loaded


def warn_unfrozen_checkpoint(
    logger: logging.Logger,
    interface: str,
    hint: str,
) -> None:
    """Log a performance warning when running a ``.pt`` checkpoint directly."""
    logger.warning(
        "%s inference directly from a .pt checkpoint can be SUBSTANTIALLY "
        "slower than a frozen .pt2 model. Use %s, or "
        "freeze the checkpoint manually and load the .pt2 file. "
        "freeze=False is intended for debugging and similar short runs "
        "that avoid the upfront compilation overhead.",
        interface,
        hint,
    )
