# SPDX-License-Identifier: LGPL-3.0-or-later
"""Single-domain export and artifact ownership for simulation clients."""

from __future__ import (
    annotations,
)

from contextlib import (
    ExitStack,
    contextmanager,
)
from dataclasses import (
    dataclass,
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
    TYPE_CHECKING,
    Any,
    Literal,
)

from deepmd.citation import (
    log_citations,
)

if TYPE_CHECKING:
    import logging
    from collections.abc import (
        Callable,
        Iterator,
    )

    from deepmd.infer import (
        DeepPot,
    )


@dataclass(frozen=True)
class SingleDomainArchive:
    """Private package and selected weights for device-specific re-export."""

    directory: TemporaryDirectory[str]
    record: dict[str, Any]


def _freeze(output: str, record: dict[str, Any], *, compress: bool) -> list[str]:
    """Export a selected head without a multi-rank communication program."""
    if compress:
        from deepmd.execution.bindings.records import (
            deserialize_export_model,
        )
        from deepmd.export.compress import (
            compress_model,
        )

        return compress_model(
            deserialize_export_model(record),
            output,
            model_def_script=record["model_def_script"],
            with_comm=False,
        )
    from deepmd.export.serialization import (
        deserialize_to_file,
    )

    return deserialize_to_file(
        output, record, lower_kind="auto", with_comm=False, do_atomic_virial=True
    )


def _export_input(
    potential: DeepPot,
    freeze: bool,
    interface: str,
    hint: str,
    logger: logging.Logger,
) -> tuple[dict[str, Any], bool] | None:
    """Snapshot eligible weights and choose compression on the target device."""
    path = potential.model_path
    if path is not None and not path.endswith(".pt"):
        return None
    if (path is None and not freeze) or potential.metadata["bounded_neighbors"]:
        return None

    from deepmd.execution.kernels.dispatch import (
        kernel_target,
    )
    from deepmd.execution.programs.contract import (
        CanonicalStatus,
        model_exports_graph_lower,
        resolve_canonical_lower,
    )
    from deepmd.export.compress import (
        can_auto_compress,
    )

    model = potential.session._weights("single-domain export")
    device = potential.session.device
    with kernel_target(device):
        compress = freeze and can_auto_compress(model)
        if not model_exports_graph_lower(model):
            route = resolve_canonical_lower(
                model, device=device, as_compressed=compress
            )
            if route.status is not CanonicalStatus.SELECTED:
                return None
    if not freeze:
        logger.warning(
            "Direct checkpoint inference skips export but can be slower on "
            "repeated %s predictions. Use %s or load a frozen .pt2 file.",
            interface,
            hint,
        )
        return None

    return potential.session.eager_record(), compress


@contextmanager
def open_single_model(
    source: Any,
    loader: Callable[..., DeepPot],
    *,
    head: str | Literal[0] | None,
    freeze: bool,
    interface: str,
    hint: str,
    logger: logging.Logger,
    source_path: Path | None = None,
    report_citations: bool = True,
) -> Iterator[tuple[DeepPot, SingleDomainArchive | None]]:
    """Publish a single-domain export only after the client accepts it.

    The first load selects the head and determines export eligibility. Each
    caller owns its private archive for the duration of its use, independent
    of later replacements of the published copy. A portable source can supply
    its original path alongside the live weights.
    """
    with ExitStack() as cleanup:
        potential = loader(source, head=head)
        cleanup.callback(potential.close)
        selected = _export_input(potential, freeze, interface, hint, logger)
        if selected is None:
            yield potential, None
            cleanup.pop_all()
            return

        from deepmd.execution.kernels.dispatch import (
            kernel_target,
        )

        record, compress = selected
        device = potential.session.device
        path = potential.model_path
        cleanup.close()
        del potential

        if path is not None:
            source_path = Path(path).resolve()
        suffix = interface.lower()
        published = None
        if source_path is not None:
            published = source_path.with_name(f"{source_path.stem}-{suffix}_single.pt2")
            logger.info("Freezing %s model %s to %s", interface, source_path, published)

        directory = TemporaryDirectory(
            prefix=f".dp-{suffix}-", dir=published.parent if published else None
        )
        cleanup.callback(directory.cleanup)
        private = Path(directory.name) / (published.name if published else "model.pt2")
        with kernel_target(device):
            keys = _freeze(str(private), record, compress=compress)
        frozen = loader(str(private))
        cleanup.callback(frozen.close)
        yield frozen, SingleDomainArchive(directory, record)
        if published is not None:
            # Separate inodes isolate readers from later writes to the public copy.
            publication = Path(directory.name) / "publish.pt2"
            copyfile(private, publication)
            publication.replace(published)
        if report_citations:
            log_citations(keys)
        cleanup.pop_all()
