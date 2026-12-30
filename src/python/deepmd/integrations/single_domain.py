# SPDX-License-Identifier: LGPL-3.0-or-later
"""Single-domain export and artifact ownership for simulation clients."""

from __future__ import (
    annotations,
)

from contextlib import (
    ExitStack,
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
)

from deepmd.citation import (
    log_citations,
)

if TYPE_CHECKING:
    import logging
    from collections.abc import (
        Callable,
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


def load_single_model(
    source: Any,
    loader: Callable[..., DeepPot],
    *,
    head: str | int | None,
    freeze: bool,
    interface: str,
    hint: str,
    logger: logging.Logger,
    source_path: Path | None = None,
    report_citations: bool = True,
) -> tuple[DeepPot, SingleDomainArchive | None]:
    """Load a potential and optionally publish its single-domain export.

    The first load selects the head and determines export eligibility. Each
    caller owns its private archive for the duration of its use, independent
    of later replacements of the published copy. A portable source can supply
    its original path alongside the live weights.
    """
    potential = loader(source, head=head)
    path = potential.model_path
    if path is not None and not path.endswith(".pt"):
        return potential, None
    if (path is None and not freeze) or potential.metadata["bounded_neighbors"]:
        return potential, None

    from deepmd.execution.programs.contract import (
        model_exports_graph_lower,
    )

    model = potential.session.feature_model("single-domain export")
    if not model_exports_graph_lower(model):
        return potential, None
    if not freeze:
        logger.warning(
            "%s inference directly from a .pt checkpoint can be SUBSTANTIALLY "
            "slower than a frozen .pt2 model. Use %s, or freeze the checkpoint "
            "manually and load the .pt2 file. Use freeze=False for debugging "
            "or short runs that avoid compilation.",
            interface,
            hint,
        )
        return potential, None

    from deepmd.execution.kernels.dispatch import (
        kernel_target,
    )
    from deepmd.export.compress import (
        can_auto_compress,
    )

    device = potential.session.device
    with kernel_target(device):
        compress = can_auto_compress(model)
    record = potential.session.eager_record()
    potential.close()
    del model, potential

    if path is not None:
        source_path = Path(path).resolve()
    suffix = interface.lower()
    published = None
    if source_path is not None:
        published = source_path.with_name(f"{source_path.stem}-{suffix}_single.pt2")
        logger.info(
            "Freezing %s checkpoint %s to %s", interface, source_path, published
        )

    with ExitStack() as cleanup:
        directory = TemporaryDirectory(
            prefix=f".dp-{suffix}-", dir=published.parent if published else None
        )
        cleanup.callback(directory.cleanup)
        private = Path(directory.name) / (published.name if published else "model.pt2")
        with kernel_target(device):
            keys = _freeze(str(private), record, compress=compress)
        frozen = loader(str(private))
        cleanup.callback(frozen.close)
        if published is not None:
            # Separate inodes isolate readers from later writes to the public copy.
            publication = Path(directory.name) / "publish.pt2"
            copyfile(private, publication)
            publication.replace(published)
        if report_citations:
            log_citations(keys)
        cleanup.pop_all()
        return frozen, SingleDomainArchive(directory, record)
