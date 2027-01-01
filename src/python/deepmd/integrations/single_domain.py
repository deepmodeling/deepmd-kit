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
)

from deepmd.citation import (
    log_citations,
)
from deepmd.files import (
    check_output_paths,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.loggers import (
    log_destinations,
)

if TYPE_CHECKING:
    import logging
    from collections.abc import (
        Iterator,
    )

    import torch

    from deepmd.options import (
        CheckpointHead,
    )


@dataclass(frozen=True)
class SingleDomainArchive:
    """Private package and selected weights for device-specific re-export."""

    directory: TemporaryDirectory[str]
    record: dict[str, Any] | None = None


def _freeze(
    output: str,
    source: Any,
    *,
    compress: bool,
    model_def_script: dict[str, Any] | None = None,
) -> list[str]:
    """Export a selected head without a multi-rank communication program."""
    if compress:
        from deepmd.export.compress import (
            compress_model,
        )

        return compress_model(
            source, output, model_def_script=model_def_script, with_comm=False
        )
    from deepmd.export.serialization import (
        export_model_record,
    )

    return export_model_record(
        output, source, lower_kind="auto", with_comm=False, do_atomic_virial=True
    )


@contextmanager
def open_single_model(
    source: Path | torch.nn.Module | dict[str, Any],
    *,
    head: CheckpointHead = None,
    device: torch.device | None = None,
    freeze: bool,
    interface: str,
    hint: str,
    logger: logging.Logger,
    report_citations: bool = True,
    retain_record: bool = False,
    **session_kwargs: Any,
) -> Iterator[tuple[DeepPot, SingleDomainArchive | None]]:
    """Publish a single-domain export only after the client accepts it.

    Eligible live inputs are checked once before opening an inference session;
    ineligible or unrequested inputs reuse the restored weights directly while
    preserving the original model path. Each caller owns its private archive.
    """
    with ExitStack() as cleanup:
        checkpoint = isinstance(source, Path) and source.suffix == ".pt"
        if not checkpoint and (isinstance(source, Path) or not freeze):
            potential = DeepPot(
                source,
                auto_batch_size=False,
                head=head,
                device=device,
                **session_kwargs,
            )
            cleanup.callback(potential.close)
            yield potential, None
            cleanup.pop_all()
            return

        from deepmd.dpmodel.model.base_model import (
            model_output_kind,
        )
        from deepmd.execution.bindings.records import (
            serialize_model,
        )
        from deepmd.execution.runtime.target import (
            kernel_target,
        )
        from deepmd.export.snapshot import (
            select_auto_export,
        )
        from deepmd.infer.session.loader import (
            bind_live_model,
            restore_live_model,
        )
        from deepmd.infer.session.torch import (
            InferenceSession,
        )

        source_path = source if isinstance(source, Path) else None
        if source_path is not None:
            source = str(source_path)
        restored = restore_live_model(source, head, device)
        model, target = restored.model, restored.device
        compress = (
            select_auto_export(model, device=target, freeze=freeze)
            if session_kwargs.get("neighbor_list") is None
            and model_output_kind(model) == "ener"
            else None
        )

        if not freeze or compress is None:
            session = InferenceSession._from_binding(
                bind_live_model(restored),
                source if isinstance(source, str) else None,
                auto_batch_size=False,
                **session_kwargs,
            )
            potential = DeepPot._from_session(session)
            cleanup.callback(potential.close)
            if not freeze and compress is not None:
                logger.warning(
                    "Direct checkpoint inference skips export but can be slower on "
                    "repeated %s predictions. Use %s or load a frozen .pt2 file.",
                    interface,
                    hint,
                )
            yield potential, None
            cleanup.pop_all()
            return

        with kernel_target(target):
            params = restored.params
            if restored.supports_embedding is False:
                model.embedding_enabled = False
            record = (
                serialize_model(model, params)
                if not compress or retain_record
                else None
            )
            if record is not None and restored.supports_embedding is not None:
                record["supports_embedding"] = restored.supports_embedding
        del restored

        suffix = interface.lower()
        published = None
        if source_path is not None:
            # Publish beside the caller's link, even if its target is shared.
            source_path = source_path.parent.resolve() / source_path.name
            published = source_path.with_name(f"{source_path.stem}-{suffix}_single.pt2")
            check_output_paths([published, *log_destinations()], [source_path])
            logger.info("Freezing %s model %s to %s", interface, source_path, published)

        directory = TemporaryDirectory(
            prefix=f".dp-{suffix}-", dir=published.parent if published else None
        )
        cleanup.callback(directory.cleanup)
        private = Path(directory.name) / (published.name if published else "model.pt2")
        with kernel_target(target):
            keys = (
                _freeze(str(private), model, compress=True, model_def_script=params)
                if compress
                else _freeze(str(private), record, compress=False)
            )
        del model
        frozen = DeepPot(
            private, auto_batch_size=False, device=device, **session_kwargs
        )
        cleanup.callback(frozen.close)
        yield frozen, SingleDomainArchive(directory, record if retain_record else None)
        if published is not None:
            # Separate inodes isolate readers from later writes to the public copy.
            publication = Path(directory.name) / "publish.pt2"
            copyfile(private, publication)
            publication.replace(published)
        if report_citations:
            log_citations(keys)
        cleanup.pop_all()
