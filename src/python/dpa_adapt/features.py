# SPDX-License-Identifier: LGPL-3.0-or-later
"""Extract and pool valid atomic descriptors for a selected checkpoint task."""

from __future__ import (
    annotations,
)

import hashlib
import os
from contextlib import (
    closing,
    contextmanager,
)
from dataclasses import (
    dataclass,
)
from functools import (
    partial,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
    BinaryIO,
    Literal,
)

import numpy as np

from deepmd.cache import (
    BoundedCache,
)
from dpa_adapt._validation import (
    resolve_pretrained,
    validate_pooling,
)
from dpa_adapt.data.desc_cache import (
    descriptor_path,
    read_descriptors,
    save_descriptors,
)
from dpa_adapt.data.errors import (
    DPADataError,
)
from dpa_adapt.data.samples import (
    open_sources,
    source_batches,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from deepmd.data.batch import (
        SampleBatch,
    )
    from deepmd.infer import (
        Session,
    )
    from deepmd.quantities import (
        ModelOutputs,
    )
    from deepmd.structures import (
        FrameRequirements,
    )
    from dpa_adapt.data.loader import (
        _DataInput,
    )


def pool_descriptors(output: ModelOutputs, method: str) -> np.ndarray:
    """Reduce each frame over its valid atomic rows, preserving request order."""
    values = output["descriptor"]
    valid = output.valid("descriptor")
    if output.slot_offsets is None:
        counts = valid.sum(axis=1)
    else:
        offsets = output.slot_offsets
        if np.any(np.diff(offsets) == 0):
            raise DPADataError("Each frame must contain a valid descriptor.")
        counts = np.add.reduceat(valid, offsets[:-1], dtype=np.int64)
    if not counts.all():
        raise DPADataError("Each frame must contain a valid descriptor.")

    # Removing invalid rows preserves the relative order of each segment.
    rows = values.reshape(-1, values.shape[-1]) if valid.all() else values[valid]
    starts = np.cumsum(counts) - counts
    total = np.add.reduceat(rows, starts, axis=0)
    if method == "sum":
        return total
    mean = total / counts[:, None].astype(total.dtype)
    if method == "mean":
        return mean
    centered = rows - np.repeat(mean, counts, axis=0)
    squares = np.add.reduceat(centered * centered, starts, axis=0)
    # With one valid atom the centered sum is zero by construction.
    std = np.sqrt(squares / np.maximum(counts[:, None] - 1, 1).astype(squares.dtype))
    parts = [mean, std]
    if method == "mean+std+max+min":
        parts.extend(
            (np.maximum.reduceat(rows, starts), np.minimum.reduceat(rows, starts))
        )
    return np.concatenate(parts, axis=1)


@dataclass(frozen=True)
class _Descriptor:
    """Read declaration of a verified task, independent of the pooled features."""

    task: str | None
    type_map: tuple[str, ...]
    requirements: FrameRequirements
    width: int
    dtype: np.dtype


# Cache only source declarations. A fitted regressor owns any live session.
_declarations: BoundedCache[tuple[str, str | None, str], _Descriptor] = BoundedCache()


class DescriptorExtractor:
    """A verified source snapshot, its selected task and feature computation."""

    def __init__(
        self,
        pretrained: str | Path,
        model_branch: str | None,
        pooling: str,
        type_map: list[str] | tuple[str, ...] | None = None,
        *,
        expected: dict[str, Any] | None = None,
    ) -> None:
        validate_pooling(pooling)
        self.pretrained = Path(resolve_pretrained(pretrained)).resolve(strict=True)
        self.model_branch = model_branch
        self.pooling = pooling
        self.unnamed_types = tuple(type_map) if type_map else None
        self.session: Session | None = None
        self.definition = expected

    def _prepare(self, stream: BinaryIO) -> _Descriptor:
        from deepmd import (
            checkpoint,
            infer,
        )

        stream.seek(0)
        source = checkpoint.read(stream)
        task = source.tasks.resolve(self.model_branch)
        session = infer.open_session(source, task=task)
        self.session = session
        requirements = session.prepare(features=("descriptor",)).frame_requirements
        return _Descriptor(
            task,
            session.type_map,
            requirements,
            session.feature_specs["descriptor"].axes[-1],
            np.dtype(str(session.precision).split(".")[-1]),
        )

    @contextmanager
    def open(
        self, *, cache: Literal["mapped", "memory"] | None = "mapped"
    ) -> Iterator[Callable[[SampleBatch], np.ndarray]]:
        """Bind each operation to one verified, open source, even on a cache hit."""
        with self.pretrained.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if self.definition is not None and self.definition["digest"] != digest:
                raise DPADataError(
                    f"Checkpoint {self.pretrained} differs from the fitted backbone."
                )
            if self.session is None:
                precision = os.environ.get("DP_INTERFACE_PREC", "high")
                key = (digest, self.model_branch, precision)
                declaration = _declarations.get(key)
                if declaration is None:
                    declaration = self._prepare(stream)
                    _declarations[key] = declaration
                    _declarations[digest, declaration.task, precision] = declaration
                self._bind(declaration, digest)
            yield partial(self._extract, stream, cache=cache)

    def _bind(self, declaration: _Descriptor, digest: str) -> None:
        self.requirements = declaration.requirements
        self.type_map = declaration.type_map
        self.width = declaration.width * len(self.pooling.split("+"))
        self.dtype = declaration.dtype
        definition = {
            "version": 1,
            "digest": digest,
            "task": declaration.task,
            "type_map": self.type_map,
            "unnamed_types": self.unnamed_types,
            "feature": "descriptor",
            "pooling": self.pooling,
            "width": self.width,
            "dtype": self.dtype.name,
        }
        if self.definition is not None and self.definition != definition:
            raise DPADataError(
                "The checkpoint task or feature layout differs from the fitted backbone."
            )
        self.definition = definition

    def close(self) -> None:
        if self.session is not None:
            self.session.close()
            self.session = None

    def _extract(
        self,
        stream: BinaryIO,
        batch: SampleBatch,
        *,
        cache: Literal["mapped", "memory"] | None,
    ) -> np.ndarray:
        """Read or compute one feature block with shape (frames, pooled width)."""
        assert self.definition is not None
        shape = (len(batch.selection), self.width)
        if cache:
            path = descriptor_path(batch, self.definition)
            cached = read_descriptors(path, shape, self.dtype, mapped=cache == "mapped")
            if cached is not None:
                return cached
        if self.session is None:
            self._prepare(stream)
        out = self.session.predict(batch.frames, features=("descriptor",))
        values = pool_descriptors(out, self.pooling).astype(self.dtype, copy=False)
        if values.shape != shape or not np.isfinite(values).all():
            raise DPADataError(
                f"Expected finite descriptors with shape {shape}, got {values.shape}."
            )
        if cache:
            save_descriptors(path, values)
            if cache == "mapped":
                return np.load(path, mmap_mode="r")
        return values


def extract_descriptors(
    data: _DataInput,
    pretrained: str | Path,
    model_branch: str | None = None,
    pooling: str = "mean",
    cache: bool = True,
    type_map: list[str] | tuple[str, ...] | None = None,
) -> np.ndarray:
    """Return one pooled descriptor per frame of NPY, LMDB or dpdata input.

    Pool valid atomic descriptors by sum, mean, mean and sample standard
    deviation, or mean, sample standard deviation, maximum and minimum.
    An explicit type map applies only to data lacking element names.
    """
    extractor = DescriptorExtractor(pretrained, model_branch, pooling, type_map)
    with (
        closing(extractor),
        open_sources(data) as (sources, dataset),
        # Export consumes each block immediately. A fold reader keeps mapped
        # blocks for subsequent, independent selections.
        extractor.open(cache="memory" if cache else None) as extract,
    ):
        result = np.empty(
            (sum(source.count for source in sources), extractor.width),
            dtype=extractor.dtype,
        )
        # Repeated paths share a single dataset snapshot. In-memory systems
        # can differ despite having the same original path.
        positions = {}
        start = 0
        for source in sources:
            stop = start + source.count
            if dataset is not None and source.path in positions:
                result[start:stop] = result[positions[source.path]]
            else:
                positions[source.path] = slice(start, stop)
                for batch in source_batches(
                    source,
                    dataset,
                    extractor.requirements,
                    extractor.type_map,
                    extractor.unnamed_types,
                    {},
                ):
                    rows = batch.selection.frame_indices
                    result[start + rows.start : start + rows.stop] = extract(batch)
            start = stop
        return result
