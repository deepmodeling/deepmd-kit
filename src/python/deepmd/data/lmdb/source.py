# SPDX-License-Identifier: LGPL-3.0-or-later
"""Structural metadata shared by LMDB readers and dataset merging."""

from dataclasses import (
    dataclass,
)
from functools import (
    cached_property,
)
from typing import (
    Any,
)

import lmdb
import numpy as np

from deepmd.data.fields import (
    model_indices_for_source_types,
    validate_stored_types,
)

from .availability import (
    _StoredAvailability,
)
from .fields import (
    LmdbDecodeConfig,
    _is_periodic,
    decode_lmdb_geometry,
)
from .storage import (
    _frame_key,
    _frame_table,
    _parse_metadata,
    _read_frame,
    _read_metadata_of,
    _read_optional_frame,
    _scan_frame_nlocs,
)


@dataclass(frozen=True)
class LmdbSource:
    """File-wide frame identity and type mapping, independent of field selection."""

    path: str
    nframes: int
    frame_format: str
    availability: _StoredAvailability | None
    natoms: int
    ntypes: int
    stored_types: tuple[str, ...] | None

    @classmethod
    def from_metadata(cls, path: str, metadata: dict[str, Any]) -> "LmdbSource":
        """Validate structural metadata without retaining per-frame count tables."""
        count, fmt, counts = _parse_metadata(metadata, source=path)
        stored = metadata.get("type_map")
        if stored is not None:
            validate_stored_types(stored, f"LMDB type_map in {path!r}")
        return cls(
            path=path,
            nframes=count,
            frame_format=fmt,
            availability=_StoredAvailability.from_metadata(metadata, count),
            natoms=sum(counts),
            ntypes=len(stored or counts),
            stored_types=tuple(stored) if stored is not None else None,
        )

    def frame_key(self, frame_index: int) -> bytes:
        """Encode one original frame index using this source's key format."""
        return _frame_key(frame_index, self.frame_format)

    def read_optional_frame(
        self, transaction: lmdb.Transaction, frame_index: int
    ) -> bytes | None:
        """Read one record from a caller-owned transaction, or ``None`` if absent."""
        return _read_optional_frame(transaction, frame_index, self.frame_format)

    def read_frame(self, transaction: lmdb.Transaction, frame_index: int) -> bytes:
        """Read one required record from a caller-owned transaction."""
        return _read_frame(
            transaction,
            frame_index,
            self.frame_format,
            dataset=self.path,
        )

    def decoder(self, model_types: list[str] | None) -> LmdbDecodeConfig:
        """Map stored types to model rows, retaining unused types in the counts."""
        if self.nframes and not model_types and not self.ntypes:
            raise ValueError(
                f"Cannot determine the number of atom types in {self.path!r}. "
                "Provide type_map or system_info.natoms in the LMDB metadata "
                "or supply a model type_map when reading."
            )
        stored = list(self.stored_types) if self.stored_types is not None else None
        remap = model_indices_for_source_types(stored, model_types)
        if remap is not None:
            remap.setflags(write=False)
        return LmdbDecodeConfig(
            ntypes=len(model_types) if model_types else self.ntypes,
            natoms=self.natoms,
            type_remap=remap,
            data_requirements={},
            dataset=self.path,
            type_map=list(model_types or stored or []),
            lmdb_type_map=stored,
        )


@dataclass(frozen=True)
class LmdbIndex:
    """File metadata and optional planning tables in the original frame order."""

    source: LmdbSource
    system_info: dict[str, Any] | list[dict[str, Any]]
    nlocs: np.ndarray | None
    system_ids: np.ndarray | None

    @classmethod
    def read(cls, path: str) -> "LmdbIndex":
        return cls.from_metadata(path, _read_metadata_of(path))

    @classmethod
    def from_metadata(cls, path: str, metadata: dict[str, Any]) -> "LmdbIndex":
        """Validate frame tables against the source declaration."""
        source = LmdbSource.from_metadata(path, metadata)
        return cls(
            source=source,
            system_info=metadata.get("system_info") or {},
            nlocs=_frame_table(
                metadata, "frame_nlocs", nframes=source.nframes, source=path
            ),
            system_ids=_frame_table(
                metadata, "frame_system_ids", nframes=source.nframes, source=path
            ),
        )

    @cached_property
    def _geometry(self) -> LmdbDecodeConfig:
        return self.source.decoder(None)

    def frame_structure(
        self, raw: bytes, index: int
    ) -> tuple[int, bool, tuple[str, ...] | None]:
        """Check a stored frame before accepting it as part of an atomic dataset."""
        path = self.source.path
        try:
            frame = decode_lmdb_geometry(
                raw, index, self._geometry, for_publication=True
            )
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid LMDB frame {index} in {path!r}: {exc}") from exc
        count = len(frame["atype"])
        if self.nlocs is not None and count != self.nlocs[index]:
            raise ValueError(
                f"Invalid LMDB frame {index} in {path!r}: expected {self.nlocs[index]} "
                f"atoms, found {count}"
            )
        periodic = _is_periodic(frame.get("box"))
        names = frame.get("atom_names")
        if names is not None and self.source.stored_types is None:
            validate_stored_types(names, f"atom_names in frame {index} of {path!r}")
            if self.source.ntypes and len(names) != self.source.ntypes:
                raise ValueError(
                    f"LMDB frame {index} in {path!r} has {len(names)} atom_names "
                    f"but system_info declares {self.source.ntypes} types."
                )
            return count, periodic, tuple(names)
        return count, periodic, None

    def atom_counts(self, env: lmdb.Environment) -> np.ndarray:
        """Use the stored counts, scanning the source only if the table is absent."""
        if self.nlocs is not None:
            return self.nlocs
        return _scan_frame_nlocs(
            self.source.nframes, env, self.source.frame_format, self.source.natoms
        )
