# SPDX-License-Identifier: LGPL-3.0-or-later
"""Structural metadata shared by LMDB readers and dataset merging."""

from collections.abc import (
    Iterable,
    Iterator,
    Mapping,
)
from contextlib import (
    ExitStack,
    contextmanager,
)
from dataclasses import (
    dataclass,
)
from functools import (
    cached_property,
)
from pathlib import (
    Path,
)

import lmdb
import numpy as np

from deepmd.data.reading.fields import (
    model_indices_for_source_types,
    validate_atom_types,
    validate_stored_types,
)

from .availability import (
    _StoredAvailability,
)
from .codec import (
    SlotCounter,
)
from .fields import (
    LmdbDecodeConfig,
    _is_periodic,
    column_aliases,
    decode_columns,
    decode_lmdb_geometry,
    normalize_box,
)
from .storage import (
    _frame_key,
    _frame_table,
    _parse_metadata,
    _read_frame,
    _read_metadata,
    _read_optional_frame,
    read_snapshot,
)


@dataclass(frozen=True)
class LmdbIndex:
    """File identity, type mapping and optional indices in original frame order."""

    path: str
    nframes: int
    snapshot_id: tuple[int, int, int]
    frame_format: str
    availability: _StoredAvailability | None
    atoms_per_type: tuple[int, ...]
    ntypes: int
    stored_types: tuple[str, ...] | None
    slot_counts: np.ndarray | None
    system_ids: np.ndarray | None

    @classmethod
    def read(cls, path: str) -> "LmdbIndex":
        with read_snapshot(path, sequential=True) as (snapshot, txn):
            return cls.from_transaction(path, snapshot, txn)

    @classmethod
    def from_transaction(
        cls, path: str, snapshot: tuple[int, int, int], txn: lmdb.Transaction
    ) -> "LmdbIndex":
        """Validate the source declaration and its optional frame tables."""
        metadata = _read_metadata(txn)
        count, fmt, counts = _parse_metadata(metadata, source=path)
        stored = metadata.get("type_map")
        if stored is not None:
            validate_stored_types(stored, f"LMDB type_map in {path!r}")
        return cls(
            path=path,
            nframes=count,
            snapshot_id=snapshot,
            frame_format=fmt,
            availability=_StoredAvailability.from_metadata(metadata, count),
            atoms_per_type=tuple(counts),
            ntypes=len(stored or counts),
            stored_types=tuple(stored) if stored is not None else None,
            slot_counts=_frame_table(
                metadata, "frame_nlocs", nframes=count, source=path
            ),
            system_ids=_frame_table(
                metadata, "frame_system_ids", nframes=count, source=path
            ),
        )

    @contextmanager
    def transaction(self, *, sequential: bool = False) -> Iterator[lmdb.Transaction]:
        """Open records only from the snapshot that supplied their metadata."""
        with read_snapshot(self.path, sequential=sequential) as (snapshot, txn):
            if snapshot != self.snapshot_id:
                raise RuntimeError(
                    f"LMDB changed after reading its index: {self.path!r}"
                )
            yield txn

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
            natoms=sum(self.atoms_per_type),
            type_remap=remap,
            data_requirements={},
            dataset=self.path,
            type_map=list(model_types or stored or []),
            lmdb_type_map=stored,
        )

    def check_slot_count(self, index: int, count: int) -> None:
        """Require the actual width to agree with the original frame index."""
        if self.slot_counts is not None and count != self.slot_counts[index]:
            raise ValueError(
                f"Invalid LMDB frame {index} in {self.path!r}: frame_nlocs gives "
                f"{self.slot_counts[index]} slots, found {count}"
            )

    @cached_property
    def _geometry(self) -> LmdbDecodeConfig:
        return self.decoder(None)

    def frame_structure(
        self, raw: bytes, index: int
    ) -> tuple[int, bool, tuple[str, ...] | None]:
        """Check a stored frame before accepting it as part of an atomic dataset."""
        path = self.path
        try:
            frame = decode_lmdb_geometry(
                raw, index, self._geometry, for_publication=True
            )
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid LMDB frame {index} in {path!r}: {exc}") from exc
        count = len(frame["atype"])
        self.check_slot_count(index, count)
        periodic = _is_periodic(frame.get("box"))
        names = frame.get("atom_names")
        if names is not None and self.stored_types is None:
            validate_stored_types(names, f"atom_names in frame {index} of {path!r}")
            if self.ntypes and len(names) != self.ntypes:
                raise ValueError(
                    f"LMDB frame {index} in {path!r} has {len(names)} atom_names "
                    f"but system_info declares {self.ntypes} types."
                )
            return count, periodic, tuple(names)
        return count, periodic, None

    def atom_counts(
        self, txn: lmdb.Transaction, indices: np.ndarray | None = None
    ) -> np.ndarray:
        """Read only the requested type vectors when there is no width table."""
        if self.slot_counts is not None:
            return self.slot_counts if indices is None else self.slot_counts[indices]
        keys = range(self.nframes) if indices is None else indices
        counts = np.empty(len(keys), dtype=np.int32)
        counter = SlotCounter()
        for row, index in enumerate(keys):
            raw = self.read_frame(txn, index)
            try:
                counts[row] = counter.count(raw)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    f"Invalid LMDB frame {index} in {self.path!r}: {exc}"
                ) from exc
        return counts


class LmdbSource:
    """Read indexed columns from a single immutable database snapshot."""

    format = "lmdb"
    copy_counts = None

    def __init__(self, path: Path) -> None:
        self.path = path
        index = LmdbIndex.read(str(path))
        self.index = index
        self._resources = ExitStack()
        self.transaction = self._resources.enter_context(index.transaction())
        self.type_map = index.stored_types
        self.ntypes = index.ntypes or None
        self.nframes = index.nframes
        self.slot_counts = index.slot_counts
        self.system_ids = index.system_ids
        self.label_availability = index.availability
        self.pbc: bool | None = None

    def close(self) -> None:
        """Release the snapshot without invalidating previously delivered rows."""
        self._resources.close()

    def read_slot_counts(self, frame_indices: np.ndarray | None = None) -> np.ndarray:
        """Cache the complete width table only when a full pass needs it."""
        if self.slot_counts is not None:
            return (
                self.slot_counts
                if frame_indices is None
                else self.slot_counts[frame_indices]
            )
        counts = self.index.atom_counts(self.transaction, frame_indices)
        if frame_indices is None:
            counts.setflags(write=False)
            self.slot_counts = counts
        return counts

    def geometries(
        self, keys: Iterable[int], decoder: LmdbDecodeConfig
    ) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
        """Decode original keys without labels or frame transforms."""
        for key in keys:
            index = int(key)
            raw = self.index.read_frame(self.transaction, index)
            frame = decode_lmdb_geometry(raw, index, decoder)
            self.index.check_slot_count(index, len(frame["atype"]))
            self.check_boundary(_is_periodic(frame.get("box")), index)
            yield index, frame

    def read_records(
        self,
        frame_indices: Iterable[int],
        names: Mapping[str, tuple[str, ...]],
    ) -> Iterator[dict[str, np.ndarray | float | int]]:
        """Read one record per original key, omitting null or masked labels."""
        aliases = column_aliases(names)
        # Frame eligibility is metadata and has no observation flag.
        observations = tuple(name for name in names if name != "frame_mask")
        for key in frame_indices:
            index = int(key)
            raw = self.index.read_frame(self.transaction, index)
            columns = decode_columns(raw, index, self.index.path, aliases, names)
            frame = {}
            if "frame_mask" in columns:
                frame["frame_mask"] = columns["frame_mask"]
            for name in observations:
                value = columns.get(name)
                if value is None or not columns.get(f"find_{name}", True):
                    continue
                if not isinstance(value, (int, float, np.ndarray)) or (
                    isinstance(value, np.ndarray) and value.dtype.kind not in "biuf"
                ):
                    raise ValueError(
                        f"Expected numeric {name!r} in LMDB frame {index} of {self.path}"
                    )
                frame[name] = value
            if "atype" in names:
                frame["atype"] = self._types(frame.get("atype"), index)
            if "coord" in names and "coord" not in frame:
                raise ValueError(f"Missing coord in LMDB frame {index} of {self.path}")
            if "box" in names:
                self._resolve_boundary(frame, index)
            yield frame

    def _types(self, values: np.ndarray | None, index: int) -> np.ndarray:
        context = f"Atom types in LMDB frame {index} of {self.path}"
        if (
            not isinstance(values, np.ndarray)
            or not values.size
            or values.squeeze().ndim > 1
        ):
            raise ValueError(f"{context} must form a nonempty vector")
        self.index.check_slot_count(index, values.size)
        # A nameless type domain can be smaller than the caller's model table.
        if self.type_map is None and self.ntypes is not None:
            validate_atom_types(values, context, self.ntypes, dtype=np.int64)
        return values.reshape(-1)

    def _resolve_boundary(
        self, frame: dict[str, np.ndarray | float | int], index: int
    ) -> None:
        box = frame.get("box")
        if box is not None:
            # The boundary convention is independent of model compute precision.
            box = normalize_box(box, f"LMDB frame {index} of {self.path}")
        periodic = _is_periodic(box)
        self.check_boundary(periodic, index)
        if not periodic:
            frame.pop("box", None)

    def check_boundary(self, periodic: bool, index: int) -> None:
        """Check the boundary at the consumer of the shared source snapshot."""
        if self.pbc is not None and periodic != self.pbc:
            raise ValueError(
                f"Inconsistent periodic and nonperiodic frames in {self.path} at frame {index}"
            )
        self.pbc = periodic
