# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exact label signatures stored alongside committed frames."""

from collections.abc import (
    Sequence,
)
from dataclasses import (
    dataclass,
)
from functools import (
    cached_property,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.data.fields import (
    DataRequirementItem,
    availability_requirement_keys,
)

from .fields import (
    _KEY_REMAP,
)


@dataclass(frozen=True)
class _AvailabilityIndex:
    """Compact availability signature ID aligned with a frame index domain."""

    ids: np.ndarray
    signature_count: int

    def groups(
        self,
        indices: np.ndarray,
        *,
        positions: np.ndarray | None = None,
    ) -> list[np.ndarray]:
        """Partition indices by cached signature IDs without source reads."""
        index_array = np.asarray(indices)
        signature_ids = (
            self.ids
            if positions is None
            else self.ids[np.asarray(positions, dtype=np.int64)]
        )
        if len(index_array) != len(signature_ids):
            raise ValueError(
                "availability index and frame indices have different lengths: "
                f"{len(signature_ids)} != {len(index_array)}"
            )
        if len(index_array) == 0:
            return []
        if self.signature_count == 1:
            return [index_array]

        if self.signature_count <= 8:
            groups: list[np.ndarray] = []
            for signature_id in range(self.signature_count):
                mask = signature_ids == signature_id
                if np.any(mask):
                    groups.append(index_array[mask])
            return groups

        order = np.argsort(signature_ids, kind="stable")
        ordered_ids = signature_ids[order]
        cuts = np.flatnonzero(ordered_ids[1:] != ordered_ids[:-1]) + 1
        ordered_indices = index_array[order]
        return list(np.split(ordered_indices, cuts))


@dataclass(frozen=True)
class _StoredAvailability:
    signatures: tuple[frozenset[str], ...]
    frame_ids: np.ndarray | None

    @staticmethod
    def _id_dtype(size: int) -> np.dtype:
        return np.dtype(np.min_scalar_type(max(0, size - 1))).newbyteorder("<")

    @classmethod
    def for_merge(
        cls, indexes: list["_StoredAvailability | None"], nframes: int
    ) -> "_StoredAvailability | None":
        """Allocate one output index when all sources have exact labels."""
        rows: dict[frozenset[str], None] = {}
        for index in indexes:
            if index is None:
                return None
            rows.update(dict.fromkeys(index.signatures))
        if not rows:
            return None
        ids = (
            np.empty(nframes, dtype=cls._id_dtype(len(rows))) if len(rows) > 1 else None
        )
        return cls(tuple(rows), ids)

    def remap(self, source: "_StoredAvailability | None") -> np.ndarray:
        """Map each source signature to its output ID."""
        assert source is not None and self.frame_ids is not None
        return np.asarray(
            [self._codes[row] for row in source.signatures], dtype=self.frame_ids.dtype
        )

    @cached_property
    def _codes(self) -> dict[frozenset[str], int]:
        return {row: i for i, row in enumerate(self.signatures)}

    def to_metadata(self, written: int) -> dict[str, Any]:
        """Serialize IDs for successfully copied frames only."""
        result: dict[str, Any] = {
            "version": 1,
            "signatures": [sorted(row) for row in self.signatures],
        }
        if self.frame_ids is not None:
            result["frame_ids"] = self.frame_ids[:written].tobytes()
        return result

    @classmethod
    def from_metadata(cls, meta: dict, nframes: int) -> "_StoredAvailability | None":
        if "label_availability" not in meta:
            return None
        index = meta["label_availability"]
        if (
            not isinstance(index, dict)
            or type(index.get("version")) is not int
            or index["version"] != 1
        ):
            raise ValueError("unsupported LMDB label_availability version")
        rows = index.get("signatures")
        if not isinstance(rows, list) or (not rows and nframes != 0):
            raise ValueError(
                f"Expected LMDB label_availability signatures for {nframes} frames"
            )
        seen: dict[frozenset[str], int] = {}
        for position, row in enumerate(rows):
            label = f"LMDB label_availability signature {position}"
            if not isinstance(row, list):
                raise ValueError(f"{label} must be a list of field names")
            for name in row:
                # An atomic_ name may denote a literal frame property.
                if (
                    not isinstance(name, str)
                    or not name
                    or name.startswith("find_")
                    or name in _KEY_REMAP
                ):
                    raise ValueError(f"{label} has invalid field name {name!r}")
            signature = frozenset(row)
            if len(signature) != len(row):
                raise ValueError(f"{label} must contain distinct field names")
            if signature in seen:
                raise ValueError(f"{label} duplicates signature {seen[signature]}")
            seen[signature] = position
        signatures = tuple(seen)
        if len(rows) == 1 and "frame_ids" not in index:
            return cls(signatures, None)
        # The signature count fixes the width; the wire representation is little endian.
        dtype = cls._id_dtype(len(rows))
        raw = index.get("frame_ids")
        if not isinstance(raw, bytes) or len(raw) != nframes * dtype.itemsize:
            raise ValueError(
                "invalid LMDB label_availability frame_ids length or encoding"
            )
        ids = np.frombuffer(raw, dtype=dtype)
        if ids.size and int(ids.max()) >= len(rows):
            raise ValueError("invalid LMDB label_availability frame_ids range")
        return cls(signatures, ids)

    def groups(
        self,
        keys: Sequence[str],
        indices: np.ndarray,
        retained_keys: np.ndarray | None = None,
    ) -> list[np.ndarray]:
        if not len(indices):
            return []
        if self.frame_ids is None:
            return [indices]
        masks = [tuple(k in row for k in keys) for row in self.signatures]
        distinct = {mask: i for i, mask in enumerate(dict.fromkeys(masks))}
        if len(distinct) == 1:
            return [indices]
        projection = np.asarray(
            [distinct[mask] for mask in masks], dtype=self.frame_ids.dtype
        )
        positions = indices if retained_keys is None else retained_keys[indices]
        return _AvailabilityIndex(
            projection[self.frame_ids[positions]], len(distinct)
        ).groups(indices)


def _availability_groups(
    indices: np.ndarray,
    requirements: dict[str, DataRequirementItem],
    stored: _StoredAvailability | None,
    retained: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Use exact metadata for planning, leaving actual availability to decoding."""
    if not len(indices):
        return []
    if stored is None:
        return [indices]
    return stored.groups(availability_requirement_keys(requirements), indices, retained)
