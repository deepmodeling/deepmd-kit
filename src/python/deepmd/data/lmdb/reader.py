# SPDX-License-Identifier: LGPL-3.0-or-later
"""Random-access LMDB reader and retained frame indices."""

import hashlib
import json
import logging
from collections.abc import (
    Callable,
    Iterator,
    Sequence,
)
from contextlib import (
    contextmanager,
)
from functools import (
    cached_property,
)
from itertools import (
    islice,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import lmdb
import msgpack
import numpy as np

from deepmd.data.config import (
    BatchRule,
)
from deepmd.data.distance import (
    pair_margin_frame_mask,
)
from deepmd.data.fields import (
    DataRequirementItem,
    availability_requirement_keys,
)
from deepmd.data.lmdb.batch import (
    decode_lmdb_batch,
)
from deepmd.data.lmdb.fields import (
    _FRAME_LEVEL_KEYS,
    _RECORD_METADATA,
    LmdbDecodeConfig,
    _is_periodic,
    _remap_keys,
    assign_frame_margin,
    decode_lmdb_frame,
    decode_lmdb_geometry,
)
from deepmd.data.lmdb.layout import (
    BatchLayout,
)
from deepmd.data.lmdb.legacy import (
    _scalar_group_index,
)
from deepmd.data.lmdb.source import (
    LmdbIndex,
)
from deepmd.data.lmdb.storage import (
    _close_lmdb,
    _decode_value,
    _group_positions_by_value,
    _open_lmdb,
    _owns_lmdb,
    _snapshot_id,
)
from deepmd.data.lmdb.validation import (
    LmdbSelection,
    LmdbTestData,
    LmdbTestDataNlocView,
)

if TYPE_CHECKING:
    from deepmd.data.lmdb.availability import (
        _AvailabilityIndex,
    )

log = logging.getLogger(__name__)


def _atom_axis(encoded: Any, nloc: int) -> bool:
    """Test whether an undeclared field has one row per atom."""
    array = _decode_value(encoded, copy_arrays=False)
    return isinstance(array, np.ndarray) and array.ndim > 0 and array.shape[0] == nloc


class LmdbDataReader:
    """Read LMDB frames as dictionaries of NumPy arrays.

    Element compatibility is checked on decoded real atoms, not on unused
    entries in the dataset's element table.

    An LMDB typically holds frames of many different atom counts. The
    ``batch_size`` rule decides how those frames are grouped:

    - Every rule except ``"mix:N"`` keeps a batch homogeneous in atom count,
      so no padding is ever needed, whichever layout it is decoded in.
    - ``"mix:N"`` allows one batch to span several atom counts. A consumer
      reading a flat node axis takes such a batch concatenated; one reading
      an ``(nf, nloc, ...)`` axis takes it padded to the batch-wide maximum,
      the padded rows carrying ``atype = -1`` so that the neighbor list, the
      atomic model and the loss all skip them. The choice is
      :meth:`use_ragged_batches`.

    Parameters
    ----------
    lmdb_path : str
        Path to the LMDB directory.
    type_map : list[str] or None
        Model element names. A missing map preserves the stored type indices.
    batch_size : int or str
        For each atom count, an integer targets that many frames and
        ``auto:N`` targets ``ceil(N / nloc)`` frames per batch. Bare ``auto``
        uses 32 atoms. The final batch of each group may be shorter.

        ``max:N`` targets ``max(1, floor(N / nloc))`` frames. A frame with more
        than ``N`` atoms forms a batch of its own. ``filter:N`` drops such
        frames before applying the same rule.

        ``mix:N`` can combine different atom counts up to a budget of ``N``
        atom slots. The budget counts concatenated slots for ragged batches
        and ``nframes * max_nloc`` for padded batches. A single oversized
        frame still forms a batch of its own.
    """

    def __init__(
        self,
        lmdb_path: str,
        type_map: list[str] | None,
        batch_size: int | str = "auto",
    ) -> None:
        self.batch_rule = BatchRule.parse(batch_size)
        if self.batch_rule.mode == "mixed":
            raise ValueError(
                "The 'mixed' batch_size rule requires NumPy or HDF5 systems."
            )
        self.lmdb_path = str(Path(lmdb_path).resolve())
        # Read large metadata records sequentially before opening the
        # random-read environment for training.
        index = LmdbIndex.read(self.lmdb_path)
        self._source = index.source
        self._type_map = list(type_map or [])
        self._decode_config = self._source.decoder(self._type_map)
        self._env = _open_lmdb(self.lmdb_path)
        self._txn = self._env.begin()
        self.snapshot_id = _snapshot_id(self.lmdb_path, self._txn)
        self._closed = False

        # Filtering changes dataset indices, but system numbers in auto_prob
        # blocks always refer to the original file.
        orig_frame_nlocs = index.atom_counts(self._env)
        orig_frame_system_ids = index.system_ids
        self._nsystems = (
            int(orig_frame_system_ids.max()) + 1
            if orig_frame_system_ids is not None and orig_frame_system_ids.size
            else 1
        )
        del index

        # Determine which original-index frames survive the filter. Without
        # ``filter:N`` every frame is retained, and the identity mapping is
        # left as the ``arange`` so no frame is copied through a mask.
        retained_keys = np.arange(self._source.nframes, dtype=np.int64)
        if self.batch_rule.mode == "filter":
            limit = self.batch_rule.size
            n_dropped = int(np.count_nonzero(orig_frame_nlocs > limit))
            if n_dropped > 0:
                retained_keys = retained_keys[orig_frame_nlocs <= limit]
                log.info(
                    f"LMDB filter:{limit} drops {n_dropped}/"
                    f"{self._source.nframes} frames with nloc > {limit} "
                    f"({self.lmdb_path})."
                )

        # Dense indices address the retained frames in source order. Only
        # the file and its label index use the original frame keys.
        self._retained_keys = retained_keys
        keys_are_identity = retained_keys.size == self._source.nframes
        self._keys_are_identity = keys_are_identity
        self._frame_nlocs = (
            orig_frame_nlocs if keys_are_identity else orig_frame_nlocs[retained_keys]
        )

        self._frame_system_ids = (
            orig_frame_system_ids
            if orig_frame_system_ids is None or keys_are_identity
            else orig_frame_system_ids[retained_keys]
        )
        self.nframes = int(retained_keys.size)

        # Statistics always use rectangular groups, including for mix:N.
        self._nloc_groups = _group_positions_by_value(self._frame_nlocs)

        # System IDs retain their original positions for probability blocks.
        # Sparse IDs must not allocate one counter for every absent system.
        self._system_groups: dict[int, np.ndarray] | None = None
        self.sampling_nsystems = (
            len(np.unique(self._frame_system_ids))
            if self._frame_system_ids is not None
            else int(self.nframes > 0)
        )

        # Nominal batch size, reported to callers that want a single number.
        # The sampler never uses it: same-nloc modes go through
        # get_batch_size_for_nloc, and ``mix:N`` sizes each batch by budget.
        if self.mixed_nloc and self._frame_nlocs.size:
            mean_nloc = max(1.0, float(self._frame_nlocs.mean()))
            self.batch_size = max(1, int(self.batch_rule.size / mean_nloc))
        else:
            self.batch_size = self.batch_rule.frames(self._source.natoms)

        self._data_requirements_frozen = False
        self._data_requirements_revision = 0
        self._test_views: list[LmdbTestDataNlocView] | None = None
        self._scalar_groups = False
        self._saved_atomic_keys: tuple[str, ...] = ()
        self._availability_index: _AvailabilityIndex | None = None
        self._availability_index_revision = -1
        # Which fields carry an atom axis follows from the registered
        # requirements, so this cache is invalidated when they change.
        self._inferred_strides: dict[str, int] = {}
        # Batches are rectangular until a consumer that reads a flat node axis
        # asks otherwise; see :meth:`use_ragged_batches`.
        self._ragged_batches = False

    def __del__(self) -> None:
        """Release the parent LMDB transaction and environment."""
        self.close()

    def close(self) -> None:
        """Release parent-process LMDB resources idempotently."""
        if getattr(self, "_closed", False):
            return
        transaction = getattr(self, "_txn", None)
        if transaction is not None:
            transaction.abort()
            self._txn = None
        environment = getattr(self, "_env", None)
        if environment is not None:
            self._env = None
            _close_lmdb(self.lmdb_path)
        self._test_views = None
        self._closed = True

    def _transaction(self) -> lmdb.Transaction:
        """Return the active parent transaction or fail after closure."""
        transaction = self._txn
        if transaction is None:
            raise RuntimeError("cannot read from a closed LMDB reader")
        return transaction

    @contextmanager
    def sequential_transaction(self) -> Iterator[lmdb.Transaction | None]:
        """Yield a sequential transaction or request an isolated scan.

        A shared random-read environment must stay open for other readers.
        Only its sole owner can switch readahead and restore the original
        transaction mode after a scan, including when the scan fails.
        """
        transaction = self._transaction()
        if self._env.flags()["readahead"]:
            yield transaction
            return
        if not _owns_lmdb(self.lmdb_path, self._env):
            yield None
            return
        transaction.abort()
        self._txn = None
        self._env = None
        _close_lmdb(self.lmdb_path)
        try:
            sequential = _open_lmdb(self.lmdb_path, sequential=True)
            with sequential.begin() as scan:
                yield scan
        finally:
            _close_lmdb(self.lmdb_path)
            self._env = _open_lmdb(self.lmdb_path)
            self._txn = self._env.begin()
            if _snapshot_id(self.lmdb_path, self._txn) != self.snapshot_id:
                raise RuntimeError(
                    f"LMDB changed during a sequential scan: {self.lmdb_path}"
                )

    def get_batch_size_for_nloc(self, nloc: int) -> int:
        """Resolve a rectangular batch size at the supplied atom count."""
        return self.batch_rule.frames(nloc)

    def __len__(self) -> int:
        return self.nframes

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Read frame from LMDB, decode, remap keys, return dict of numpy arrays.

        ``index`` addresses the retained dataset. Under ``filter:N``, the
        original file key may differ from the dataset index.
        """
        self._data_requirements_frozen = True
        original_key = self._original_key(index)
        raw = self._source.read_frame(self._transaction(), original_key)
        frame = decode_lmdb_frame(
            raw,
            original_key,
            self._decode_config,
            copy_arrays=True,
        )
        # A direct read exposes a field-sized default. Only batch consumers
        # expand missing Cartesian matrices to a shared atom width.
        for key, field in self._decode_config.hessians.items():
            if key not in frame:
                frame[key] = np.full(
                    field.ndof, field.default, dtype=field.resolved_dtype
                )
        return frame

    def _original_key(self, index: int) -> int:
        if index < 0 or index >= self.nframes:
            raise IndexError(f"dataset index {index} out of range [0, {self.nframes})")
        return int(self._retained_keys[index])

    def original_keys(self, indices: Sequence[int]) -> list[int]:
        """Translate dataset indices to original integer LMDB keys."""
        return [self._original_key(index) for index in indices]

    def batch_layout(
        self,
        indices: Sequence[int],
        *,
        ragged: bool | None = None,
        draw: tuple[int, ...] = (),
    ) -> BatchLayout:
        """Return where one batch's per-atom rows belong once decoded.

        The layout fixes the shape of every field of the decoded batch, so a
        decode split across worker processes resolves it here once and cuts a
        chunk's share from it. Resolving it per chunk would let two chunks
        disagree, both on the padded width and on the field classification,
        which falls back to comparing a leading axis against the atom count of
        whichever frame the chunk happens to start with.

        Parameters
        ----------
        indices : Sequence[int]
            Dataset indices forming one batch.
        ragged : bool, optional
            Layout to use, overriding the one configured for training batches.
            Consumers with a layout of their own, such as statistics, name it
            rather than inherit it.
        draw : tuple[int, ...]
            Logical batch key for transforms that sample per occurrence.

        Returns
        -------
        BatchLayout
            The per-frame atom counts, the per-atom strides, and whether the
            frames are concatenated or padded to a common width.
        """
        # Widened after gathering, and only to the batch's own size: a layout
        # carries int64 counts wherever it is built, including in the decode
        # workers a chunk of it is shipped to.
        return BatchLayout.over(
            self._frame_nlocs[np.asarray(indices, dtype=np.int64)].astype(np.int64),
            self.per_atom_strides(indices[0]),
            ragged=self._ragged_batches if ragged is None else ragged,
            draw=draw,
        )

    @property
    def ragged_batches(self) -> bool:
        """Whether decoded batches concatenate their frames rather than pad."""
        return self._ragged_batches

    def use_ragged_batches(self, ragged: bool) -> None:
        """Use a flat atom axis for mix:N when the model supports it."""
        self._ragged_batches = ragged and self.mixed_nloc

    def per_atom_strides(self, index: int | None = None) -> dict[str, int]:
        """Return the leading-axis entries per atom of each per-atom field.

        A task's selected columns have known axes, so layout planning needs
        no frame reads. For an unknown field in a general reader,
        the leading axis is compared with the atom count on the selected frame
        and on a representative record of every other atom-count group that
        carries it. Missing optional fields do not settle the classification.
        These probes read raw field shapes, without validating, transforming,
        or deriving labels in records outside the selected batch.

        Parameters
        ----------
        index : int, optional
            Inspect undeclared fields in the selected frame. Without an
            index, return the strides resolved for the current batches.

        Returns
        -------
        dict[str, int]
            Entries per atom, keyed by field name.
        """
        config = self._decode_config
        if config.select_fields and config.data_requirements:
            return config.atom_strides
        if index is not None:
            self._infer_atom_axes(index)
        return config.atom_strides | {
            key: stride for key, stride in self._inferred_strides.items() if stride
        }

    def _infer_atom_axes(self, index: int) -> None:
        """Classify newly observed optional fields using raw shapes alone."""
        config = self._decode_config
        record = self._raw_fields(index)
        nloc = self._frame_nlocs[index]
        unknown = record.keys() - self._inferred_strides.keys()
        unknown -= (
            _FRAME_LEVEL_KEYS
            | _RECORD_METADATA
            | config.batch_fields
            | config.atom_strides.keys()
        )
        fields = {
            key
            for key in unknown
            if not key.startswith("find_") and record[key] is not None
        }
        atomic = {key for key in fields if _atom_axis(record[key], nloc)}
        # A frame property's width can match one of the system sizes.
        # Check the other sizes once per new field. A missing value gives
        # no evidence about the field's axis.
        for size, indices in self._nloc_groups.items():
            if not atomic:
                break
            if size != nloc:
                self._check_atom_axes(atomic, size, indices)
        self._inferred_strides.update({key: int(key in atomic) for key in fields})

    def _check_atom_axes(
        self, atomic: set[str], size: int, indices: np.ndarray
    ) -> None:
        unseen = atomic.copy()
        for index in indices:
            sample = self._raw_fields(int(index))
            for key in unseen.intersection(sample):
                if sample[key] is None:
                    continue
                unseen.remove(key)
                if not _atom_axis(sample[key], size):
                    atomic.remove(key)
            if not unseen:
                break

    def _raw_fields(self, index: int) -> dict[str, Any]:
        """Inspect available shapes without transforming or requiring a frame."""
        raw = self._source.read_optional_frame(
            self._transaction(), self._original_key(index)
        )
        return _remap_keys(msgpack.unpackb(raw, raw=False)) if raw is not None else {}

    def decode_batch(
        self,
        indices: Sequence[int],
        *,
        ragged: bool | None = None,
        draw: tuple[int, ...] = (),
    ) -> dict[str, Any]:
        """Decode one batch directly into contiguous NumPy arrays.

        Parameters
        ----------
        indices : Sequence[int]
            Dataset indices forming one batch.
        ragged : bool, optional
            Layout to decode into, overriding the one configured for training
            batches. See :meth:`batch_layout`.
        draw : tuple[int, ...]
            Logical batch key for transforms that sample per occurrence.

        Returns
        -------
        dict[str, Any]
            One collated batch of contiguous NumPy arrays.
        """
        self._data_requirements_frozen = True
        return decode_lmdb_batch(
            self._transaction(),
            self.original_keys(indices),
            self.frame_format,
            self._decode_config,
            self.batch_layout(indices, ragged=ragged, draw=draw),
        )

    @property
    def system_dirs(self) -> list[str]:
        """Return the physical LMDB source used for this selection."""
        return [self.lmdb_path]

    @property
    def frame_format(self) -> str:
        """Format specification used for integer LMDB frame keys."""
        return self._source.frame_format

    @property
    def decode_config(self) -> LmdbDecodeConfig:
        """Decoder state for in-process consumers.

        The returned object shares the reader's live requirement mapping and
        reading it does not freeze registration, unlike
        :meth:`worker_decode_config`, which hands the state to another process
        and so must fix it first.
        """
        return self._decode_config

    def worker_decode_config(self) -> LmdbDecodeConfig:
        """Freeze and return decoder state for worker serialization."""
        self._data_requirements_frozen = True
        return self._decode_config

    @property
    def closed(self) -> bool:
        """Whether parent-process LMDB resources have been released."""
        return self._closed

    def add_data_requirements(
        self,
        data_requirement: list[DataRequirementItem],
        *,
        select_fields: bool = False,
    ) -> None:
        """Register the consumer data contract before resolving any frame.

        Training selects structural fields and declared labels so that unrelated
        variable-size arrays never enter collation. General readers retain all
        fields by default.
        """
        if self._data_requirements_frozen:
            raise RuntimeError(
                "LMDB data requirements must be registered before reading any frame"
            )
        self._decode_config.add_data_requirements(data_requirement)
        self._decode_config.select_fields |= select_fields
        self._data_requirements_revision += 1
        self._inferred_strides.clear()
        self._test_views = None

    @property
    def _sampling_requirements(self) -> dict[str, DataRequirementItem]:
        """Project labels onto the field names used to partition a saved pass."""
        if not self._saved_atomic_keys:
            return self._decode_config.data_requirements
        # A cursor may be restored before the training labels are registered.
        names = self._decode_config.source_names
        aliases = {names[key]: key for key in self._saved_atomic_keys if key in names}
        return {
            aliases.get(key, key): item
            for key, item in self._decode_config.data_requirements.items()
        }

    @property
    def scalar_groups(self) -> bool:
        """Whether sampling follows the scalar-only grouping convention."""
        return self._scalar_groups

    @cached_property
    def _layout_digest(self) -> str:
        """Identify the frame order and grouping tables of this immutable snapshot."""
        labels = self._source.availability
        description = (
            self._source.frame_format,
            self._source.stored_types,
            None if labels is None else [sorted(keys) for keys in labels.signatures],
        )
        digest = hashlib.sha256(json.dumps(description).encode())
        for table in (
            None if self._keys_are_identity else self._retained_keys,
            self._frame_nlocs,
            self._frame_system_ids,
            None if labels is None else labels.frame_ids,
        ):
            if table is None:
                digest.update(b"-")
            else:
                digest.update(f"{table.dtype.str}:{table.size}:".encode())
                digest.update(np.ascontiguousarray(table))
        return digest.hexdigest()

    def sampling_config(self) -> dict[str, Any]:
        """Identify the source and grouping rules without reading frame data."""
        rule = self.batch_rule
        threshold = self._decode_config.pair_margin
        return {
            "path": self.lmdb_path,
            "layout": self._layout_digest,
            "min_pair_dist": float(threshold.default) if threshold is not None else 0.0,
            "transaction": self._transaction().id(),
            "nframes": self.nframes,
            "type_map": list(self.type_map),
            # The checkpoint has one slot per budget. Filtering also uses max.
            "batch_rule": [
                self.batch_size,
                rule.size if rule.mode == "auto" else None,
                rule.size if rule.mode in {"max", "filter"} else None,
                rule.size if rule.mode == "filter" else None,
                self.atom_budget,
            ],
            "ragged": self.ragged_batches,
            "availability_keys": list(
                availability_requirement_keys(self._sampling_requirements)
            ),
        }

    def use_scalar_groups(
        self, required: bool, *, saved_keys: Sequence[str] = ()
    ) -> None:
        """Select the grouping rule fixed by a scalar consumer or saved plan."""
        # A cursor can name atomic_* labels that never matched the atom_*
        # source signatures. Preserve that partition only for sampling.
        atomic_keys = tuple(key for key in saved_keys if key.startswith("atomic_"))
        if self._scalar_groups != required or self._saved_atomic_keys != atomic_keys:
            self._scalar_groups = required
            self._saved_atomic_keys = atomic_keys
            self._data_requirements_revision += 1

    def availability_groups(self, indices: np.ndarray) -> list[np.ndarray]:
        """Partition by declared signatures, preserving order within each.

        Training reads labels only for selected frames. Files without a label
        index can produce mixed batches, with frame-aligned availability.
        A scalar-only sampler plan carries its own grouping convention.
        """
        if not len(indices):
            return []
        stored = self._source.availability
        if stored is None and not self._scalar_groups:
            return [indices]
        if self._availability_index_revision != self._data_requirements_revision:
            keys = availability_requirement_keys(self._sampling_requirements)
            self._availability_index = (
                stored.project(keys)
                if stored is not None
                else _scalar_group_index(self, keys)
            )
            self._availability_index_revision = self._data_requirements_revision
        if self._availability_index is None:
            return [indices]
        retained = None if self._keys_are_identity else self._retained_keys
        return self._availability_index.groups(indices, retained)

    @property
    def data_requirements(self) -> list[DataRequirementItem]:
        """Registered data requirements in insertion order."""
        return list(self._decode_config.data_requirements.values())

    @property
    def data_requirements_revision(self) -> int:
        """Monotonic revision used to invalidate dependent sampling plans."""
        return self._data_requirements_revision

    def print_summary(self, name: str) -> None:
        """Print basic dataset info."""
        n_groups = len(self._nloc_groups)
        rule = self.batch_rule
        bs_str = str(rule.size) if rule.mode == "fixed" else f"{rule.mode}:{rule.size}"

        log.info(
            f"LMDB {name}: {self.lmdb_path}, "
            f"{self.nframes} frames, {n_groups} nloc groups, "
            f"batch_size={bs_str}, "
            f"mixed_nloc={self.mixed_nloc}"
        )
        # Print nloc groups in rows of ~10 for readability
        items = [
            f"{nloc}({len(idxs)})" for nloc, idxs in sorted(self._nloc_groups.items())
        ]
        per_row = 10
        for i in range(0, len(items), per_row):
            row = ", ".join(items[i : i + per_row])
            log.info(f"  nloc groups: {row}")

    def set_frame_transform(
        self, transform: Callable[[dict[str, Any], int], dict[str, Any]] | None
    ) -> None:
        """Install a per-frame transform, or remove it with ``None``.

        Draw-keyed transforms may run in decoder workers. Other callables
        receive ``(frame, frame_index)`` in the consuming process and retain
        their state between training batches.
        """
        self._decode_config.frame_transform = transform
        self._inferred_strides.clear()
        self._test_views = None

    def test_data(self) -> "LmdbTestData":
        """Build a fixed validation view of the same input and label contract."""
        # Validation reads original LMDB keys, including for the label index
        # and the periodicity probe. Reader groups hold dense dataset indices.
        return LmdbTestData(
            LmdbSelection(
                self._source,
                self._decode_config.for_validation(),
                {
                    nloc: self._retained_keys[indices]
                    for nloc, indices in self._nloc_groups.items()
                },
            )
        )

    @property
    def data_systems(self) -> list[LmdbTestDataNlocView]:
        """Cache validation views of the same source and registered fields."""
        if self._test_views is None:
            snapshot = self.test_data()
            self._test_views = [
                LmdbTestDataNlocView(snapshot, nloc)
                for nloc in sorted(snapshot.nloc_groups)
            ]
        return self._test_views

    @property
    def batch_sizes(self) -> list[int]:
        return [self.batch_size]

    @property
    def mixed_nloc(self) -> bool:
        """Whether one batch may span several atom counts."""
        return self.batch_rule.mode == "mix"

    @property
    def atom_budget(self) -> int | None:
        """Atom-axis budget of a ``mix:N`` batch, or ``None`` in other modes.

        The budget counts stored slots before removing vacant sites. Rectangular
        batches also count the padding up to the largest frame.
        """
        return self.batch_rule.size if self.mixed_nloc else None

    @property
    def type_map(self) -> list[str]:
        """Model-side type map used when constructing the reader."""
        return self._type_map

    @property
    def nloc_groups(self) -> dict[int, np.ndarray]:
        """Atom count → the ascending dataset indices holding it."""
        return self._nloc_groups

    @property
    def frame_nlocs(self) -> np.ndarray:
        """Per-frame atom count, indexed by dataset index."""
        return self._frame_nlocs

    @property
    def nsystems(self) -> int:
        """Number of original systems merged into this LMDB."""
        return self._nsystems

    @property
    def frame_system_ids(self) -> np.ndarray | None:
        """Per-frame system index, or None when the metadata omits it."""
        return self._frame_system_ids

    @property
    def system_groups(self) -> dict[int, np.ndarray]:
        """System index → the ascending dataset indices of its frames.

        The lists are built only for consumers that need individual system
        indices. Training probabilities use :attr:`system_nframes` directly.
        """
        if self._system_groups is None:
            self._system_groups = (
                _group_positions_by_value(self._frame_system_ids)
                if self._frame_system_ids is not None
                else {0: np.arange(self.nframes, dtype=np.int64)}
            )
        return self._system_groups

    @property
    def system_nframes(self) -> list[int]:
        """Counts in the original index space, including gaps for block weights."""
        if self._frame_system_ids is None:
            return [self.nframes]
        return np.bincount(self._frame_system_ids, minlength=self._nsystems).tolist()

    def get_type_map(self) -> list[str]:
        """Name the element rows in the decoded geometry."""
        return self._decode_config.type_map or []

    def get_ntypes(self) -> int:
        """Return the decoded type count, including unobserved elements."""
        return self._decode_config.ntypes

    def _geometries(
        self, keys: np.ndarray, *, training: bool
    ) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
        """Decode retained keys independently of labels, transforms and sampling."""
        margin = self._decode_config.pair_margin if training else None
        transaction = self._transaction()
        for key in keys:
            index = int(key)
            raw = self._source.read_frame(transaction, index)
            frame = decode_lmdb_geometry(raw, index, self._decode_config)
            if margin is not None:
                assign_frame_margin(frame, margin)
                if not pair_margin_frame_mask(frame, True).item():
                    continue
            yield index, frame

    def has_eligible_frame(self) -> bool:
        """Scan retained keys outside the current rank's shuffled subsample."""
        if self._decode_config.pair_margin is None:
            return bool(len(self))
        frames = self._geometries(self._retained_keys, training=True)
        return next(frames, None) is not None

    def iter_neighbor_sets(
        self, max_frames: int = 2000, *, training: bool = True
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray | None, str]]:
        """Sample eligible geometries by atom count and periodicity.

        A fixed permutation selects the same frames at every descriptor cutoff
        without advancing the training RNG. Rejected frames spend no budget.
        """
        keys = self._retained_keys
        if len(keys) > max_frames:
            keys = np.random.RandomState(42).permutation(keys)
        geometries = self._geometries(keys, training=training)
        sampled = sorted(islice(geometries, max_frames))
        if len(keys) > max_frames:
            log.info(
                "LMDB neighbor survey of %s sampled %d frames without replacement "
                "from %d size-selected frames. Extrema refer to this sample.",
                self.lmdb_path,
                len(sampled),
                len(keys),
            )
        groups: dict[
            tuple[int, bool], list[tuple[np.ndarray, np.ndarray, np.ndarray | None]]
        ] = {}
        for _, frame in sampled:
            atype = frame["atype"]
            box = frame.get("box")
            groups.setdefault((len(atype), _is_periodic(box)), []).append(
                (frame["coord"], atype, box)
            )

        for (nloc, periodic), frames in groups.items():
            coord = np.stack([c.reshape(nloc * 3) for c, _, _ in frames])
            types = np.stack([a.reshape(nloc) for _, a, _ in frames])
            boxes = np.stack([b.reshape(9) for _, _, b in frames]) if periodic else None
            yield coord, types, boxes, f"{self.lmdb_path} [nloc={nloc}]"
