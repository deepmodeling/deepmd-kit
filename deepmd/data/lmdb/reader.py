# SPDX-License-Identifier: LGPL-3.0-or-later
"""Random-access LMDB reader and retained frame indices."""

import logging
import warnings
from collections.abc import (
    Callable,
    Sequence,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import lmdb
import msgpack
import numpy as np

from deepmd.data.fields import (
    DataRequirementItem,
    availability_requirement_keys,
)
from deepmd.data.lmdb.availability import (
    _availability_groups,
    _AvailabilityIndex,
    _StoredAvailability,
)
from deepmd.data.lmdb.batch import (
    decode_lmdb_batch,
)
from deepmd.data.lmdb.fields import (
    LmdbDecodeConfig,
    SampledFrameTransform,
    _decode_value,
    _is_periodic,
    _make_type_remap,
    _remap_keys,
    _resolve_frame_dtype,
    decode_lmdb_frame,
)
from deepmd.data.lmdb.layout import (
    BatchLayout,
    per_atom_strides,
    resolve_per_atom_keys,
)
from deepmd.data.lmdb.legacy import (
    _scalar_group_index,
)
from deepmd.data.lmdb.sampling import (
    LmdbBatchSampler,
)
from deepmd.data.lmdb.storage import (
    _close_lmdb,
    _frame_nlocs,
    _frame_table,
    _group_positions_by_value,
    _open_lmdb,
    _parse_metadata,
    _read_metadata_of,
)
from deepmd.data.lmdb.validation import (
    LmdbTestData,
    LmdbTestDataNlocView,
)

log = logging.getLogger(__name__)


def _compute_batch_size(nloc: int, rule: int) -> int:
    """Compute batch_size for a given nloc using the auto rule."""
    bsi = rule // max(nloc, 1)
    if bsi * nloc < rule:
        bsi += 1
    return max(bsi, 1)


#: Seed of the representative shuffle behind :attr:`LmdbDataReader.total_batch`.
#: Fixed so that the reported count is reproducible across calls and processes.
_TOTAL_BATCH_SEED = 0


def _parse_positive_rule(spec: str, prefix: str) -> int:
    """Parse the ``N`` in ``<prefix>N`` and require ``N > 0``.

    Rejects missing/non-integer/non-positive ``N`` up front so that
    misconfigurations (``"filter:"``, ``"filter:0"``, ``"max:-5"``) fail at
    construction time instead of silently producing an empty dataset or a
    batch_size=1 fallback downstream.
    """
    _, _, raw = spec.partition(":")
    try:
        n = int(raw)
    except ValueError:
        raise ValueError(
            f"Unsupported batch_size {spec!r}. "
            f"Expected '{prefix}N' with N a positive integer."
        ) from None
    if n <= 0:
        raise ValueError(
            f"Unsupported batch_size {spec!r}: N must be a positive integer, got {n}."
        )
    return n


class LmdbDataReader:
    """Framework-agnostic LMDB dataset reader.

    Reads LMDB frames and returns dicts of numpy arrays.
    Backend-specific Dataset classes (PyTorch, JAX, etc.) wrap this.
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
    type_map : list[str]
        Global type map from model config.
    batch_size : int or str
        Batch size rule used to derive per-nloc batch sizes. Supports:

        - ``int``: fixed, identical batch size for every nloc group.
        - ``"auto"`` / ``"auto:N"``: ``ceil(N / nloc)`` per nloc group
          (``N=32`` for bare ``"auto"``). Acts as a *lower* bound —
          each batch has at least ``N`` atoms, but may exceed ``N``
          by up to ``nloc - 1``.
        - ``"max:N"``: ``max(1, floor(N / nloc))`` per nloc group.
          Acts as an *upper* bound for groups with ``nloc <= N``
          (batch has at most ``N`` atoms). For groups with
          ``nloc > N`` the ``max(1, ...)`` floor kicks in: ``bsi=1``
          and a single-frame batch still carries ``nloc`` atoms,
          which exceeds ``N``.
        - ``"filter:N"``: same per-nloc formula as ``"max:N"`` **and**
          drops every frame whose ``nloc > N`` from the dataset. By
          construction every retained batch has at most ``N`` atoms.
        - ``"mix:N"``: mixed-nloc batching with an atom-axis budget of
          ``N``. Frames of different atom counts share a batch, whose atom
          axis holds at most ``N`` entries: the total atom count under the
          ragged layout, the padded ``nframes * max_nloc`` under the
          rectangular one. This is the natural extension of ``"max:N"``:
          the bound is on the decoded batch, and a lone frame with
          ``nloc > N`` still forms a batch of its own. Filling batches
          rather than cutting them at atom-count boundaries also keeps the
          frame-level loss terms closer to the weighting an atom budget asks
          for than ``"max:N"`` manages; see :func:`_chop_mixed_nloc`.
    """

    def __init__(
        self,
        lmdb_path: str,
        type_map: list[str] | None,
        batch_size: int | str = "auto",
    ) -> None:
        self.lmdb_path = str(Path(lmdb_path).resolve())
        self._type_map = type_map or []
        # Read before opening the frame-serving environment, which disables
        # the readahead this one large sequential value depends on. Training
        # draws frames in shuffled order and so leaves it disabled.
        meta = _read_metadata_of(self.lmdb_path)
        self.nframes, self._frame_fmt, self._natoms_per_type = _parse_metadata(meta)
        self._stored_availability = _StoredAvailability.from_metadata(
            meta, self.nframes
        )
        self._env = _open_lmdb(self.lmdb_path)
        self._natoms = sum(self._natoms_per_type)
        self._ntypes = len(type_map) if type_map else len(self._natoms_per_type)

        self._lmdb_type_map = meta.get("type_map")
        self._type_remap = _make_type_remap(self._lmdb_type_map, type_map)

        # The parent transaction serves synchronous reads. Decoder workers open
        # independent process-local environments and transactions.
        self._txn = self._env.begin()
        self._closed = False

        # Filtering changes dataset indices, but system numbers in auto_prob
        # blocks always refer to the original file.
        orig_frame_nlocs = _frame_nlocs(meta, self._env, self._frame_fmt, self._natoms)
        orig_frame_system_ids = _frame_table(meta, "frame_system_ids")
        self._nsystems = (
            int(orig_frame_system_ids.max()) + 1
            if orig_frame_system_ids is not None
            else 1
        )
        del meta

        # Parse batch_size spec. ``auto_rule``, ``max_rule`` and ``mix_rule``
        # are mutually exclusive; ``filter_rule`` implies ``max_rule`` plus
        # dropping frames whose nloc exceeds the threshold.
        self._auto_rule: int | None = None
        self._max_rule: int | None = None
        self._filter_rule: int | None = None
        self._mix_rule: int | None = None
        if isinstance(batch_size, str):
            if batch_size == "auto":
                self._auto_rule = 32
            elif batch_size.startswith("auto:"):
                self._auto_rule = _parse_positive_rule(batch_size, "auto:")
            elif batch_size.startswith("max:"):
                self._max_rule = _parse_positive_rule(batch_size, "max:")
            elif batch_size.startswith("filter:"):
                self._filter_rule = _parse_positive_rule(batch_size, "filter:")
                self._max_rule = self._filter_rule
            elif batch_size.startswith("mix:"):
                self._mix_rule = _parse_positive_rule(batch_size, "mix:")
            else:
                raise ValueError(
                    f"Unsupported batch_size {batch_size!r}. Expected int, "
                    "'auto', 'auto:N', 'max:N', 'filter:N', or 'mix:N'."
                )

        # Determine which original-index frames survive the filter. Without
        # ``filter:N`` every frame is retained, and the identity mapping is
        # left as the ``arange`` so no frame is copied through a mask.
        retained_keys = np.arange(self.nframes, dtype=np.int64)
        if self._filter_rule is not None:
            n_dropped = int(np.count_nonzero(orig_frame_nlocs > self._filter_rule))
            if n_dropped > 0:
                retained_keys = retained_keys[orig_frame_nlocs <= self._filter_rule]
                log.info(
                    f"LMDB filter:{self._filter_rule} drops {n_dropped}/"
                    f"{self.nframes} frames with nloc > {self._filter_rule} "
                    f"({self.lmdb_path})."
                )

        # Dataset-index → original LMDB frame key. ``__getitem__`` looks up
        # this table so that ``reader[i]`` is a valid LMDB read for every
        # ``0 <= i < len(reader)``, no matter how many frames were filtered.
        self._retained_keys: np.ndarray = retained_keys

        # Re-key _frame_nlocs / _frame_system_ids into the dataset-index
        # space so that every downstream consumer (nloc_groups, system_groups,
        # LmdbBatchSampler, _resample_indices_by_blocks) operates in a single,
        # self-consistent indexing scheme.
        keys_are_identity = retained_keys.size == self.nframes
        self._keys_are_identity = keys_are_identity
        self._frame_nlocs = (
            orig_frame_nlocs if keys_are_identity else orig_frame_nlocs[retained_keys]
        )

        if orig_frame_system_ids is None:
            self._frame_system_ids: np.ndarray | None = None
        elif keys_are_identity:
            self._frame_system_ids = orig_frame_system_ids
        else:
            self._frame_system_ids = orig_frame_system_ids[retained_keys]

        # Dataset indices cover the retained frames in source order.
        self.nframes = int(retained_keys.size)

        # Group retained frames by nloc using dataset indices (0..len-1).
        # Statistics collection consumes these groups in every batching mode,
        # because per-nloc groups are the largest units that stack without
        # padding.
        self._nloc_groups = _group_positions_by_value(self._frame_nlocs)

        # Frames per original system id; the sid numbering is preserved (no
        # compression) so user-facing auto_prob slices stay meaningful across
        # filter thresholds. Fully-dropped systems count zero. The per-system
        # index lists themselves are built only if asked for; see
        # :attr:`system_groups`.
        self._system_groups: dict[int, np.ndarray] | None = None
        if self._frame_system_ids is not None:
            self._system_nframes: list[int] = np.bincount(
                self._frame_system_ids, minlength=self._nsystems
            ).tolist()
        else:
            self._system_nframes = [self.nframes]
        self.sampling_nsystems = sum(count > 0 for count in self._system_nframes)

        # Nominal batch size, reported to callers that want a single number.
        # The sampler never uses it: same-nloc modes go through
        # get_batch_size_for_nloc, and ``mix:N`` sizes each batch by budget.
        mean_nloc = (
            float(self._frame_nlocs.mean()) if self._frame_nlocs.size else self._natoms
        )
        if self._auto_rule is not None:
            self.batch_size = _compute_batch_size(self._natoms, self._auto_rule)
        elif self._max_rule is not None:
            self.batch_size = max(1, self._max_rule // max(self._natoms, 1))
        elif self._mix_rule is not None:
            self.batch_size = max(1, int(self._mix_rule / max(mean_nloc, 1.0)))
        else:
            self.batch_size = int(batch_size)

        # Data requirements tracking
        self._data_requirements: dict[str, DataRequirementItem] = {}
        self._data_requirements_frozen = False
        self._data_requirements_revision = 0
        self._test_views: list[LmdbTestDataNlocView] | None = None
        self._scalar_groups = False
        self._saved_atomic_keys: tuple[str, ...] = ()
        self._scalar_index: _AvailabilityIndex | None = None
        self._scalar_index_revision = -1
        self._decode_config = LmdbDecodeConfig(
            ntypes=self._ntypes,
            natoms=self._natoms,
            type_remap=self._type_remap,
            data_requirements=self._data_requirements,
            dataset=self.lmdb_path,
            type_map=self._type_map,
            lmdb_type_map=self._lmdb_type_map,
        )
        # Which fields carry an atom axis follows from the registered
        # requirements, so this cache is invalidated when they change.
        self._per_atom_strides: dict[str, int] | None = None
        # Batches are rectangular until a consumer that reads a flat node axis
        # asks otherwise; see :meth:`use_ragged_batches`.
        self._ragged_batches = False

    def _resolve_dtype(self, key: str) -> np.dtype:
        """Resolve the target numpy dtype for a given key.

        Priority: DataRequirementItem.dtype > DataRequirementItem.high_prec >
        built-in defaults (energy=high, others=normal).
        """
        return _resolve_frame_dtype(self._decode_config, key)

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

    def get_batch_size_for_nloc(self, nloc: int) -> int:
        """Return the per-nloc batch size for the configured rule.

        - ``auto`` / ``auto:N``: ``ceil(N / nloc)`` — may overshoot the
          atom budget by up to ``nloc - 1`` atoms.
        - ``max:N``: ``max(1, floor(N / nloc))``. Acts as an upper bound
          for groups with ``nloc <= N`` (batch has at most ``N`` atoms).
          For groups with ``nloc > N`` the floor clamps to 1 and the
          single-frame batch still carries ``nloc`` atoms, exceeding ``N``.
        - ``filter:N``: same per-nloc formula as ``max:N``; by
          construction every retained group satisfies ``nloc <= N`` so
          no overshoot occurs.
        - ``mix:N``: ``max(1, floor(N / nloc))``, the count a batch would
          hold were every one of its frames this size. Training batches are
          sized by budget instead; this value serves the per-nloc statistics
          groups, which stack without padding and therefore batch like
          ``max:N``.
        - fixed int: the same value for every nloc group.
        """
        if self._auto_rule is not None:
            return _compute_batch_size(nloc, self._auto_rule)
        atom_budget = self._max_rule if self._max_rule is not None else self._mix_rule
        if atom_budget is not None:
            return max(1, atom_budget // max(nloc, 1))
        return self.batch_size

    def __len__(self) -> int:
        return self.nframes

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Read frame from LMDB, decode, remap keys, return dict of numpy arrays.

        ``index`` is a dataset-level index in ``[0, len(self))``. Under
        ``filter:N`` the LMDB key space may have gaps (dropped frames), so
        we translate through ``self._retained_keys`` before hitting LMDB.
        """
        self._data_requirements_frozen = True
        if index < 0 or index >= self.nframes:
            raise IndexError(f"dataset index {index} out of range [0, {self.nframes})")
        original_key = int(self._retained_keys[index])
        key = format(original_key, self._frame_fmt).encode()
        raw = self._transaction().get(key)
        if raw is None:
            raise IndexError(
                f"Frame {original_key} not found in LMDB (dataset index {index})"
            )
        return decode_lmdb_frame(
            raw,
            original_key,
            self._decode_config,
            copy_arrays=True,
        )

    def original_keys(self, indices: Sequence[int]) -> list[int]:
        """Translate dataset indices to original integer LMDB keys."""
        keys: list[int] = []
        for index in indices:
            index = int(index)
            if index < 0 or index >= self.nframes:
                raise IndexError(
                    f"dataset index {index} out of range [0, {self.nframes})"
                )
            keys.append(int(self._retained_keys[index]))
        return keys

    def batch_pad_nloc(self, indices: Sequence[int]) -> int:
        """Return the atom count every frame of one batch is padded to.

        Parameters
        ----------
        indices : Sequence[int]
            Dataset indices forming one batch.

        Returns
        -------
        int
            The largest atom count in the batch. Batches drawn from a single
            nloc group return that group's atom count, so padding is a no-op.
        """
        return int(self._frame_nlocs[np.asarray(indices, dtype=np.int64)].max())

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
        """Select the layout mixed-nloc training batches are delivered in.

        The choice belongs to both the batching rule and the model. Only
        ``mix:N`` may place different atom counts in one batch and therefore
        needs a layout choice: a model reading a flat node axis takes those
        frames concatenated, while one reading an ``(nf, nloc, ...)`` axis
        needs them padded to a common width. Every other batching rule keeps
        the established rectangular layout. Only the trainer sees both the
        model and the data, so it requests the model-compatible layout once,
        before training starts. Consumers with a layout of their own --
        statistics, validation -- name theirs at the point of use and are
        unaffected.

        The layout also decides how the sampler packs frames, since padding is
        what makes a batch's cost depend on its widest frame.

        Parameters
        ----------
        ragged : bool
            Whether the consumer accepts concatenated mixed-nloc frames.
        """
        self._ragged_batches = ragged and self.mixed_nloc

    def per_atom_strides(self, index: int = 0) -> dict[str, int]:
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
            Dataset index of the frame used to initialize the cached strides.
            Batch consumers supply a member of their selected indices.

        Returns
        -------
        dict[str, int]
            Entries per atom, keyed by field name.
        """
        config = self._decode_config
        if config.select_fields and config.data_requirements:
            return config.atom_strides
        if self._per_atom_strides is None:
            frame = self[index]
            keys = set(resolve_per_atom_keys(frame, config))
            inferred = keys - config.atom_strides.keys()
            for nloc, indices in self._nloc_groups.items():
                if nloc == self._frame_nlocs[index] or not inferred:
                    continue
                pending = inferred.copy()
                for other in indices:
                    key = format(
                        int(self._retained_keys[other]), self._frame_fmt
                    ).encode()
                    raw = self._transaction().get(key)
                    if raw is None:
                        raise IndexError(f"Frame {key.decode()} not found in LMDB")
                    record = _remap_keys(msgpack.unpackb(raw, raw=False))
                    present = pending & record.keys()
                    for field in present:
                        value = _decode_value(record[field], copy_arrays=False)
                        if not (
                            isinstance(value, np.ndarray)
                            and value.ndim >= 1
                            and value.shape[0] == nloc
                        ):
                            keys.remove(field)
                            inferred.remove(field)
                    pending -= present
                    if not pending:
                        break
            self._per_atom_strides = config.atom_strides | per_atom_strides(frame, keys)
        return self._per_atom_strides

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
            self._frame_fmt,
            self._decode_config,
            self.batch_layout(indices, ragged=ragged, draw=draw),
        )

    @property
    def frame_format(self) -> str:
        """Format specification used for integer LMDB frame keys."""
        return self._frame_fmt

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

    def add_data_requirement(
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
        self._decode_config.add_data_requirement(data_requirement)
        self._decode_config.select_fields |= select_fields
        self._data_requirements_revision += 1
        self._per_atom_strides = None
        self._test_views = None

    @property
    def _sampling_requirements(self) -> dict[str, DataRequirementItem]:
        """Project labels onto the field names used to partition a saved pass."""
        if not self._saved_atomic_keys:
            return self._data_requirements
        # A cursor may be restored before the training labels are registered.
        names = self._decode_config.source_names
        aliases = {names[key]: key for key in self._saved_atomic_keys if key in names}
        return {
            aliases.get(key, key): item for key, item in self._data_requirements.items()
        }

    def _use_scalar_groups(
        self, required: bool, *, saved_keys: Sequence[str] = ()
    ) -> None:
        """Select the grouping rule fixed by a scalar consumer or saved plan."""
        # A cursor can name atomic_* labels that never matched the atom_*
        # source signatures. Preserve that partition only for sampling.
        atomic_keys = tuple(key for key in saved_keys if key.startswith("atomic_"))
        if self._scalar_groups != required or self._saved_atomic_keys != atomic_keys:
            self._scalar_groups = required
            self._saved_atomic_keys = atomic_keys
            self._scalar_index = None
            self._data_requirements_revision += 1

    def availability_groups(self, indices: np.ndarray) -> list[np.ndarray]:
        """Partition by declared signatures, preserving order within each.

        Training reads labels only for selected frames. Files without a label
        index can produce mixed batches, with frame-aligned availability.
        A scalar-only sampler plan carries its own grouping convention.
        """
        if self._scalar_groups and self._stored_availability is None and len(indices):
            if self._scalar_index_revision != self._data_requirements_revision:
                self._scalar_index = _scalar_group_index(
                    self, availability_requirement_keys(self._sampling_requirements)
                )
                self._scalar_index_revision = self._data_requirements_revision
            if self._scalar_index is not None:
                return self._scalar_index.groups(indices, positions=indices)
        return _availability_groups(
            indices,
            self._sampling_requirements,
            self._stored_availability,
            None if self._keys_are_identity else self._retained_keys,
        )

    @property
    def data_requirements(self) -> list[DataRequirementItem]:
        """Registered data requirements in insertion order."""
        return list(self._data_requirements.values())

    @property
    def data_requirements_revision(self) -> int:
        """Monotonic revision used to invalidate dependent sampling plans."""
        return self._data_requirements_revision

    def print_summary(self, name: str, prob: Any) -> None:
        """Print basic dataset info."""
        n_groups = len(self._nloc_groups)
        if self._auto_rule is not None:
            bs_str = f"auto:{self._auto_rule}"
        elif self._filter_rule is not None:
            bs_str = f"filter:{self._filter_rule}"
        elif self._max_rule is not None:
            bs_str = f"max:{self._max_rule}"
        elif self._mix_rule is not None:
            bs_str = f"mix:{self._mix_rule}"
        else:
            bs_str = str(self.batch_size)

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

    def set_noise(self, noise_settings: dict[str, Any]) -> None:
        """Deprecated no-op kept for backward compatibility.

        The denoising pipeline this hook belonged to was removed; the method
        never did anything and is retained only so that existing callers do
        not break. It will be removed in a future release.
        """
        warnings.warn(
            "LmdbDataReader.set_noise() is deprecated and does nothing. "
            "The denoising data pipeline it belonged to has been removed; "
            "drop the call. This shim will be removed in a future release.",
            DeprecationWarning,
            stacklevel=2,
        )

    def set_frame_transform(
        self, transform: Callable[[dict[str, Any], int], dict[str, Any]] | None
    ) -> None:
        """Install a per-frame transform, or remove it with ``None``.

        The transform runs on every decoded frame, in whichever process decodes
        it, and receives ``(frame, frame_index)``. Self-supervised training uses
        it to corrupt inputs and derive labels before the model runs.
        """
        self._decode_config.frame_transform = transform
        self._per_atom_strides = None
        self._test_views = None

    def test_data(self) -> "LmdbTestData":
        """Build a fixed validation view of the same input and label contract."""
        # Validation reads original LMDB keys, including for the label index
        # and the periodicity probe. Reader groups hold dense dataset indices.
        snapshot = LmdbTestData(
            self.lmdb_path,
            type_map=list(self.type_map),
            shuffle_test=False,
            _retained_groups={
                nloc: self._retained_keys[indices]
                for nloc, indices in self._nloc_groups.items()
            },
        )
        snapshot.add_data_requirement(self.data_requirements)
        snapshot._decode_config.select_fields = self._decode_config.select_fields
        transform = self._decode_config.frame_transform
        if isinstance(transform, SampledFrameTransform):
            snapshot._decode_config.frame_transform = transform
        return snapshot

    @property
    def data_systems(self) -> list[LmdbTestDataNlocView]:
        """Cache validation views of the same source and registered fields."""
        if self._test_views is None:
            snapshot = self.test_data()
            self._test_views = [
                LmdbTestDataNlocView(snapshot, nloc, indices)
                for nloc, group in snapshot.nloc_groups.items()
                for indices in snapshot.availability_groups(group)
            ]
        return self._test_views

    @property
    def index(self) -> list[int]:
        """Number of batches per system (single system)."""
        return [self.total_batch]

    @property
    def total_batch(self) -> int:
        """Number of batches in one pass over the dataset.

        Every batching rule but ``mix:N`` fixes the count independently of the
        order frames are visited in. ``mix:N`` fills batches to an atom budget
        instead, so its count follows the shuffle: a pass in dataset order
        groups frames of one original system together, which are already close
        in atom count, and needs measurably fewer batches than the shuffled
        pass training actually performs. The count is therefore taken from a
        shuffled pass under a fixed seed, which is drawn from the same
        distribution as a training pass while staying reproducible. It remains
        an estimate: consult the sampler that will actually be iterated when
        the exact count matters, as the trainers do to derive an epoch length.
        """
        return len(LmdbBatchSampler(self, shuffle=True, seed=_TOTAL_BATCH_SEED))

    @property
    def batch_sizes(self) -> list[int]:
        return [self.batch_size]

    @property
    def mixed_nloc(self) -> bool:
        """Whether one batch may span several atom counts."""
        return self._mix_rule is not None

    @property
    def atom_budget(self) -> int | None:
        """Atom-axis budget of a ``mix:N`` batch, or ``None`` in other modes.

        The axis is measured in the layout the batch will be decoded in: real
        atoms when the frames are concatenated, padded slots when they are not.
        """
        return self._mix_rule

    @property
    def mixed_type(self) -> bool:
        """LMDB datasets are always mixed_type (frames may have different compositions)."""
        return True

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

        Built on demand: the per-system index lists cost an array the size of
        the dataset, which the training and statistics paths never need --
        they consult :attr:`system_nframes` instead.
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
        """Number of frames per system."""
        return self._system_nframes


def make_neighbor_stat_data(
    lmdb_path: str,
    type_map: list[str] | None,
    max_frames: int = 2000,
    *,
    batch_size: int | str = "auto",
) -> Any:
    """Create a duck-typed DeepmdDataSystem-like object for neighbor stat from LMDB.

    Samples up to *max_frames* frames retained by the batch size rule, groups
    them by atom count and periodicity, and returns an object compatible with
    ``NeighborStat.iterator()`` and ``UpdateSel.get_nbor_stat()``.
    """
    from types import (
        SimpleNamespace,
    )

    reader = LmdbDataReader(lmdb_path, type_map=type_map, batch_size=batch_size)
    nframes = len(reader)
    rng = np.random.RandomState(42)
    if nframes > max_frames:
        indices = np.sort(rng.choice(nframes, max_frames, replace=False))
    else:
        indices = np.arange(nframes, dtype=np.int64)

    groups: dict[
        tuple[int, bool], list[tuple[np.ndarray, np.ndarray, np.ndarray | None]]
    ] = {}
    for idx in indices:
        frame = reader[int(idx)]
        atype = frame["atype"]
        box = frame.get("box")
        groups.setdefault((len(atype), _is_periodic(box)), []).append(
            (frame["coord"], atype, box)
        )

    data_systems = []
    system_dirs: list[str] = []
    for (nloc, has_box), frames in groups.items():
        coords = np.stack([c.reshape(nloc * 3) for c, _, _ in frames])
        types = np.stack([a.reshape(nloc) for _, a, _ in frames])
        boxes = np.stack([b.reshape(9) for _, _, b in frames]) if has_box else None
        set_data = {"coord": coords, "type": types, "box": boxes}
        label = f"lmdb:{nloc}atoms"
        proxy = SimpleNamespace(
            dirs=[label],
            pbc=has_box,
            mixed_type=True,
            get_natoms=lambda _nloc=nloc: _nloc,
            _load_set=lambda _d, _sd=set_data: _sd,
        )
        data_systems.append(proxy)
        system_dirs.append(label)

    ntypes = len(type_map) if type_map else reader._ntypes
    return SimpleNamespace(
        system_dirs=system_dirs,
        data_systems=data_systems,
        get_batch=lambda: None,
        get_ntypes=lambda: ntypes,
        mixed_type=True,
    )
