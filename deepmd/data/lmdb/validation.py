# SPDX-License-Identifier: LGPL-3.0-or-later
"""Streaming LMDB validation views and frame selection."""

import logging
from collections.abc import (
    Iterator,
    Sequence,
)
from itertools import (
    groupby,
    islice,
)
from typing import (
    Any,
)

import array_api_compat
import msgpack
import numpy as np

from deepmd.data.fields import (
    DataRequirementItem,
    DataRequirementSourcePolicy,
    availability_requirement_keys,
    batch_find_flag,
    frame_major_extent,
)
from deepmd.data.sampling import (
    frames_per_test_chunk,
)
from deepmd.utils import random as dp_random

from .availability import (
    _availability_groups,
    _StoredAvailability,
)
from .fields import (
    _STRUCTURAL_KEYS,
    LmdbDecodeConfig,
    _decode_value,
    _frame_source_available,
    _is_periodic,
    _make_type_remap,
    _normalize_box,
    _periodic_cells,
    _remap_keys,
    _resolve_frame_dtype,
    decode_lmdb_frame,
    padded_hessian,
)
from .storage import (
    _close_lmdb,
    _frame_nlocs,
    _group_positions_by_value,
    _open_lmdb,
    _parse_metadata,
    _read_metadata_of,
)

log = logging.getLogger(__name__)


class LmdbTestData:
    """LMDB-backed data reader for dp test.

    Mimics the DeepmdData interface used by test_ener():
    .add(), .get_test(), .mixed_type, .pbc

    For mixed-nloc datasets, frames are grouped by nloc.
    get_test(nloc=...) returns data for a specific group.
    Only types used by decoded frames must be supported by the model;
    unused element-table entries do not restrict the model's type map.
    """

    def __init__(
        self,
        lmdb_path: str,
        type_map: list[str] | None = None,
        shuffle_test: bool = True,
        max_frames: float | None = None,
        *,
        _retained_groups: dict[int, np.ndarray] | None = None,
        **kwargs: Any,
    ) -> None:
        self.lmdb_path = str(lmdb_path)
        self._type_map = type_map or []
        meta = _read_metadata_of(self.lmdb_path)
        # Every read this class serves walks a group in ascending key order,
        # which is the pattern kernel readahead exists for.
        self.nframes, self._frame_fmt, self._natoms_per_type = _parse_metadata(meta)
        self._stored_availability = _StoredAvailability.from_metadata(
            meta, self.nframes
        )
        self._env = _open_lmdb(self.lmdb_path, sequential=True)
        self._natoms = sum(self._natoms_per_type)
        self._ntypes = (
            len(self._type_map) if self._type_map else len(self._natoms_per_type)
        )

        self._lmdb_type_map = meta.get("type_map")
        self._type_remap = _make_type_remap(self._lmdb_type_map, self._type_map or None)

        # Full validation inherits the reader's selection. Reusing its groups
        # also avoids rescanning files without a frame_nlocs table.
        if _retained_groups is None:
            self._nloc_groups = self._select_frames(meta, shuffle_test, max_frames)
        else:
            self._nloc_groups = _retained_groups
            self.nframes = sum(len(group) for group in _retained_groups.values())

        # Data requirements
        self._requirements: dict[str, DataRequirementItem] = {}
        self._decode_config = LmdbDecodeConfig(
            ntypes=self._ntypes,
            natoms=self._natoms,
            type_remap=self._type_remap,
            data_requirements=self._requirements,
            dataset=self.lmdb_path,
            type_map=self._type_map,
            lmdb_type_map=self._lmdb_type_map,
        )

        # Keep the original precision for box requirements registered after construction.
        self._probe_box = None
        first = next(
            (indices[0] for indices in self._nloc_groups.values() if len(indices)), None
        )
        if first is not None:
            with self._env.begin() as transaction:
                raw = transaction.get(format(first, self._frame_fmt).encode())
            if raw is not None:
                frame = _remap_keys(msgpack.unpackb(raw, raw=False))
                self._probe_box = _decode_value(frame.get("box"), copy_arrays=True)
        self._refresh_pbc()
        self.mixed_type = True

    def _refresh_pbc(self) -> None:
        self.pbc = self._probe_box is not None and _is_periodic(
            _normalize_box(self._probe_box, self._decode_config)
        )

    def _select_frames(
        self,
        meta: dict,
        shuffle_test: bool,
        max_frames: float | None,
    ) -> dict[int, np.ndarray]:
        """Group the frame indices by atom count, then sample each group.

        Parameters
        ----------
        meta : dict
            The LMDB metadata. ``frame_nlocs`` gives the atom count of every
            frame; without it the frames have to be scanned for it.
        shuffle_test : bool
            Whether the frames of a group are drawn in random order.
        max_frames : int or float or None
            Upper bound on the number of frames retained per group. ``None``
            and a non-finite bound retain the whole group.

        Returns
        -------
        dict[int, numpy.ndarray]
            The retained LMDB frame indices of each atom count.
        """
        nlocs = _frame_nlocs(meta, self._env, self._frame_fmt, self._natoms)
        groups = _group_positions_by_value(nlocs)
        keep = (
            None
            if max_frames is None or not np.isfinite(max_frames)
            else int(max_frames)
        )
        if not shuffle_test and keep is None:
            return groups

        for nloc, indices in groups.items():
            if shuffle_test:
                dp_random.shuffle(indices)
            groups[nloc] = indices if keep is None else indices[:keep]
        return groups

    def _iter_frames(
        self, frame_indices: Sequence[int], *, include_hessian: bool = True
    ) -> Iterator[dict[str, Any]]:
        """Decode selected frames without holding a read transaction across yields."""
        for index in frame_indices:
            with self._env.begin() as transaction:
                raw = transaction.get(format(index, self._frame_fmt).encode())
            if raw is not None:
                # The decoded arrays can borrow the unpacked bytes until stacking.
                frame = decode_lmdb_frame(
                    raw, int(index), self._decode_config, copy_arrays=False
                )
                del raw
                if not include_hessian:
                    frame.pop("hessian", None)
                yield frame

    def __del__(self) -> None:
        """Release the LMDB environment ref-count on garbage collection.

        The count is released only once, and only if construction got as far
        as taking it: an instance that failed earlier holds no reference, and
        releasing one it never took would close the environment underneath
        whichever reader does hold it.
        """
        if getattr(self, "_env", None) is None:
            return
        self._env = None
        _close_lmdb(self.lmdb_path)

    @property
    def nloc_groups(self) -> dict[int, np.ndarray]:
        """Nloc → the LMDB frame indices retained for that atom count."""
        return self._nloc_groups

    def availability_groups(self, frame_indices: np.ndarray) -> list[np.ndarray]:
        """Return metadata groups without decoding the validation set."""
        return _availability_groups(
            frame_indices, self._requirements, self._stored_availability
        )

    def get_test_by_indices(self, frame_indices: Sequence[int]) -> dict[str, Any]:
        """Stack one homogeneous validation group selected by frame index."""
        if not len(frame_indices):
            raise ValueError("frame_indices must contain at least one frame")
        frames = list(self._iter_frames(frame_indices))
        nlocs = {
            len(frame["atype"])
            for frame in frames
            if isinstance(frame.get("atype"), np.ndarray)
        }
        if len(nlocs) != 1:
            raise ValueError(
                "LMDB validation group must contain exactly one atom count, "
                f"got {sorted(nlocs)}"
            )
        return self._stack_frames(frames, nlocs.pop())

    def add(
        self,
        key: str,
        ndof: int,
        atomic: bool = False,
        must: bool = True,
        high_prec: bool = False,
        repeat: int = 1,
        default: float = 0.0,
        dtype: np.dtype | None = None,
        source_policy: DataRequirementSourcePolicy = "tracked",
        **kwargs: Any,
    ) -> None:
        """Register a data requirement (mirrors DeepmdData.add)."""
        requirement = DataRequirementItem(
            key,
            ndof,
            atomic=atomic,
            must=must,
            high_prec=high_prec,
            repeat=repeat,
            default=default,
            dtype=dtype,
            special_shape=kwargs.get("special_shape"),
            source_policy=source_policy,
        )
        self.add_data_requirement([requirement])

    def add_data_requirement(self, data_requirement: list[DataRequirementItem]) -> None:
        """Register expected keys from ``DataRequirementItem`` objects.

        Mirrors :meth:`LmdbDataReader.add_data_requirement` so the same
        requirement list can be forwarded to both the training reader and
        the full-validation test data.
        """
        self._decode_config.add_data_requirement(data_requirement)
        if "box" in self._requirements:
            self._refresh_pbc()

    def _resolve_dtype(self, key: str) -> np.dtype:
        return _resolve_frame_dtype(self._decode_config, key)

    def get_test(self, nloc: int | None = None) -> dict[str, Any]:
        """Return frames stacked as numpy arrays.

        Parameters
        ----------
        nloc : int or None
            If specified, return only frames with this atom count.
            If None and all frames have the same nloc, return all.
            If None and mixed nloc, return the largest group and log a warning.
        Returns dict matching DeepmdData.get_test() format:
        """
        frame_indices, natoms = self._resolve_group(nloc)
        return self._stack_frames(list(self._iter_frames(frame_indices)), natoms)

    def iter_test(
        self,
        *,
        chunk_atoms: int,
        numb_test: float = float("inf"),
        hessian_output: bool = False,
        nloc: int | None = None,
        frame_indices: Sequence[int] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield the test frames in chunks, reading each chunk on demand.

        A scalar find flag describes a contiguous run of selected frames.
        Decoding stops at the chunk limit or the first frame of the next run.

        Parameters
        ----------
        chunk_atoms : int
            Work budget in atoms, frame-major points or Cartesian Hessian
            entries, whichever is largest. Each chunk holds at least one frame.
        numb_test : float, optional
            Upper bound on the number of frames served. A non-finite bound
            serves every frame of the group.
        hessian_output : bool
            The model emits a full Hessian even on frames without a label.
        nloc : int or None, optional
            Atom count selecting the group, resolved as in :meth:`get_test`.
        frame_indices : Sequence[int] or None, optional
            Frames to serve in place of the whole group, which is how a
            label-compatible subgroup names itself. They must all have the
            atom count ``nloc`` selects.

        Yields
        ------
        dict[str, Any]
            One chunk of frames, stacked as :meth:`get_test` stacks them.
        """
        group_indices, natoms = self._resolve_group(nloc)
        frame_indices = group_indices if frame_indices is None else frame_indices
        if np.isfinite(numb_test):
            frame_indices = frame_indices[: int(numb_test)]
        tracked = tuple(
            (key, f"find_{key}")
            for key in availability_requirement_keys(self._requirements)
        )
        grids = {
            key: requirement.dict
            for key, requirement in self._requirements.items()
            if requirement.special_shape == "frame_major"
        }
        frames = self._iter_frames(
            frame_indices, include_hessian="hessian" in self._requirements
        )

        def signature(frame: dict[str, Any]) -> tuple[tuple[str, ...], int]:
            # The decoder resolves every registered field's find flag.
            present = tuple(key for key, flag in tracked if frame[flag])
            extent = frame_major_extent(frame, grids, self.lmdb_path) if grids else 0
            return present, extent

        hessian = self._requirements.get("hessian")
        mandatory_hessian = hessian is not None and hessian.must
        for (present, extent), run in groupby(frames, signature):
            step = frames_per_test_chunk(
                chunk_atoms,
                natoms,
                has_hessian=hessian_output or mandatory_hessian or "hessian" in present,
                frame_extent=extent,
            )
            while batch := list(islice(run, step)):
                yield self._stack_frames(batch, natoms)
                del batch

    def _resolve_group(self, nloc: int | None) -> tuple[np.ndarray, int]:
        """Return the retained frame indices and atom count of one group.

        Parameters
        ----------
        nloc : int or None
            The atom count to select. ``None`` selects the only group when the
            dataset is uniform, and the largest group otherwise.

        Returns
        -------
        tuple[numpy.ndarray, int]
            The LMDB frame indices of the group and its atom count.

        Raises
        ------
        ValueError
            If no frame has the requested atom count.
        """
        if nloc is not None:
            if nloc not in self._nloc_groups:
                raise ValueError(
                    f"No frames with nloc={nloc}. Available: {sorted(self._nloc_groups.keys())}"
                )
            return self._nloc_groups[nloc], nloc
        if len(self._nloc_groups) == 1:
            natoms = next(iter(self._nloc_groups))
            return self._nloc_groups[natoms], natoms
        natoms = max(self._nloc_groups, key=lambda k: len(self._nloc_groups[k]))
        group_summary = {k: len(v) for k, v in sorted(self._nloc_groups.items())}
        log.warning(
            f"Mixed-nloc LMDB for dp test: using nloc={natoms} group "
            f"({len(self._nloc_groups[natoms])} frames). "
            f"Available groups: {group_summary}"
        )
        return self._nloc_groups[natoms], natoms

    def _stack_frames(
        self, frames: list[dict[str, Any]], natoms: int
    ) -> dict[str, Any]:
        """Stack a list of same-nloc frames into numpy arrays.

        Direct selection preserves mixed flags. Streaming validation splits
        each chunk at the first change in the registered label signature.
        """
        nframes = len(frames)
        result: dict[str, Any] = {}

        # Core arrays
        coords = []
        boxes = []
        zero_box = np.zeros(9, dtype=self._resolve_dtype("box"))
        atypes = []

        for frame in frames:
            if "coord" in frame and isinstance(frame["coord"], np.ndarray):
                coords.append(
                    frame["coord"]
                    .reshape(natoms * 3)
                    .astype(self._resolve_dtype("coord"))
                )
            boxes.append(frame["box"] if frame.get("box") is not None else zero_box)
            if "atype" in frame and isinstance(frame["atype"], np.ndarray):
                atypes.append(frame["atype"].reshape(natoms).astype(np.int64))

        result["coord"] = (
            np.stack(coords)
            if coords
            else np.zeros((0, natoms * 3), dtype=self._resolve_dtype("coord"))
        )
        result["box"] = (
            np.stack(boxes)
            if boxes
            else np.zeros((0, 9), dtype=self._resolve_dtype("box"))
        )
        xp = array_api_compat.array_namespace(result["box"])
        if xp.any(_periodic_cells(result["box"]) != self.pbc):
            raise ValueError(
                "LMDB test frames mix periodic and nonperiodic boundary conditions. "
                "Test periodic and nonperiodic systems separately."
            )
        result["type"] = (
            np.stack(atypes) if atypes else np.zeros((0, natoms), dtype=np.int64)
        )

        # Registered columns always have one slot per frame. An unregistered
        # optional array is stackable only when every frame supplies it.
        keys = dict.fromkeys(
            key
            for key in (frames[0] if frames else ())
            if key not in _STRUCTURAL_KEYS and not key.startswith("find_")
        )
        keys.update(dict.fromkeys(self._requirements))
        for key in keys:
            flag = f"find_{key}"
            if key in self._requirements:
                values = [frame[flag] for frame in frames]
                result[flag] = batch_find_flag(values)
                has_key = any(values)
            else:
                if not all(_frame_source_available(frame, key) for frame in frames):
                    continue
                result[flag] = np.float32(1.0)
                has_key = True
            if key == "box" or (key == "hessian" and not has_key):
                continue
            arrays: list[np.ndarray] = []
            for frame in frames:
                value = frame.get(key)
                if key == "hessian" and not frame[flag]:
                    value = np.zeros((3 * natoms) ** 2, dtype=self._resolve_dtype(key))
                elif key == "hessian" and np.size(value) != (3 * natoms) ** 2:
                    value = padded_hessian(
                        value, frame["atype"] >= 0, natoms, frame["fid"], self.lmdb_path
                    )
                if isinstance(value, np.ndarray):
                    arrays.append(
                        value.astype(self._resolve_dtype(key), copy=False).ravel()
                    )
                elif value is not None:
                    arrays.append(
                        np.array([float(value)], dtype=self._resolve_dtype(key))
                    )
                else:
                    raise RuntimeError(
                        f"Resolved LMDB field {key!r} is absent in frame "
                        f"{frame.get('fid', '<unknown>')} of {self.lmdb_path}"
                    )
            result[key] = np.stack(arrays)

        return result


class LmdbTestDataNlocView:
    """Expose one stack-compatible subset of :class:`LmdbTestData`.

    The underlying :class:`LmdbTestData` groups frames by atom count. This
    view fixes one ``nloc`` and can additionally select a label-compatible
    subgroup within it. All other attributes (``pbc``, ``mixed_type``, …)
    are forwarded to the underlying object. It lets downstream consumers
    that expect a ``DeepmdData``-style system work on mixed-nloc or
    partially labeled LMDB datasets without vector find flags.
    """

    def __init__(
        self,
        lmdb_test_data: "LmdbTestData",
        nloc: int,
        frame_indices: Sequence[int] | None = None,
    ) -> None:
        self._inner = lmdb_test_data
        self._nloc = nloc
        self._frame_indices = frame_indices

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def get_test(self) -> dict[str, Any]:
        if self._frame_indices is not None:
            return self._inner.get_test_by_indices(self._frame_indices)
        return self._inner.get_test(nloc=self._nloc)

    def iter_test(
        self,
        *,
        chunk_atoms: int,
        numb_test: float = float("inf"),
        hessian_output: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Yield this group's frames in chunks, as :meth:`get_test` selects them."""
        return self._inner.iter_test(
            chunk_atoms=chunk_atoms,
            numb_test=numb_test,
            hessian_output=hessian_output,
            nloc=self._nloc,
            frame_indices=self._frame_indices,
        )
