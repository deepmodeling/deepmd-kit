# SPDX-License-Identifier: LGPL-3.0-or-later
"""Streaming LMDB validation views and frame selection."""

import logging
from collections.abc import (
    Iterator,
    Sequence,
)
from contextlib import (
    ExitStack,
)
from copy import (
    copy,
)
from dataclasses import (
    dataclass,
)
from functools import (
    cached_property,
)
from itertools import (
    groupby,
    islice,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.data.batch import (
    FrameSelection,
)
from deepmd.data.fields import (
    DataBatch,
    DataRequirementItem,
    availability_requirement_keys,
    batch_find_flag,
)
from deepmd.data.sampling import (
    frames_per_test_chunk,
)

from .fields import (
    _STRUCTURAL_KEYS,
    LmdbDecodeConfig,
    _batch_hessian,
    _frame_source_available,
    _is_periodic,
    _periodic_cells,
    _resolve_frame_dtype,
    decode_columns,
    decode_lmdb_frame,
    normalize_box,
    require_geometry,
)
from .source import (
    LmdbIndex,
)
from .storage import (
    _group_positions_by_value,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LmdbSelection:
    """Validation fields and original frame keys retained by a training reader."""

    source: LmdbIndex
    decoder: LmdbDecodeConfig
    groups: dict[int, np.ndarray]


class _ValidationFile:
    """Share an open environment across differently configured evaluation views."""

    def __init__(self, source: LmdbIndex) -> None:
        self.source = source
        self._resources = ExitStack()
        self.transaction = self._resources.enter_context(
            source.transaction(sequential=True)
        )

    def close(self) -> None:
        self._resources.close()

    def __del__(self) -> None:
        self.close()


class LmdbTestData:
    """Stream original LMDB keys or a training reader's validation selection.

    Rectangular validation views can request the index by slot count. A full
    sequential pass discovers each record's width during decoding.
    """

    def __init__(
        self,
        lmdb_path: str | LmdbSelection,
        type_map: list[str] | None = None,
    ) -> None:
        if isinstance(lmdb_path, LmdbSelection):
            source = lmdb_path.source
            self.source_name = source.path
            self._decode_config = lmdb_path.decoder
            self._selection = lmdb_path.groups
            self.nframes = sum(len(group) for group in self._selection.values())
        else:
            self.source_name = str(lmdb_path)
            source = LmdbIndex.read(str(Path(lmdb_path).resolve()))
            self._decode_config = source.decoder(type_map)
            self._selection = None
            self.nframes = source.nframes

        self.lmdb_path = source.path
        self._file = _ValidationFile(source)
        self._pbc: bool | None = None
        self.mixed_type = True

    def _read_probe_box(self) -> Any:
        """Read the cell of the first present selected frame for PBC detection."""
        groups = (
            self._selection.values()
            if self._selection is not None
            else (range(self.nframes),)
        )
        for indices in groups:
            for index in indices:
                raw = self._file.source.read_optional_frame(
                    self._file.transaction, int(index)
                )
                if raw is not None:
                    frame = decode_columns(
                        raw,
                        int(index),
                        self.lmdb_path,
                        self._decode_config.source_names,
                        ("box",),
                        bound=self._decode_config.data_requirements,
                    )
                    return frame.get("box")
        return None

    @property
    def pbc(self) -> bool:
        """Use the first streamed cell unless periodicity is requested earlier."""
        if self._pbc is None:
            box = self._read_probe_box()
            self._pbc = box is not None and _is_periodic(
                normalize_box(box, self.lmdb_path, self._decode_config.box_dtype)
            )
        return self._pbc

    def _iter_frames(self, frame_indices: Sequence[int]) -> Iterator[dict[str, Any]]:
        """Decode selected frames from the same read-only snapshot."""
        for index in frame_indices:
            raw = self._file.source.read_frame(self._file.transaction, int(index))
            # The decoded arrays can borrow the unpacked bytes until stacking.
            frame = decode_lmdb_frame(
                raw, int(index), self._decode_config, copy_arrays=False
            )
            del raw
            require_geometry(frame, int(index), self._decode_config)
            self._file.source.check_slot_count(int(index), len(frame["atype"]))
            yield frame

    def for_evaluation(self, requirements: list[DataRequirementItem]) -> "LmdbTestData":
        """Share selected keys and bind a private decoder."""
        data = copy(self)
        data._decode_config = self._decode_config.for_validation(requirements)
        data._pbc = None
        return data

    @cached_property
    def nloc_groups(self) -> dict[int, np.ndarray]:
        """Group original keys lazily when a rectangular view is requested."""
        if self._selection is not None:
            return self._selection
        return _group_positions_by_value(
            self._file.source.atom_counts(self._file.transaction)
        )

    def get_test_by_indices(self, frame_indices: Sequence[int]) -> dict[str, Any]:
        """Stack one homogeneous validation group selected by frame index."""
        if not len(frame_indices):
            raise ValueError("frame_indices must contain at least one frame")
        frames = list(self._iter_frames(frame_indices))
        nlocs = {len(frame["atype"]) for frame in frames}
        if len(nlocs) != 1:
            raise ValueError(
                "LMDB validation group must contain exactly one atom count, "
                f"got {sorted(nlocs)}"
            )
        return self._stack_frames(frames, nlocs.pop())

    def add_data_requirements(
        self, data_requirement: list[DataRequirementItem]
    ) -> None:
        """Register the fields consumed by evaluation."""
        self._decode_config.add_data_requirements(data_requirement)
        if "box" in self._decode_config.data_requirements:
            self._pbc = None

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

        Returns
        -------
        dict[str, Any]
            Coordinates with shape (nframes, 3 * nloc), cells with shape
            (nframes, 9), types with shape (nframes, nloc) and flattened
            field arrays. Mixed availability flags have shape (nframes,).
        """
        frame_indices, natoms = self._resolve_group(nloc)
        return self._stack_frames(list(self._iter_frames(frame_indices)), natoms)

    def iter_test(
        self,
        *,
        chunk_atoms: int,
        hessian_output: bool = False,
        nloc: int | None = None,
        frame_indices: Sequence[int] | None = None,
    ) -> Iterator[DataBatch]:
        """Yield the test frames in chunks, reading each chunk on demand.

        A scalar find flag describes a contiguous run of selected frames.
        Decoding stops at the chunk limit or the first frame of the next run.

        Parameters
        ----------
        chunk_atoms : int
            Work budget in atoms, frame-major points or Cartesian Hessian
            entries, whichever is largest. Each chunk holds at least one frame.
        hessian_output : bool
            The model emits a full Hessian even on frames without a label.
        nloc : int or None, optional
            Restrict the stream to a single validation group. By default a
            dataset path yields every original key in numeric order.
        frame_indices : Sequence[int] or None, optional
            Ordered frame keys supplied by the caller.
            Repeated keys represent separate occurrences.

        Yields
        ------
        DataBatch
            A rectangular batch retaining its original numeric frame keys.
        """
        if frame_indices is None:
            if nloc is None and self._selection is None:
                frame_indices = range(self.nframes)
            else:
                frame_indices, _ = self._resolve_group(nloc)
        config = self._decode_config
        tracked = tuple(
            (key, f"find_{key}")
            for key in availability_requirement_keys(config.data_requirements)
        )
        grid = next(iter(config.frame_major), None)
        frames = self._iter_frames(frame_indices)

        def signature(frame: dict[str, Any]) -> tuple[int, tuple[str, ...], int]:
            # The decoder resolves every registered field's find flag.
            present = tuple(key for key, flag in tracked if frame[flag])
            if (
                "hessian" in frame
                and "hessian" not in config.data_requirements
                and _frame_source_available(frame, "hessian")
            ):
                present += ("hessian",)
            extent = frame[grid].shape[0] if grid is not None else 0
            return len(frame["atype"]), present, extent

        fixed_hessian = hessian_output or any(
            field.must or field.source_policy == "default"
            for field in config.hessians.values()
        )
        start = 0
        for (natoms, present, extent), run in groupby(frames, signature):
            step = frames_per_test_chunk(
                chunk_atoms,
                natoms,
                has_hessian=fixed_hessian
                or "hessian" in present
                or not config.hessians.keys().isdisjoint(present),
                frame_extent=extent,
            )
            while batch := list(islice(run, step)):
                stop = start + len(batch)
                yield DataBatch(
                    self._stack_frames(batch, natoms),
                    selection=FrameSelection(
                        config.source_index, frame_indices[start:stop]
                    ),
                )
                start = stop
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
        groups = self.nloc_groups
        if nloc is not None:
            if nloc not in groups:
                raise ValueError(
                    f"No frames with nloc={nloc}. "
                    f"Available atom counts: {sorted(groups)}"
                )
            return groups[nloc], nloc
        if not groups:
            raise ValueError(f"LMDB dataset {self.lmdb_path!r} contains no frames")
        if len(groups) == 1:
            natoms = next(iter(groups))
            return groups[natoms], natoms
        natoms = max(groups, key=lambda k: len(groups[k]))
        group_summary = {k: len(v) for k, v in sorted(groups.items())}
        log.warning(
            f"Mixed-nloc LMDB: using nloc={natoms} group "
            f"({len(groups[natoms])} frames). "
            f"Available groups: {group_summary}"
        )
        return groups[natoms], natoms

    def _stack_frames(
        self, frames: list[dict[str, Any]], natoms: int
    ) -> dict[str, Any]:
        """Stack a list of same-nloc frames into numpy arrays.

        Direct selection preserves mixed flags. Streaming validation splits
        each chunk at the first change in the registered label signature.
        """
        result: dict[str, Any] = {}

        # Core arrays
        coords = []
        boxes = []
        zero_box = np.zeros(9, dtype=self._resolve_dtype("box"))
        atypes = []

        for frame in frames:
            coords.append(frame["coord"].reshape(natoms * 3))
            boxes.append(frame["box"] if frame.get("box") is not None else zero_box)
            atypes.append(frame["atype"].reshape(natoms))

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
        periodic = _periodic_cells(result["box"])
        if self._pbc is None and periodic.size:
            self._pbc = bool(periodic[0])
        if np.any(periodic != self._pbc):
            raise ValueError(
                "LMDB test frames mix periodic and nonperiodic boundary conditions. "
                "Test periodic and nonperiodic systems separately."
            )
        result["type"] = (
            np.stack(atypes) if atypes else np.zeros((0, natoms), dtype=np.int64)
        )

        if any("frame_mask" in frame for frame in frames):
            result["frame_mask"] = np.array(
                [frame.get("frame_mask", True) for frame in frames], dtype=np.bool_
            )

        # Registered columns always have one slot per frame. An unregistered
        # optional array is stackable only when every frame supplies it.
        keys = dict.fromkeys(
            key
            for key in (frames[0] if frames else ())
            if key not in _STRUCTURAL_KEYS and not key.startswith("find_")
        )
        config = self._decode_config
        keys.update(dict.fromkeys(config.data_requirements))
        # Evaluation exposes atom types under "type". A literal frame label
        # of the same name is bound to "label:type" by frame_label.
        keys.pop("type", None)
        for key in keys:
            flag = f"find_{key}"
            if key in config.data_requirements:
                values = [frame[flag] for frame in frames]
                result[flag] = batch_find_flag(values)
                has_key = any(values)
            else:
                if not all(_frame_source_available(frame, key) for frame in frames):
                    continue
                result[flag] = np.float32(1.0)
                has_key = True
            if key == "box":
                continue
            # Direct reads may include a stored Hessian without registration.
            if key in config.hessians or key == "hessian":
                if has_key:
                    result[key] = np.stack(
                        [_batch_hessian(frame, key, natoms, config) for frame in frames]
                    )
                continue
            arrays: list[np.ndarray] = []
            for frame in frames:
                value = frame.get(key)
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
    """Select frames with one atom count, optionally restricted by label.

    ``get_test`` preserves mixed availability flags. ``iter_test`` splits chunks
    when label availability or grid size changes.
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
        self.source_name = lmdb_test_data.source_name
        if len(lmdb_test_data.nloc_groups) > 1:
            self.source_name += f" [nloc={nloc}]"

    def get_type_map(self) -> list[str] | None:
        """Return the element order used to decode these frame indices."""
        return self._inner._decode_config.type_map

    def for_evaluation(
        self, requirements: list[DataRequirementItem]
    ) -> "LmdbTestDataNlocView":
        """Bind one evaluation without editing the shared field selection."""
        return LmdbTestDataNlocView(
            self._inner.for_evaluation(requirements), self._nloc, self._frame_indices
        )

    @property
    def pbc(self) -> bool:
        return self._inner.pbc

    @property
    def mixed_type(self) -> bool:
        return self._inner.mixed_type

    def add_data_requirements(
        self, data_requirement: list[DataRequirementItem]
    ) -> None:
        """Register the evaluation fields shared by this source's groups."""
        self._inner.add_data_requirements(data_requirement)

    def get_test(self) -> dict[str, Any]:
        if self._frame_indices is not None:
            return self._inner.get_test_by_indices(self._frame_indices)
        return self._inner.get_test(nloc=self._nloc)

    def iter_test(
        self,
        *,
        chunk_atoms: int,
        hessian_output: bool = False,
    ) -> Iterator[DataBatch]:
        """Yield this group's frames in chunks, as :meth:`get_test` selects them."""
        return self._inner.iter_test(
            chunk_atoms=chunk_atoms,
            hessian_output=hessian_output,
            nloc=self._nloc,
            frame_indices=self._frame_indices,
        )
