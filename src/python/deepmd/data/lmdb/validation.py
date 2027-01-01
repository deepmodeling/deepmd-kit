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

from deepmd import (
    sampling_rng,
)
from deepmd.data.fields import (
    DataRequirementItem,
    availability_requirement_keys,
    batch_find_flag,
)
from deepmd.data.paths import (
    SystemPath,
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
    """Group LMDB frames by atom count for evaluation.

    Direct evaluation samples each group, while a training selection supplies
    the exact original keys and field bindings. Only elements in decoded frames
    must be supported by the model. ``iter_test`` streams compatible chunks.
    """

    def __init__(
        self,
        lmdb_path: str | LmdbSelection,
        type_map: list[str] | None = None,
        shuffle_test: bool = True,
        max_frames: float | None = None,
    ) -> None:
        if isinstance(lmdb_path, LmdbSelection):
            source = lmdb_path.source
            self.source_name = source.path
            self._decode_config = lmdb_path.decoder
            self._nloc_groups = lmdb_path.groups
            self.nframes = sum(len(group) for group in self._nloc_groups.values())
        else:
            self.source_name = str(lmdb_path)
            source = LmdbIndex.read(str(Path(lmdb_path).resolve()))
            self._decode_config = source.decoder(type_map)
            self.nframes = source.nframes

        self.lmdb_path = source.path
        with ExitStack() as rollback:
            self._file = _ValidationFile(source)
            rollback.callback(self._file.close)
            if not isinstance(lmdb_path, LmdbSelection):
                self._nloc_groups = self._select_frames(
                    source.atom_counts(self._file.transaction), shuffle_test, max_frames
                )

            # Keep the original box precision for subsequent registrations.
            self._probe_box = self._read_probe_box()
            self._refresh_pbc()
            rollback.pop_all()
        self.mixed_type = True

    def _read_probe_box(self) -> Any:
        """Read the cell of the first present selected frame for PBC detection."""
        for indices in self._nloc_groups.values():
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

    def _refresh_pbc(self) -> None:
        self.pbc = self._probe_box is not None and _is_periodic(
            normalize_box(
                self._probe_box, self.lmdb_path, self._decode_config.box_dtype
            )
        )

    @staticmethod
    def _select_frames(
        nlocs: np.ndarray,
        shuffle_test: bool,
        max_frames: float | None,
    ) -> dict[int, np.ndarray]:
        """Group by atom count before sampling up to max_frames per group."""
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
                sampling_rng.shuffle(indices)
            groups[nloc] = indices if keep is None else indices[:keep]
        return groups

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
        """Share selected keys and the original cell, binding a private decoder."""
        data = copy(self)
        data._decode_config = self._decode_config.for_validation(requirements)
        data._refresh_pbc()
        return data

    @property
    def nloc_groups(self) -> dict[int, np.ndarray]:
        """Nloc → the LMDB frame indices retained for that atom count."""
        return self._nloc_groups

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
            Ordered frame keys for a subset of this atom-count group.
            Repeated keys represent separate occurrences.

        Yields
        ------
        dict[str, Any]
            One chunk of frames, stacked as :meth:`get_test` stacks them.
        """
        group_indices, natoms = self._resolve_group(nloc)
        frame_indices = group_indices if frame_indices is None else frame_indices
        if np.isfinite(numb_test):
            frame_indices = frame_indices[: int(numb_test)]
        config = self._decode_config
        tracked = tuple(
            (key, f"find_{key}")
            for key in availability_requirement_keys(config.data_requirements)
        )
        grid = next(iter(config.frame_major), None)
        frames = self._iter_frames(frame_indices)

        def signature(frame: dict[str, Any]) -> tuple[tuple[str, ...], int]:
            # The decoder resolves every registered field's find flag.
            present = tuple(key for key, flag in tracked if frame[flag])
            if (
                "hessian" in frame
                and "hessian" not in config.data_requirements
                and _frame_source_available(frame, "hessian")
            ):
                present += ("hessian",)
            extent = frame[grid].shape[0] if grid is not None else 0
            return present, extent

        fixed_hessian = hessian_output or any(
            field.must or field.source_policy == "default"
            for field in config.hessians.values()
        )
        for (present, extent), run in groupby(frames, signature):
            step = frames_per_test_chunk(
                chunk_atoms,
                natoms,
                has_hessian=fixed_hessian
                or "hessian" in present
                or not config.hessians.keys().isdisjoint(present),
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
                    f"No frames with nloc={nloc}. "
                    f"Available atom counts: {sorted(self._nloc_groups)}"
                )
            return self._nloc_groups[nloc], nloc
        if not self._nloc_groups:
            raise ValueError(f"LMDB dataset {self.lmdb_path!r} contains no frames")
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
        if np.any(_periodic_cells(result["box"]) != self.pbc):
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

    @property
    def system_path(self) -> SystemPath:
        """Return the database shared by all atom-count groups."""
        return SystemPath(self._inner.lmdb_path, "lmdb")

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
