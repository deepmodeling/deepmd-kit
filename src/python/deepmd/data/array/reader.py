# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read frame and atom columns from NumPy or HDF5 sets."""

import copy
import hashlib
from collections.abc import (
    Iterator,
)
from functools import (
    cached_property,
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
from deepmd.data.array.columns import (
    SetColumns,
    SetRows,
    assemble_rows,
    column_path,
    frame_count,
    grid_extent,
)
from deepmd.data.array.sampling import (
    FramePopulation,
    SetSelection,
)
from deepmd.data.batch import (
    FrameSelection,
)
from deepmd.data.distance import (
    assign_pair_margin,
    pair_margin_frame_mask,
)
from deepmd.data.fields import (
    DataBatch,
    DataRequirementItem,
    availability_requirement_keys,
    batch_find_flag,
    canonical_data_key,
    frame_major_extent,
    frame_type_counts,
    model_indices_for_source_types,
    source_columns,
    validate_atom_types,
    validate_stored_types,
)
from deepmd.data.paths import (
    SystemPath,
)
from deepmd.files.paths import (
    DPOSPath,
    DPPath,
)

# Bound both HDF5 point-selection work and decoded storage per active set.
_MAX_BLOCK_FRAMES = 128
_MAX_BLOCK_BYTES = 1 << 20


class DeepmdData:
    """Read a system of NumPy or HDF5 sets with a shared field layout.

    Parameters
    ----------
    sys_path
        Path to a directory or HDF5 group.
    set_prefix
        Prefix of the frame sets within the system.
    shuffle_test
        Shuffle test rows after applying frame copy counts.
    type_map
        Element names in model order.
    optional_type_map
        Allow systems without a ``type_map.raw`` file.
    sort_atoms
        Sort fixed-type atoms and their labels by model type. Mixed-type
        frames retain source order.
    """

    def __init__(
        self,
        sys_path: str,
        set_prefix: str = "set",
        shuffle_test: bool = True,
        type_map: list[str] | None = None,
        optional_type_map: bool = True,
        *,
        sort_atoms: bool = True,
    ) -> None:
        self.source_name = str(sys_path)
        root = DPPath(sys_path)
        if not root.is_dir():
            raise FileNotFoundError(f"System {sys_path} is not found!")
        self.system_path = SystemPath(str(Path(sys_path).absolute()), set_prefix + ".*")
        self.dirs = sorted(
            path for path in root.glob(self.system_path.pattern) if path.is_dir()
        )
        if not self.dirs:
            raise FileNotFoundError(
                f"No directories or groups matching {self.system_path.pattern!r} "
                f"in {sys_path}."
            )
        # Progress identifies sets by their configured names. Deferred reads
        # and output protection must stay bound to the original directory.
        self._set_names = [str(path) for path in self.dirs]
        if isinstance(root, DPOSPath) and not root.path.is_absolute():
            self.dirs = [DPOSPath(Path(name).absolute()) for name in self._set_names]
        self.mixed_type = self._check_mode(self.dirs[0])
        for directory in self.dirs[1:]:
            if self._check_mode(directory) != self.mixed_type:
                raise ValueError(
                    "Expected real_atom_types.npy in every set or in none. "
                    f"{self.dirs[0]} and {directory} disagree."
                )
        self.type_map = self._load_type_map(root)
        if self.type_map is None and not optional_type_map:
            raise AssertionError(
                f"System {sys_path} must have type_map.raw in this mode!"
            )
        path = root / "type.raw"
        types = path.load_txt(ndmin=1)
        validate_atom_types(
            types,
            f"Atom types in {path}",
            len(self.type_map) if self.type_map is not None else None,
            dtype=np.int32,
        )
        self.atom_type = types.astype(np.int32)
        self.natoms = len(self.atom_type)
        self.pbc = not (root / "nopbc").is_file()
        self.type_idx_map = model_indices_for_source_types(self.type_map, type_map)
        if self.type_idx_map is not None:
            missing_elements = [
                name
                for name, index in zip(self.type_map, self.type_idx_map, strict=True)
                if index < 0
            ]
            if missing_elements:
                raise ValueError(
                    f"Elements {missing_elements} are not present in the provided `type_map`."
                )
            # A vacant slot has index -1 in both source and model order.
            self.type_idx_map = np.append(self.type_idx_map, np.int32(-1))
            if not self.mixed_type:
                self.atom_type = self.type_idx_map[self.atom_type]
            self.type_map = type_map
        # Unnamed mixed systems index the model map; their type.raw contains
        # only placeholders. Non-mixed systems retain their own numeric domain,
        # which can include the virtual atom types of a spin model.
        self._model_ntypes = len(type_map or ())
        if self.mixed_type and self.type_map is None and not self._model_ntypes:
            raise RuntimeError("mixed_type format must have type_map!")
        self.sort_atoms = sort_atoms
        self.idx_map = self._make_idx_map(self.atom_type)
        self.requirements: dict[str, DataRequirementItem] = {}
        self._pass_number = 0
        self._next_position = 0
        self._batch_shuffle_state: tuple | None = None
        self._batch_indices: np.ndarray | None = None
        self._shuffle_test = shuffle_test
        self._test_rows: tuple[np.ndarray, np.ndarray] | None = None
        self._test_set: SetSelection | None = None
        self._set_sizes = {path: frame_count(path) for path in self.dirs}
        self._boundaries = np.cumsum([0, *self._set_sizes.values()], dtype=np.int64)
        self.nframes = int(self._boundaries[-1])
        self.add_data_requirements(
            [
                DataRequirementItem("box", 9, must=self.pbc),
                DataRequirementItem("coord", 3, atomic=True, must=True),
                DataRequirementItem(
                    "numb_copy", 1, default=1, dtype=int, source_policy="default"
                ),
            ]
        )

    def add_data_requirements(self, requirements: list[DataRequirementItem]) -> None:
        """Register source fields without mutating the caller's requirements."""
        for item in requirements:
            key = canonical_data_key(item.key, atomic=item.atomic)
            if key == "real_atom_types":
                raise ValueError(
                    "The real_atom_types column stores the element indices."
                )
            self.requirements[key] = item
            if key == "numb_copy":
                self._batch_indices = None
                self._test_rows = None
                self.__dict__.pop("population", None)
        self._bind_columns()

    def _bind_columns(self) -> None:
        """Bind source filenames and discard arrays for stale requirements."""
        self._column_names = source_columns(self.requirements)
        # The system's boundary condition determines cell availability across
        # all sets. A nonperiodic batch retains only the zero placeholder.
        if not self.pbc and not self.requirements["box"].must:
            self._column_names["box"] = ()
        self._sets = [
            SetColumns(path, size, self._column_names)
            for path, size in self._set_sizes.items()
        ]
        # Compact mixed labels and frame-major point counts can vary by
        # selection. Wider speculative reads would impose extra shape checks.
        self._variable_shape = any(
            (self.mixed_type and field.compact) or field.special_shape == "frame_major"
            for field in self.requirements.values()
        )
        self._canonical: dict[str, Any] | None = None
        self._batch_block: tuple[int, int, dict[str, Any]] | None = None
        self._cache_capacity = 0
        self._test_set = None

    def _copy_counts(self, columns: SetColumns) -> np.ndarray | None:
        """Read explicit copy weights, keeping an absent column implicit."""
        field = self.requirements["numb_copy"]
        if columns.column("numb_copy", field.must) is None:
            return None
        _, copies = SetRows(columns).field(
            "numb_copy", field, self.atom_type, self.idx_map
        )
        copies = copies.ravel()
        limit = np.iinfo(np.intp).max
        if copies.size and copies.max() > limit // copies.size:
            if sum(map(int, copies)) > limit:
                raise ValueError(
                    f"Total numb_copy is out of range in {columns.directory}"
                )
        return copies

    @cached_property
    def population(self) -> FramePopulation:
        """Combine copy counts in original frame order, defaulting to one."""
        counts = None
        total = 0
        for index, columns in enumerate(self._sets):
            copies = self._copy_counts(columns)
            total += columns.nframes if copies is None else int(copies.sum())
            if copies is not None and not np.all(copies == 1):
                if counts is None:
                    counts = np.ones(self.nframes, dtype=np.int64)
                start, stop = self._boundaries[index : index + 2]
                counts[start:stop] = copies
        if total > np.iinfo(np.intp).max:
            raise ValueError(f"Total numb_copy is out of range in {self.source_name}")
        return FramePopulation(self.nframes, counts)

    def iter_stat_batches(self, batch_size: int) -> Iterator[dict[str, Any]]:
        """Read one ordered pass without advancing the training cursor."""
        for rows in self.population.ordered_batches(batch_size):
            data = self._decode_frames(rows)
            self._resolve_derived_fields(data)
            data["fid"] = rows
            yield data

    def get_batch(self, batch_size: int) -> dict[str, Any]:
        """Draw a whole-system batch and retain the original frame identities."""
        rows = self._draw_rows(batch_size)
        data = self._read_batch(rows)
        data["fid"] = rows
        return data

    def _draw_rows(self, batch_size: int) -> np.ndarray:
        """Select original frame indices, dropping at most one tail per pass."""
        population = self.population
        size = population.occurrences
        if not size:
            raise ValueError(f"No frames with positive numb_copy in {self.source_name}")
        if not self._pass_number or self._next_position + batch_size > size:
            self._batch_shuffle_state = sampling_rng.get_state()
            self._batch_indices = population.shuffled_rows()
            self._pass_number += 1
            self._next_position = 0
            self._batch_block = None
            # Reuse small sources in original order after measuring their
            # decoded footprint. Zero-copy frames need never be read.
            if (
                self._canonical is None
                and self.nframes <= self._cache_capacity
                and (population.copies is None or np.all(population.copies > 0))
            ):
                self._canonical = self._decode_frames(
                    np.arange(self.nframes, dtype=np.int64)
                )
        elif self._batch_indices is None:
            self._batch_indices = population.shuffled_rows(self._batch_shuffle_state)
        start = self._next_position
        self._next_position = min(start + batch_size, size)
        return self._batch_indices[start : self._next_position]

    def _read_batch(self, rows: np.ndarray) -> dict[str, Any]:
        """Derive distance margins only for this draw, outside the decoded cache."""
        if self._canonical is not None:
            data = self._get_subdata(self._canonical, rows)
        elif self._variable_shape:
            data = self._decode_frames(rows)
        else:
            data = self._read_draws(rows)
        self._resolve_derived_fields(data)
        return data

    def _read_draws(self, rows: np.ndarray) -> dict[str, Any]:
        """Amortize decoding over bounded intervals in the current permutation."""
        assert self._batch_indices is not None
        stop = self._next_position
        start = stop - len(rows)
        # A mixed batch may span multiple passes over the same system.
        if start < 0:
            return self._decode_frames(rows)
        if self._batch_block is not None:
            begin, end, data = self._batch_block
            if begin <= start and stop <= end:
                return self._get_subdata(
                    data, np.arange(start - begin, stop - begin, dtype=np.intp)
                )

        # Limit read-ahead by measured storage and work already requested.
        size = min(
            _MAX_BLOCK_FRAMES,
            self._cache_capacity,
            start,
            len(self._batch_indices) - start,
        )
        if size <= len(rows):
            data = self._decode_frames(rows)
            if not self._cache_capacity:
                fixed = sum(v.nbytes for v in data.values() if not v.ndim)
                per_frame = sum(v.nbytes for v in data.values() if v.ndim) // len(rows)
                self._cache_capacity = (_MAX_BLOCK_BYTES - fixed) // per_frame
            return data
        block = self._batch_indices[start : start + size]
        data = self._decode_frames(block)
        self._batch_block = (start, start + size, data)
        return self._get_subdata(data, np.arange(len(rows), dtype=np.intp))

    def _decode_frames(self, indices: np.ndarray) -> dict[str, Any]:
        """Resolve system-wide indices only after the caller chooses the batch."""
        if len(self._sets) == 1:
            return self._decode_rows(SetRows(self._sets[0], indices))
        sets = np.searchsorted(self._boundaries[1:], indices, side="right")
        return self._gather_rows(sets, indices - self._boundaries[sets])

    def _progress_identity(self) -> dict[str, Any]:
        """Describe the source using metadata already read at construction."""
        return {
            "sets": self._set_names,
            "prefix_sum": self._boundaries[1:].tolist(),
            "atom_types": hashlib.sha256(self.atom_type.tobytes()).hexdigest(),
            "type_map": self.type_map,
            "sort_atoms": self.sort_atoms,
            "mixed_type": self.mixed_type,
            "pbc": self.pbc,
        }

    def _sampling_identity(self) -> dict[str, Any]:
        """Identify the sampling contract independently of decoded frame content."""
        threshold = self.requirements.get("pair_margin")
        return {
            "min_pair_dist": float(threshold.default) if threshold is not None else 0.0,
            "copies": self.population.copy_digest,
            "type_indices": self.type_idx_map.tolist()
            if self.type_idx_map is not None
            else None,
        }

    def state_dict(self) -> dict[str, Any]:
        """Record the pass and next occurrence, excluding speculative reads.

        The state before this pass reconstructs its permutation. The trainer
        separately records the shared stream after all consumed draws.
        """
        return copy.deepcopy(
            {
                "version": 1,
                "identity": self._progress_identity(),
                "sampling": self._sampling_identity(),
                "pass_number": self._pass_number,
                "next_position": self._next_position,
                "shuffle_state": self._batch_shuffle_state,
            }
        )

    def _validate_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("version") != 1:
            raise ValueError("Unsupported DeepmdData progress version")
        if state.get("identity") != self._progress_identity():
            raise ValueError("DeepmdData progress does not match the data source")
        if state.get("sampling") != self._sampling_identity():
            raise ValueError(
                "Array sampling changed (numb_copy, type mapping or min_pair_dist). "
                "Set training.reset_data_progress=true to restart sampling."
            )
        for key in ("pass_number", "next_position"):
            if type(state.get(key)) is not int or state[key] < 0:
                raise ValueError(f"Invalid DeepmdData progress {key}")
        shuffle_state = state.get("shuffle_state")
        if state["pass_number"] == 0:
            if state["next_position"] or shuffle_state is not None:
                raise ValueError("Invalid unstarted DeepmdData progress")
            return
        if not 0 < state["next_position"] <= self.population.occurrences:
            raise ValueError("DeepmdData progress exceeds the sampling pass")
        if shuffle_state is None:
            raise ValueError("Missing DeepmdData shuffle state")
        try:
            sampling_rng.numpy_state(shuffle_state)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Invalid DeepmdData shuffle state") from error

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore the cursor while preserving any cache in original frame order."""
        self._validate_state_dict(state)
        if self._batch_shuffle_state != state["shuffle_state"]:
            self._batch_indices = None
            self._batch_block = None
        self._pass_number = state["pass_number"]
        self._next_position = state["next_position"]
        self._batch_shuffle_state = copy.deepcopy(state["shuffle_state"])

    def _resolve_derived_fields(self, data: dict[str, Any]) -> None:
        """Compute the geometric filter only on the selected frames."""
        requirement = self.requirements.get("pair_margin")
        if requirement is not None:
            assign_pair_margin(
                data,
                requirement,
                types=data["type"],
                boxes=data["box"] if self.pbc else None,
            )

    def for_evaluation(self, requirements: list[DataRequirementItem]) -> "DeepmdData":
        """Reuse the selected rows with a private set of model fields."""
        self._sample_test_rows()
        reader = copy.copy(self)
        reader.requirements = {
            key: self.requirements[key] for key in ("coord", "box", "numb_copy")
        }
        reader.add_data_requirements(requirements)
        return reader

    def get_test(self, ntests: int = -1) -> dict:
        """Read the sampled prefix, or all test frames for ``ntests=-1``.

        A ``find_*`` flag is a scalar when the field is uniformly present or
        absent and a vector with shape (nframes,) for mixed availability.
        """
        total = len(self.test_set)
        count = total if ntests == -1 else min(ntests, total)
        data = self._gather_rows(*self.test_set.rows(0, count))
        self._resolve_derived_fields(data)
        return data

    def iter_test(
        self,
        *,
        chunk_atoms: int,
        numb_test: float = float("inf"),
        hessian_output: bool = False,
    ) -> Iterator[dict]:
        """Yield test data in chunks bounded by ``chunk_atoms`` work units.

        Scalar find flags describe contiguous runs in the sampled order.
        The selected rows of each source column are read after determining
        the chunk size from availability and shape metadata.

        Parameters
        ----------
        chunk_atoms : int
            Work budget in atoms, frame-major points or Cartesian Hessian
            entries, whichever is largest. Each chunk holds at least one frame.
        numb_test : float, optional
            Upper bound on the number of frames served. A non-finite bound
            serves the whole test set.
        hessian_output : bool
            The model emits a full Hessian even on frames without a label.

        Yields
        ------
        dict
            One chunk of test data, keyed as :meth:`get_test`.
        """
        for sets, rows in self.test_set.batches(
            self.natoms, chunk_atoms, numb_test, hessian_output
        ):
            data = self._gather_rows(sets, rows, include_missing=False)
            self._resolve_derived_fields(data)
            selection = FrameSelection(0, self._boundaries[sets] + rows)
            yield DataBatch(data, selection=selection)

    def _gather_rows(
        self, sets: np.ndarray, rows: np.ndarray, *, include_missing: bool = True
    ) -> dict[str, Any]:
        """Gather each set once and restore the requested frame order."""
        if not len(sets) or np.all(sets == sets[0]):
            columns = self._sets[sets[0] if len(sets) else 0]
            return self._decode_rows(
                SetRows(columns, rows), include_missing=include_missing
            )

        positions = np.argsort(sets, kind="stable")
        boundaries = np.flatnonzero(np.diff(sets[positions])) + 1
        parts = (
            (
                group,
                self._decode_rows(
                    SetRows(self._sets[sets[group[0]]], rows[group]),
                    include_missing=include_missing,
                ),
            )
            for group in np.split(positions, boundaries)
        )
        return assemble_rows(parts, len(rows), self.requirements)

    def has_eligible_frame(self) -> bool:
        """Check retained geometries without consuming the training cursor."""
        return (
            "pair_margin" not in self.requirements
            or next(self.iter_neighbor_sets(), None) is not None
        )

    def iter_neighbor_sets(
        self, *, training: bool = True
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray | None, str]]:
        """Read each eligible geometry once, independently of its multiplicity."""
        for columns in self._sets:
            path = columns.directory
            copies = self._copy_counts(columns) if training else None
            for start in range(0, columns.nframes, _MAX_BLOCK_FRAMES):
                rows = np.arange(
                    start,
                    min(start + _MAX_BLOCK_FRAMES, columns.nframes),
                    dtype=np.int64,
                )
                if copies is not None:
                    rows = rows[copies[rows] > 0]
                if not rows.size:
                    continue
                data = self._geometry(SetRows(columns, rows))
                coord, types, box = data["coord"], data["type"], data.get("box")
                if training and "pair_margin" in self.requirements:
                    self._resolve_derived_fields(data)
                    keep = pair_margin_frame_mask(data, True)
                    if not keep.any():
                        continue
                    coord, types = coord[keep], types[keep]
                    if box is not None:
                        box = box[keep]
                yield coord, types, box, str(path)

    def _geometry(self, rows: SetRows) -> dict[str, np.ndarray]:
        types = self._mixed_frame_types(rows) if self.mixed_type else self.atom_type
        _, coord = rows.field("coord", self.requirements["coord"], types, self.idx_map)
        data = {"coord": coord}
        if self.pbc:
            _, data["box"] = rows.field(
                "box", self.requirements["box"], types, self.idx_map
            )
        data["type"] = (
            types if self.mixed_type else np.tile(types[self.idx_map], (rows.count, 1))
        )
        return data

    def get_ntypes(self) -> int:
        """Number of atom types in the system."""
        if self.type_map is not None:
            return len(self.type_map)
        if self.mixed_type:
            # With no dataset map, real frame types index the supplied model map;
            # type.raw contains only placeholder indices.
            return self._model_ntypes
        return max(self.atom_type) + 1

    def get_type_map(self) -> list[str] | None:
        """Get the type map."""
        return self.type_map

    def get_natoms_vec(self, ntypes: int) -> np.ndarray:
        """Count atom slots in entries 0 and 1 and atoms of type t in entry 2 + t."""
        return frame_type_counts(
            self.atom_type[None, :], ntypes, np.array([self.natoms]), np.int32
        )[0]

    def get_single_frame(self, index: int) -> dict[str, Any]:
        """Read one frame by system-wide index with explicit atomic component axes."""
        if index < 0 or index >= self.nframes:
            raise IndexError(f"Frame index {index} out of range [0, {self.nframes})")
        batch = self._decode_frames(np.asarray([index], dtype=np.int64))
        self._resolve_derived_fields(batch)
        frame = self._get_subdata(batch, 0)
        for key, options in self.requirements.items():
            if key == "type" or options.special_shape == "hessian":
                continue
            if options.atomic and key in frame:
                width = options.ndof * options.repeat
                frame[key] = frame[key].reshape(-1, width)
        frame["atype"] = frame["type"]
        if not self.pbc:
            frame["box"] = None
        frame["fid"] = index
        return frame

    @staticmethod
    def _get_subdata(data: dict[str, Any], idx: np.ndarray | int) -> dict[str, Any]:
        """Slice labeled rows, preserving scalar flags for uniform availability."""
        result = {}
        for key, value in data.items():
            if not value.ndim:
                result[key] = value
            elif key.startswith("find_"):
                result[key] = batch_find_flag(value[idx])
            else:
                result[key] = value[idx]
        return result

    @property
    def shuffle_test(self) -> bool:
        return self._shuffle_test

    @shuffle_test.setter
    def shuffle_test(self, enabled: bool) -> None:
        if enabled != self._shuffle_test:
            self._shuffle_test = enabled
            self._test_rows = None
            self._test_set = None

    def _sample_test_rows(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Fix the test permutation independently of the selected label columns."""
        if self.shuffle_test and self._test_rows is None:
            order = self.population.shuffled_rows()
            boundaries = self._boundaries
            sets = np.searchsorted(boundaries[1:], order, side="right")
            self._test_rows = sets, order - boundaries[sets]
        return self._test_rows

    @property
    def test_set(self) -> SetSelection:
        """Plan source rows and work budgets without reading label payloads."""
        if self._test_set is None:
            self._test_set = self._plan_test()
        return self._test_set

    def _plan_test(self) -> SetSelection:
        flags = []
        extent = np.zeros(len(self.dirs), dtype=np.int64)
        hessian = np.zeros(len(self.dirs), dtype=bool)
        tracked = availability_requirement_keys(self.requirements)
        for key, requirement in self.requirements.items():
            grid = requirement.special_shape == "frame_major"
            matrix = requirement.special_shape == "hessian"
            if key not in tracked and not grid and not matrix:
                continue
            paths = [
                column_path(directory, key, requirement.must, self._column_names)
                for directory in self.dirs
            ]
            present = np.asarray([path is not None for path in paths])
            flags.append(present)
            if matrix:
                hessian |= present
            if grid:
                extents = np.array(
                    [
                        grid_extent(path, size, requirement.ndof) if path else 0
                        for path, size in zip(
                            paths, self._set_sizes.values(), strict=True
                        )
                    ]
                )
                sizes = np.unique(extents[extents > 0])
                if len(sizes) > 1:
                    raise ValueError(
                        f"The frame-major data {key} has inconsistent "
                        f"extents {sizes.tolist()} across the sets of this system"
                    )
                extent = np.maximum(extent, extents)

        return SetSelection(
            self._boundaries,
            self._sample_test_rows(),
            tuple(flags),
            extent,
            hessian,
        )

    def _decode_rows(
        self, rows: SetRows, *, include_missing: bool = True
    ) -> dict[str, Any]:
        directory = rows.source.directory
        atom_type = self._mixed_frame_types(rows) if self.mixed_type else self.atom_type
        data = {}
        for key, requirement in self.requirements.items():
            if requirement.source_policy == "derived":
                continue
            if not include_missing and requirement.special_shape == "hessian":
                if rows.source.column(key, requirement.must) is None:
                    data["find_" + key] = np.float32(0)
                    continue
            data["find_" + key], data[key] = rows.field(
                key, requirement, atom_type, self.idx_map
            )
        frame_major_extent(data, self.requirements, directory, batched=True)
        if self.mixed_type:
            data["type"] = atom_type
            data["real_natoms_vec"] = frame_type_counts(
                atom_type,
                self.get_ntypes(),
                np.full(len(atom_type), self.natoms, dtype=np.int32),
                np.int32,
            )
        else:
            data["type"] = np.tile(atom_type[self.idx_map], (rows.count, 1))
        return data

    def _mixed_frame_types(self, rows: SetRows) -> np.ndarray:
        """Map selected frames to model types before selecting atomic labels."""
        directory = rows.source.directory
        types = rows.atom_types(self.natoms)
        ntypes = self.get_ntypes()
        limit = len(self.type_idx_map) - 1 if self.type_idx_map is not None else ntypes
        validate_atom_types(
            types, f"Mixed atom types in {directory}", limit, dtype=np.int32
        )
        # The selected frame may borrow a read-only mapping.
        if self.type_idx_map is not None:
            return self.type_idx_map[types.astype(np.int32, copy=False)]
        return types.astype(np.int32)

    def _make_idx_map(self, atom_type: np.ndarray) -> np.ndarray:
        natoms = atom_type.shape[0]
        idx = np.arange(natoms, dtype=np.int64)
        # Mixed frames retain source order. Their type.raw contains placeholders.
        if self.sort_atoms and not self.mixed_type:
            return np.lexsort((idx, atom_type))
        return idx

    def _load_type_map(self, sys_path: DPPath) -> list[str] | None:
        fname = sys_path / "type_map.raw"
        if not fname.is_file():
            return None
        names = fname.load_txt(dtype=str, ndmin=1).tolist()
        validate_stored_types(names, str(fname))
        return names

    def _check_mode(self, set_path: DPPath) -> bool:
        return (set_path / "real_atom_types.npy").is_file()
