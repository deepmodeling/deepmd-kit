# SPDX-License-Identifier: LGPL-3.0-or-later
"""Prepare rectangular training and validation batches from indexed NPY data."""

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
    batch_columns,
    grid_extent,
    project_batch,
)
from deepmd.data.array.sampling import (
    FramePopulation,
    SetSelection,
)
from deepmd.data.batch import (
    FrameSelection,
)
from deepmd.data.dataset import (
    Dataset,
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
    frame_type_counts,
    source_columns,
)
from deepmd.data.paths import (
    SystemPath,
)
from deepmd.structures import (
    FrameRequirements,
)

# Bound the decoded storage and speculative work per active system.
_MAX_BLOCK_FRAMES = 128
_MAX_BLOCK_BYTES = 1 << 20


class DeepmdData:
    """Read one NPY source in the bound training layout.

    Parameters
    ----------
    sys_path
        System directory or an indexed dataset shared between readers.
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
    source_index
        Source occurrence in the indexed dataset.
    """

    def __init__(
        self,
        sys_path: str | Dataset,
        set_prefix: str = "set",
        shuffle_test: bool = True,
        type_map: list[str] | None = None,
        optional_type_map: bool = True,
        *,
        sort_atoms: bool = True,
        source_index: int = 0,
    ) -> None:
        if isinstance(sys_path, Dataset):
            self._dataset = sys_path
            self.source_name = str(sys_path.paths[source_index])
        else:
            self.source_name = str(sys_path)
            self._dataset = Dataset((Path(sys_path).absolute(),), set_prefix=set_prefix)
        self.source_index = source_index
        self._source = self._dataset.index[source_index]
        self.system_path = SystemPath(
            str(self._dataset.paths[source_index]), "deepmd", set_prefix + ".*"
        )
        self._set_names = [
            str(Path(self.source_name) / path.name) for path in self._source.set_paths
        ]
        self._boundaries = self._source.frame_offsets
        self.nframes = self._source.nframes
        self.mixed_type = self._source.mixed
        source_types = self._source.type_map
        if source_types is None and not optional_type_map:
            raise AssertionError(
                f"System {self.source_name} must have type_map.raw in this mode!"
            )
        # Unnamed fixed systems retain their numeric domain. A mixed system
        # uses type.raw only for its slot count and maps each selected frame.
        self.type_map = (
            list(type_map or source_types) if source_types is not None else None
        )
        self._target = (
            tuple(type_map) if type_map and (source_types or self.mixed_type) else None
        )
        self.atom_type = (
            self._source.types
            if self.mixed_type
            else self._source.fixed_types(self._target)
        )
        self.natoms = self._source.slot_counts
        self.pbc = self._source.pbc
        self._model_ntypes = len(type_map or ())
        if self.mixed_type and self.type_map is None and not self._model_ntypes:
            raise RuntimeError("mixed_type format must have type_map!")
        self.sort_atoms = sort_atoms
        self.idx_map = None
        if (
            sort_atoms
            and not self.mixed_type
            and np.any(self.atom_type[1:] < self.atom_type[:-1])
        ):
            self.idx_map = np.argsort(self.atom_type, kind="stable")
        self.requirements: dict[str, DataRequirementItem] = {}
        self._pass_number = 0
        self._next_position = 0
        self._batch_shuffle_state: tuple | None = None
        self._batch_indices: np.ndarray | None = None
        self._shuffle_test = shuffle_test
        self._test_rows: tuple[np.ndarray, np.ndarray] | None = None
        self._test_set: SetSelection | None = None
        self.add_data_requirements(
            [
                DataRequirementItem("box", 9, must=self.pbc),
                DataRequirementItem("coord", 3, atomic=True, must=True),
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
        self._bind_columns()

    def _bind_columns(self) -> None:
        """Bind source filenames and discard arrays for stale requirements."""
        self._column_names = source_columns(self.requirements)
        # The system's boundary condition determines cell availability across
        # all sets. A nonperiodic batch retains only the zero placeholder.
        if not self.pbc and not self.requirements["box"].must:
            self._column_names["box"] = ()
        self._read_samples = batch_columns(
            self._dataset, self.requirements, self._target
        )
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

    @cached_property
    def population(self) -> FramePopulation:
        """Reference the immutable multiplicities shared by this system's draws."""
        return FramePopulation(self.nframes, self._source.copy_counts)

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

        # Bound the first pass by observed demand. A complete pass already
        # establishes demand for the next one. Keep only complete batches.
        demand = start if self._pass_number == 1 else _MAX_BLOCK_FRAMES
        size = min(
            _MAX_BLOCK_FRAMES,
            self._cache_capacity,
            demand,
            len(self._batch_indices) - start,
        )
        size -= size % len(rows)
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

    def _decode_frames(
        self, indices: np.ndarray, *, include_missing: bool = True
    ) -> dict[str, Any]:
        selection = FrameSelection(self.source_index, indices)
        sample = self._read_samples(selection)
        data = project_batch(
            sample,
            self.requirements,
            self.idx_map,
            self.source_name,
            include_missing=include_missing,
        )
        if self.mixed_type:
            data["real_natoms_vec"] = frame_type_counts(
                data["type"],
                self.get_ntypes(),
                np.full(len(indices), self.natoms, dtype=np.int32),
                np.int32,
            )
        return data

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
            "source_type_map": self._source.type_map,
            "target_type_map": self._target,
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
        reader.requirements = {key: self.requirements[key] for key in ("coord", "box")}
        reader.add_data_requirements(requirements)
        return reader

    def get_test(self) -> dict:
        """Read the complete selection in a single batch.

        A ``find_*`` flag is a scalar when the field is uniformly present or
        absent and a vector with shape (nframes,) for mixed availability.
        """
        sets, rows = self.test_set.rows(0, len(self.test_set))
        data = self._decode_frames(self._boundaries[sets] + rows)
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
            indices = self._boundaries[sets] + rows
            data = self._decode_frames(indices, include_missing=False)
            self._resolve_derived_fields(data)
            selection = FrameSelection(self.source_index, indices)
            yield DataBatch(data, selection=selection)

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
        read = self._dataset.reader(type_map=self._target, frames=FrameRequirements())
        copies = self._source.copy_counts if training else None
        for index, path in enumerate(self._source.set_paths):
            begin, end = self._boundaries[index : index + 2]
            for start in range(begin, end, _MAX_BLOCK_FRAMES):
                rows = np.arange(
                    start, min(start + _MAX_BLOCK_FRAMES, end), dtype=np.int64
                )
                if copies is not None:
                    rows = rows[copies[rows] > 0]
                if not rows.size:
                    continue
                sample = read(FrameSelection(self.source_index, rows))
                frames = sample.frames
                coord = frames.positions.reshape(len(rows), -1)
                types = frames.atom_types
                box = frames.cell.reshape(len(rows), 9) if self.pbc else None
                if training and "pair_margin" in self.requirements:
                    data = {"coord": coord, "type": types, "box": box}
                    self._resolve_derived_fields(data)
                    keep = pair_margin_frame_mask(data, True)
                    if not keep.any():
                        continue
                    coord, types = coord[keep], types[keep]
                    if box is not None:
                        box = box[keep]
                yield coord, types, box, str(path)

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
        extent = np.zeros(len(self._source.set_paths), dtype=np.int64)
        hessian = np.zeros(len(self._source.set_paths), dtype=bool)
        tracked = availability_requirement_keys(self.requirements)
        for key, requirement in self.requirements.items():
            grid = requirement.special_shape == "frame_major"
            matrix = requirement.special_shape == "hessian"
            if key not in tracked and not grid and not matrix:
                continue
            paths = [
                self._source.column_path(index, self._column_names[key])
                for index in range(len(self._source.set_paths))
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
                            paths, np.diff(self._boundaries), strict=True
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
