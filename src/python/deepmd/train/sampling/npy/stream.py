# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read requested NPY rows and sample homogeneous or mixed batches."""

import copy
import hashlib
import logging
import warnings
from collections.abc import (
    Iterator,
)
from fractions import (
    Fraction,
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

from deepmd.atomistic.frames import (
    FrameRequirements,
)
from deepmd.atomistic.pair_distance import (
    assign_pair_margin,
    pair_margin_frame_mask,
)
from deepmd.config.sources import (
    BatchRule,
    is_batch_count,
)
from deepmd.data.npy.sets import (
    grid_extent,
)
from deepmd.data.reading.batch import (
    DataBatch,
    FrameSelection,
)
from deepmd.data.reading.columns import (
    canonical_data_key,
    source_columns,
)
from deepmd.data.reading.dataset import (
    Dataset,
)
from deepmd.data.reading.fields import (
    DataRequirementItem,
    availability_requirement_keys,
    batch_find_flag,
    check_type_map_consistency,
    frame_type_counts,
)
from deepmd.data.reading.paths import (
    SystemPath,
)
from deepmd.data.reading.windows import (
    SetSelection,
)
from deepmd.train.sampling.delivery.batch import (
    assemble_rows,
    project_batch,
)
from deepmd.train.sampling.delivery.fields import (
    batch_columns,
)
from deepmd.train.sampling.npy.plan import (
    FramePopulation,
)
from deepmd.train.sampling.plan import rng as sampling_rng
from deepmd.train.sampling.plan.probabilities import (
    system_probabilities,
    uniform_sampling_weights,
)
from deepmd.train.schedule.budget import (
    compute_total_numb_batch,
)

log = logging.getLogger(__name__)


class DeepmdDataSystem:
    """Select, batch and checkpoint a group of NPY systems."""

    def __init__(
        self,
        systems: list[str] | Dataset,
        batch_size: int | str | list[int],
        *,
        set_prefix: str = "set",
        shuffle_test: bool = True,
        type_map: list[str] | None = None,
        optional_type_map: bool = True,
        sys_probs: list[float] | None = None,
        auto_prob_style: str = "prob_sys_size",
        sort_atoms: bool = True,
        source_indices: tuple[int, ...] | None = None,
    ) -> None:
        """Open each system and establish its sampling probabilities.

        Parameters
        ----------
        systems
            Array paths or an indexed dataset shared by the configured sources.
        batch_size
            Frame count per system or the configured atom-budget rule.
        set_prefix
            Prefix of the frame directories within each system.
        shuffle_test
            Whether to shuffle test frames before selecting a prefix.
        type_map
            Element names in model order.
        optional_type_map
            Whether unnamed integer types are accepted.
        sys_probs
            Batch probabilities in retained system order. Negative entries share the
            unassigned mass in proportion to the systems' batch counts.
        auto_prob_style
            Batch weighting when ``sys_probs`` is absent. ``prob_uniform``
            equalizes frame shares. ``prob_sys_size`` uses batch counts and
            accepts explicit probability blocks.
        sort_atoms
            Sort fixed-type atoms and their labels together by model type.
        source_indices
            Positions of retained systems in the expanded input list.
        """
        self.owned_dataset: Dataset | None = None
        if isinstance(systems, Dataset):
            dataset = systems
            indices = (
                source_indices
                if source_indices is not None
                else tuple(range(len(dataset.index)))
            )
        else:
            dataset = Dataset(
                tuple(Path(path).absolute() for path in systems), set_prefix=set_prefix
            )
            self.owned_dataset = dataset
            from deepmd.train.sampling.plan.sources import (
                array_source,
            )

            source = array_source(systems, batch_size, dataset=dataset)
            indices = source.indices
            batch_size = source.batch_size
        if not indices:
            raise ValueError("No array systems available for batching")
        if source_indices is not None and len(source_indices) != len(indices):
            raise ValueError("Each retained system requires one source index.")
        self.source_indices = np.asarray(
            indices if source_indices is None else source_indices, dtype=np.int64
        )
        self.data_systems = [
            DeepmdData(
                dataset,
                source_index=index,
                set_prefix=set_prefix,
                shuffle_test=shuffle_test,
                type_map=type_map,
                optional_type_map=optional_type_map,
                sort_atoms=sort_atoms,
            )
            for index in indices
        ]
        self.mixed_type = self.data_systems[0].mixed_type
        if any(system.mixed_type != self.mixed_type for system in self.data_systems):
            raise ValueError("All NumPy data systems must agree on mixed_type.")

        self.mixed_systems = False
        is_auto_bs = False
        if isinstance(batch_size, list):
            if len(batch_size) != len(self.data_systems) or not all(
                map(is_batch_count, batch_size)
            ):
                raise ValueError(
                    "Each system requires one positive integer batch size."
                )
            self.batch_size = list(batch_size)
        else:
            rule = BatchRule.parse(batch_size)
            is_auto_bs = rule.mode == "auto"
            self.mixed_systems = rule.mode == "mixed"
            self.mixed_type |= self.mixed_systems
            if rule.mode == "mix":
                raise RuntimeError(
                    "The 'mix' batch_size rule packs frames of unequal atom "
                    "count into one batch and is only available for LMDB datasets"
                )
            self.batch_size = [
                rule.frames(system.natoms) for system in self.data_systems
            ]

        self.nsystems = len(self.data_systems)
        self.sys_ntypes = max(system.get_ntypes() for system in self.data_systems)
        self.natoms = [system.natoms for system in self.data_systems]
        self.nbatches = [
            system.population.nominal_batches(size)
            for system, size in zip(self.data_systems, self.batch_size, strict=True)
        ]
        self.type_map = check_type_map_consistency(
            [system.get_type_map() for system in self.data_systems]
        )

        self.set_sys_probs(sys_probs, auto_prob_style)
        if not is_auto_bs and not self.mixed_systems:
            for system, size, probability in zip(
                self.data_systems, self.batch_size, self.sys_probs, strict=True
            ):
                if probability == 0:
                    continue
                available = system.population.occurrences
                if available < size:
                    warnings.warn(
                        f"The frame count in {system.source_name} after applying numb_copy "
                        f"({available}) is below the requested batch size ({size})."
                    )

    @cached_property
    def natoms_vec(self) -> list[np.ndarray]:
        """Count atoms after the group has fixed the common type axis."""
        return [
            system.get_natoms_vec(self.sys_ntypes).astype(int)
            for system in self.data_systems
        ]

    @property
    def pair_filter_enabled(self) -> bool:
        """Whether this source computes a pair-distance margin."""
        return "pair_margin" in self.data_systems[0].requirements

    def add_data_requirements(
        self, data_requirements: list[DataRequirementItem]
    ) -> None:
        """Register the same fields on every system in this source."""
        for system in self.data_systems:
            system.add_data_requirements(data_requirements)

    def set_sys_probs(
        self,
        sys_probs: list[float] | None = None,
        auto_prob_style: str = "prob_sys_size",
    ) -> None:
        self.epoch_shares = system_probabilities(
            self.nbatches,
            sys_probs=sys_probs,
            auto_prob=auto_prob_style,
            batch_nframes=(
                self.mean_batch_nframes
                if sys_probs is None and auto_prob_style == "prob_uniform"
                else None
            ),
        )

        dtype = (
            np.asarray(sys_probs).dtype
            if sys_probs is not None
            else np.dtype(np.float64)
        )
        probabilities = np.asarray(
            self.epoch_shares, dtype=dtype if dtype.kind == "f" else np.float64
        )
        if np.any((probabilities > 0) & (np.asarray(self.nbatches) == 0)):
            raise ValueError(
                "A system with positive probability needs positive numb_copy."
            )
        if any(self.nbatches) and not probabilities.any():
            raise ValueError("No nonempty system has positive probability.")

        if self.mixed_systems and self.batch_size[0] > 1:
            periodic = {
                system.pbc
                for system, probability in zip(
                    self.data_systems, probabilities, strict=True
                )
                if probability > 0
            }
            if len(periodic) > 1:
                raise ValueError(
                    "Mixed batches require the same boundary conditions in every "
                    "sampled system. Separate periodic and nonperiodic systems."
                )

        self.sys_probs = probabilities

    @cached_property
    def mean_batch_nframes(self) -> np.ndarray:
        """Return native mean batch sizes for per-system selection."""
        if self.mixed_systems:
            return (np.asarray(self.nbatches) > 0).astype(np.int64)
        return np.asarray(
            [
                min(system.population.occurrences, size)
                for system, size in zip(self.data_systems, self.batch_size, strict=True)
            ],
            dtype=np.int64,
        )

    @cached_property
    def uniform_sampling_mass(self) -> float:
        """Select the fixed-width source with its nominal frame weight."""
        return float(self.uniform_nominal_mass)

    @cached_property
    def uniform_nominal_mass(self) -> Fraction:
        """Allocate the same frame share to every sampleable system."""
        if self.mixed_systems:
            return Fraction(int(np.count_nonzero(self.nbatches)), self.batch_size[0])
        return sum(uniform_sampling_weights(self.mean_batch_nframes), Fraction(0))

    def get_batch(self, sys_idx: int | None = None) -> dict[str, Any]:
        """Draw one training batch using the precomputed system probabilities.

        A fixed system index bypasses system selection for ordinary
        batches. Mixed batches select one system for each drawn frame.
        """
        if self.mixed_systems:
            return self._get_batch_mixed()
        index = (
            int(sampling_rng.choice(self.nsystems, p=self.sys_probs))
            if sys_idx is None
            else sys_idx
        )
        system = self.data_systems[index]
        batch = system.get_batch(self.batch_size[index])
        batch["sid"] = int(self.source_indices[index])
        batch["natoms_vec"] = self.natoms_vec[index]
        if not system.pbc:
            batch["box"] = None
        return batch

    def state_dict(self) -> dict[str, Any]:
        """Return logical sampling progress for all systems.

        The caller must save the shared ``sampling_rng`` state separately,
        once for all training and validation data sources.
        """
        return {
            "version": 1,
            "source_indices": self.source_indices.tolist(),
            "batch_size": [int(size) for size in self.batch_size],
            "sys_probs": np.asarray(self.sys_probs).tolist(),
            "mixed_systems": self.mixed_systems,
            "systems": [data.state_dict() for data in self.data_systems],
        }

    def _validate_progress(self, state: dict[str, Any]) -> np.ndarray:
        """Validate all source identities before applying saved system weights."""
        if state.get("version") != 1:
            raise ValueError("Unsupported DeepmdDataSystem progress version")
        if state.get("source_indices") != self.source_indices.tolist():
            raise ValueError("Array progress has different source positions")
        if state.get("batch_size") != [int(size) for size in self.batch_size]:
            raise ValueError("DeepmdDataSystem progress has different batch sizes")
        try:
            saved_probs = np.array(state.get("sys_probs"), dtype=float, copy=True)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(
                "DeepmdDataSystem progress has invalid probabilities"
            ) from error
        if (
            saved_probs.shape != (self.nsystems,)
            or not np.all(np.isfinite(saved_probs))
            or np.any(saved_probs < 0)
            or not np.allclose(saved_probs, self.sys_probs, rtol=1e-12, atol=0)
        ):
            raise ValueError("DeepmdDataSystem progress has different probabilities")
        if state.get("mixed_systems") != self.mixed_systems:
            raise ValueError("DeepmdDataSystem progress has a different batching mode")
        states = state.get("systems", [])
        if len(states) != self.nsystems:
            raise ValueError("DeepmdDataSystem progress has different systems")
        for data, data_state, size in zip(
            self.data_systems, states, self.batch_size, strict=True
        ):
            data._validate_state_dict(data_state)
            stride = 1 if self.mixed_systems else min(size, data.population.occurrences)
            if stride and data_state["next_position"] % stride:
                raise ValueError("Array progress is not on a batch boundary")
        # Retain the checkpoint's exact thresholds for selection and rounding
        # the epoch length. NumPy uses the dtype for its probability tolerance.
        return saved_probs.astype(self.sys_probs.dtype, copy=False)

    def prepare_initial_epoch(self, state: dict[str, Any]) -> None:
        """Use the saved system weights before rounding the epoch length."""
        self.sys_probs = self._validate_progress(state)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore progress without materializing any frame data."""
        saved_probs = self._validate_progress(state)
        for data, data_state in zip(self.data_systems, state["systems"], strict=True):
            data.load_state_dict(data_state)
        self.sys_probs = saved_probs

    def iter_neighbor_sets(
        self,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray | None, str]]:
        """Read source geometries without drawing a training batch."""
        for system in self.data_systems:
            yield from system.iter_neighbor_sets()

    def has_eligible_frame(self) -> bool:
        """Check the geometry of positive-weight rows without drawing a batch."""
        return any(
            system.has_eligible_frame()
            for system, weight in zip(self.data_systems, self.sys_probs, strict=True)
            if weight > 0
        )

    def stat_sampling_config(self) -> list[dict[str, Any]]:
        """Identify each pass without visiting its frame payload or cursor."""
        return [
            {"batch_size": int(size), **system._sampling_identity()}
            for system, size in zip(self.data_systems, self.batch_size, strict=True)
        ]

    def get_stat_nsystems(self) -> int:
        """Each system defines one statistical population, including all sets."""
        return self.nsystems

    def iter_stat_batches(self, sys_idx: int) -> Iterator[dict[str, Any]]:
        """Yield rectangular statistics batches in source order."""
        counts = self.natoms_vec[sys_idx].astype(np.int32, copy=False)
        system = self.data_systems[sys_idx]
        for batch in system.iter_stat_batches(self.batch_size[sys_idx]):
            batch["sid"] = int(self.source_indices[sys_idx])
            batch["natoms_vec"] = counts
            if not system.pbc:
                batch["box"] = None
            yield batch

    def _get_batch_mixed(self) -> dict:
        """Interleave source and frame draws, then read each source once."""
        size = self.batch_size[0]
        systems = np.empty(size, dtype=np.int64)
        rows = np.empty(size, dtype=np.int64)
        groups: dict[int, list[int]] = {}
        for position in range(size):
            # Source selection and shuffling consume the same random stream.
            index = int(sampling_rng.choice(self.nsystems, p=self.sys_probs))
            systems[position] = index
            rows[position] = self.data_systems[index]._draw_rows(1)[0]
            groups.setdefault(index, []).append(position)

        counts = np.stack([self.natoms_vec[index] for index in systems])
        max_atoms = int(counts[:, 0].max())

        def parts() -> Iterator[tuple[np.ndarray, dict[str, Any]]]:
            for system, positions in groups.items():
                selection = np.asarray(positions)
                data = self.data_systems[system]._read_batch(rows[selection])
                # A shorter local type map occupies the prefix of the
                # system-wide type axis.
                actual = data.pop("real_natoms_vec", None)
                if actual is not None:
                    counts[selection, : actual.shape[1]] = actual
                yield selection, data

        batch = assemble_rows(
            parts(), size, self.data_systems[0].requirements, pad_atoms=max_atoms
        )
        natoms = np.zeros(2 + self.get_ntypes(), dtype=int)
        natoms[:3] = max_atoms
        batch["natoms_vec"] = natoms
        batch["real_natoms_vec"] = counts
        batch["sid"] = self.source_indices[systems]
        batch["fid"] = rows
        if not self.data_systems[systems[0]].pbc:
            batch["box"] = None
        return batch

    def iter_source_paths(self) -> Iterator[SystemPath]:
        """Yield the systems retained by the slot budget in source order."""
        for system in self.data_systems:
            yield system.system_path

    def close(self) -> None:
        """Release the underlying source files if this sampler owns the dataset."""
        if self.owned_dataset is not None:
            self.owned_dataset.close()

    def get_type_map(self) -> list[str]:
        """Get the type map."""
        return self.type_map

    def get_ntypes(self) -> int:
        """Get the number of types."""
        return self.sys_ntypes

    def get_model_sampling_size(self) -> int:
        """Count sampleable systems independently of their copy multiplicities."""
        return int(np.count_nonzero(self.nbatches))

    def get_batch_pass_length(self, *, planned: bool = False) -> int:
        """Count batches in a copy-weighted local sampling pass.

        The planned and consumed passes have the same size for array data.

        Standard batches draw from one system. Mixed batches select a
        system for each position, so their frame draws are grouped into
        batches after applying system probabilities.
        """
        counts = [
            system.population.training_batches(1 if self.mixed_systems else size)
            for system, size in zip(self.data_systems, self.batch_size, strict=True)
        ]
        if not any(counts):
            return 0
        draws = compute_total_numb_batch(counts, self.epoch_shares)
        draws_per_batch = int(self.batch_size[0]) if self.mixed_systems else 1
        return (draws + draws_per_batch - 1) // draws_per_batch

    def get_epoch_batch_counts(self, world_size: int) -> list[Fraction]:
        """Return optimizer workloads for the replicated NumPy data reader."""
        return [Fraction(count, world_size) for count in self.nbatches]

    def print_summary(self, name: str) -> None:
        """Report the per-system workload and batch-selection probabilities."""
        width = 42
        log.info("Summary of %s with %d systems", name, self.nsystems)
        log.info(
            "%*s  %-6s  %-6s  %-6s  %-9s  %-3s",
            width,
            "system",
            "natoms",
            "bch_sz",
            "n_bch",
            "prob",
            "pbc",
        )
        for index, system in enumerate(self.data_systems):
            path = system.source_name
            if len(path) > width:
                path = "-- " + path[-(width - 3) :]
            log.info(
                "%*s  %6d  %6d  %6d  %9.3e  %3s",
                width,
                path,
                self.natoms[index],
                self.batch_size[index],
                self.nbatches[index],
                self.sys_probs[index],
                "T" if system.pbc else "F",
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
        self._target = tuple(type_map) if type_map else None
        self.atom_type = (
            self._source.types
            if self.mixed_type
            else self._source.fixed_types(self._target)
        )
        self.natoms = self._source.slot_counts
        self.pbc = self._source.pbc
        if self.mixed_type and self.type_map is None and self._target is None:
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
        """Select the requested rows from bounded, source-derived columns."""
        if self._canonical is not None:
            return self._get_subdata(self._canonical, rows)
        if self._variable_shape:
            return self._decode_frames(rows)
        return self._read_draws(rows)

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
        return self._decode_frames(self._boundaries[sets] + rows)

    def iter_test(
        self,
        *,
        chunk_atoms: int,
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
        hessian_output : bool
            The model emits a full Hessian even on frames without a label.

        Yields
        ------
        dict
            One chunk of test data, keyed as :meth:`get_test`.
        """
        for sets, rows in self.test_set.batches(
            self.natoms, chunk_atoms, hessian_output
        ):
            indices = self._boundaries[sets] + rows
            data = self._decode_frames(indices, include_missing=False)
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
                    data = {}
                    assign_pair_margin(
                        data,
                        self.requirements["pair_margin"],
                        coord=coord,
                        types=types,
                        boxes=box,
                    )
                    keep = pair_margin_frame_mask(data, True)
                    if not keep.any():
                        continue
                    coord, types = coord[keep], types[keep]
                    if box is not None:
                        box = box[keep]
                yield coord, types, box, str(path)

    def get_ntypes(self) -> int:
        """Number of atom types in the system."""
        if self._target is not None:
            return len(self._target)
        if self.type_map is not None:
            return len(self.type_map)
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
