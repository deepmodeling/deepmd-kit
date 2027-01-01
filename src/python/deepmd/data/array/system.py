# SPDX-License-Identifier: LGPL-3.0-or-later
"""System selection and batch assembly for NPY sources."""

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

from deepmd import (
    sampling_rng,
)
from deepmd.data.array.columns import (
    assemble_rows,
)
from deepmd.data.array.reader import (
    DeepmdData,
)
from deepmd.data.config import (
    BatchRule,
    array_source,
    check_type_map_consistency,
    is_batch_count,
)
from deepmd.data.dataset import (
    Dataset,
)
from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.data.paths import (
    SystemPath,
)
from deepmd.data.sampling import (
    compute_total_numb_batch,
    system_probabilities,
    uniform_sampling_weights,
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
