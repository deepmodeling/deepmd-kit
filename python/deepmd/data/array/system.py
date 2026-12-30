# SPDX-License-Identifier: LGPL-3.0-or-later
"""System selection and batch assembly for NumPy and HDF5 sources."""

import logging
import warnings
from collections.abc import (
    Iterator,
)
from functools import (
    cached_property,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

import deepmd.utils.random as dp_random
from deepmd.common import (
    make_default_mesh,
)
from deepmd.data.array.columns import (
    assemble_rows,
)
from deepmd.data.array.reader import (
    DeepmdData,
)
from deepmd.data.config import (
    BatchRule,
    check_type_map_consistency,
)
from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.data.sampling import (
    compute_total_numb_batch,
    system_probabilities,
    uniform_sampling_weights,
)

if TYPE_CHECKING:
    from deepmd.utils.path import (
        DPPath,
    )

log = logging.getLogger(__name__)


class DeepmdDataSystem:
    """Select, batch and checkpoint a group of NumPy or HDF5 systems."""

    def __init__(
        self,
        systems: list[str],
        batch_size: int | str | list[int],
        test_size: int | str | list[int],
        set_prefix: str = "set",
        shuffle_test: bool = True,
        type_map: list[str] | None = None,
        optional_type_map: bool = True,
        *,
        sys_probs: list[float] | None = None,
        auto_prob_style: str = "prob_sys_size",
        sort_atoms: bool = True,
    ) -> None:
        """Open each system and establish its sampling probabilities.

        Parameters
        ----------
        systems
            Paths to directories or HDF5 groups in sampling order.
        batch_size
            Frame count per system or the configured atom-budget rule.
        test_size
            Number of test frames or percentage of each system.
        set_prefix
            Prefix of the frame directories within each system.
        shuffle_test
            Whether to shuffle test frames before selecting a prefix.
        type_map
            Element names in model order.
        optional_type_map
            Whether unnamed integer types are accepted.
        sys_probs
            Per-system batch probabilities. Negative entries share the
            unassigned mass in proportion to the systems' batch counts.
        auto_prob_style
            Batch weighting when ``sys_probs`` is absent. ``prob_uniform``
            equalizes frame shares. ``prob_sys_size`` uses batch counts and
            accepts explicit probability blocks.
        sort_atoms
            Sort fixed-type atoms and their labels together by model type.
        """
        if not systems:
            raise ValueError("No systems provided")
        self.system_dirs = list(systems)
        self.data_systems = [
            DeepmdData(
                path,
                set_prefix=set_prefix,
                shuffle_test=shuffle_test,
                type_map=type_map,
                optional_type_map=optional_type_map,
                sort_atoms=sort_atoms,
            )
            for path in systems
        ]
        self.mixed_type = self.data_systems[0].mixed_type
        if any(system.mixed_type != self.mixed_type for system in self.data_systems):
            raise ValueError("All NumPy data systems must agree on mixed_type.")

        self.mixed_systems = False
        is_auto_bs = False
        if isinstance(batch_size, list):
            if len(batch_size) != len(systems) or any(
                not isinstance(size, int) or size <= 0 for size in batch_size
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
            if rule.mode == "filter":
                kept = [
                    index
                    for index, system in enumerate(self.data_systems)
                    if system.get_natoms() <= rule.size
                ]
                if not kept:
                    raise ValueError(f"No system left after applying {batch_size!r}")
                self.system_dirs = [systems[index] for index in kept]
                self.data_systems = [self.data_systems[index] for index in kept]
            self.batch_size = [
                rule.frames(system.get_natoms()) for system in self.data_systems
            ]

        self.nsystems = len(self.data_systems)
        self.sys_ntypes = max(system.get_ntypes() for system in self.data_systems)
        self.natoms = [system.get_natoms() for system in self.data_systems]
        self.nbatches = [
            system.get_sys_numb_batch(size)
            for system, size in zip(self.data_systems, self.batch_size, strict=True)
        ]
        self.type_map = check_type_map_consistency(
            [system.get_type_map() for system in self.data_systems]
        )

        if isinstance(test_size, int):
            self.test_size = [test_size] * self.nsystems
        elif isinstance(test_size, str):
            percent = int(test_size.removesuffix("%"))
            self.test_size = [
                int(size * count * percent / 100)
                for size, count in zip(self.batch_size, self.nbatches, strict=True)
            ]
        elif isinstance(test_size, list) and len(test_size) == self.nsystems:
            self.test_size = list(test_size)
        else:
            raise ValueError("Each system requires one test size.")

        self.pick_idx = 0
        self.set_sys_probs(sys_probs, auto_prob_style)

        # check batch and test size
        for ii in range(self.nsystems):
            chk_ret = self.data_systems[ii].check_batch_size(self.batch_size[ii])
            if chk_ret is not None and not is_auto_bs and not self.mixed_systems:
                warnings.warn(
                    f"system {self.system_dirs[ii]} required batch size is larger than the size of the dataset {chk_ret[0]} ({self.batch_size[ii]} > {chk_ret[1]})"
                )
            chk_ret = self.data_systems[ii].check_batch_size(self.test_size[ii])
            if chk_ret is not None and not is_auto_bs and not self.mixed_systems:
                warnings.warn(
                    f"system {self.system_dirs[ii]} required test size is larger than the size of the dataset {chk_ret[0]} ({self.test_size[ii]} > {chk_ret[1]})"
                )

    @cached_property
    def natoms_vec(self) -> list[np.ndarray]:
        """Count atoms after the group has fixed the common type axis."""
        return [
            system.get_natoms_vec(self.sys_ntypes).astype(int)
            for system in self.data_systems
        ]

    @cached_property
    def default_mesh(self) -> list[np.ndarray]:
        """Mesh for each system."""
        return [
            make_default_mesh(
                self.data_systems[ii].pbc, self.data_systems[ii].mixed_type
            )
            for ii in range(self.nsystems)
        ]

    def add_data_requirements(
        self, data_requirements: list[DataRequirementItem]
    ) -> None:
        """Add items to the data system by a list of `DataRequirementItem`."""
        for system in self.data_systems:
            system.add_data_requirements(data_requirements)

    def set_sys_probs(
        self,
        sys_probs: list[float] | None = None,
        auto_prob_style: str = "prob_sys_size",
    ) -> None:
        probabilities = system_probabilities(
            self.nbatches,
            sys_probs=sys_probs,
            auto_prob=auto_prob_style,
            batch_nframes=(
                self.mean_batch_nframes
                if sys_probs is None and auto_prob_style == "prob_uniform"
                else None
            ),
        )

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
            return np.ones(self.nsystems, dtype=np.float64)
        return np.asarray(
            [
                system.get_mean_batch_nframes(size)
                for system, size in zip(self.data_systems, self.batch_size, strict=True)
            ],
            dtype=np.float64,
        )

    @cached_property
    def uniform_sampling_mass(self) -> float:
        """Return the summed systems-per-frame weights of the native streams."""
        if self.mixed_systems:
            return float(self.nsystems / self.batch_size[0])
        return float(uniform_sampling_weights(self.mean_batch_nframes).sum())

    @property
    def uniform_nominal_mass(self) -> float:
        """Return the systems-per-frame weight averaged over native passes."""
        return self.uniform_sampling_mass

    def get_batch(self, sys_idx: int | None = None) -> dict[str, Any]:
        """Draw one training batch using the precomputed system probabilities.

        A fixed system index bypasses system selection for ordinary
        batches. Mixed batches select one system for each drawn frame.
        """
        if self.mixed_systems:
            return self._get_batch_mixed()
        self.pick_idx = (
            int(dp_random.choice(self.nsystems, p=self.sys_probs))
            if sys_idx is None
            else sys_idx
        )
        index = self.pick_idx
        batch = self.data_systems[index].get_batch(self.batch_size[index])
        batch["natoms_vec"] = self.natoms_vec[index]
        batch["default_mesh"] = self.default_mesh[index]
        return batch

    def state_dict(self) -> dict[str, Any]:
        """Return logical sampling progress for all systems.

        The caller must save the shared ``dp_random`` state separately,
        once for all training and validation data sources.
        """
        return {
            "version": 1,
            "batch_size": [int(size) for size in self.batch_size],
            "sys_probs": np.asarray(self.sys_probs).tolist(),
            "mixed_systems": self.mixed_systems,
            "pick_idx": int(self.pick_idx),
            "systems": [data.state_dict() for data in self.data_systems],
        }

    def _validate_progress(self, state: dict[str, Any]) -> np.ndarray:
        """Validate all source identities before applying saved system weights."""
        if state.get("version") != 1:
            raise ValueError("Unsupported DeepmdDataSystem progress version")
        if state.get("batch_size") != [int(size) for size in self.batch_size]:
            raise ValueError("DeepmdDataSystem progress has different batch sizes")
        try:
            saved_probs = np.array(state.get("sys_probs"), dtype=float, copy=True)
        except (TypeError, ValueError) as error:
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
        pick_idx = state.get("pick_idx")
        if type(pick_idx) is not int or not 0 <= pick_idx < self.nsystems:
            raise ValueError("Invalid DeepmdDataSystem progress pick_idx")
        for data, data_state in zip(self.data_systems, states, strict=True):
            data._validate_state_dict(data_state)
        # Retain the checkpoint's exact thresholds for selection and rounding
        # the epoch length. NumPy uses the dtype for its probability tolerance.
        if np.array_equal(saved_probs, self.sys_probs):
            return np.array(self.sys_probs, copy=True)
        return saved_probs

    def prepare_initial_epoch(self, state: dict[str, Any]) -> None:
        """Use the saved system weights before rounding the epoch length."""
        self.sys_probs = self._validate_progress(state)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore progress without materializing any frame data."""
        saved_probs = self._validate_progress(state)
        for data, data_state in zip(self.data_systems, state["systems"], strict=True):
            data.load_state_dict(data_state)
        self.sys_probs = saved_probs
        self.pick_idx = state["pick_idx"]

    def iter_neighbor_sets(
        self,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray | None, str]]:
        """Read source geometries without drawing a training batch."""
        for system in self.data_systems:
            for path in system.dirs:
                arrays = system._load_set(path)
                cell = arrays["box"] if system.pbc else None
                yield arrays["coord"], arrays["type"], cell, str(path)

    def get_stat_nsystems(self) -> int:
        """Each system defines one statistical population, including all sets."""
        return self.nsystems

    def iter_stat_batches(self, sys_idx: int) -> Iterator[dict[str, Any]]:
        """Yield this system's finite, rectangular statistics stream."""
        counts = self.natoms_vec[sys_idx].astype(np.int32, copy=False)
        for batch in self.data_systems[sys_idx].iter_stat_batches(
            self.batch_size[sys_idx]
        ):
            batch["natoms_vec"] = counts
            batch["default_mesh"] = self.default_mesh[sys_idx]
            yield batch

    def _get_batch_mixed(self) -> dict:
        """Interleave system and frame draws, then read each selected set once."""
        size = self.batch_size[0]
        systems = np.empty(size, dtype=np.int64)
        rows = np.empty(size, dtype=np.int64)
        groups: dict[tuple[int, DPPath], list[int]] = {}
        for position in range(size):
            # Advancing a set may reshuffle its rows using the same RNG as
            # system selection. Grouping therefore follows all logical draws.
            self.pick_idx = int(dp_random.choice(self.nsystems, p=self.sys_probs))
            systems[position] = self.pick_idx
            directory, selected = self.data_systems[self.pick_idx]._draw_rows(1)
            rows[position] = selected[0]
            groups.setdefault((self.pick_idx, directory), []).append(position)

        counts = np.stack([self.natoms_vec[index] for index in systems])
        max_atoms = int(counts[:, 0].max())

        def parts() -> Iterator[tuple[np.ndarray, dict[str, Any]]]:
            for (system, directory), positions in groups.items():
                selection = np.asarray(positions)
                data = self.data_systems[system]._read_batch(directory, rows[selection])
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
        batch["default_mesh"] = self.default_mesh[self.pick_idx]
        return batch

    def get_test(
        self, sys_idx: int | None = None, n_test: int = -1
    ) -> dict[str, np.ndarray]:
        """Read the selected system and requested prefix of the test sequence.

        Parameters
        ----------
        sys_idx
            Index of the system to read. The default is the selected training system.
        n_test
            Number of requested frames. The default of -1 returns every frame.
        """
        # Draw permutations in system order even when the first request is
        # for a later system. Label payloads remain local to that request.
        for system in self.data_systems:
            if system.shuffle_test:
                system._sample_test_rows()
        idx = self.pick_idx if sys_idx is None else sys_idx
        test_system_data = self.data_systems[idx].get_test(ntests=n_test)
        test_system_data["natoms_vec"] = self.natoms_vec[idx]
        test_system_data["default_mesh"] = self.default_mesh[idx]
        return test_system_data

    def get_type_map(self) -> list[str]:
        """Get the type map."""
        return self.type_map

    def get_ntypes(self) -> int:
        """Get the number of types."""
        return self.sys_ntypes

    def get_model_sampling_size(self) -> int:
        """Count array systems for multi-task sampling, independently of copies."""
        return self.nsystems

    def get_batch_pass_length(self) -> int:
        """Count batches in a copy-weighted local sampling pass.

        Standard batches draw from one set at a time. Mixed batches select a
        system for each frame and can cross set boundaries, so their frame
        draws are grouped into batches after applying system probabilities.
        """
        counts = [
            system.get_sampling_pass_length(1 if self.mixed_systems else size)
            for system, size in zip(self.data_systems, self.batch_size, strict=True)
        ]
        draws = compute_total_numb_batch(counts, self.sys_probs)
        draws_per_batch = int(self.batch_size[0]) if self.mixed_systems else 1
        return (draws + draws_per_batch - 1) // draws_per_batch

    def get_epoch_batch_counts(self, world_size: int) -> np.ndarray:
        """Return optimizer workloads for the replicated NumPy data reader."""
        return np.asarray(self.nbatches, dtype=np.float64) / world_size

    def print_summary(self, name: str) -> None:
        print_summary(
            name,
            self.nsystems,
            self.system_dirs,
            self.natoms,
            self.batch_size,
            self.nbatches,
            self.sys_probs,
            [ii.pbc for ii in self.data_systems],
        )


def _format_name_length(name: str, width: int) -> str:
    if len(name) <= width:
        return "{: >{}}".format(name, width)
    else:
        name = name[-(width - 3) :]
        name = "-- " + name
        return name


def print_summary(
    name: str,
    nsystems: int,
    system_dirs: list[str],
    natoms: list[int],
    batch_size: list[int],
    nbatches: list[int],
    sys_probs: list[float],
    pbc: list[bool],
    e_max: list[int] | None = None,
) -> None:
    """Print summary of systems.

    Parameters
    ----------
    name : str
        The name of the system
    nsystems : int
        The number of systems
    system_dirs : list of str
        The directories of the systems
    natoms : list of int
        The number of atoms
    batch_size : list of int
        The batch size
    nbatches : list of int
        The number of batches
    sys_probs : list of float
        The probabilities
    pbc : list of bool
        The periodic boundary conditions
    e_max : list of int, optional
        The maximal number of valid edges per frame for each system.
    """
    # width 65
    sys_width = 42
    log.info(
        f"---Summary of DataSystem: {name.capitalize():13s}-----------------------------------------------"
    )
    log.info("Found %d System(s):", nsystems)
    use_e_max = e_max is not None and len(e_max) == nsystems
    if use_e_max:
        emax_width = max(5, len(str(max(e_max))))
        log.info(
            "%s  %-6s  %-*s  %-6s  %-6s  %-9s  %-3s",
            _format_name_length("system", sys_width),
            "natoms",
            emax_width,
            "e_max",
            "bch_sz",
            "n_bch",
            "prob",
            "pbc",
        )
    else:
        log.info(
            "%s  %-6s  %-6s  %-6s  %-9s  %-3s",
            _format_name_length("system", sys_width),
            "natoms",
            "bch_sz",
            "n_bch",
            "prob",
            "pbc",
        )
    for ii in range(nsystems):
        if use_e_max:
            log.info(
                "%s  %6d  %*d  %6d  %6d  %9.3e  %3s",
                _format_name_length(system_dirs[ii], sys_width),
                natoms[ii],
                emax_width,
                e_max[ii],
                batch_size[ii],
                nbatches[ii],
                sys_probs[ii],
                "T" if pbc[ii] else "F",
            )
        else:
            log.info(
                "%s  %6d  %6d  %6d  %9.3e  %3s",
                _format_name_length(system_dirs[ii], sys_width),
                natoms[ii],
                batch_size[ii],
                nbatches[ii],
                sys_probs[ii],
                "T" if pbc[ii] else "F",
            )
    log.info(
        "--------------------------------------------------------------------------------------"
    )
