# SPDX-License-Identifier: LGPL-3.0-or-later
"""Batch-level composition of independently configured data systems."""

from __future__ import (
    annotations,
)

import logging
from copy import (
    deepcopy,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.data.config import (
    check_type_map_consistency,
)
from deepmd.data.fields import (
    DataBatch,
)
from deepmd.data.sampling import (
    compute_total_numb_batch,
    data_child_seeds,
    get_training_data_size,
    group_probabilities,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Sequence,
    )

    from deepmd.data.fields import (
        DataRequirementItem,
    )

log = logging.getLogger(__name__)


def iter_data_sources(data: Any) -> Iterator[Any]:
    """Visit each native data source of a composed dataset in order."""
    children = getattr(data, "children", None)
    if children is not None:
        for child in children:
            yield from iter_data_sources(child)
    else:
        yield data


def epoch_batch_counts(data: Any, world_size: int) -> np.ndarray:
    """Resolve local workloads while preserving the replicated-reader contract."""
    get_counts = getattr(data, "get_epoch_batch_counts", None)
    if get_counts is not None:
        return get_counts(world_size)
    return np.asarray(data.nbatches, dtype=np.float64) / world_size


class GroupedDataSystem:
    """Select whole batches while preserving every child's batching rules.

    The child owns its within-system probabilities, batching, and I/O. This
    node owns only the probability of selecting that child. Training and
    statistical system indices are separate flattened views: an LMDB is one
    training source but may expose several homogeneous statistical systems.

    Uniform composition selects each native source with weight ``M / n``,
    where ``M`` counts its retained systems and ``n`` is its next batch's
    frame count, or its mean batch size for a persistent fixed-pass stream.
    Each system therefore supplies the same long-run frame share despite
    different native batch sizes. Nominal epoch weights use pass means;
    runtime weights can change as LMDB packing advances.
    """

    def __init__(
        self,
        children: Sequence[Any],
        probabilities: Sequence[float | None],
        *,
        seed: int | None = None,
        uniform: bool = False,
    ) -> None:
        if not children or len(children) != len(probabilities):
            raise ValueError("Data groups require one probability per nonempty child.")
        self.children = tuple(children)
        self._assigned_probabilities = tuple(probabilities)
        self._uniform = uniform
        self._rng = np.random.default_rng(data_child_seeds(seed, 1)[0])
        self._probabilities: np.ndarray | None = None
        self._cdf: np.ndarray | None = None
        self._filter_enabled: tuple[bool, ...] | None = None
        self._remaining = 0
        self._pass_length = 0
        self._align_metadata()

    def _align_metadata(self) -> None:
        """Resolve metadata shared by the native data sources."""
        sources = list(iter_data_sources(self))
        self.type_map = check_type_map_consistency(
            [source.get_type_map() for source in sources]
        )
        self._ntypes = max(source.get_ntypes() for source in sources)
        self.mixed_type = any(source.mixed_type for source in sources)

    @property
    def component_probabilities(self) -> np.ndarray:
        """Return this sampling pass's probabilities over child datasets."""
        if self._probabilities is None:
            self._probabilities = group_probabilities(
                [
                    child.uniform_nominal_mass if self._uniform else sum(child.nbatches)
                    for child in self.children
                ],
                self._assigned_probabilities,
            )
        return self._probabilities

    @property
    def nbatches(self) -> list[int]:
        """Return global batch counts in the flattened training-system view."""
        return [count for child in self.children for count in child.nbatches]

    @property
    def sys_probs(self) -> np.ndarray:
        """Return global probabilities without duplicating child sampling state."""
        return np.concatenate(
            [
                probability * np.asarray(child.sys_probs)
                for child, probability in zip(
                    self.children, self.component_probabilities, strict=True
                )
            ]
        )

    def set_filter_enabled(self, enabled: Sequence[bool]) -> None:
        """Bind the configured frame-filter policy to each child stream."""
        if len(enabled) != len(self.children):
            raise ValueError("Each data group requires one frame-filter policy.")
        self._filter_enabled = tuple(enabled)

    def _batch_context(self, batch: dict[str, Any], child: int) -> dict[str, Any]:
        if self._filter_enabled is None:
            return batch
        return DataBatch(batch, self._filter_enabled[child])

    def _invalidate_sampling(self) -> None:
        self._probabilities = None
        self._cdf = None
        self._remaining = 0

    def _start_pass(self) -> None:
        self._probabilities = None
        probabilities = self.component_probabilities
        self._cdf = np.cumsum(probabilities)
        self._cdf[-1] = 1.0
        self._pass_length = self._reader_pass_length()
        self._remaining = self._pass_length

    @staticmethod
    def _locate(index: int, sizes: Sequence[int]) -> tuple[int, int]:
        if index < 0:
            raise IndexError(f"System index {index} must be non-negative.")
        for child, size in enumerate(sizes):
            if index < size:
                return child, index
            index -= size
        raise IndexError("System index is outside the grouped dataset.")

    def get_batch(self, sys_idx: int | None = None) -> dict[str, Any]:
        """Draw a child batch, or address one flattened training system."""
        if sys_idx is not None:
            child, local = self._locate(
                sys_idx, [source.get_nsystems() for source in self.children]
            )
            return self._batch_context(
                self.children[child].get_batch(sys_idx=local), child
            )
        if self._remaining == 0:
            self._start_pass()
        assert self._cdf is not None
        cdf = self._cdf
        if self._uniform:
            probabilities = group_probabilities(
                [child.uniform_sampling_mass for child in self.children],
                self._assigned_probabilities,
            )
            cdf = np.cumsum(probabilities)
            cdf[-1] = 1.0
        index = int(np.searchsorted(cdf, self._rng.random(), side="right"))
        self._remaining -= 1
        return self._batch_context(self.children[index].get_batch(), index)

    def _sampling_config(self) -> dict[str, Any]:
        return {
            "probabilities": [
                None if value is None else float(value)
                for value in self._assigned_probabilities
            ],
            "uniform": self._uniform,
        }

    def state_dict(self) -> dict[str, Any]:
        """Save this node's selection stream and each child's logical cursor."""
        return {
            "version": 1,
            "config": self._sampling_config(),
            "rng": deepcopy(self._rng.bit_generator.state),
            "remaining": self._remaining,
            "pass_length": self._pass_length,
            "probabilities": (
                self.component_probabilities.tolist() if self._remaining else None
            ),
            "children": [child.state_dict() for child in self.children],
        }

    def _saved_children(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        if state.get("version") != 1:
            raise ValueError("Unsupported grouped-data progress version")
        if state.get("config") != self._sampling_config():
            raise ValueError("Grouped data progress has different sampling settings")
        children = state.get("children")
        if not isinstance(children, list) or len(children) != len(self.children):
            raise ValueError("Grouped data progress has different children")
        return children

    def prepare_initial_epoch(self, state: dict[str, Any]) -> None:
        """Derive initial group probabilities from each child's first pass."""
        children = self._saved_children(state)
        for child, saved in zip(self.children, children, strict=True):
            prepare = getattr(child, "prepare_initial_epoch", None)
            if prepare is not None:
                prepare(saved)
        self._invalidate_sampling()
        self._pass_length = 0

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore the hierarchy without drawing batches or decoding frames."""
        children = self._saved_children(state)
        for key in ("remaining", "pass_length"):
            if type(state.get(key)) is not int or state[key] < 0:
                raise ValueError(f"Grouped data progress {key} must be non-negative")
        if state["remaining"] > state["pass_length"]:
            raise ValueError("Grouped data progress exceeds its pass length")
        probabilities = state.get("probabilities")
        if probabilities is not None:
            probabilities = np.asarray(probabilities, dtype=np.float64)
            if (
                probabilities.shape != (len(self.children),)
                or not np.all(np.isfinite(probabilities))
                or np.any(probabilities < 0)
                or not np.isclose(probabilities.sum(), 1.0, rtol=1e-12, atol=0)
            ):
                raise ValueError("Grouped data progress has invalid probabilities")
        elif state["remaining"]:
            raise ValueError(
                "Grouped data progress is missing active-pass probabilities"
            )
        if "rng" not in state:
            raise ValueError("Grouped data progress is missing its selection RNG")
        rng = np.random.default_rng(0)
        rng.bit_generator.state = state["rng"]
        for child, progress in zip(self.children, children, strict=True):
            child.load_state_dict(progress)
        self._rng = rng
        self._remaining = state["remaining"]
        self._pass_length = state["pass_length"]
        self._probabilities = probabilities
        self._cdf = None if probabilities is None else np.cumsum(probabilities)
        if self._cdf is not None:
            self._cdf[-1] = 1.0

    def _reader_pass_length(self) -> int:
        return compute_total_numb_batch(
            [child.get_batch_pass_length() for child in self.children],
            self.component_probabilities,
        )

    def get_batch_pass_length(self) -> int:
        """Return the local reader-pass length belonging to the current draw."""
        return self._pass_length or self._reader_pass_length()

    def get_epoch_batch_counts(self, world_size: int) -> np.ndarray:
        """Expose local optimizer workloads, including each leaf's sharding."""
        return np.concatenate(
            [epoch_batch_counts(child, world_size) for child in self.children]
        )

    def get_stat_nsystems(self) -> int:
        return sum(_get_stat_nsystems(child) for child in self.children)

    def get_stat_numb_batches(self, sys_idx: int) -> int:
        child, local = self._locate(
            sys_idx, [_get_stat_nsystems(source) for source in self.children]
        )
        return _get_stat_pass_length(self.children[child], local)

    def get_stat_batch(self, sys_idx: int) -> dict[str, Any]:
        child, local = self._locate(
            sys_idx, [_get_stat_nsystems(source) for source in self.children]
        )
        return self._batch_context(_get_stat_batch(self.children[child], local), child)

    def add_data_requirements(self, requirements: list[DataRequirementItem]) -> None:
        for child in self.children:
            child.add_data_requirements(requirements)
        self._invalidate_sampling()

    def use_ragged_batches(self, ragged: bool) -> None:
        for child in self.children:
            configure = getattr(child, "use_ragged_batches", None)
            if configure is not None:
                configure(ragged)
        self._invalidate_sampling()

    def set_frame_transform(self, transform: Any) -> None:
        """Assign each native reader a stable position across nested groups."""
        for_source = getattr(transform, "for_source", None)
        for index, source in enumerate(iter_data_sources(self)):
            configure = getattr(source, "set_frame_transform", None)
            if configure is None:
                raise ValueError("Frame transforms require LMDB data in every group.")
            configure(transform if for_source is None else for_source(index))

    def close(self) -> None:
        for child in self.children:
            close = getattr(child, "close", None)
            if close is not None:
                close()

    def get_nsystems(self) -> int:
        return sum(child.get_nsystems() for child in self.children)

    def get_model_sampling_size(self) -> int:
        """Sum native data sizes without applying within-task batch probabilities."""
        return sum(get_training_data_size(child) for child in self.children)

    def get_ntypes(self) -> int:
        return self._ntypes

    def get_type_map(self) -> list[str]:
        return self.type_map

    def get_nbatches(self) -> list[int]:
        return self.nbatches

    def get_batch_size(self) -> list[int]:
        return [size for child in self.children for size in child.get_batch_size()]

    @property
    def data_systems(self) -> list[Any]:
        return [system for child in self.children for system in child.data_systems]

    @property
    def system_dirs(self) -> list[str]:
        return [path for child in self.children for path in child.system_dirs]

    def print_summary(self, name: str) -> None:
        for index, (child, probability) in enumerate(
            zip(self.children, self.component_probabilities, strict=True)
        ):
            label = f"{name}/group_{index}"
            log.info("%s: batch probability %.6g", label, probability)
            child.print_summary(label)


def _get_stat_nsystems(data: Any) -> int:
    """Return the number of shape-compatible systems used for statistics."""
    get_stat_nsystems = getattr(data, "get_stat_nsystems", None)
    if get_stat_nsystems is not None:
        return int(get_stat_nsystems())
    return int(data.get_nsystems())


def _get_stat_batch(data: Any, sys_idx: int) -> dict[str, Any]:
    """Return one batch from a shape-compatible statistical system."""
    get_stat_batch = getattr(data, "get_stat_batch", None)
    if get_stat_batch is not None:
        return get_stat_batch(sys_idx)
    return data.get_batch(sys_idx=sys_idx)


def _get_stat_pass_length(data: Any, sys_idx: int) -> int:
    """Return the batch count of one pass over a statistical system."""
    get_pass_length = getattr(data, "get_stat_pass_length", None)
    if get_pass_length is not None:
        return int(get_pass_length(sys_idx))
    get_stat_numb_batches = getattr(data, "get_stat_numb_batches", None)
    if get_stat_numb_batches is not None:
        return int(get_stat_numb_batches(sys_idx))
    return int(data.get_nbatches()[sys_idx])
