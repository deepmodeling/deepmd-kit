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
    group_probabilities,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Sequence,
    )
    from fractions import (
        Fraction,
    )

    from deepmd.data.dataset import (
        Dataset,
    )
    from deepmd.data.fields import (
        DataRequirementItem,
        SampledFrameTransform,
    )

log = logging.getLogger(__name__)


def iter_data_sources(data: Any) -> Iterator[Any]:
    """Visit each native data source of a composed dataset in order."""
    if isinstance(data, GroupedDataSystem):
        for child in data.children:
            yield from iter_data_sources(child)
    else:
        yield data


def bind_batches(
    data: Any,
    requirements: list[DataRequirementItem],
    *,
    ragged: bool,
    transform: SampledFrameTransform | None,
) -> bool:
    """Bind fields, frame transforms and layout before planning a sampling pass.

    Each source already owns its group's filter. Transform streams follow
    the expanded source order before any size filtering.
    """
    data.add_data_requirements(requirements)
    for source in iter_data_sources(data):
        if transform is not None:
            install = getattr(source, "set_frame_transform", None)
            if install is None:
                raise ValueError(
                    f"{type(source).__name__} cannot apply the required "
                    f"per-frame transform {type(transform).__name__}."
                )
            install(transform.for_source(source.source_index))
        set_layout = getattr(source, "use_ragged_batches", None)
        if set_layout is not None:
            set_layout(ragged)
    return data.pair_filter_enabled


def _cumulative_probabilities(probabilities: np.ndarray) -> np.ndarray:
    """Close the final positive interval without assigning mass to trailing zeros."""
    cdf = np.cumsum(probabilities)
    cdf /= cdf[-1]
    return cdf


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
        self.owned_dataset: Dataset | None = None
        self.children = tuple(children)
        self._assigned_probabilities = tuple(probabilities)
        self._uniform = uniform
        self._rng = np.random.default_rng(data_child_seeds(seed, 1)[0])
        self._pass_length = 0
        self._align_metadata()
        self._invalidate_sampling()

    def _align_metadata(self) -> None:
        """Resolve metadata shared by the native data sources."""
        sources = list(iter_data_sources(self))
        self.type_map = check_type_map_consistency(
            [source.get_type_map() for source in sources]
        )
        self._ntypes = max(source.get_ntypes() for source in sources)
        self.mixed_type = any(source.mixed_type for source in sources)

    def _planned_probabilities(self) -> tuple[Fraction, ...]:
        """Compute pass probabilities from every child's current consumed position."""
        return group_probabilities(
            [
                child.uniform_nominal_mass if self._uniform else sum(child.nbatches)
                for child in self.children
            ],
            self._assigned_probabilities,
        )

    @property
    def component_probabilities(self) -> np.ndarray:
        """Return the active pass's probabilities, or plan them from current cursors."""
        if self._remaining and self._probabilities is not None:
            return self._probabilities
        return np.asarray(self._planned_probabilities(), dtype=np.float64)

    @property
    def epoch_shares(self) -> tuple[Fraction, ...]:
        """Compose unrounded nominal shares at the start of the schedule."""
        return tuple(
            probability * share
            for child, probability in zip(
                self.children, self._planned_probabilities(), strict=True
            )
            for share in child.epoch_shares
        )

    @property
    def nbatches(self) -> list[int]:
        """Return global batch counts in the flattened training-system view."""
        return [count for child in self.children for count in child.nbatches]

    @property
    def sys_probs(self) -> np.ndarray:
        """Report nominal probabilities in the flattened source order."""
        return np.asarray(self.epoch_shares, dtype=np.float64)

    def _batch_context(self, batch: dict[str, Any], child: int) -> dict[str, Any]:
        """Apply the selected source's policy while retaining its layout and labels."""
        if not self.pair_filter_enabled:
            return batch
        enabled = self.children[child].pair_filter_enabled
        if isinstance(batch, DataBatch):
            if batch.pair_filter_enabled is None:
                batch.pair_filter_enabled = enabled
            return batch
        return DataBatch(batch, enabled)

    def _invalidate_sampling(self) -> None:
        self.pair_filter_enabled = any(
            child.pair_filter_enabled for child in self.children
        )
        self._probabilities: np.ndarray | None = None
        self._cdf: np.ndarray | None = None
        self._remaining = 0

    def _start_pass(self) -> None:
        probabilities = self._planned_probabilities()
        self._probabilities = np.asarray(probabilities, dtype=np.float64)
        self._cdf = _cumulative_probabilities(self._probabilities)
        self._pass_length = self._planned_pass_length(probabilities)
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

    def get_batch(self) -> dict[str, Any]:
        """Draw and consume one batch from a selected child stream."""
        if self._remaining == 0:
            self._start_pass()
        assert self._cdf is not None
        cdf = self._cdf
        if self._uniform:
            masses = np.asarray(
                [child.uniform_sampling_mass for child in self.children],
                dtype=np.float64,
            )
            cdf = _cumulative_probabilities(masses)
        index = int(np.searchsorted(cdf, self._rng.random(), side="right"))
        batch = self.children[index].get_batch()
        self._remaining -= 1
        if self._remaining == 0:
            self._probabilities = None
            self._cdf = None
        return self._batch_context(batch, index)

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
            child.prepare_initial_epoch(saved)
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
            probabilities = np.array(probabilities, dtype=np.float64, copy=True)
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
        self._probabilities = probabilities if self._remaining else None
        self._cdf = (
            None
            if self._probabilities is None
            else _cumulative_probabilities(self._probabilities)
        )

    def _planned_pass_length(
        self, probabilities: tuple[Fraction, ...] | None = None
    ) -> int:
        weights = (
            self._planned_probabilities() if probabilities is None else probabilities
        )
        return compute_total_numb_batch(
            [child.get_batch_pass_length(planned=True) for child in self.children],
            weights,
        )

    def get_batch_pass_length(self, *, planned: bool = False) -> int:
        """Use the consumed pass for filtering or plan from the current child cursors."""
        if planned or not self._pass_length:
            return self._planned_pass_length()
        return self._pass_length

    def get_epoch_batch_counts(self, world_size: int) -> list[int | Fraction]:
        """Expose local optimizer workloads, including each leaf's sharding."""
        return [
            count
            for child in self.children
            for count in child.get_epoch_batch_counts(world_size)
        ]

    def has_eligible_frame(self) -> bool:
        """Check only sources reachable by the group sampler."""
        return any(
            child.has_eligible_frame()
            for child, weight in zip(
                self.children, self.component_probabilities, strict=True
            )
            if weight > 0
        )

    def get_stat_nsystems(self) -> int:
        return sum(child.get_stat_nsystems() for child in self.children)

    def iter_stat_batches(self, sys_idx: int) -> Iterator[dict[str, Any]]:
        """Forward one child's population with its configured filter."""
        child, local = self._locate(
            sys_idx, [source.get_stat_nsystems() for source in self.children]
        )
        for batch in self.children[child].iter_stat_batches(local):
            yield self._batch_context(batch, child)

    def add_data_requirements(self, requirements: list[DataRequirementItem]) -> None:
        for child in self.children:
            child.add_data_requirements(requirements)
        self.pair_filter_enabled = any(
            child.pair_filter_enabled for child in self.children
        )

    def close(self) -> None:
        for child in self.children:
            close = getattr(child, "close", None)
            if close is not None:
                close()
        if self.owned_dataset is not None:
            self.owned_dataset.close()

    def get_model_sampling_size(self) -> int:
        """Sum native data sizes without applying within-task batch probabilities."""
        return sum(child.get_model_sampling_size() for child in self.children)

    def get_ntypes(self) -> int:
        return self._ntypes

    def get_type_map(self) -> list[str]:
        return self.type_map

    @property
    def data_systems(self) -> list[Any]:
        return [system for child in self.children for system in child.data_systems]

    def print_summary(self, name: str) -> None:
        for index, (child, probability) in enumerate(
            zip(self.children, self.component_probabilities, strict=True)
        ):
            label = f"{name}/group_{index}"
            log.info("%s: batch probability %.6g", label, probability)
            child.print_summary(label)
