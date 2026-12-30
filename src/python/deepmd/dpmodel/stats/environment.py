# SPDX-License-Identifier: LGPL-3.0-or-later
import logging
from abc import (
    ABC,
    abstractmethod,
)
from collections import (
    defaultdict,
)
from collections.abc import (
    Callable,
    Iterator,
)

import numpy as np

from deepmd.data.paths import (
    DPPath,
)
from deepmd.data.stat_file import (
    load_required_items,
    save_items,
)

log = logging.getLogger(__name__)


class StatItem:
    """A class to store the statistics of the environment matrix.

    Parameters
    ----------
    number : float
        The total size of given array.
    sum : float
        The sum value of the matrix.
    squared_sum : float
        The sum squared value of the matrix.
    """

    def __init__(
        self, number: float = 0, sum: float = 0, squared_sum: float = 0
    ) -> None:
        self.number = number
        self.sum = sum
        self.squared_sum = squared_sum

    def __add__(self, other: "StatItem") -> "StatItem":
        return StatItem(
            number=self.number + other.number,
            sum=self.sum + other.sum,
            squared_sum=self.squared_sum + other.squared_sum,
        )

    def __mul__(self, scalar: float) -> "StatItem":
        return StatItem(
            number=self.number * scalar,
            sum=self.sum * scalar,
            squared_sum=self.squared_sum * scalar,
        )

    def compute_avg(self, default: float = 0) -> float:
        """Compute the average of the environment matrix.

        Parameters
        ----------
        default : float, optional
            The default value of the average, by default 0.

        Returns
        -------
        float
            The average of the environment matrix.
        """
        if self.number == 0:
            return default
        return self.sum / self.number

    def compute_std(self, default: float = 1e-1, protection: float = 1e-2) -> float:
        """Compute the standard deviation of the environment matrix.

        Parameters
        ----------
        default : float, optional
            The default value of the standard deviation, by default 1e-1.
        protection : float, optional
            The protection value for the standard deviation, by default 1e-2.

        Returns
        -------
        float
            The standard deviation of the environment matrix.
        """
        if self.number == 0:
            return default
        val = np.sqrt(
            np.clip(
                self.squared_sum / self.number
                - np.multiply(self.sum / self.number, self.sum / self.number),
                a_min=0,
                a_max=None,
            )
        )
        if np.abs(val) < protection:
            val = protection
        return val


class EnvMatStat(ABC):
    """A base class to store and calculate the statistics of the environment matrix."""

    def __init__(self) -> None:
        super().__init__()
        self.stats = defaultdict(StatItem)

    def compute_stats(
        self, data: list[dict[str, np.ndarray]], *, center_type: int | None = None
    ) -> None:
        """Estimate all moments or replace just one center type's moments."""
        if self.stats and center_type is None:
            raise ValueError("The statistics have already been computed.")
        moments = defaultdict(StatItem)
        for sample in self.iter(data, center_type=center_type):
            for key, item in sample.items():
                moments[key] += item
        if not moments:
            raise ValueError("Environment statistics require at least one sample.")
        self.stats.update(moments)

    @abstractmethod
    def iter(
        self, data: list[dict[str, np.ndarray]], *, center_type: int | None = None
    ) -> Iterator[dict[str, StatItem]]:
        """Yield moments for the requested centers in each sample."""

    @abstractmethod
    def get_stat_keys(self, center_type: int | None = None) -> list[str]:
        """Get the dataset names for one center type or all types."""

    def save_stats(self, path: DPPath, *, center_type: int | None = None) -> None:
        """Save the raw moments of the requested centers."""
        if not self.stats:
            raise ValueError("The statistics have not been computed.")
        items = {}
        for key in self.get_stat_keys(center_type):
            item = self.stats[key]
            items[key] = np.array([item.number, item.sum, item.squared_sum])
        save_items(path, items)

    def load_stats(self, path: DPPath) -> bool:
        """Restore a complete group of environment statistics if available."""
        if self.stats:
            raise ValueError("The statistics have already been computed.")
        items = load_required_items(path, self.get_stat_keys())
        if items is None:
            return False
        self.stats.update({key: StatItem(*values) for key, values in items.items()})
        return True

    def load_or_compute_stats(
        self,
        data: (Callable[[], list[dict[str, np.ndarray]]] | list[dict[str, np.ndarray]]),
        path: DPPath | None = None,
    ) -> None:
        """Restore environment moments or estimate them from the supplied sample.

        A complete group may contain empty rows for a query type. Recompute
        those rows together and retain the cached moments of the atom types.
        In read mode the computed rows remain in memory.

        Parameters
        ----------
        data : Callable or list[dict[str, np.ndarray]]
            The environment-matrix data or a lazy callable that returns it.
        path : DPPath
            The path to load the statistics of the environment matrix.

        Raises
        ------
        FileNotFoundError
            If a read-only cache is missing its statistics group or any
            required dataset.
        """
        center_type = None
        if path is not None and self.load_stats(path):
            log.info(f"Load stats from {path}.")
            # Absent elements legitimately have zero samples. Query centers
            # need observations for every component of their normalization.
            center_type = getattr(data, "query_type", None)
            if not isinstance(center_type, int) or all(
                0 < self.stats[key].number < np.inf
                for key in self.get_stat_keys(center_type)
            ):
                return

        sampled = data() if callable(data) else data
        self.compute_stats(sampled, center_type=center_type)
        if path is None:
            return
        if getattr(path, "mode", None) == "r":
            log.warning(
                "Query statistics for type %d were recomputed in memory because "
                "the statistics cache %s is read-only.",
                center_type,
                path,
            )
            return
        self.save_stats(path, center_type=center_type)
        log.info(f"Save stats to {path}.")

    def get_avg(self, default: float = 0) -> dict[str, float]:
        """Get the average of the environment matrix.

        Parameters
        ----------
        default : float, optional
            The default value of the average, by default 0.

        Returns
        -------
        dict[str, float]
            The average of the environment matrix.
        """
        return {kk: vv.compute_avg(default=default) for kk, vv in self.stats.items()}

    def get_std(
        self, default: float = 1e-1, protection: float = 1e-2
    ) -> dict[str, float]:
        """Get the standard deviation of the environment matrix.

        Parameters
        ----------
        default : float, optional
            The default value of the standard deviation, by default 1e-1.
        protection : float, optional
            The protection value for the standard deviation, by default 1e-2.

        Returns
        -------
        dict[str, float]
            The standard deviation of the environment matrix.
        """
        return {
            kk: vv.compute_std(default=default, protection=protection)
            for kk, vv in self.stats.items()
        }
