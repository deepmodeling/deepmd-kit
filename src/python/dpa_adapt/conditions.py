# SPDX-License-Identifier: LGPL-3.0-or-later
"""Condition manager for scalar condition inputs (e.g. temperature, pressure)."""

import pickle

import numpy as np

from deepmd.dpmodel.precision import (
    is_real_dtype,
)


class DPAConditionError(Exception):
    """Raised when conditions are missing, mismatched, or used before fit."""


def check_condition_values(values: np.ndarray, name: str) -> None:
    """Require observed scalar conditions before scaling or regression."""
    if not is_real_dtype(values.dtype) or not np.isfinite(values).all():
        raise DPAConditionError(f"Expected finite real values for {name}.")


class ConditionManager:
    """Standardize one scalar array per condition with one value per frame.

    Output columns follow the sorted keys recorded by ``fit()``. Saving and
    loading the manager preserves this order and each column's scale.
    """

    def __init__(self) -> None:
        self._scalers = None
        self._keys = None

    @staticmethod
    def _columns(
        conditions: dict[str, np.ndarray], keys: list[str]
    ) -> dict[str, np.ndarray]:
        """Preserve the frame axis and the fitted order of scalar inputs."""
        if not keys:
            raise DPAConditionError("At least one condition is required.")
        columns = {}
        frames = None
        for key in keys:
            if key not in conditions:
                raise DPAConditionError(
                    f"Condition key {key!r} is missing from transform()."
                )
            values = np.asarray(conditions[key])
            if (
                values.ndim not in (1, 2)
                or not values.size
                or (values.ndim == 2 and values.shape[1] != 1)
                or (frames is not None and len(values) != frames)
            ):
                raise DPAConditionError(
                    f"Expected {key!r} as one scalar per frame with "
                    f"{frames or 'a common number of'} rows, got {values.shape}."
                )
            frames = len(values)
            check_condition_values(values, key)
            columns[key] = values.reshape(frames, 1)
        return columns

    def fit(self, conditions: dict[str, np.ndarray]) -> None:
        from sklearn.preprocessing import (
            StandardScaler,
        )

        keys = sorted(conditions)
        self._scalers = {
            key: StandardScaler().fit(values)
            for key, values in self._columns(conditions, keys).items()
        }
        self._keys = keys

    def transform(self, conditions: dict[str, np.ndarray]) -> np.ndarray:
        if self._scalers is None:
            raise DPAConditionError("ConditionManager.transform() called before fit().")
        return np.hstack(
            [
                self._scalers[key].transform(values)
                for key, values in self._columns(conditions, self._keys).items()
            ]
        )

    def fit_transform(self, conditions: dict[str, np.ndarray]) -> np.ndarray:
        self.fit(conditions)
        return self.transform(conditions)

    def save(self, path: str) -> None:
        from deepmd.files import (
            staged_file_path,
        )

        with staged_file_path(path) as staged, open(staged, "wb") as f:
            pickle.dump({"scalers": self._scalers, "keys": self._keys}, f)

    @classmethod
    def load(cls, path: str) -> "ConditionManager":
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls()
        obj._scalers = data["scalers"]
        obj._keys = data["keys"]
        return obj
