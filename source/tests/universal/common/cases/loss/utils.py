# SPDX-License-Identifier: LGPL-3.0-or-later

import numpy as np

from .....seed import (
    GLOBAL_SEED,
)


def _huber(error: np.ndarray, delta: float) -> np.ndarray:
    magnitude = np.abs(error)
    quadratic = np.minimum(magnitude, delta)
    return 0.5 * quadratic**2 + delta * (magnitude - quadratic)


class LossTestCase:
    """Check required labels and the weighted objective at the starting rate."""

    def test_forward(self) -> None:
        requirements = self.module.label_requirement
        weights = self.key_to_pref_map
        assert sorted(item.key for item in requirements) == sorted(
            key for key, weight in weights.items() if weight > 0
        )
        nframes, natoms = 2, 5
        rng = np.random.default_rng(GLOBAL_SEED)
        labels = {}
        predictions = {}
        prediction_keys = {"atom_ener": "atom_energy"}
        if "tensor_name" in self.inputs:
            name = self.inputs["tensor_name"]
            prediction_keys.update({f"atom_{name}": name, name: f"global_{name}"})

        expected = 0.0
        for item in requirements:
            shape = (
                (nframes, natoms, item.ndof) if item.atomic else (nframes, item.ndof)
            )
            target, prediction = rng.random((2, *shape))
            # The data loader normalizes the atomic_ prefix to atom_.
            key = item.key.replace("atomic_", "atom_")
            labels[key] = self.convert_from_numpy(target)
            labels[f"find_{key}"] = self.convert_from_numpy(np.asarray(1.0))
            predictions[prediction_keys.get(key, key)] = self.convert_from_numpy(
                prediction
            )
            expected += weights[item.key] * self._term(key, prediction - target, natoms)
        if "force_mag" in predictions:
            predictions["mask_mag"] = self.convert_from_numpy(
                np.ones((nframes, natoms, 1), dtype=bool)
            )

        rate = self.inputs.get("starter_learning_rate", 1.0)
        loss, _ = self.module(rate, natoms, predictions, labels)
        assert expected > 0
        np.testing.assert_allclose(self.convert_to_numpy(loss), expected, rtol=1e-6)

    def _term(self, key: str, error: np.ndarray, natoms: int) -> float:
        if "out_std" in self.inputs:
            # Property smooth L1 sums standardized per-atom errors over all tasks.
            return _huber(error / natoms / self.inputs["out_std"], 1.0).sum()
        norm = natoms if key in ("energy", "virial") else 1
        if self.inputs.get("use_huber"):
            return _huber(error / norm, 0.01).mean()
        return np.square(error).mean() / norm
