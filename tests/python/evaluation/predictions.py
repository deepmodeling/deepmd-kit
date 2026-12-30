# SPDX-License-Identifier: LGPL-3.0-or-later
"""Named model outputs for synthetic evaluation batches."""

from collections.abc import (
    Callable,
)

import numpy as np


def predict_columns(
    outputs: dict[str, np.ndarray], expected: set[str]
) -> Callable[..., dict[str, np.ndarray]]:
    """Check the requested fields before selecting prediction columns."""

    def predict(
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        *,
        output: tuple[str, ...],
        **kwargs: object,
    ) -> dict[str, np.ndarray]:
        assert set(output) == expected
        return {key: outputs[key] for key in output}

    return predict
