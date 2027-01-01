# SPDX-License-Identifier: LGPL-3.0-or-later
"""Spin inputs and automatic batching with fixed virtual-spin weights."""

from unittest.mock import (
    patch,
)

import numpy as np
import pytest

from deepmd.infer import (
    DeepEval,
)

from ...cases.data.water import (
    six_atom_inputs,
    six_atom_spins,
)
from ...cases.deployment.generators.gen_common import (
    read_weights,
)
from ...cases.paths import (
    DEPLOYMENT_INPUTS,
)

WEIGHTS = DEPLOYMENT_INPUTS / "deeppot_dpa_spin.json"
COORD, BOX, ATOM_TYPES = six_atom_inputs()
SPIN = six_atom_spins()


def test_spin_is_forwarded_and_sliced_by_auto_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A flattened multi-frame spin input must follow coordinate batching."""
    coords = np.concatenate([COORD, COORD])
    boxes = np.concatenate([BOX, BOX])
    spins = np.concatenate([SPIN, 2.0 * SPIN])

    monkeypatch.setenv("DP_INFER_BATCH_SIZE", str(len(ATOM_TYPES)))
    with (
        DeepEval(read_weights(WEIGHTS)) as batched_eval,
        patch.object(
            batched_eval.session, "_eval_model", wraps=batched_eval.session._eval_model
        ) as evaluate,
    ):
        actual = batched_eval.eval(coords, boxes, ATOM_TYPES, spin=spins)
    assert [len(call.args[0]) for call in evaluate.call_args_list] == [1, 1]

    with DeepEval(read_weights(WEIGHTS), auto_batch_size=False) as separate:
        assert separate.use_spin == batched_eval.use_spin
        expected_by_frame = [
            separate.eval(COORD, BOX, ATOM_TYPES, spin=frame_spin)
            for frame_spin in (SPIN, 2.0 * SPIN)
        ]
    expected = tuple(
        np.concatenate([frame_result[index] for frame_result in expected_by_frame])
        for index in range(len(actual))
    )

    assert len(actual) == 5  # energy, force, virial, magnetic force, magnetic mask
    for actual_value, expected_value in zip(actual, expected, strict=True):
        np.testing.assert_allclose(actual_value, expected_value, equal_nan=False)
    assert not np.isnan(actual[-1]).any()
    # Distinct spin vectors must reach the model instead of being ignored.
    assert actual[0][0, 0] != pytest.approx(actual[0][1, 0])


def test_spin_model_requires_spin_input() -> None:
    """Report the missing model input at the evaluator boundary."""
    with (
        DeepEval(read_weights(WEIGHTS), auto_batch_size=False) as evaluator,
        pytest.raises(ValueError, match="spin must be provided"),
    ):
        evaluator.eval(COORD, BOX, ATOM_TYPES)
