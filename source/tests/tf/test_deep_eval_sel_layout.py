# SPDX-License-Identifier: LGPL-3.0-or-later
"""The TF evaluator must reject tensor frames whose selected atoms move."""

import numpy as np
import pytest

from deepmd.tf.infer.deep_eval import DeepEval as DeepEvalTF


def test_same_selected_positions_are_accepted() -> None:
    DeepEvalTF._check_sel_layout(np.array([[0, 1, 1], [0, 2, 1]]), np.array([0]))


def test_all_types_selected_is_accepted() -> None:
    DeepEvalTF._check_sel_layout(np.array([[0, 1, -1], [1, 0, -1]]), np.array([0, 1]))


def test_virtual_atom_swap_is_rejected() -> None:
    with pytest.raises(NotImplementedError, match="selected atoms"):
        DeepEvalTF._check_sel_layout(np.array([[0, -1], [-1, 0]]), np.array([0]))


def test_moved_selected_positions_are_rejected() -> None:
    with pytest.raises(NotImplementedError, match="selected atoms"):
        DeepEvalTF._check_sel_layout(np.array([[0, 1, 1], [1, 0, 1]]), np.array([0]))


def test_swapped_selected_types_are_rejected_when_types_must_match() -> None:
    types = np.array([[0, 1], [1, 0]])
    DeepEvalTF._check_sel_layout(types, np.array([0, 1]))
    with pytest.raises(NotImplementedError, match="selected atoms"):
        DeepEvalTF._check_sel_layout(types, np.array([0, 1]), same_types=True)


def test_same_selected_types_are_accepted_when_types_must_match() -> None:
    DeepEvalTF._check_sel_layout(
        np.array([[0, 2, 1], [0, 3, 1]]), np.array([0, 1]), same_types=True
    )
