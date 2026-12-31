# SPDX-License-Identifier: LGPL-3.0-or-later
"""Sampling finite streams with precomputed pair margins."""

import unittest
from collections.abc import (
    Iterator,
)

import numpy as np

from deepmd.data.samples import (
    make_stat_input,
)


class _StatDataSystem:
    """A finite stream of one-frame batches for each system.

    Frame ``k`` of a system is tagged by ``coord == k`` and carries the listed
    pair margin, so a test reads off which frames were kept.
    """

    def __init__(self, margins: list[list[float]], derived: bool = True) -> None:
        self.margins = margins
        self.derived = derived
        self.cursor = [0] * len(margins)

    def get_stat_nsystems(self) -> int:
        return len(self.margins)

    def iter_stat_batches(
        self, sys_idx: int, *, include_undeclared: bool = True
    ) -> Iterator[dict]:
        for frame, margin in enumerate(self.margins[sys_idx]):
            self.cursor[sys_idx] += 1
            yield {
                "coord": np.full((1, 6), float(frame)),
                "type": np.zeros((1, 2), dtype=np.int32),
                "natoms_vec": np.array([2, 2, 2]),
                "pair_margin": np.array([[margin]]),
                "find_pair_margin": float(self.derived),
            }


class TestStatisticsFilter(unittest.TestCase):
    """`make_stat_input` packs the frames whose pairs clear their window."""

    def test_scan_replaces_filtered_batches(self) -> None:
        data = _StatDataSystem([[0.2, 0.3, 1.5, 0.1, 1.2], [0.1, 0.2, 0.3]])
        packed = make_stat_input(data, nbatches=2, filter_enabled=True)
        # The second system contributes no valid frames.
        self.assertEqual(len(packed), 1)
        np.testing.assert_array_equal(packed[0]["coord"][:, 0], [2.0, 4.0])
        np.testing.assert_array_equal(packed[0]["pair_margin"][:, 0], [1.5, 1.2])
        self.assertEqual(data.cursor, [5, 3])

    def test_scan_stops_at_the_requested_batches(self) -> None:
        data = _StatDataSystem([[1.5, 0.2, 1.2, 1.4]])
        packed = make_stat_input(data, nbatches=2, filter_enabled=True)
        np.testing.assert_array_equal(packed[0]["coord"][:, 0], [0.0, 2.0])
        self.assertEqual(data.cursor, [3])

    def test_disabled_filter_takes_the_next_batches(self) -> None:
        data = _StatDataSystem([[0.2, 0.3, 1.5], [0.1, 0.2]])
        packed = make_stat_input(data, nbatches=3)
        np.testing.assert_array_equal(packed[0]["coord"][:, 0], [0.0, 1.0, 2.0])
        np.testing.assert_array_equal(packed[1]["coord"][:, 0], [0.0, 1.0])

        repeated = make_stat_input(data, nbatches=3)
        for first, second in zip(packed, repeated, strict=True):
            np.testing.assert_array_equal(first["coord"], second["coord"])
        self.assertEqual(data.cursor, [6, 4])

    def test_one_pass_reads_each_system_to_exhaustion(self) -> None:
        data = _StatDataSystem([[1.0] * 2, [1.0] * 5])
        packed = make_stat_input(data, nbatches=0, one_pass=True)
        np.testing.assert_array_equal(packed[0]["coord"][:, 0], [0.0, 1.0])
        np.testing.assert_array_equal(packed[1]["coord"][:, 0], [0, 1, 2, 3, 4])
        self.assertEqual(data.cursor, [2, 5])

    def test_dataset_without_valid_frames_is_reported(self) -> None:
        data = _StatDataSystem([[0.2, 0.3], [0.1]])
        with self.assertRaisesRegex(RuntimeError, "minimum pair distance filter"):
            make_stat_input(data, nbatches=2, filter_enabled=True)

    def test_underived_distance_is_refused(self) -> None:
        data = _StatDataSystem([[1.5, 1.2]], derived=False)
        with self.assertRaisesRegex(RuntimeError, "did not derive"):
            make_stat_input(data, nbatches=1, filter_enabled=True)
