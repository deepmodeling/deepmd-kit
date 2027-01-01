# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

from deepmd.dpmodel.elements.type_map import (
    map_atom_exclude_types,
    map_pair_exclude_types,
    transfer_rows_and_has_new_types,
)


class TestTypeIndexMap(unittest.TestCase):
    def test_transfer_rows_and_new_types(self) -> None:
        for elements, expected in (
            (["O", "H", "C"], ([0, 1, 2], False)),
            (["C", "O", "H"], ([2, 0, 1], False)),
            (["C", "O"], ([2, 0], False)),
            (["N", "C", "Si", "O", "H"], ([-5, 2, -3, 0, 1], True)),
        ):
            with self.subTest(elements=elements):
                self.assertEqual(
                    transfer_rows_and_has_new_types(["O", "H", "C"], elements), expected
                )

    def test_map_exclude_types(self) -> None:
        # [O, H, C] -> [C, O] drops H. Pair order and self-pairs survive.
        shrink = [2, 0]
        self.assertEqual(map_atom_exclude_types([0, 1, 2], shrink), [1, 0])
        self.assertEqual(
            map_pair_exclude_types([(1, 0), (2, 1), (0, 2), (2, 2)], shrink),
            [(1, 0), (0, 0)],
        )
        expand = [1, -2, 0]
        self.assertEqual(map_atom_exclude_types([0, 1], expand), [2, 0])
        self.assertEqual(
            map_pair_exclude_types([(0, 1), (0, 0)], expand), [(2, 0), (2, 2)]
        )
