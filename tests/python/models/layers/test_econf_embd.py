# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

from deepmd.dpmodel.elements.configuration import (
    electronic_configuration_embedding,
    normalized_electronic_configuration_embedding,
    orbital_populations,
)


class TestEConfEmbd(unittest.TestCase):
    def test_fe(self) -> None:
        res = orbital_populations("Fe")
        expected_res = {
            (1, "s"): [2],
            (2, "s"): [2],
            (2, "p"): [2, 2, 2],
            (3, "s"): [2],
            (3, "p"): [2, 2, 2],
            (3, "d"): [2, 1, 1, 1, 1],
            (4, "s"): [2],
            (4, "p"): [0, 0, 0],
            (4, "d"): [0, 0, 0, 0, 0],
            (4, "f"): [0, 0, 0, 0, 0, 0, 0],
            (5, "s"): [0],
            (5, "p"): [0, 0, 0],
            (5, "d"): [0, 0, 0, 0, 0],
            (5, "f"): [0, 0, 0, 0, 0, 0, 0],
            (6, "s"): [0],
            (6, "p"): [0, 0, 0],
            (6, "d"): [0, 0, 0, 0, 0],
            (7, "s"): [0],
            (7, "p"): [0, 0, 0],
        }
        self.assertDictEqual({kk: list(vv) for kk, vv in res.items()}, expected_res)

        # Four singly occupied 3d orbitals precede the filled 4s orbital.
        spin = [1, 1] * 10 + [-1, 1] * 4 + [1, 1] + [-1, -1] * 44
        self.assertEqual(list(electronic_configuration_embedding["Fe"]), spin)
        self.assertEqual(
            list(normalized_electronic_configuration_embedding["Fe"]),
            [value / len(spin) ** 0.5 for value in spin],
        )
