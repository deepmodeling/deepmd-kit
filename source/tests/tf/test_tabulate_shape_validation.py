# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np

from deepmd.tf.env import (
    op_module,
    tf,
)


class TestTabulateShapeValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.table = tf.constant(np.zeros((2, 12)), dtype=tf.float64)
        self.table_info = tf.constant([0, 1, 2, 1, 1, -1], dtype=tf.float64)
        self.em_x = tf.constant([[0.25, 0.5, 0.75]], dtype=tf.float64)
        self.em = tf.constant(np.zeros((1, 3, 4)), dtype=tf.float64)

    def test_rejects_short_two_embed(self) -> None:
        descriptor = op_module.tabulate_fusion_se_atten(
            self.table,
            self.table_info,
            self.em_x,
            self.em,
            tf.constant([[1.0]], dtype=tf.float64),
            last_layer_size=2,
            is_sorted=True,
        )
        with (
            self.assertRaisesRegex(
                tf.errors.InvalidArgumentError, "two_embed must be rank 2"
            ),
            tf.Session() as sess,
        ):
            sess.run(descriptor)

    def test_accepts_flattened_em_x_layout(self) -> None:
        descriptor = op_module.tabulate_fusion_se_a(
            self.table,
            self.table_info,
            tf.reshape(self.em_x, [-1, 1]),
            self.em,
            last_layer_size=2,
        )
        with tf.Session() as sess:
            self.assertEqual(sess.run(descriptor).shape, (1, 4, 2))

    def test_rejects_mismatched_em_x(self) -> None:
        descriptor = op_module.tabulate_fusion_se_a(
            self.table,
            self.table_info,
            self.em_x[:, :2],
            self.em,
            last_layer_size=2,
        )
        with (
            self.assertRaisesRegex(
                tf.errors.InvalidArgumentError, "em_x must be rank 2"
            ),
            tf.Session() as sess,
        ):
            sess.run(descriptor)

    def test_rejects_zero_neighbors_for_nonempty_atoms(self) -> None:
        empty_em_x = tf.zeros((1, 0), dtype=tf.float64)
        empty_em = tf.zeros((1, 0, 4), dtype=tf.float64)
        descriptor = op_module.tabulate_fusion_se_a(
            self.table,
            self.table_info,
            empty_em_x,
            empty_em,
            last_layer_size=2,
        )
        gradients = op_module.tabulate_fusion_se_a_grad(
            self.table,
            self.table_info,
            empty_em_x,
            empty_em,
            tf.zeros((1, 4, 2), dtype=tf.float64),
            tf.zeros((1, 4, 2), dtype=tf.float64),
        )
        for operation in (descriptor, gradients):
            with (
                self.subTest(operation=operation),
                self.assertRaisesRegex(
                    tf.errors.InvalidArgumentError, "at least one neighbor"
                ),
                tf.Session() as sess,
            ):
                sess.run(operation)

    def test_rejects_mismatched_gradient_shape(self) -> None:
        gradients = op_module.tabulate_fusion_se_a_grad(
            self.table,
            self.table_info,
            self.em_x,
            self.em,
            tf.zeros((1, 4, 1), dtype=tf.float64),
            tf.zeros((1, 4, 2), dtype=tf.float64),
        )
        with (
            self.assertRaisesRegex(
                tf.errors.InvalidArgumentError, "dy has an unexpected shape"
            ),
            tf.Session() as sess,
        ):
            sess.run(gradients)

    def test_rejects_short_table_info(self) -> None:
        descriptor = op_module.tabulate_fusion_se_a(
            self.table,
            self.table_info[:4],
            self.em_x,
            self.em,
            last_layer_size=2,
        )
        with (
            self.assertRaisesRegex(
                tf.errors.InvalidArgumentError, "table_info must contain"
            ),
            tf.Session() as sess,
        ):
            sess.run(descriptor)

    def test_rejects_short_table(self) -> None:
        descriptor = op_module.tabulate_fusion_se_a(
            self.table[:, :-1],
            self.table_info,
            self.em_x,
            self.em,
            last_layer_size=2,
        )
        with (
            self.assertRaisesRegex(
                tf.errors.InvalidArgumentError, "table does not contain enough"
            ),
            tf.Session() as sess,
        ):
            sess.run(descriptor)

    def _assert_table_row_boundary(
        self,
        table_info: list[float],
        em_x_values: list[float],
        short_rows: int,
        required_rows: int,
    ) -> None:
        info = tf.constant(table_info, dtype=tf.float64)
        em_x = tf.constant([em_x_values], dtype=tf.float64)
        em = tf.zeros((1, len(em_x_values), 4), dtype=tf.float64)
        short_descriptor = op_module.tabulate_fusion_se_a(
            tf.zeros((short_rows, 12), dtype=tf.float64),
            info,
            em_x,
            em,
            last_layer_size=2,
        )
        with (
            self.assertRaisesRegex(
                tf.errors.InvalidArgumentError, "table does not contain enough"
            ),
            tf.Session() as sess,
        ):
            sess.run(short_descriptor)

        descriptor = op_module.tabulate_fusion_se_a(
            tf.zeros((required_rows, 12), dtype=tf.float64),
            info,
            em_x,
            em,
            last_layer_size=2,
        )
        with tf.Session() as sess:
            self.assertEqual(sess.run(descriptor).shape, (1, 4, 2))

    def test_fractional_regions_require_every_reachable_row(self) -> None:
        self._assert_table_row_boundary(
            [0, 1.2, 2.4, 1, 1, -1], [2.4, 3.0], short_rows=2, required_rows=3
        )

    def test_max_equal_to_upper_requires_high_tail_row(self) -> None:
        self._assert_table_row_boundary(
            [0, 1, 1, 1, 1, -1], [1.0, 2.0], short_rows=1, required_rows=2
        )

    def test_se_t_forward_enforces_symmetric_table_and_shapes(self) -> None:
        info = tf.constant([0.0, 1.0, 2.0, 0.5, 0.5, -1.0], dtype=tf.float64)
        em_x = tf.constant([[0.25, 0.5]], dtype=tf.float64)
        em = tf.zeros((1, 1, 2), dtype=tf.float64)
        short_table_op = op_module.tabulate_fusion_se_t(
            tf.zeros((7, 12), dtype=tf.float64), info, em_x, em, last_layer_size=2
        )
        with (
            self.assertRaisesRegex(
                tf.errors.InvalidArgumentError, "table does not contain enough"
            ),
            tf.Session() as sess,
        ):
            sess.run(short_table_op)

        short_em_x_op = op_module.tabulate_fusion_se_t(
            tf.zeros((8, 12), dtype=tf.float64),
            info,
            em_x[:, :1],
            em,
            last_layer_size=2,
        )
        with (
            self.assertRaisesRegex(
                tf.errors.InvalidArgumentError, "em_x must be rank 2"
            ),
            tf.Session() as sess,
        ):
            sess.run(short_em_x_op)

        valid_op = op_module.tabulate_fusion_se_t(
            tf.zeros((8, 12), dtype=tf.float64), info, em_x, em, last_layer_size=2
        )
        with tf.Session() as sess:
            self.assertEqual(sess.run(valid_op).shape, (1, 2))

    def test_se_r_forward_rejects_short_table_and_bad_em_rank(self) -> None:
        em_r = tf.zeros((1, 2), dtype=tf.float64)
        short_table_op = op_module.tabulate_fusion_se_r(
            self.table[:, :-1], self.table_info, em_r, last_layer_size=2
        )
        with (
            self.assertRaisesRegex(
                tf.errors.InvalidArgumentError, "table does not contain enough"
            ),
            tf.Session() as sess,
        ):
            sess.run(short_table_op)

        bad_rank_op = op_module.tabulate_fusion_se_r(
            self.table,
            self.table_info,
            tf.zeros((1, 2, 1), dtype=tf.float64),
            last_layer_size=2,
        )
        with (
            self.assertRaisesRegex(tf.errors.InvalidArgumentError, "em must be rank 2"),
            tf.Session() as sess,
        ):
            sess.run(bad_rank_op)


if __name__ == "__main__":
    unittest.main()
