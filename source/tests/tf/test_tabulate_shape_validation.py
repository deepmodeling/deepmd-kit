# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np

from deepmd.tf.env import (
    op_module,
    tf,
)
from deepmd.utils.tabulate import (
    BaseTabulate,
)


class _TfDummyTabulate(BaseTabulate):
    """Minimal concrete BaseTabulate for TF producer-to-op numerical tests."""

    def __init__(
        self,
        descrpt_type: str,
        lower: float,
        upper: float,
        data_type: type = np.float64,
    ) -> None:
        super().__init__(descrpt=None, neuron=[2], type_one_side=True, exclude_types=[])
        self.descrpt_type = descrpt_type
        self.ntypes = 1
        self.sel_a = [1]
        self.table_size = 1
        self.data_type = data_type
        self.last_layer_size = 2
        self._lower_bound = lower
        self._upper_bound = upper

    def _get_env_mat_range(self, min_nbor_dist: float) -> tuple[np.ndarray, np.ndarray]:
        return np.array([self._lower_bound], dtype=np.float64), np.array(
            [self._upper_bound], dtype=np.float64
        )

    @staticmethod
    def eval_embedding(xx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(xx, dtype=np.float64)
        t = np.tanh(0.3 * x)
        sech2 = 1.0 - t * t
        vals = np.stack([x, t + 0.1 * x], axis=-1)
        d1 = np.stack([np.ones_like(x), 0.3 * sech2 + 0.1], axis=-1)
        d2 = np.stack([np.zeros_like(x), -0.18 * t * sech2], axis=-1)
        return vals, d1, d2

    def _make_data(
        self, xx: np.ndarray, idx: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        vals, d1, d2 = self.eval_embedding(xx)
        return (
            vals.astype(self.data_type, copy=True),
            d1.astype(self.data_type, copy=True),
            d2.astype(self.data_type, copy=True),
        )

    def _get_descrpt_type(self) -> str:
        return self.descrpt_type

    def _get_layer_size(self) -> int:
        return 1

    def _get_bias(self) -> dict:
        return {}

    def _get_matrix(self) -> dict:
        return {}

    def _convert_numpy_to_tensor(self) -> None:
        self._convert_numpy_float_to_int()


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

    def test_producer_to_tf_op_boundary_accuracy(self) -> None:
        """Tables from BaseTabulate.build must match analytically across boundaries."""
        cases = [
            ("A", 0.0, 1.0, 5.0, 0.01, np.float64),
            ("A", 0.0, 1.0, 5.0, 0.001, np.float32),
            ("A", 0.0, 1.0, 1.0, 0.001, np.float32),
            ("A", 0.0, 1.0, 1.0, 0.01, np.float64),
            ("R", 0.0, 1.0, 5.0, 0.01, np.float64),
            ("R", 0.0, 1.0, 5.0, 0.001, np.float32),
            ("T", -2.0, 2.0, 5.0, 0.1, np.float64),
            ("T", -2.0, 2.0, 5.0, 0.001, np.float32),
        ]
        for descrpt_type, lower, upper, extrapolate, stride0, dtype in cases:
            stride1 = 10.0 * stride0
            symmetric = descrpt_type == "T"
            tf_dtype = tf.float32 if dtype is np.float32 else tf.float64
            fp = np.dtype(dtype).type
            tab = _TfDummyTabulate(descrpt_type, lower, upper, dtype)
            lowers, uppers = tab.build(
                min_nbor_dist=0.5,
                extrapolate=extrapolate,
                stride0=stride0,
                stride1=stride1,
            )
            self.assertGreater(tab.stride0, 0.0)
            self.assertGreater(tab.stride1, 0.0)
            net = next(iter(tab.data))
            max_bound = float(uppers[net] * extrapolate)
            min_bound = -max_bound if symmetric else float(lowers[net])
            probes = [
                min_bound - 0.3,
                lower + 0.35 * stride0,
                upper - 0.5 * stride0,
                float(np.nextafter(fp(upper), fp(lower), dtype=fp)),
                upper,
                max_bound,
                max_bound + 0.4,
            ]
            if symmetric:
                probes.extend(
                    [
                        lower - 0.35 * stride1,
                        float(np.nextafter(fp(lower), fp(min_bound), dtype=fp)),
                        lower,
                    ]
                )
            if max_bound > upper:
                probes.extend([upper + 0.35 * stride1, max_bound - 0.35 * stride1])
            xs = np.array(probes, dtype=dtype)
            v, _, _ = _TfDummyTabulate.eval_embedding(xs)
            v_min, d_min, _ = _TfDummyTabulate.eval_embedding(np.array([min_bound]))
            v_max, d_max, _ = _TfDummyTabulate.eval_embedding(np.array([max_bound]))
            expected = v.copy()
            low_mask = xs < min_bound
            if np.any(low_mask):
                expected[low_mask] = v_min[0] + d_min[0] * (
                    xs[low_mask, None] - min_bound
                )
            high_mask = xs >= max_bound
            if np.any(high_mask):
                expected[high_mask] = v_max[0] + d_max[0] * (
                    xs[high_mask, None] - max_bound
                )

            n = len(xs)
            table_tf = tf.constant(tab.data[net], dtype=tf_dtype)
            info_tf = tf.constant(
                [lowers[net], uppers[net], max_bound, tab.stride0, tab.stride1, -1.0],
                dtype=tf_dtype,
            )
            if descrpt_type == "A":
                em_np = np.zeros((n, 1, 4), dtype=dtype)
                em_np[:, 0, 0] = 1.0
                op = op_module.tabulate_fusion_se_a(
                    table_tf,
                    info_tf,
                    tf.constant(xs.reshape(n, 1), dtype=tf_dtype),
                    tf.constant(em_np, dtype=tf_dtype),
                    last_layer_size=2,
                )[:, 0, :]
            elif descrpt_type == "R":
                op = op_module.tabulate_fusion_se_r(
                    table_tf,
                    info_tf,
                    tf.constant(xs.reshape(n, 1), dtype=tf_dtype),
                    last_layer_size=2,
                )[:, 0, :]
            else:
                op = op_module.tabulate_fusion_se_t(
                    table_tf,
                    info_tf,
                    tf.constant(xs.reshape(n, 1), dtype=tf_dtype),
                    tf.constant(np.ones((n, 1, 1), dtype=dtype), dtype=tf_dtype),
                    last_layer_size=2,
                )
                expected = expected * xs.astype(np.float64)[:, None]
            atol = 2e-4 if dtype is np.float32 else 1e-7
            rtol = 1e-5 if dtype is np.float32 else 1e-6
            with (
                self.subTest(
                    descrpt_type=descrpt_type,
                    extrapolate=extrapolate,
                    stride0=stride0,
                    dtype=dtype.__name__,
                ),
                tf.Session() as sess,
            ):
                actual = sess.run(op)
                np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)

    def test_producer_rejects_nondivisible_grid_in_float32(self) -> None:
        tab = _TfDummyTabulate("A", 0.0, 1.0, np.float32)
        with self.assertRaisesRegex(ValueError, "Unsupported tabulation grid"):
            tab.build(
                min_nbor_dist=0.5,
                extrapolate=5.0,
                stride0=0.009,
                stride1=0.09,
            )


if __name__ == "__main__":
    unittest.main()
