# SPDX-License-Identifier: LGPL-3.0-or-later
import tempfile
import unittest
from pathlib import (
    Path,
)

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

    @staticmethod
    def _build_legacy_se_a_table(
        lower: float,
        upper: float,
        extrapolate: float,
        stride0: float,
        stride1: float,
        dtype: type,
    ) -> np.ndarray:
        """Build an SE-A table using the pre-PR #5932 legacy ``np.arange`` formula."""
        xx = np.arange(lower, upper, stride0, dtype=dtype)
        xx = np.append(xx, np.arange(upper, extrapolate * upper, stride1, dtype=dtype))
        xx = np.append(xx, np.array([extrapolate * upper], dtype=dtype))
        vv, dd, d2 = _TfDummyTabulate.eval_embedding(xx)
        vv = vv.astype(dtype)
        dd = dd.astype(dtype)
        d2 = d2.astype(dtype)

        nspline = int(
            (upper - lower) / stride0 + (extrapolate * upper - upper) / stride1
        )
        last_layer_size = 2
        coeffs = np.zeros([nspline, 6 * last_layer_size], dtype=dtype)
        tt = np.full((nspline, last_layer_size), stride1, dtype=np.float64)
        tt[: int((upper - lower) / stride0), :] = stride0
        hh = vv[1 : nspline + 1, :last_layer_size] - vv[:nspline, :last_layer_size]

        coeffs[:, : 6 * last_layer_size : 6] = vv[:nspline, :last_layer_size]
        coeffs[:, 1 : 6 * last_layer_size : 6] = dd[:nspline, :last_layer_size]
        coeffs[:, 2 : 6 * last_layer_size : 6] = 0.5 * d2[:nspline, :last_layer_size]
        coeffs[:, 3 : 6 * last_layer_size : 6] = (1.0 / (2.0 * tt**3)) * (
            20.0 * hh
            - (
                8.0 * dd[1 : nspline + 1, :last_layer_size]
                + 12.0 * dd[:nspline, :last_layer_size]
            )
            * tt
            - (
                3.0 * d2[:nspline, :last_layer_size]
                - d2[1 : nspline + 1, :last_layer_size]
            )
            * tt
            * tt
        )
        coeffs[:, 4 : 6 * last_layer_size : 6] = (1.0 / (2.0 * tt**4)) * (
            -30.0 * hh
            + (
                14.0 * dd[1 : nspline + 1, :last_layer_size]
                + 16.0 * dd[:nspline, :last_layer_size]
            )
            * tt
            + (
                3.0 * d2[:nspline, :last_layer_size]
                - 2.0 * d2[1 : nspline + 1, :last_layer_size]
            )
            * tt
            * tt
        )
        coeffs[:, 5 : 6 * last_layer_size : 6] = (1.0 / (2.0 * tt**5)) * (
            12.0 * hh
            - 6.0
            * (dd[1 : nspline + 1, :last_layer_size] + dd[:nspline, :last_layer_size])
            * tt
            + (d2[1 : nspline + 1, :last_layer_size] - d2[:nspline, :last_layer_size])
            * tt
            * tt
        )
        return coeffs

    def test_legacy_compressed_pb_loading_and_numerical_parity(self) -> None:
        """Pin loading and parity for adequate legacy frozen ``.pb`` tables.

        Serializes legacy pre-PR #5932 tables into a frozen TensorFlow ``.pb``
        GraphDef, reloads the archive into a fresh Graph, and verifies:
        - adequate legacy tables (``extrapolate=5, step=0.01``, 140 rows) load
          and match the analytic embedding across fine, coarse, boundary, and
          extrapolation probes in both ``float64`` and ``float32``;
        - inadequate legacy tables (``extrapolate=1, step=0.01``, 100 rows < 101
          required) fail cleanly at inference; and
        - an adequate legacy ``float32`` ``step=0.001`` table (1400 rows, raw
          ``float32(0.001)`` stride) still runs with unchanged legacy locator
          indexing (mapping ``x = 1.0`` to row ``999``).
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            for dtype in (np.float64, np.float32):
                tf_dtype = tf.float32 if dtype is np.float32 else tf.float64
                fp = np.dtype(dtype).type
                legacy_table = self._build_legacy_se_a_table(
                    0.0, 1.0, 5.0, 0.01, 0.1, dtype
                )
                self.assertEqual(legacy_table.shape, (140, 12))

                pb_path = tmp_path / f"legacy_adequate_{dtype.__name__}.pb"
                with tf.Graph().as_default() as build_graph:
                    em_x_ph = tf.placeholder(tf_dtype, shape=[None, 1], name="em_x")
                    em_ph = tf.placeholder(tf_dtype, shape=[None, 1, 4], name="em")
                    table_const = tf.constant(
                        legacy_table, dtype=tf_dtype, name="table"
                    )
                    info_const = tf.constant(
                        [0.0, 1.0, 5.0, 0.01, 0.1, -1.0],
                        dtype=tf_dtype,
                        name="table_info",
                    )
                    out = op_module.tabulate_fusion_se_a(
                        table_const, info_const, em_x_ph, em_ph, last_layer_size=2
                    )
                    tf.identity(out[:, 0, :], name="out")
                    pb_path.write_bytes(build_graph.as_graph_def().SerializeToString())

                reloaded_def = tf.GraphDef()
                reloaded_def.ParseFromString(pb_path.read_bytes())
                probes = np.array(
                    [
                        -0.25,
                        0.0,
                        0.355,
                        float(np.nextafter(fp(1.0), fp(0.0), dtype=fp)),
                        1.0,
                        2.35,
                        5.0,
                        5.4,
                    ],
                    dtype=dtype,
                )
                v, _, _ = _TfDummyTabulate.eval_embedding(probes)
                v_min, d_min, _ = _TfDummyTabulate.eval_embedding(np.array([0.0]))
                v_max, d_max, _ = _TfDummyTabulate.eval_embedding(np.array([5.0]))
                expected = v.copy()
                low_mask = probes < 0.0
                expected[low_mask] = v_min[0] + d_min[0] * (
                    probes[low_mask, None] - 0.0
                )
                high_mask = probes >= 5.0
                expected[high_mask] = v_max[0] + d_max[0] * (
                    probes[high_mask, None] - 5.0
                )

                em_np = np.zeros((len(probes), 1, 4), dtype=dtype)
                em_np[:, 0, 0] = 1.0
                atol = 2e-4 if dtype is np.float32 else 1e-7
                rtol = 1e-5 if dtype is np.float32 else 1e-6
                with (
                    self.subTest(case="adequate_legacy_pb", dtype=dtype.__name__),
                    tf.Graph().as_default() as load_graph,
                ):
                    tf.import_graph_def(reloaded_def, name="")
                    with tf.Session(graph=load_graph) as sess:
                        actual = sess.run(
                            load_graph.get_tensor_by_name("out:0"),
                            feed_dict={
                                load_graph.get_tensor_by_name("em_x:0"): probes.reshape(
                                    -1, 1
                                ),
                                load_graph.get_tensor_by_name("em:0"): em_np,
                            },
                        )
                        np.testing.assert_allclose(
                            actual, expected, atol=atol, rtol=rtol
                        )

            # Negative control: inadequate legacy extrapolate=1 .pb (100 rows < 101).
            short_table = self._build_legacy_se_a_table(
                0.0, 1.0, 1.0, 0.01, 0.1, np.float64
            )
            self.assertEqual(short_table.shape, (100, 12))
            short_pb_path = tmp_path / "legacy_short_extrap1.pb"
            with tf.Graph().as_default() as build_graph:
                em_x_ph = tf.placeholder(tf.float64, shape=[None, 1], name="em_x")
                em_ph = tf.placeholder(tf.float64, shape=[None, 1, 4], name="em")
                out = op_module.tabulate_fusion_se_a(
                    tf.constant(short_table, dtype=tf.float64),
                    tf.constant([0.0, 1.0, 1.0, 0.01, 0.1, -1.0], dtype=tf.float64),
                    em_x_ph,
                    em_ph,
                    last_layer_size=2,
                )
                tf.identity(out[:, 0, :], name="out")
                short_pb_path.write_bytes(
                    build_graph.as_graph_def().SerializeToString()
                )

            short_def = tf.GraphDef()
            short_def.ParseFromString(short_pb_path.read_bytes())
            with (
                self.subTest(case="short_legacy_pb"),
                tf.Graph().as_default() as load_graph,
            ):
                tf.import_graph_def(short_def, name="")
                with (
                    self.assertRaisesRegex(
                        tf.errors.InvalidArgumentError, "table does not contain enough"
                    ),
                    tf.Session(graph=load_graph) as sess,
                ):
                    sess.run(
                        load_graph.get_tensor_by_name("out:0"),
                        feed_dict={
                            load_graph.get_tensor_by_name("em_x:0"): np.array(
                                [[0.5]], dtype=np.float64
                            ),
                            load_graph.get_tensor_by_name("em:0"): np.ones(
                                (1, 1, 4), dtype=np.float64
                            ),
                        },
                    )

            # Unchanged legacy locator check: legacy float32 step=0.001 (1400 rows
            # >= 1399 required, raw float32(0.001) stride) executes and maps x=1.0
            # to row int(1.0f / 0.001f) == 999.
            legacy_f32_001 = self._build_legacy_se_a_table(
                0.0, 1.0, 5.0, 0.001, 0.01, np.float32
            )
            self.assertEqual(legacy_f32_001.shape, (1400, 12))
            xs = np.array([0.25, 0.75, 1.0], dtype=np.float32)
            em_np = np.zeros((len(xs), 1, 4), dtype=np.float32)
            em_np[:, 0, 0] = 1.0
            with (
                self.subTest(case="legacy_locator_unchanged_f32_001"),
                tf.Graph().as_default() as graph,
            ):
                op = op_module.tabulate_fusion_se_a(
                    tf.constant(legacy_f32_001, dtype=tf.float32),
                    tf.constant([0.0, 1.0, 5.0, 0.001, 0.01, -1.0], dtype=tf.float32),
                    tf.constant(xs.reshape(-1, 1), dtype=tf.float32),
                    tf.constant(em_np, dtype=tf.float32),
                    last_layer_size=2,
                )[:, 0, :]
                with tf.Session(graph=graph) as sess:
                    actual = sess.run(op)
                fine_expected, _, _ = _TfDummyTabulate.eval_embedding(xs[:2])
                np.testing.assert_allclose(
                    actual[:2], fine_expected, atol=2e-4, rtol=1e-5
                )
                np.testing.assert_allclose(
                    actual[2], legacy_f32_001[999, 0::6], atol=1e-6, rtol=1e-6
                )


if __name__ == "__main__":
    unittest.main()
