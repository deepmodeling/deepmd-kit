# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for TensorFlow learning rate schedule wrapper.

This module tests the TF-specific wrapper logic only.
Core learning rate algorithms are tested in dpmodel tests.
"""

import unittest

import numpy as np

from deepmd.dpmodel.train.learning_rate import (
    LearningRateExp,
    LearningRateWSD,
)
from deepmd.tf.env import (
    tf,
)
from deepmd.tf.utils.learning_rate import (
    LearningRateSchedule,
)


class TestLearningRateScheduleValidation(unittest.TestCase):
    """Test TF wrapper validation and error handling."""

    def test_value_before_build(self) -> None:
        """Test that calling value() before build() raises RuntimeError."""
        lr_schedule = LearningRateSchedule({"start_lr": 1e-3})
        with self.assertRaises(RuntimeError) as cm:
            lr_schedule.value(100)
        self.assertIn("not built", str(cm.exception))

    def test_base_lr_before_build(self) -> None:
        """Test that accessing base_lr before build() raises RuntimeError."""
        lr_schedule = LearningRateSchedule({"start_lr": 1e-3})
        with self.assertRaises(RuntimeError) as cm:
            _ = lr_schedule.base_lr
        self.assertIn("not built", str(cm.exception))


class TestLearningRateScheduleBuild(unittest.TestCase):
    """Test TF tensor building and integration."""

    def test_build_returns_tensor(self) -> None:
        """Test that build() returns a TF tensor with correct dtype."""
        lr_schedule = LearningRateSchedule({"start_lr": 1e-3, "stop_lr": 1e-5})
        global_step = tf.constant(0, dtype=tf.int64)
        lr_tensor = lr_schedule.build(global_step, num_steps=10000)

        self.assertIsInstance(lr_tensor, tf.Tensor)
        self.assertEqual(lr_tensor.dtype, tf.float32)

    def test_default_type_exp(self) -> None:
        """Test that default type is 'exp' when not specified."""
        lr_schedule = LearningRateSchedule({"start_lr": 1e-3, "stop_lr": 1e-5})
        global_step = tf.constant(0, dtype=tf.int64)
        lr_schedule.build(global_step, num_steps=10000)

        self.assertIsInstance(lr_schedule.base_lr, LearningRateExp)

    def test_value_method_matches_base_lr(self) -> None:
        """Test that value() method matches BaseLR.value() after build."""
        lr_schedule = LearningRateSchedule(
            {
                "start_lr": 1e-3,
                "stop_lr": 1e-5,
                "type": "exp",
                "decay_steps": 1000,
            }
        )
        test_step = 5000
        global_step = tf.constant(test_step, dtype=tf.int64)
        lr_schedule.build(global_step, num_steps=10000)

        # value() method returns base_lr.value() as float
        method_value = lr_schedule.value(test_step)
        base_lr_value = lr_schedule.base_lr.value(test_step)

        np.testing.assert_allclose(method_value, base_lr_value, rtol=1e-10)

    def test_start_lr_accessor(self) -> None:
        """Test start_lr() accessor returns correct value."""
        lr_schedule = LearningRateSchedule({"start_lr": 1e-3})
        self.assertEqual(lr_schedule.start_lr(), 1e-3)

    def test_exponential_graph_boundaries(self) -> None:
        """Evaluate the graph before, at and after each decay boundary."""
        schedule = LearningRateSchedule(
            {"type": "exp", "start_lr": 1e-3, "stop_lr": 1e-5, "decay_steps": 500}
        )
        steps = [0, 499, 500, 501, 999, 1000, 1001]
        with tf.Graph().as_default(), tf.Session() as session:
            global_step = tf.placeholder(tf.int64, shape=())
            lr = schedule.build(global_step, num_steps=1000)
            values = [session.run(lr, feed_dict={global_step: step}) for step in steps]

        np.testing.assert_allclose(
            values, [1e-3, 1e-3, 1e-4, 1e-4, 1e-4, 1e-5, 1e-5], rtol=1e-6
        )

    def test_wsd_build_and_value(self) -> None:
        """Test TF wrapper with the WSD scheduler."""
        lr_schedule = LearningRateSchedule(
            {
                "start_lr": 1e-3,
                "stop_lr": 1e-5,
                "type": "wsd",
                "decay_phase_ratio": 0.1,
            }
        )
        global_step = tf.constant(0, dtype=tf.int64)
        lr_schedule.build(global_step, num_steps=10000)

        self.assertIsInstance(lr_schedule.base_lr, LearningRateWSD)
        np.testing.assert_allclose(
            lr_schedule.value(9500), lr_schedule.base_lr.value(9500), rtol=1e-10
        )

    def test_wsd_cosine_build_and_value(self) -> None:
        """Test TF wrapper with cosine WSD decay."""
        lr_schedule = LearningRateSchedule(
            {
                "start_lr": 1e-3,
                "stop_lr": 1e-5,
                "type": "wsd",
                "decay_phase_ratio": 0.1,
                "decay_type": "cosine",
            }
        )
        global_step = tf.constant(0, dtype=tf.int64)
        lr_schedule.build(global_step, num_steps=10000)

        np.testing.assert_allclose(
            lr_schedule.value(9500), lr_schedule.base_lr.value(9500), rtol=1e-10
        )


if __name__ == "__main__":
    unittest.main()
