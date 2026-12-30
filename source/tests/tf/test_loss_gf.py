# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np

from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.tf.env import (
    GLOBAL_NP_FLOAT_PRECISION,
    GLOBAL_TF_FLOAT_PRECISION,
    tf,
)
from deepmd.tf.loss import (
    EnerStdLoss,
)

from ..seed import (
    GLOBAL_SEED,
)


class TestLossGf(tf.test.TestCase):
    def setUp(self) -> None:
        super().setUp()
        self.loss = EnerStdLoss(
            1e-3,
            start_pref_e=0,
            limit_pref_e=0,
            start_pref_f=0,
            limit_pref_f=0,
            start_pref_v=0,
            limit_pref_v=0,
            start_pref_ae=0,
            limit_pref_ae=0,
            start_pref_gf=1,
            limit_pref_gf=1,
            numb_generalized_coord=2,
        )

    def test_label_requirements(self) -> None:
        """Test label_requirements are expected."""
        self.assertCountEqual(
            self.loss.label_requirement,
            [
                DataRequirementItem(
                    "energy",
                    1,
                    atomic=False,
                    must=False,
                    high_prec=True,
                    repeat=1,
                ),
                DataRequirementItem(
                    "force",
                    3,
                    atomic=True,
                    must=False,
                    high_prec=False,
                    repeat=1,
                ),
                DataRequirementItem(
                    "virial",
                    9,
                    atomic=False,
                    must=False,
                    high_prec=False,
                    repeat=1,
                ),
                DataRequirementItem(
                    "atom_pref",
                    1,
                    atomic=True,
                    must=False,
                    high_prec=False,
                    repeat=3,
                ),
                DataRequirementItem(
                    "atom_ener",
                    1,
                    atomic=True,
                    must=False,
                    high_prec=False,
                    repeat=1,
                ),
                DataRequirementItem(
                    "drdq",
                    2 * 3,
                    atomic=True,
                    must=False,
                    high_prec=False,
                    repeat=1,
                ),
            ],
        )

    def test_build_loss(self) -> None:
        rng = np.random.default_rng(GLOBAL_SEED)
        force = rng.random((1, 6 * 3), dtype=GLOBAL_NP_FLOAT_PRECISION)
        label_force = rng.random((1, 6 * 3), dtype=GLOBAL_NP_FLOAT_PRECISION)
        drdq = rng.random((6 * 3, 2), dtype=GLOBAL_NP_FLOAT_PRECISION)
        model_dict = {
            "energy": tf.zeros((1, 1), dtype=tf.float64),
            "force": tf.constant(force),
            "virial": tf.zeros((1, 9), dtype=GLOBAL_TF_FLOAT_PRECISION),
            "atom_ener": tf.zeros((1, 6), dtype=GLOBAL_TF_FLOAT_PRECISION),
        }
        label_dict = {
            **model_dict,
            "force": tf.constant(label_force),
            "atom_pref": tf.zeros((1, 6), dtype=GLOBAL_TF_FLOAT_PRECISION),
            "find_energy": 0.0,
            "find_force": 1.0,
            "find_virial": 0.0,
            "find_atom_ener": 0.0,
            "find_atom_pref": 0.0,
            "drdq": tf.constant(drdq.reshape(1, -1)),
            "find_drdq": 1.0,
        }
        total, components = self.loss.build(
            tf.constant(1e-3),
            tf.constant([6, 6]),
            model_dict,
            label_dict,
            "_test_gf_loss",
        )
        with self.cached_session() as sess:
            losses = sess.run([total, components["l2_gen_force_loss"]])

        residual = force.astype(np.float64) - label_force
        expected = np.mean(np.square(residual @ drdq))
        tol = 1e-6 if GLOBAL_NP_FLOAT_PRECISION == np.float32 else 1e-12
        np.testing.assert_allclose(losses, expected, rtol=tol, atol=tol)
