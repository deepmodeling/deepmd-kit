# SPDX-License-Identifier: LGPL-3.0-or-later
import itertools
import unittest
from unittest.mock import (
    patch,
)

import numpy as np
import paddle

from deepmd.dpmodel.descriptor.dpa3 import DescrptDPA3 as DPDescrptDPA3
from deepmd.dpmodel.descriptor.dpa3 import (
    RepFlowArgs,
)
from deepmd.pd.model.descriptor import (
    DescrptDPA3,
)
from deepmd.pd.utils import (
    env,
)
from deepmd.pd.utils.env import (
    PRECISION_DICT,
)

from ...seed import (
    GLOBAL_SEED,
)
from .test_env_mat import (
    TestCaseSingleFrameWithNlist,
)

dtype = env.GLOBAL_PD_FLOAT_PRECISION


class TestDescrptDPA3(unittest.TestCase, TestCaseSingleFrameWithNlist):
    def setUp(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)

    def test_non_trainable_parameters_stop_gradient(self) -> None:
        """A non-trainable descriptor must disable Paddle autograd parameters."""
        # Paddle 3.0 does not expose the newer ``requires_grad`` compatibility
        # alias. Ignore writes to that alias so this test retains minimum-version
        # semantics when the CI environment uses a newer Paddle release.
        requires_grad_alias = property(
            lambda parameter: not parameter.stop_gradient,
            lambda _parameter, _value: None,
        )
        with patch.object(
            paddle.Tensor, "requires_grad", requires_grad_alias, create=True
        ):
            descriptor = DescrptDPA3(
                self.nt,
                repflow=RepFlowArgs(
                    n_dim=4,
                    e_dim=4,
                    a_dim=4,
                    nlayers=1,
                    e_sel=2,
                    a_sel=1,
                    axis_neuron=2,
                ),
                trainable=False,
                add_chg_spin_ebd=True,
                seed=GLOBAL_SEED,
            )
            serialized_descriptor = descriptor.serialize()
            deserialized_descriptor = DescrptDPA3.deserialize(serialized_descriptor)

        # Optional charge/spin layers must serialize their effective frozen
        # state so cross-backend deserializers do not re-enable gradients.
        self.assertFalse(serialized_descriptor["chg_embedding"]["trainable"])
        self.assertFalse(serialized_descriptor["spin_embedding"]["trainable"])
        self.assertFalse(serialized_descriptor["mix_cs_mlp"]["trainable"])

        for stage, checked_descriptor in (
            ("constructed", descriptor),
            ("deserialized", deserialized_descriptor),
        ):
            with self.subTest(stage=stage):
                parameters = list(checked_descriptor.named_parameters())
                self.assertTrue(parameters)
                parameters_with_grad = [
                    name
                    for name, parameter in parameters
                    if not parameter.stop_gradient
                ]
                self.assertEqual([], parameters_with_grad)

    def test_non_trainable_change_type_map_stays_frozen(self) -> None:
        """Type remapping must not make a frozen embedding trainable again."""
        descriptor = DescrptDPA3(
            self.nt,
            repflow=RepFlowArgs(
                n_dim=4,
                e_dim=4,
                a_dim=4,
                nlayers=1,
                e_sel=2,
                a_sel=1,
                axis_neuron=2,
            ),
            trainable=False,
            type_map=["O", "H"],
            seed=GLOBAL_SEED,
        )

        descriptor.change_type_map(["H", "O"])

        parameters_with_grad = [
            name
            for name, parameter in descriptor.named_parameters()
            if not parameter.stop_gradient
        ]
        self.assertEqual([], parameters_with_grad)

    def test_share_params_rejects_mismatched_trainable(self) -> None:
        """Sharing must not let one descriptor rewrite another's gradients."""
        repflow = RepFlowArgs(
            n_dim=4,
            e_dim=4,
            a_dim=4,
            nlayers=1,
            e_sel=2,
            a_sel=1,
            axis_neuron=2,
        )
        for shared_level in (0, 1):
            with self.subTest(shared_level=shared_level):
                trainable_descriptor = DescrptDPA3(
                    self.nt,
                    repflow=repflow,
                    trainable=True,
                    seed=GLOBAL_SEED,
                )
                frozen_descriptor = DescrptDPA3(
                    self.nt,
                    repflow=repflow,
                    trainable=False,
                    seed=GLOBAL_SEED,
                )

                with self.assertRaisesRegex(ValueError, "same trainable setting"):
                    trainable_descriptor.share_params(
                        frozen_descriptor, shared_level=shared_level
                    )

                # Validation happens before either the embedding or repflow
                # layers can be aliased to the other descriptor.
                self.assertIsNot(
                    trainable_descriptor.type_embedding,
                    frozen_descriptor.type_embedding,
                )
                self.assertIsNot(
                    trainable_descriptor.repflows,
                    frozen_descriptor.repflows,
                )

    def test_consistency(
        self,
    ) -> None:
        rng = np.random.default_rng(100)
        nf, nloc, nnei = self.nlist.shape
        davg = rng.normal(size=(self.nt, nnei, 4))
        dstd = rng.normal(size=(self.nt, nnei, 4))
        dstd = 0.1 + np.abs(dstd)

        # Compression affects only the angular update. The edge compression
        # rate and split mode matter only when compression is enabled.
        angle_cases = (
            # update angles, compression rate, edge compression rate, split
            (False, 0, 1, False),
            (True, 0, 1, False),
            (True, 1, 1, False),
            (True, 1, 1, True),
            (True, 1, 2, False),
            (True, 1, 2, True),
        )
        prec = "float64"
        dtype = PRECISION_DICT[prec]
        rtol, atol = 0.0, 1e-8
        for angle, init, nme, add_chg_spin in itertools.product(
            angle_cases, ["norm", "const"], [1, 2], [True, False]
        ):
            update, rate, edge_rate, split = angle
            repflow = RepFlowArgs(
                n_dim=20,
                e_dim=10,
                a_dim=8,
                nlayers=3,
                e_rcut=self.rcut,
                e_rcut_smth=self.rcut_smth,
                e_sel=nnei,
                a_rcut=self.rcut - 0.1,
                a_rcut_smth=self.rcut_smth,
                a_sel=nnei - 1,
                a_compress_rate=rate,
                a_compress_e_rate=edge_rate,
                a_compress_use_split=split,
                n_multi_edge_message=nme,
                axis_neuron=4,
                update_angle=update,
                update_style="res_residual",
                update_residual_init=init,
                smooth_edge_update=True,
            )

            dd0 = DescrptDPA3(
                self.nt,
                repflow=repflow,
                exclude_types=[],
                precision=prec,
                use_econf_tebd=False,
                add_chg_spin_ebd=add_chg_spin,
                seed=GLOBAL_SEED,
            ).to(env.DEVICE)

            dd0.repflows.mean = paddle.to_tensor(davg, dtype=dtype, place=env.DEVICE)
            dd0.repflows.stddev = paddle.to_tensor(dstd, dtype=dtype, place=env.DEVICE)

            # Prepare charge_spin if needed
            charge_spin = None
            charge_spin_np = None
            if add_chg_spin:
                charge_spin = paddle.to_tensor(
                    [[5, 1]], dtype=dtype, place=env.DEVICE
                ).expand([nf, -1])
                charge_spin_np = np.array([[5, 1]], dtype=np.float64).repeat(nf, axis=0)

            rd0, _, _, _, _ = dd0(
                paddle.to_tensor(self.coord_ext, dtype=dtype, place=env.DEVICE),
                paddle.to_tensor(self.atype_ext, dtype=paddle.int64, place=env.DEVICE),
                paddle.to_tensor(self.nlist, dtype=paddle.int64, place=env.DEVICE),
                paddle.to_tensor(self.mapping, dtype=paddle.int64, place=env.DEVICE),
                charge_spin=charge_spin,
            )
            # serialization
            dd1 = DescrptDPA3.deserialize(dd0.serialize())
            rd1, _, _, _, _ = dd1(
                paddle.to_tensor(self.coord_ext, dtype=dtype, place=env.DEVICE),
                paddle.to_tensor(self.atype_ext, dtype=paddle.int64, place=env.DEVICE),
                paddle.to_tensor(self.nlist, dtype=paddle.int64, place=env.DEVICE),
                paddle.to_tensor(self.mapping, dtype=paddle.int64, place=env.DEVICE),
                charge_spin=charge_spin,
            )
            np.testing.assert_allclose(
                rd0.numpy(),
                rd1.numpy(),
                rtol=rtol,
                atol=atol,
            )
            # dp impl
            dd2 = DPDescrptDPA3.deserialize(dd0.serialize())
            rd2, _, _, _, _ = dd2.call(
                self.coord_ext,
                self.atype_ext,
                self.nlist,
                self.mapping,
                charge_spin=charge_spin_np,
            )
            np.testing.assert_allclose(
                rd0.numpy(),
                rd2,
                rtol=rtol,
                atol=atol,
            )

    def test_jit(self) -> None:
        self._run_compiled(backend=None, prec="float64")

    @unittest.skipIf(
        not paddle.device.is_compiled_with_cinn() or not env.CINN,
        "CINN requires an enabled Paddle build with compiler support.",
    )
    def test_cinn_compiler(self) -> None:
        self._run_compiled(backend="CINN", prec="float32")

    def _run_compiled(self, backend: str | None, prec: str) -> None:
        rng = np.random.default_rng(100)
        nf, nloc, nnei = self.nlist.shape
        davg = rng.normal(size=(self.nt, nnei, 4))
        dstd = rng.normal(size=(self.nt, nnei, 4))
        dstd = 0.1 + np.abs(dstd)

        dtype = PRECISION_DICT[prec]
        for rate, nme in itertools.product([0, 1], [1, 2]):
            repflow = RepFlowArgs(
                n_dim=20,
                e_dim=10,
                a_dim=8,
                nlayers=3,
                e_rcut=self.rcut,
                e_rcut_smth=self.rcut_smth,
                e_sel=nnei,
                a_rcut=self.rcut - 0.1,
                a_rcut_smth=self.rcut_smth,
                a_sel=nnei - 1,
                a_compress_rate=rate,
                a_compress_e_rate=2,
                a_compress_use_split=True,
                n_multi_edge_message=nme,
                axis_neuron=4,
                update_angle=True,
                update_style="res_residual",
                update_residual_init="const",
                smooth_edge_update=True,
            )

            dd0 = DescrptDPA3(
                self.nt,
                repflow=repflow,
                exclude_types=[],
                precision=prec,
                use_econf_tebd=False,
                seed=GLOBAL_SEED,
            ).to(env.DEVICE)

            dd0.repflows.mean = paddle.to_tensor(davg, dtype=dtype, place=env.DEVICE)
            dd0.repflows.stddev = paddle.to_tensor(dstd, dtype=dtype, place=env.DEVICE)
            dd0.forward = paddle.jit.to_static(full_graph=True, backend=backend)(
                dd0.forward
            )
            _ = dd0(
                paddle.to_tensor(self.coord_ext, dtype=dtype, place=env.DEVICE),
                paddle.to_tensor(self.atype_ext, dtype=paddle.int64, place=env.DEVICE),
                paddle.to_tensor(self.nlist, dtype=paddle.int64, place=env.DEVICE),
                paddle.to_tensor(self.mapping, dtype=paddle.int64, place=env.DEVICE),
            )
