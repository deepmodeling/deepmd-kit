# SPDX-License-Identifier: LGPL-3.0-or-later
import itertools
import unittest

import numpy as np
import torch

from deepmd.dpmodel.descriptor.dpa3 import (
    RepFlowArgs,
)
from deepmd.pt.model.descriptor import (
    DescrptDPA3,
    DescrptHybrid,
)
from deepmd.pt.utils import (
    env,
)

from ...common.test_mixins import (
    TestCaseSingleFrameWithNlist,
)
from ...seed import (
    GLOBAL_SEED,
)


def _repflow_args() -> RepFlowArgs:
    return RepFlowArgs(
        n_dim=8,
        e_dim=6,
        a_dim=4,
        nlayers=1,
        e_rcut=4.0,
        e_rcut_smth=0.5,
        e_sel=12,
        a_rcut=3.5,
        a_rcut_smth=0.5,
        a_sel=8,
        axis_neuron=4,
        update_angle=False,
    )


class TestDescrptDPA3(unittest.TestCase, TestCaseSingleFrameWithNlist):
    def setUp(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)
        self.inputs = tuple(
            torch.as_tensor(value, device=env.DEVICE)
            for value in (self.coord_ext, self.atype_ext, self.nlist, self.mapping)
        )
        rng = np.random.default_rng(100)
        shape = (self.nt, self.nlist.shape[-1], 4)
        self.mean = torch.as_tensor(rng.normal(size=shape), device=env.DEVICE)
        self.stddev = torch.as_tensor(
            0.1 + np.abs(rng.normal(size=shape)), device=env.DEVICE
        )

    def _descriptor(
        self,
        *,
        use_loc_mapping: bool = True,
        charge_spin: bool = False,
        default_chg_spin: list[float] | None = None,
        **flow: bool | str | float,
    ) -> DescrptDPA3:
        nnei = self.nlist.shape[-1]
        repflow = RepFlowArgs(
            n_dim=20,
            e_dim=10,
            nlayers=3,
            e_rcut=self.rcut,
            e_rcut_smth=self.rcut_smth,
            e_sel=nnei,
            a_rcut=self.rcut - 0.1,
            a_rcut_smth=self.rcut_smth,
            axis_neuron=4,
            smooth_edge_update=True,
            **flow,
        )
        descriptor = DescrptDPA3(
            self.nt,
            repflow=repflow,
            precision="float64",
            use_loc_mapping=use_loc_mapping,
            add_chg_spin_ebd=charge_spin,
            default_chg_spin=default_chg_spin,
            seed=GLOBAL_SEED,
        ).to(env.DEVICE)
        descriptor.repflows.mean = self.mean.clone()
        descriptor.repflows.stddev = self.stddev.clone()
        return descriptor

    def test_consistency(self) -> None:
        # Compression acts only on updated angles. For nonzero rates the
        # angle layer either splits channels or projects them with a linear map.
        cases = (
            {"update_angle": False, "update_residual_init": "norm"},
            {"n_multi_edge_message": 2},
            {"sequential_update": True, "update_residual_init": "norm"},
            {"a_compress_rate": 1, "a_compress_e_rate": 1},
            {"a_compress_rate": 1, "a_compress_e_rate": 2, "sequential_update": True},
            {"a_compress_rate": 1, "a_compress_use_split": True},
            {
                "a_compress_rate": 1,
                "a_compress_e_rate": 2,
                "a_compress_use_split": True,
                "sequential_update": True,
                "n_multi_edge_message": 2,
            },
        )
        charge = torch.tensor(
            [[5.0, 1.0]], dtype=torch.float64, device=env.DEVICE
        ).expand(self.nf, -1)
        for flow, mode in itertools.product(cases, ("none", "explicit", "default")):
            with self.subTest(flow=flow, mode=mode):
                options = {"a_dim": 8, "a_sel": self.nlist.shape[-1] - 1, **flow}
                descriptor = self._descriptor(
                    **options,
                    charge_spin=mode != "none",
                    default_chg_spin=[5.0, 1.0] if mode == "default" else None,
                )
                # The atomic model supplies the charge and spin to the descriptor
                # even when their default values come from the model definition.
                value = None if mode == "none" else charge
                output = descriptor(*self.inputs, charge_spin=value)[0]
                restored = DescrptDPA3.deserialize(descriptor.serialize())
                torch.testing.assert_close(
                    restored(*self.inputs, charge_spin=value)[0],
                    output,
                    rtol=0,
                    atol=1e-8,
                )
                if mode == "default":
                    explicit = self._descriptor(**options, charge_spin=True)
                    torch.testing.assert_close(
                        explicit(*self.inputs, charge_spin=charge)[0],
                        output,
                        rtol=0,
                        atol=1e-8,
                    )

    def test_neighbor_layouts(self) -> None:
        """Check dynamic selection and ghost mapping against dense evaluation."""
        layouts = (
            {"update_angle": False},
            {"n_multi_edge_message": 2, "update_residual_init": "norm"},
            {"a_compress_rate": 1, "update_residual_init": "norm"},
            {"a_compress_rate": 1, "n_multi_edge_message": 2},
        )
        repeated = tuple(
            tensor[:1].repeat_interleave(2, dim=0) for tensor in self.inputs
        )
        for flow, optimized in itertools.product(layouts, (True, False)):
            with self.subTest(flow=flow, optimized=optimized):
                options = {
                    "a_dim": 10,
                    "a_sel": self.nlist.shape[-1],
                    "optim_update": optimized,
                    **flow,
                }
                # With no reduction in the neighbor count the normalization
                # of the dynamic and fixed-width descriptors is identical.
                fixed = self._descriptor(**options, sel_reduce_factor=1.0)
                dynamic = self._descriptor(
                    **options, use_dynamic_sel=True, sel_reduce_factor=1.0
                )
                torch.testing.assert_close(
                    dynamic(*self.inputs)[0], fixed(*self.inputs)[0], rtol=0, atol=1e-8
                )
                for use_dynamic in (False, True):
                    local = self._descriptor(**options, use_dynamic_sel=use_dynamic)
                    extended = self._descriptor(
                        **options, use_dynamic_sel=use_dynamic, use_loc_mapping=False
                    )
                    torch.testing.assert_close(
                        local(*repeated)[0], extended(*repeated)[0], rtol=0, atol=1e-8
                    )

    def test_hybrid_default_chg_spin_semantics(self) -> None:
        def make_dpa3(default_chg_spin: list[float] | None) -> DescrptDPA3:
            return DescrptDPA3(
                self.nt,
                repflow=_repflow_args(),
                precision="float64",
                add_chg_spin_ebd=True,
                default_chg_spin=default_chg_spin,
                seed=GLOBAL_SEED,
            ).to(env.DEVICE)

        shared_default = DescrptHybrid(
            list=[make_dpa3([5.0, 1.0]), make_dpa3([5.0, 1.0])]
        )
        self.assertTrue(shared_default.has_default_chg_spin())
        torch.testing.assert_close(
            shared_default.get_default_chg_spin(),
            torch.tensor([5.0, 1.0], dtype=torch.float64, device=env.DEVICE),
        )

        missing_default = DescrptHybrid(list=[make_dpa3([5.0, 1.0]), make_dpa3(None)])
        self.assertFalse(missing_default.has_default_chg_spin())
        self.assertIsNone(missing_default.get_default_chg_spin())

        mismatched_default = DescrptHybrid(
            list=[make_dpa3([5.0, 1.0]), make_dpa3([6.0, 1.0])]
        )
        self.assertFalse(mismatched_default.has_default_chg_spin())
        self.assertIsNone(mismatched_default.get_default_chg_spin())

    def test_jit(self) -> None:
        for rate, messages, sequential in itertools.product(
            (0, 1), (1, 2), (False, True)
        ):
            descriptor = self._descriptor(
                a_dim=8,
                a_sel=self.nlist.shape[-1] - 1,
                a_compress_rate=rate,
                a_compress_e_rate=2,
                a_compress_use_split=True,
                n_multi_edge_message=messages,
                sequential_update=sequential,
            )
            torch.jit.script(descriptor)
