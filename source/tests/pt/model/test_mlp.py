# SPDX-License-Identifier: LGPL-3.0-or-later
import itertools
import unittest

import numpy as np
import torch

from deepmd.dpmodel.nn.network import EmbeddingNet as DPEmbeddingNet
from deepmd.dpmodel.nn.network import FittingNet as DPFittingNet
from deepmd.dpmodel.nn.network import (
    NativeLayer,
    NativeNet,
)
from deepmd.pt.model.network.mlp import (
    MLP,
    EmbeddingNet,
    FittingNet,
    MLPLayer,
)
from deepmd.pt.utils import (
    env,
)
from deepmd.pt.utils.env import (
    PRECISION_DICT,
)

from ...common.test_mixins import (
    get_tols,
)

# Both precisions cover identity and doubling residuals, incompatible widths
# and a plain linear layer. Bias and timestep are independent of batch rank.
# (input and output widths, bias, timestep, activation, residual)
_LAYER_CASES = (
    ((5, 5), True, True, "tanh", True),
    ((5, 5), False, False, "none", True),
    ((5, 5), True, False, "none", False),
    ((5, 10), False, True, "none", True),
    ((5, 10), True, False, "tanh", True),
    ((5, 10), False, True, "tanh", False),
    ((5, 8), True, True, "none", True),
    ((8, 5), False, False, "tanh", True),
)
_PRECISIONS = ("float32", "double")


class TestMLPLayer(unittest.TestCase):
    def setUp(self) -> None:
        self.test_cases = [
            (*case, prec) for case in _LAYER_CASES for prec in _PRECISIONS
        ]

    def test_match_native_layer(
        self,
    ) -> None:
        for ((ninp, nout), bias, ut, ac, resnet, prec), ashp in itertools.product(
            self.test_cases, [None, [4], [3, 2]]
        ):
            # input
            inp_shap = [ninp]
            if ashp is not None:
                inp_shap = ashp + inp_shap
            rtol, atol = get_tols(prec)
            dtype = PRECISION_DICT[prec]
            xx = torch.arange(np.prod(inp_shap), dtype=dtype, device=env.DEVICE).view(
                inp_shap
            )
            # def mlp layer
            ml = MLPLayer(ninp, nout, bias, ut, ac, resnet, precision=prec).to(
                env.DEVICE
            )
            # check consistency
            nl = NativeLayer.deserialize(ml.serialize())
            np.testing.assert_allclose(
                ml.forward(xx).detach().cpu().numpy(),
                nl.call(xx.detach().cpu().numpy()),
                rtol=rtol,
                atol=atol,
                err_msg=f"(i={ninp}, o={nout}) bias={bias} use_dt={ut} act={ac} resnet={resnet} prec={prec}",
            )
            # check self-consistency
            ml1 = MLPLayer.deserialize(ml.serialize()).to(env.DEVICE)
            np.testing.assert_allclose(
                ml.forward(xx).detach().cpu().numpy(),
                ml1.forward(xx).detach().cpu().numpy(),
                rtol=rtol,
                atol=atol,
                err_msg=f"(i={ninp}, o={nout}) bias={bias} use_dt={ut} act={ac} resnet={resnet} prec={prec}",
            )

    def test_jit(self) -> None:
        for (ninp, nout), bias, ut, ac, resnet, prec in self.test_cases:
            ml = MLPLayer(ninp, nout, bias, ut, ac, resnet, precision=prec)
            model = torch.jit.script(ml)
            ml1 = MLPLayer.deserialize(ml.serialize())
            model = torch.jit.script(ml1)


class TestMLP(unittest.TestCase):
    def setUp(self) -> None:
        self.test_cases = [
            (dims, bias, dt, activation, residual, prec)
            for dims in ([2, 2, 4, 8], [1, 3, 3])
            for bias, dt, activation, residual in (
                (True, True, "tanh", True),
                (False, False, "none", True),
                (False, True, "tanh", False),
                (True, False, "none", False),
            )
            for prec in _PRECISIONS
        ]

    def test_match_native_net(
        self,
    ) -> None:
        for (ndims, bias, ut, ac, resnet, prec), ashp in itertools.product(
            self.test_cases, [None, [4], [3, 2]]
        ):
            # input
            inp_shap = [ndims[0]]
            if ashp is not None:
                inp_shap = ashp + inp_shap
            rtol, atol = get_tols(prec)
            dtype = PRECISION_DICT[prec]
            xx = torch.arange(np.prod(inp_shap), dtype=dtype, device=env.DEVICE).view(
                inp_shap
            )
            # def MLP
            layers = []
            for ii in range(1, len(ndims)):
                layers.append(
                    MLPLayer(
                        ndims[ii - 1], ndims[ii], bias, ut, ac, resnet, precision=prec
                    ).serialize()
                )
            ml = MLP(layers).to(env.DEVICE)
            # check consistency
            nl = NativeNet.deserialize(ml.serialize())
            np.testing.assert_allclose(
                ml.forward(xx).detach().cpu().numpy(),
                nl.call(xx.detach().cpu().numpy()),
                rtol=rtol,
                atol=atol,
                err_msg=f"net={ndims} bias={bias} use_dt={ut} act={ac} resnet={resnet} prec={prec}",
            )
            # check self-consistency
            ml1 = MLP.deserialize(ml.serialize()).to(env.DEVICE)
            np.testing.assert_allclose(
                ml.forward(xx).detach().cpu().numpy(),
                ml1.forward(xx).detach().cpu().numpy(),
                rtol=rtol,
                atol=atol,
                err_msg=f"net={ndims} bias={bias} use_dt={ut} act={ac} resnet={resnet} prec={prec}",
            )

    def test_jit(self) -> None:
        for ndims, bias, ut, ac, resnet, prec in self.test_cases:
            layers = []
            for ii in range(1, len(ndims)):
                layers.append(
                    MLPLayer(
                        ndims[ii - 1], ndims[ii], bias, ut, ac, resnet, precision=prec
                    ).serialize()
                )
            ml = MLP(layers)
            self.assertEqual(len(ml.layers), len(ndims) - 1)
            model = torch.jit.script(ml)
            ml1 = MLP.deserialize(ml.serialize())
            self.assertEqual(len(ml1.layers), len(ndims) - 1)
            model = torch.jit.script(ml1)


class TestEmbeddingNet(unittest.TestCase):
    def setUp(self) -> None:
        self.test_cases = [
            (*case, prec)
            for case in (
                (1, [24, 48, 96], "tanh", True),
                (3, [24, 48, 96], "none", False),
                (1, [24, 36], "none", True),
                (3, [24, 36], "tanh", False),
            )
            for prec in _PRECISIONS
        ]

    def test_match_embedding_net(
        self,
    ) -> None:
        for idim, nn, act, idt, prec in self.test_cases:
            # input
            rtol, atol = get_tols(prec)
            dtype = PRECISION_DICT[prec]
            xx = torch.arange(idim, dtype=dtype, device=env.DEVICE)
            # def MLP
            ml = EmbeddingNet(idim, nn, act, idt, prec).to(env.DEVICE)
            # check consistency
            nl = DPEmbeddingNet.deserialize(ml.serialize())
            np.testing.assert_allclose(
                ml.forward(xx).detach().cpu().numpy(),
                nl.call(xx.detach().cpu().numpy()),
                rtol=rtol,
                atol=atol,
                err_msg=f"idim={idim} nn={nn} use_dt={idt} act={act} prec={prec}",
            )
            # check self-consistency
            ml1 = EmbeddingNet.deserialize(ml.serialize()).to(env.DEVICE)
            np.testing.assert_allclose(
                ml.forward(xx).detach().cpu().numpy(),
                ml1.forward(xx).detach().cpu().numpy(),
                rtol=rtol,
                atol=atol,
                err_msg=f"idim={idim} nn={nn} use_dt={idt} act={act} prec={prec}",
            )

    def test_jit(
        self,
    ) -> None:
        for idim, nn, act, idt, prec in self.test_cases:
            # def MLP
            ml = EmbeddingNet(idim, nn, act, idt, prec).to(env.DEVICE)
            ml1 = EmbeddingNet.deserialize(ml.serialize()).to(env.DEVICE)
            model = torch.jit.script(ml)
            model = torch.jit.script(ml1)


class TestFittingNet(unittest.TestCase):
    def setUp(self) -> None:
        self.test_cases = [
            (*case, prec, bias_out)
            for case in (
                (1, 1, [24, 48, 96], "tanh", True),
                (3, 5, [24, 48, 96], "none", False),
                (1, 5, [24, 36], "none", True),
                (3, 1, [24, 36], "tanh", False),
            )
            for prec in _PRECISIONS
            for bias_out in (True, False)
        ]

    def test_match_fitting_net(
        self,
    ) -> None:
        for idim, odim, nn, act, idt, prec, ob in self.test_cases:
            # input
            rtol, atol = get_tols(prec)
            dtype = PRECISION_DICT[prec]
            xx = torch.arange(idim, dtype=dtype, device=env.DEVICE)
            # def MLP
            ml = FittingNet(
                idim,
                odim,
                neuron=nn,
                activation_function=act,
                resnet_dt=idt,
                precision=prec,
                bias_out=ob,
            ).to(env.DEVICE)
            # check consistency
            nl = DPFittingNet.deserialize(ml.serialize())
            np.testing.assert_allclose(
                ml.forward(xx).detach().cpu().numpy(),
                nl.call(xx.detach().cpu().numpy()),
                rtol=rtol,
                atol=atol,
                err_msg=f"idim={idim} nn={nn} use_dt={idt} act={act} prec={prec}",
            )
            # check self-consistency
            ml1 = FittingNet.deserialize(ml.serialize()).to(env.DEVICE)
            np.testing.assert_allclose(
                ml.forward(xx).detach().cpu().numpy(),
                ml1.forward(xx).detach().cpu().numpy(),
                rtol=rtol,
                atol=atol,
                err_msg=f"idim={idim} nn={nn} use_dt={idt} act={act} prec={prec}",
            )

    def test_jit(
        self,
    ) -> None:
        for idim, odim, nn, act, idt, prec, ob in self.test_cases:
            # def MLP
            ml = FittingNet(
                idim,
                odim,
                neuron=nn,
                activation_function=act,
                resnet_dt=idt,
                precision=prec,
                bias_out=ob,
            ).to(env.DEVICE)
            ml1 = FittingNet.deserialize(ml.serialize()).to(env.DEVICE)
            model = torch.jit.script(ml)
            model = torch.jit.script(ml1)
