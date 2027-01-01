# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 activation recomputation and CPU fallback for Triton bindings."""

from copy import (
    deepcopy,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4 import (
    DescrptDPA4,
)
from deepmd.dpmodel.descriptor.dpa4_nn import (
    block,
)
from deepmd.dpmodel.descriptor.dpa4_nn.so2 import (
    DynamicRadialDegreeMixer,
    SO2Convolution,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.policy import (
    ValidationPolicy,
    validation_policy,
)
from deepmd.execution.runtime.precision import (
    parameter_gradient_scope,
    supports_block_kernels,
)

from ....cases.models.dpa4 import (
    dpa4_model_config,
    jitter_zero_arrays,
)
from ...support.dpa4_kernels import (
    selected,
)
from ...support.dpa4_parity import (
    DPA4Frame,
)


class TestDPA4RuntimeFeatures(DPA4Frame):
    @pytest.fixture(autouse=True)
    def _setup(self, monkeypatch: pytest.MonkeyPatch, portable_baseline: None) -> None:
        self.device = torch.device("cpu")
        monkeypatch.setattr(env, "DEVICE", self.device)

    def _weights(self, mmax: int) -> dict:
        config = dpa4_model_config()["descriptor"]
        config.pop("type")
        config.update(
            ntypes=self.nt,
            sel=self.sel_mix,
            rcut=self.rcut,
            mmax=mmax,
            grid_branch=[1, 1, 1],
            s2_activation=[False, True],
            random_gamma=False,
            seed=7,
        )
        return jitter_zero_arrays(
            DescrptDPA4(**config).serialize(), np.random.default_rng(73)
        )

    def test_activation_checkpoint_matches_eager(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only evaluation with checkpointing enabled recomputes block activations."""
        data = self._weights(mmax=1)

        def evaluate(
            enabled: bool, training: bool, *, recompute: bool = False
        ) -> tuple[torch.Tensor, torch.Tensor]:
            monkeypatch.setenv("DP_ACT_INFER", str(int(enabled)))
            model = DescrptDPA4.deserialize(data).cpu().train(training)
            functions = selected(model)
            positions, *neighbors = self.inputs()
            routes = []
            convolution = next(
                m for m in model.modules() if isinstance(m, SO2Convolution)
            )
            with (
                convolution.register_forward_pre_hook(
                    lambda module, args: routes.append(
                        supports_block_kernels(module.training)
                    )
                ),
                patch.object(block, "checkpoint", wraps=block.checkpoint) as checkpoint,
            ):
                with parameter_gradient_scope():
                    output = model(
                        positions.requires_grad_(), *neighbors, functions=functions
                    )[0]
                assert checkpoint.called is recompute
                (gradient,) = torch.autograd.grad(output.sum(), positions)
            if recompute:
                assert routes == [False, False]
            return output.detach(), gradient

        baseline = evaluate(False, False)
        assert baseline[1].abs().max() > 1e-10
        for training in (False, True):
            actual = evaluate(True, training, recompute=not training)
            torch.testing.assert_close(actual, baseline, rtol=1e-12, atol=1e-14)
        for compiled in (False, True):
            policy = ValidationPolicy.from_config(
                {"compiled_infer": True}, enable_compile=compiled
            )
            with validation_policy(policy):
                actual = evaluate(True, False, recompute=not compiled)
            torch.testing.assert_close(actual, baseline, rtol=1e-12, atol=1e-14)
        monkeypatch.setenv("DP_ACT_INFER", "invalid")
        with pytest.raises(ValueError, match="DP_ACT_INFER"):
            selected(DescrptDPA4.deserialize(data))

    @pytest.mark.parametrize("mmax", [1, 2], ids=["block", "dense"])
    def test_triton_eager_fallback_parity(
        self, monkeypatch: pytest.MonkeyPatch, mmax: int
    ) -> None:
        """CPU fallback preserves eager predictions and their coordinate derivatives."""
        data = self._weights(mmax)
        monkeypatch.setenv("DP_TRITON_INFER", "0")
        eager = DescrptDPA4.deserialize(data).cpu().eval()
        monkeypatch.setenv("DP_TRITON_INFER", "1")
        model = DescrptDPA4.deserialize(data).cpu().eval()
        functions = selected(model)
        so2 = next(x for x in model.modules() if isinstance(x, SO2Convolution))
        assert functions.layers[so2].target.infer >= 1
        assert functions.layers[so2].rotate_to_local_fn is not None
        assert functions.layers[so2].rotate_back_fn is not None
        mixers = [x for x in model.modules() if isinstance(x, DynamicRadialDegreeMixer)]
        assert mixers and all(x in functions.layers for x in mixers)

        inputs = self.inputs()
        positions = inputs[0].requires_grad_()
        reference = eager(*inputs)[0]
        if mmax == 2:
            # A copied dense rotation must read the copy's coefficient indices.
            copied = deepcopy(model)
            so2.coeff_index_m = so2.coeff_index_m.flip(0)
            altered = model(*inputs, functions=functions)[0]
            out = copied(*inputs, functions=selected(copied))[0]
            assert not torch.allclose(altered, out)
        else:
            out = model(*inputs, functions=functions)[0]

        torch.testing.assert_close(out, reference, rtol=1e-12, atol=1e-14)
        (gradient,) = torch.autograd.grad(out.sum(), positions)
        (expected,) = torch.autograd.grad(reference.sum(), positions)
        assert expected.abs().max() > 1e-10
        torch.testing.assert_close(gradient, expected, rtol=1e-12, atol=1e-14)
