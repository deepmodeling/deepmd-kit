# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np

from deepmd.common import (
    VALID_ACTIVATION,
)
from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.nn.network import get_activation_fn as get_activation_fn_dp

from ..seed import (
    GLOBAL_SEED,
)
from .common import (
    INSTALLED_ARRAY_API_STRICT,
    INSTALLED_PT_EXPT,
    parameterized_cases,
)

if INSTALLED_PT_EXPT:
    import torch

    from deepmd.pt_expt.nn.network import (
        _torch_activation,
    )
    from deepmd.pt_expt.runtime.env import DEVICE as PT_EXPT_DEVICE


ACTIVATION_FUNCTION_CURATED_CASES = tuple(
    (x.capitalize(),) for x in sorted(VALID_ACTIVATION)
)


class TorchActivationTest:
    """Compare PyTorch activation implementations with the dpmodel values."""

    @unittest.skipUnless(INSTALLED_PT_EXPT, "PyTorch is not installed")
    def test_pt_expt_consistent_with_ref(self) -> None:
        x = torch.tensor(self.random_input, dtype=torch.float64, device=PT_EXPT_DEVICE)
        test = _torch_activation(x, self.activation).detach().cpu().numpy()
        np.testing.assert_allclose(self.ref, test, atol=1e-10)

    @unittest.skipUnless(INSTALLED_PT_EXPT, "PyTorch is not installed")
    def test_activation_gradient(self) -> None:
        """Avoid the ReLU kink at zero when taking central differences."""
        probe = np.linspace(-3.0, 3.0, 24)
        x = torch.tensor(probe, device=PT_EXPT_DEVICE, requires_grad=True)
        (grad,) = torch.autograd.grad(_torch_activation(x, self.activation).sum(), x)
        eps = 1e-6
        ref = get_activation_fn_dp(self.activation)
        expected = (ref(probe + eps) - ref(probe - eps)) / (2 * eps)
        np.testing.assert_allclose(to_numpy_array(grad), expected, rtol=1e-5, atol=1e-6)


@parameterized_cases(*ACTIVATION_FUNCTION_CURATED_CASES)
class TestActivationFunctionConsistent(TorchActivationTest, unittest.TestCase):
    def setUp(self) -> None:
        (self.activation,) = self.param
        self.random_input = np.random.default_rng(GLOBAL_SEED).normal(
            scale=10, size=(10, 10)
        )
        self.ref = get_activation_fn_dp(self.activation)(self.random_input)

    @unittest.skipUnless(
        INSTALLED_ARRAY_API_STRICT, "array_api_strict is not installed"
    )
    def test_array_api_strict(self) -> None:
        import array_api_strict as xp

        input = xp.asarray(self.random_input)
        test = get_activation_fn_dp(self.activation)(input)
        np.testing.assert_allclose(self.ref, to_numpy_array(test), atol=1e-10)


SILUT_VARIANT_CURATED_CASES = (
    ("silut",),  # default threshold 3.0
    ("silut:3.0",),  # explicit threshold 3.0
    ("silut:10.0",),  # large threshold
    ("custom_silu:5.0",),  # alias
)


@parameterized_cases(*SILUT_VARIANT_CURATED_CASES)
class TestSilutVariantsConsistent(TorchActivationTest, unittest.TestCase):
    """Check both activation branches for each silut threshold."""

    def setUp(self) -> None:
        (self.activation,) = self.param
        # Parse threshold to build input that covers both branches
        threshold = (
            float(self.activation.split(":")[-1]) if ":" in self.activation else 3.0
        )
        rng = np.random.default_rng(GLOBAL_SEED)
        # Values below threshold (silu branch) and above threshold (tanh branch)
        below = rng.uniform(-threshold - 5, threshold - 0.1, size=(5, 10))
        above = rng.uniform(threshold + 0.1, threshold + 20, size=(5, 10))
        self.random_input = np.concatenate([below, above], axis=0)
        self.ref = get_activation_fn_dp(self.activation)(self.random_input)
