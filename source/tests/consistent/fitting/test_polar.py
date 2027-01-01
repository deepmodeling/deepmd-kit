# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    Any,
)

import numpy as np

from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.fitting.polarizability_fitting import PolarFitting as PolarFittingDP
from deepmd.env import (
    GLOBAL_NP_FLOAT_PRECISION,
)

from ..common import (
    INSTALLED_ARRAY_API_STRICT,
    INSTALLED_JAX,
    INSTALLED_PT,
    INSTALLED_PT_EXPT,
    INSTALLED_TF,
    INSTALLED_TF2,
    CommonTest,
    parameterized_cases,
)
from .common import (
    DipoleFittingTest,
)

if INSTALLED_PT:
    import torch

    from deepmd.pt.model.task.polarizability import PolarFittingNet as PolarFittingPT
    from deepmd.pt_expt.runtime.env import DEVICE as PT_DEVICE
else:
    PolarFittingPT = object
if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.fitting.polarizability_fitting import (
        PolarFitting as PolarFittingPTExpt,
    )
    from deepmd.pt_expt.runtime.env import DEVICE as PT_EXPT_DEVICE
else:
    PolarFittingPTExpt = None
if INSTALLED_TF:
    from deepmd.tf.fit.polar import PolarFittingSeA as PolarFittingTF
else:
    PolarFittingTF = object
if INSTALLED_TF2:
    from deepmd.tf2.common import (
        to_tensorflow_array,
    )
    from deepmd.tf2.fitting.fitting import PolarFittingNet as PolarFittingTF2
else:
    PolarFittingTF2 = object
if INSTALLED_JAX:
    from deepmd.jax.env import (
        jnp,
    )
    from deepmd.jax.fitting.fitting import PolarFittingNet as PolarFittingJAX
else:
    PolarFittingJAX = object
if INSTALLED_ARRAY_API_STRICT:
    import array_api_strict

    from ...array_api_strict.fitting.fitting import (
        PolarFittingNet as PolarFittingArrayAPIStrict,
    )
else:
    PolarFittingArrayAPIStrict = object
from deepmd.utils.argcheck import (
    fitting_polar,
)

POLAR_FITTING_CASE_FIELDS = (
    "resnet_dt",
    "precision",
    "mixed_types",
)

POLAR_FITTING_BASELINE_CASE = {
    "resnet_dt": True,
    "precision": "float64",
    "mixed_types": True,
}


def polar_fitting_case(**overrides: Any) -> tuple:
    case = POLAR_FITTING_BASELINE_CASE | overrides
    return tuple(case[field] for field in POLAR_FITTING_CASE_FIELDS)


POLAR_FITTING_CURATED_CASES = (
    polar_fitting_case(),
    polar_fitting_case(resnet_dt=False),
    polar_fitting_case(precision="float32"),
    polar_fitting_case(mixed_types=False),
    polar_fitting_case(resnet_dt=False, precision="float32", mixed_types=False),
)


@parameterized_cases(*POLAR_FITTING_CURATED_CASES)
class TestPolar(CommonTest, DipoleFittingTest, unittest.TestCase):
    @property
    def data(self) -> dict:
        (
            resnet_dt,
            precision,
            mixed_types,
        ) = self.param
        return {
            "neuron": [5, 5, 5],
            "resnet_dt": resnet_dt,
            "precision": precision,
            "seed": 20240217,
            "activation_function": "relu",
        }

    @property
    def skip_pt(self) -> bool:
        (
            resnet_dt,
            precision,
            mixed_types,
        ) = self.param
        return CommonTest.skip_pt

    tf_class = PolarFittingTF
    tf2_class = PolarFittingTF2
    dp_class = PolarFittingDP
    pt_class = PolarFittingPT
    pt_expt_class = PolarFittingPTExpt
    jax_class = PolarFittingJAX
    array_api_strict_class = PolarFittingArrayAPIStrict
    args = fitting_polar()
    skip_jax = not INSTALLED_JAX
    skip_array_api_strict = not INSTALLED_ARRAY_API_STRICT
    skip_tf2 = not INSTALLED_TF2

    @property
    def skip_pt_expt(self) -> bool:
        return CommonTest.skip_pt_expt

    def setUp(self) -> None:
        CommonTest.setUp(self)

        self.ntypes = 2
        self.natoms = np.array([6, 6, 2, 4], dtype=np.int32)
        self.inputs = np.ones((1, 6, 20), dtype=GLOBAL_NP_FLOAT_PRECISION)
        self.gr = np.ones((1, 6, 30, 3), dtype=GLOBAL_NP_FLOAT_PRECISION)
        self.atype = np.array([0, 1, 1, 0, 1, 1], dtype=np.int32)
        # inconsistent if not sorted
        self.atype.sort()

    @property
    def additional_data(self) -> dict:
        (
            resnet_dt,
            precision,
            mixed_types,
        ) = self.param
        return {
            "ntypes": self.ntypes,
            "dim_descrpt": self.inputs.shape[-1],
            "mixed_types": mixed_types,
            "embedding_width": 30,
        }

    def build_tf(self, obj: Any, suffix: str) -> tuple[list, dict]:
        (
            resnet_dt,
            precision,
            mixed_types,
        ) = self.param
        return self.build_tf_fitting(
            obj,
            self.inputs.ravel(),
            self.gr,
            self.natoms,
            self.atype,
            None,
            suffix,
        )

    def eval_pt(self, pt_obj: Any) -> Any:
        (
            resnet_dt,
            precision,
            mixed_types,
        ) = self.param
        return (
            pt_obj(
                torch.from_numpy(self.inputs).to(device=PT_DEVICE),
                torch.from_numpy(self.atype.reshape(1, -1)).to(device=PT_DEVICE),
                torch.from_numpy(self.gr).to(device=PT_DEVICE),
                None,
            )["polarizability"]
            .detach()
            .cpu()
            .numpy()
        )

    def eval_pt_expt(self, pt_expt_obj: Any) -> Any:
        return (
            pt_expt_obj(
                torch.from_numpy(self.inputs).to(device=PT_EXPT_DEVICE),
                torch.from_numpy(self.atype.reshape(1, -1)).to(device=PT_EXPT_DEVICE),
                gr=torch.from_numpy(self.gr).to(device=PT_EXPT_DEVICE),
            )["polarizability"]
            .detach()
            .cpu()
            .numpy()
        )

    def eval_dp(self, dp_obj: Any) -> Any:
        (
            resnet_dt,
            precision,
            mixed_types,
        ) = self.param
        return dp_obj(
            self.inputs,
            self.atype.reshape(1, -1),
            self.gr,
            None,
        )["polarizability"]

    def eval_tf2(self, tf2_obj: Any) -> Any:
        return to_numpy_array(
            tf2_obj(
                to_tensorflow_array(self.inputs),
                to_tensorflow_array(self.atype.reshape(1, -1)),
                to_tensorflow_array(self.gr),
                None,
            )["polarizability"]
        )

    def eval_jax(self, jax_obj: Any) -> Any:
        return np.asarray(
            jax_obj(
                jnp.asarray(self.inputs),
                jnp.asarray(self.atype.reshape(1, -1)),
                jnp.asarray(self.gr),
                None,
            )["polarizability"]
        )

    def eval_array_api_strict(self, array_api_strict_obj: Any) -> Any:
        return to_numpy_array(
            array_api_strict_obj(
                array_api_strict.asarray(self.inputs),
                array_api_strict.asarray(self.atype.reshape(1, -1)),
                array_api_strict.asarray(self.gr),
                None,
            )["polarizability"]
        )

    def extract_ret(self, ret: Any, backend) -> tuple[np.ndarray, ...]:
        if backend == self.RefBackend.TF:
            # shape is not same
            ret = ret[0].reshape(-1, self.natoms[0], 1)
        return (ret,)

    @property
    def rtol(self) -> float:
        """Relative tolerance for comparing the return value."""
        (
            resnet_dt,
            precision,
            mixed_types,
        ) = self.param
        if precision == "float64":
            return 1e-10
        elif precision == "float32":
            return 1e-3
        else:
            raise ValueError(f"Unknown precision: {precision}")

    @property
    def atol(self) -> float:
        """Absolute tolerance for comparing the return value."""
        (
            resnet_dt,
            precision,
            mixed_types,
        ) = self.param
        if precision == "float64":
            return 1e-10
        elif precision == "float32":
            return 1e-3
        else:
            raise ValueError(f"Unknown precision: {precision}")
