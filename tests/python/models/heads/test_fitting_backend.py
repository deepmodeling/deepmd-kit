# SPDX-License-Identifier: LGPL-3.0-or-later
"""Portable fitting buffers follow backend-native inputs."""

import numpy as np
import pytest

from deepmd.dpmodel.fitting import (
    BaseFitting,
    InvarFitting,
)
from deepmd.dpmodel.fitting.polarizability_fitting import (
    PolarFitting,
)

torch = pytest.importorskip("torch")


def _check_buffers(
    fitting: BaseFitting,
    output: str,
    descriptor: np.ndarray,
    atype: np.ndarray,
    **fields: np.ndarray,
) -> None:
    # Passing tensors directly leaves the portable head's buffers in NumPy.
    expected = fitting(descriptor, atype, **fields)[output]
    result = fitting(
        torch.from_numpy(descriptor),
        torch.from_numpy(atype),
        **{key: torch.from_numpy(value) for key, value in fields.items()},
    )[output]
    assert isinstance(result, torch.Tensor)
    assert result.dtype == torch.float64
    assert result.device.type == "cpu"
    np.testing.assert_allclose(result.detach().numpy(), expected)


def test_scale_and_shift_follow_torch_prediction() -> None:
    fitting = PolarFitting(
        ntypes=2,
        dim_descrpt=3,
        embedding_width=2,
        neuron=[5, 5],
        precision="float64",
        mixed_types=True,
        fit_diag=True,
        scale=[1.5, 0.25],
        shift_diag=True,
        seed=20260717,
    )
    fitting.constant_matrix[:] = [0.75, -0.5]

    descriptor = np.array([[[0.2, -0.1, 0.4], [0.5, 0.3, -0.2]]], dtype=np.float64)
    atype = np.array([[0, 1]], dtype=np.int64)
    rotation = np.array(
        [
            [
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            ]
        ],
        dtype=np.float64,
    )
    _check_buffers(fitting, "polarizability", descriptor, atype, gr=rotation)


def test_runtime_buffers_follow_torch_descriptor() -> None:
    """Portable fitting buffers must materialize on the active backend."""
    fitting = InvarFitting(
        "energy",
        ntypes=2,
        dim_descrpt=3,
        dim_out=1,
        neuron=[5, 5],
        numb_fparam=2,
        numb_aparam=1,
        dim_case_embd=2,
        default_fparam=[0.5, -0.25],
        precision="float64",
        mixed_types=True,
        seed=20260717,
    )
    fitting.bias_atom_e[:] = [[1.5], [-0.75]]
    fitting.fparam_avg[:] = [0.1, -0.2]
    fitting.fparam_inv_std[:] = [2.0, 0.5]
    fitting.aparam_avg[:] = [0.25]
    fitting.aparam_inv_std[:] = [4.0]
    fitting.case_embd[:] = [0.3, -0.6]

    descriptor = np.array(
        [[[0.2, -0.1, 0.4], [0.5, 0.3, -0.2], [-0.4, 0.7, 0.1]]],
        dtype=np.float64,
    )
    atype = np.array([[0, 1, 0]], dtype=np.int64)
    aparam = np.array([[[0.5], [0.0], [1.0]]], dtype=np.float64)
    _check_buffers(fitting, "energy", descriptor, atype, aparam=aparam)


def test_integral_conditions_use_fitting_precision() -> None:
    """The same statistics apply to rectangular rows and flat graph nodes."""
    fitting = InvarFitting(
        "energy", 1, 2, 1, neuron=[], numb_fparam=1, numb_aparam=1, seed=7
    )
    fitting.fparam_avg[:] = fitting.aparam_avg[:] = 0.5
    fitting.fparam_inv_std[:] = fitting.aparam_inv_std[:] = 1.5
    features = np.array([[[0.1, 0.2]]])
    types = np.zeros((1, 1), dtype=np.int64)
    fp = np.ones((1, 1), dtype=np.int32)
    dense = fitting(
        features, types, fparam=fp, aparam=fp[:, :, None], return_middle_output=True
    )
    graph = fitting.call_graph(
        features[0], types[0], fparam=fp, aparam=fp, return_middle_output=True
    )
    np.testing.assert_allclose(dense["middle_output"][0, 0, -2:], [0.75, 0.75])
    np.testing.assert_allclose(dense["energy"][0], graph["energy"])
