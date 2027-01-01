# SPDX-License-Identifier: LGPL-3.0-or-later
"""Portable fitting buffers follow backend-native inputs."""

import numpy as np
import pytest

from deepmd.dpmodel.fitting import (
    BaseFitting,
    InvarFitting,
    SeZMEnergyFittingNet,
)
from deepmd.dpmodel.fitting.polarizability_fitting import (
    PolarFitting,
)
from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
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
    assert result.detach().numpy().dtype == GLOBAL_NP_FLOAT_PRECISION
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

    # A scalar offset applies to each diagonal entry in the prediction dtype.
    value = torch.zeros((1, 2, 3, 3), dtype=torch.float32)
    bias = torch.eye(3, dtype=value.dtype).repeat(2, 1, 1).requires_grad_()
    calibrated = fitting.calibrate_output(value, torch.from_numpy(atype), bias, bias)
    expected = torch.tensor([1.5, 0.25], dtype=value.dtype)
    torch.testing.assert_close(calibrated, bias[None] * expected[:, None, None])
    (gradient,) = torch.autograd.grad(calibrated.sum(), bias)
    torch.testing.assert_close(gradient, bias * expected[:, None, None])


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


def test_case_modulation_preserves_descriptor_gradients() -> None:
    """Portable FiLM weights and a differentiable descriptor use one backend."""
    fitting = SeZMEnergyFittingNet(
        1, 3, [5], dim_case_embd=2, case_film_embd=True, precision="float64", seed=7
    )
    fitting.set_case_embd(1)
    rng = np.random.default_rng(12)
    for weight in fitting.nets[0].case_film.projectors:
        weight[:] = rng.normal(size=weight.shape)
    x = rng.normal(size=(1, 2, 3))
    types = np.zeros((1, 2), dtype=np.int64)
    descriptor = torch.from_numpy(x).requires_grad_()
    energy = fitting(descriptor, torch.from_numpy(types))["energy"]
    np.testing.assert_allclose(energy.detach().numpy(), fitting(x, types)["energy"])
    (gradient,) = torch.autograd.grad(energy.sum(), descriptor)
    delta = 1e-5 * rng.normal(size=x.shape)
    difference = (
        fitting(x + delta, types)["energy"] - fitting(x - delta, types)["energy"]
    )
    np.testing.assert_allclose((gradient.numpy() * delta).sum(), difference.sum() / 2)


def test_bfloat16_portable_parameters_follow_torch() -> None:
    fitting = InvarFitting(
        "energy",
        1,
        3,
        1,
        neuron=[4],
        dim_case_embd=2,
        numb_fparam=1,
        default_fparam=[0.5],
        precision="bfloat16",
        seed=7,
    )
    fitting.set_case_embd(1)
    features = torch.ones(1, 2, 3, dtype=torch.bfloat16, requires_grad=True)
    result = fitting(features, torch.zeros((1, 2), dtype=torch.long))
    result["energy"].sum().backward()
    assert torch.isfinite(features.grad).all()
