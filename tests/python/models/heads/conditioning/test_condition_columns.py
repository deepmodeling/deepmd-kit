# SPDX-License-Identifier: LGPL-3.0-or-later
"""Assignment of frame, site and task inputs to flat graph nodes."""

import torch

from deepmd.dpmodel.fitting.projection.invariant import (
    InvarFitting,
)
from deepmd.tensors.device import (
    default_device,
)


def test_normalized_conditions() -> None:
    """Normalize integer inputs in fitting precision and distinguish missing frame data."""
    fitting = InvarFitting(
        "energy",
        2,
        1,
        1,
        neuron=[],
        numb_fparam=2,
        numb_aparam=1,
        dim_case_embd=2,
        default_fparam=[0.5, -0.25],
        precision="float64",
        seed=7,
    ).to(default_device())
    features = torch.tensor(
        [[[1.0], [2.0]]], dtype=torch.float64, device=default_device()
    )
    types = torch.tensor([[0, 1]], device=default_device())
    site = torch.tensor([[[1], [0]]], dtype=torch.int32, device=default_device())
    fitting.set_case_embd(1)
    fitting.bias_atom_e.copy_(features.new_tensor([[1.5], [-0.75]]))
    fitting.fparam_avg.fill_(0.25)
    fitting.fparam_inv_std.copy_(features.new_tensor([2.0, 0.5]))
    fitting.aparam_avg.fill_(0.5)
    fitting.aparam_inv_std.fill_(1.5)
    with torch.no_grad():
        layer = fitting.nets[0][0]
        layer.w.copy_(features.new_tensor([2, 3, 5, 7, 11, 13])[:, None])
        layer.b.zero_()

    # Each row contains the descriptor, two frame columns, one site column and
    # the one-hot task code. The final scalar includes the element bias.
    for frame, first, second, energies in (
        (None, 0.5, -0.25, [22.0, 11.25]),
        (site.new_zeros(1, 2), -0.5, -0.125, [19.625, 8.875]),
    ):
        expected = features.new_tensor(
            [[1, first, second, 0.75, 0, 1], [2, first, second, -0.75, 0, 1]]
        )
        dense_features = {}
        graph_features = {}
        dense = fitting(
            features, types, fparam=frame, aparam=site, feature_outputs=dense_features
        )
        graph = fitting.call_graph(
            features[0],
            types[0],
            fparam=None if frame is None else frame.expand(2, 2),
            aparam=site[0],
            feature_outputs=graph_features,
        )
        torch.testing.assert_close(
            dense_features["atomic_feature"][0], expected, rtol=0, atol=0
        )
        torch.testing.assert_close(
            graph_features["atomic_feature"], expected, rtol=0, atol=0
        )
        torch.testing.assert_close(
            dense["energy"][0, :, 0], features.new_tensor(energies), rtol=0, atol=0
        )
        torch.testing.assert_close(graph["energy"], dense["energy"][0], rtol=0, atol=0)


def test_bfloat16_condition_gradients() -> None:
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
    ).to(default_device())
    fitting.set_case_embd(1)
    features = torch.ones(
        1, 2, 3, dtype=torch.bfloat16, device=default_device(), requires_grad=True
    )
    result = fitting(
        features, torch.zeros((1, 2), dtype=torch.long, device=default_device())
    )
    result["energy"].sum().backward()
    assert torch.isfinite(features.grad).all()
    assert features.grad.abs().max() > 0
