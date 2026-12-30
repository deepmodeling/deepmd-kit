# SPDX-License-Identifier: LGPL-3.0-or-later
"""Isolated atom references for full-neighborhood DPA1 and DPA2."""

import pytest
import torch

from deepmd.pt_expt.model import (
    EnergyModel,
)
from deepmd.pt_expt.runtime import (
    env,
)

from ...common.dpmodel.test_vacuum_descriptor_graph import (
    make_model,
)


@pytest.mark.parametrize("kind", ["dpa1", "dpa2"])
def test_graph_vacuum_reference_preserves_parameter_gradients(kind: str) -> None:
    """Subtract a bounded isolated atom of each type from the full pair energy."""
    source = make_model(kind)
    descriptor = source.descriptor
    blocks = (
        [descriptor.se_atten]
        if kind == "dpa1"
        else [descriptor.repinit, descriptor.repformers]
    )
    for block in blocks:
        block.mean[...] = 0.3

    model = EnergyModel.deserialize(source.serialize()).to(env.DEVICE)
    source.fitting_net.vacuum_ref = False
    raw = EnergyModel.deserialize(source.serialize()).to(env.DEVICE)
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.2, 0.0]]],
        dtype=torch.float64,
        device=env.DEVICE,
    )
    atype = torch.tensor([[0, 1]], dtype=torch.int64, device=env.DEVICE)
    request = frozenset({"atom_energy"})
    actual = model(coord, atype, request=request)["atom_energy"]
    pair = raw(coord, atype, request=request)["atom_energy"]
    isolated = (coord.reshape(2, 1, 3), atype.reshape(2, 1))
    empty = raw(*isolated, request=request)["atom_energy"]
    raw.get_descriptor().disable_graph_lower()
    reference = raw(*isolated, request=request)["atom_energy"]
    assert (reference - empty).abs().max() > 1e-7
    expected = pair - reference.reshape_as(pair)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def gradients(
        energy: torch.Tensor, network: torch.nn.Module
    ) -> dict[str, torch.Tensor | None]:
        params = {k: p for k, p in network.named_parameters() if p.requires_grad}
        values = torch.autograd.grad(
            energy.sum(), tuple(params.values()), allow_unused=True, retain_graph=True
        )
        return dict(zip(params, values, strict=True))

    reference_grad = gradients(reference, raw.get_descriptor())
    assert any(g is not None and g.abs().max() > 1e-7 for g in reference_grad.values())
    torch.testing.assert_close(
        gradients(actual, model), gradients(expected, raw), rtol=1e-12, atol=1e-12
    )
