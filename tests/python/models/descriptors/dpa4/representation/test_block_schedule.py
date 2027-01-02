# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)
from unittest.mock import (
    Mock,
)

import numpy as np
import torch

from deepmd.dpmodel import (
    build,
)
from tests.cases.data.cluster import (
    make_inputs,
)
from tests.cases.model_inputs.dpa4 import (
    dpa4_model_config,
    jitter_zero_arrays,
    message_sensitive_descriptor,
)
from tests.cases.training.config import (
    normalize_model,
)
from tests.python.models.descriptors.dpa4.representation.inputs import (
    scheduled_descriptor,
)

if TYPE_CHECKING:
    import pytest

    from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
        DescrptDPA4,
    )


def run_forward(
    descriptor: DescrptDPA4, inputs: tuple[np.ndarray, np.ndarray, np.ndarray]
) -> torch.Tensor:
    """Return the descriptor output of one forward pass."""
    return descriptor(*(torch.from_numpy(value) for value in inputs))[0]


def test_identical_list_reproduces_integer_path() -> None:
    """An all-equal list yields the same parameters and outputs as the integer.

    The serialized config echoes the option form the user wrote, so only the
    parameter tree and the forward output are compared here.
    """
    as_integer = scheduled_descriptor(ffn_blocks=2, mixing_layers=1)
    as_list = scheduled_descriptor(ffn_blocks=[2, 2], mixing_layers=[1, 1])
    np.testing.assert_equal(
        as_list.serialize()["@variables"], as_integer.serialize()["@variables"]
    )
    as_integer, as_list = (
        message_sensitive_descriptor(model, seed=22) for model in (as_integer, as_list)
    )
    inputs = make_inputs(ntypes=2, nf=1, nnei=12)
    assert torch.equal(run_forward(as_list, inputs), run_forward(as_integer, inputs))
    as_list.share_params(as_integer, shared_level=0)
    source = as_integer.blocks[1].ffns[1]
    target = as_list.blocks[1].ffns[1]
    assert source.so3_linear_1.weight is target.so3_linear_1.weight
    assert source.so3_linear_2.weight is target.so3_linear_2.weight


@torch.no_grad()
def test_moe_routes_follow_the_per_block_schedule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An identifiable expert contribution reaches each FFN and the scalar readout."""
    descriptor = scheduled_descriptor(
        l_schedule=[2, 3, 4, 4], ffn_blocks=[1, 1, 2, 2], moe={"n_experts": 2}
    )
    first, second, third, fourth = descriptor.blocks
    units = [
        first.ffns[0],
        second.ffns[0],
        third.ffns[0],
        third.ffns[1],
        fourth.ffns[0],
        fourth.ffns[1],
        *descriptor.readout_pre_layers,
        descriptor.output_ffn,
    ]
    probability = torch.arange(1, len(units) + 1, dtype=torch.float64) / (
        len(units) + 1
    )
    router = descriptor.expert_router
    router.adamw_head.zero_()
    router.head_bias.copy_(
        torch.stack([probability, 1 - probability], dim=1).log().ravel()
    )
    for unit in units:
        unit.so3_linear_1.expert_weight[0].fill_(1.0)
        monkeypatch.setattr(unit, "_forward", Mock(wraps=unit._forward))
    result = run_forward(descriptor, make_inputs(ntypes=2, nf=1, nnei=12))
    assert torch.isfinite(result).all()
    for unit, expected in zip(units, probability, strict=True):
        route = unit._forward.call_args.args[1]
        delta = route.map(0).weight - unit.so3_linear_1.weight
        torch.testing.assert_close(
            delta, expected.expand_as(delta), rtol=1e-12, atol=1e-12
        )


def test_ffn_neurons_sets_the_hidden_width_independently() -> None:
    """``ffn_neurons`` fixes the FFN hidden width regardless of the depth."""
    descriptor = scheduled_descriptor(ffn_neurons=32, ffn_blocks=[1, 3])
    widths = {ffn.hidden_channels for block in descriptor.blocks for ffn in block.ffns}
    assert widths == {32}


def test_model_roundtrip_keeps_the_schedule() -> None:
    """Check the FFN schedule from normalized input through the restored model."""
    model_config = dpa4_model_config()
    model_config["type"] = "standard"
    schedule = [1, 1, 2, 2]
    model_config["descriptor"].update(
        l_schedule=[2, 3, 4, 4], ffn_blocks=schedule, random_gamma=False
    )
    config = normalize_model(model_config)
    assert config["descriptor"]["ffn_blocks"] == schedule
    model = build(config)
    model = type(model).deserialize(
        jitter_zero_arrays(model.serialize(), np.random.default_rng(29))
    )
    descriptor = model.atomic_model.descriptor.cpu().eval()
    rebuilt = (
        type(model).deserialize(model.serialize()).cpu().eval().atomic_model.descriptor
    )
    for candidate in (descriptor, rebuilt):
        assert candidate.ffn_blocks == schedule
        assert candidate.ffn_block_schedule == schedule
        assert [len(block.ffns) for block in candidate.blocks] == schedule
    np.testing.assert_equal(rebuilt.serialize(), descriptor.serialize())
    inputs = make_inputs(ntypes=2, nf=1, nnei=12)
    expected = run_forward(descriptor, inputs)
    assert expected.shape == (*inputs[1].shape, descriptor.get_dim_out())
    assert torch.isfinite(expected).all()
    isolated = run_forward(descriptor, (*inputs[:2], np.full_like(inputs[2], -1)))
    assert not torch.allclose(expected, isolated)
    assert torch.equal(run_forward(rebuilt, inputs), expected)
