# SPDX-License-Identifier: LGPL-3.0-or-later
"""Per-block FFN depth in the DPA4 descriptor."""

from __future__ import (
    annotations,
)

from unittest.mock import (
    Mock,
)

import numpy as np
import pytest
import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.descriptors.dpa4 import (
    DescrptDPA4,
)

from .....cases.data.cluster import (
    make_inputs,
)
from .....cases.models.dpa4 import (
    dpa4_model_config,
    jitter_zero_arrays,
)
from .....cases.training.config import (
    normalize_model,
)
from ....support.dpa4_parity import (
    message_sensitive_descriptor,
)


def make_descriptor(**overrides: object) -> DescrptDPA4:
    """Build a small float64 DPA4 descriptor two blocks tall by default."""
    kwargs = {
        "ntypes": 2,
        "sel": 8,
        "rcut": 4.0,
        "channels": 16,
        "n_radial": 8,
        "lmax": 2,
        "l_schedule": [2, 2],
        "mmax": 1,
        "grid_branch": [1, 1, 1],
        "s2_activation": [False, True],
        "random_gamma": False,
        "precision": "float64",
        "seed": 42,
    }
    kwargs.update(overrides)
    return DescrptDPA4(**kwargs).cpu().eval()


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
    as_integer = make_descriptor(ffn_blocks=2, mixing_layers=1)
    as_list = make_descriptor(ffn_blocks=[2, 2], mixing_layers=[1, 1])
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
    descriptor = make_descriptor(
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
    descriptor = make_descriptor(ffn_neurons=32, ffn_blocks=[1, 3])
    widths = {ffn.hidden_channels for block in descriptor.blocks for ffn in block.ffns}
    assert widths == {32}


@pytest.mark.parametrize(
    ("key", "reason"),
    [
        ("radial_embedding.net.0.matrix", r"RadialMLP.*0\.matrix"),
        ("blocks.0.so2_conv.adamw_attn_logit_w", "SO2Convolution.*adamw_attn_logit_w"),
    ],
)
def test_descriptor_requires_configured_weights(key: str, reason: str) -> None:
    """Every active projection must restore its trained weights."""
    data = make_descriptor(n_atten_head=1).serialize()
    del data["@variables"][key]
    with pytest.raises(ValueError, match=reason):
        DescrptDPA4.deserialize(data)


@pytest.mark.parametrize(
    ("key", "shape"),
    [
        ("film_scale_strength_log", (16,)),
        ("env_seed_embedding.rbf_proj_layer1.matrix", (1, 32)),
        ("radial_embedding.net.0.matrix", (1, 16)),
        ("blocks.0.adam_ffn_layer_scales.0", (1,)),
        ("blocks.0.so2_conv.so2_linears.0.weight_m.0", (64, 32)),
        ("blocks.0.so2_conv.adamw_attn_logit_w", (1, 1, 1)),
        ("blocks.0.so2_conv.node_wise_grid_product.frame_expand.weight", (3, 1, 48)),
    ],
)
def test_descriptor_rejects_inconsistent_weight_shapes(
    key: str, shape: tuple[int, ...]
) -> None:
    """Broadcasting and reshaping must not redefine a configured projection."""
    data = make_descriptor(
        n_atten_head=1, layer_scale=True, node_wise_so3=True
    ).serialize()
    data["@variables"][key] = np.zeros(shape)
    with pytest.raises(ValueError, match="must have shape"):
        DescrptDPA4.deserialize(data)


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
    model = get_model(config)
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
