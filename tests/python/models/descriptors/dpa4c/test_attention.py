# SPDX-License-Identifier: LGPL-3.0-or-later
"""Message passing, equivariant transport and block cutoffs."""

import copy
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa4c import (
    DescrptDPA4C,
)
from deepmd.dpmodel.descriptor.dpa4c_nn import (
    BlockAttention,
)
from deepmd.dpmodel.math.cartesian_harmonics import (
    build_angular_basis,
)

from .support import (
    ATYPE,
    BLOCK_CONFIG,
    COORD,
    evaluate,
    orthogonal_matrix,
    randomize_attentions,
)

pytestmark = pytest.mark.cpu_ci


def test_further_block_is_the_identity_at_initialization() -> None:
    single = DescrptDPA4C(rcut=3.0, **BLOCK_CONFIG)
    multi_block = DescrptDPA4C(rcut=[3.0, 2.5], n_blocks=2, **BLOCK_CONFIG)
    assert multi_block.get_dim_out() == single.get_dim_out()
    # Every output map starts at zero, so every block reproduces the
    # moments of the first.
    np.testing.assert_allclose(
        evaluate(multi_block), evaluate(single), atol=1e-14, rtol=0.0
    )


def test_further_blocks_are_o3_invariant_and_alter_the_descriptor() -> None:
    single = DescrptDPA4C(rcut=3.0, **BLOCK_CONFIG)
    multi_block = randomize_attentions(
        DescrptDPA4C(rcut=[3.0, 2.5, 2.5], n_blocks=3, **BLOCK_CONFIG)
    )
    reference = evaluate(multi_block)
    assert np.max(np.abs(reference - evaluate(single))) > 1e-3
    rng = np.random.default_rng(61)
    for determinant in (1.0, -1.0):
        rotation = orthogonal_matrix(rng, determinant)
        np.testing.assert_allclose(
            evaluate(multi_block, COORD @ rotation.T),
            reference,
            atol=1e-11,
            rtol=1e-11,
        )


def test_large_half_precision_key_preserves_direction() -> None:
    block = BlockAttention([8, 6, 4], 16, precision="float16", seed=17)
    projection = block.key_projections[0]
    projection.w.fill(0.0)
    projection.w[0, 0] = 1.0
    moments = np.zeros((2, block.degree_offsets[-1]), dtype=np.float16)
    moments[0, 8] = 300.0
    moments[1, 14] = 300.0
    sources, _ = block.node_features(moments, np.zeros((2, 16), dtype=np.float16))
    keys = sources[:, : 3 * block.HEADS : block.HEADS]
    expected = np.eye(2, 3) * 300.0 / np.sqrt(1.0 + (300.0 / block.KEY_KNEE) ** 2)
    np.testing.assert_allclose(keys, expected, rtol=1e-3, atol=0)


def test_block_attention_matches_the_explicit_terms() -> None:
    descriptor = randomize_attentions(
        DescrptDPA4C(rcut=[3.0, 2.0], n_blocks=2, **BLOCK_CONFIG)
    )
    block = descriptor.attentions[0]
    rng = np.random.default_rng(67)
    n_node, n_edge, channels = 3, 7, 32
    heads = block.HEADS
    moments = rng.normal(size=(n_node, descriptor.degree_offsets[-1]))
    invariants = rng.normal(size=(n_node, block.descriptor_dim))
    direction = rng.normal(size=(n_edge, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    basis = build_angular_basis(direction, 3)
    src = rng.integers(0, n_node, size=n_edge)
    dst = rng.integers(0, n_node, size=n_edge)
    amplitude = rng.normal(size=(n_edge, channels))
    envelope = rng.uniform(0.0, 1.0, size=n_edge)
    block_envelope = rng.uniform(0.0, 1.0, size=n_edge)
    rescaled, transport = block.call(
        *block.node_features(moments, invariants),
        amplitude,
        basis,
        envelope,
        block_envelope,
        src,
        dst,
    )

    def saturate(value: np.ndarray, knee: float) -> np.ndarray:
        return value / np.sqrt(1.0 + (value / knee) ** 2)

    # Every head of every degree of the source is saturated by its norm,
    # and the fields read it along the reversed bond, which flips the
    # sign of every odd degree.
    keys, fields = [], []
    for degree, projection in enumerate(block.key_projections, start=1):
        start, end = descriptor.degree_offsets[degree : degree + 2]
        moment = moments[src, start:end].reshape(
            n_edge, 2 * degree + 1, descriptor.degree_channels[degree]
        )
        key = np.einsum("emc,ch->emh", moment, projection.w)
        key /= np.sqrt(1.0 + np.sum(key**2, axis=1, keepdims=True) / block.KEY_KNEE**2)
        keys.append(key)
        fields.append(
            (-1.0) ** degree
            * np.einsum("em,emh->eh", basis[:, degree**2 : (degree + 1) ** 2], key)
        )
    keys = np.concatenate(keys, axis=1)
    fields = np.stack(fields, axis=1)
    state_input = saturate(invariants, block.STATE_KNEE)[src]
    amplitude_input = saturate(amplitude, block.AMPLITUDE_KNEE)
    field = np.einsum("elh,lh->eh", fields, block.adam_field_gain)
    hidden = (
        block.hidden_state.call(state_input)
        + block.hidden_field.call(fields.reshape(n_edge, -1))
        + block.hidden_amplitude.call(amplitude_input)
    )
    logit = (
        field[:, np.arange(channels) % heads]
        + block.state_encoder.call(state_input)
        + block.hidden_output.call(hidden / (1.0 + np.exp(-hidden)))
    )
    np.testing.assert_allclose(
        rescaled,
        amplitude * (1.0 + block_envelope[:, None] * np.tanh(logit)),
        atol=1e-12,
        rtol=1e-12,
    )

    # The keys reach the centers through an envelope-weighted softmax of
    # the capped logits of the leading channels, with a null mass.
    cap = block.LOGIT_CAP
    mass = (envelope * block_envelope)[:, None] ** 2 * np.exp(
        cap * np.tanh(logit[:, :heads] / cap)
    )
    null = np.log1p(
        np.exp(block.null_mass.call(saturate(invariants, block.STATE_KNEE)))
    )
    denominator = null + block.NULL_FLOOR
    numerator = np.zeros((n_node, keys.shape[1], heads))
    weight = mass * block.transport_radial.call(amplitude_input)
    for edge in range(n_edge):
        denominator[dst[edge]] += mass[edge]
        numerator[dst[edge]] += weight[edge] * keys[edge]
    reduced = numerator / denominator[:, None, :]
    expected, start = [], 0
    for degree, output in enumerate(block.transport_outputs, start=1):
        size = 2 * degree + 1
        expected.append(
            np.einsum(
                "nmh,hc->nmc", reduced[:, start : start + size], output.w
            ).reshape(n_node, -1)
        )
        start += size
    np.testing.assert_allclose(
        transport, np.concatenate(expected, axis=1), atol=1e-12, rtol=1e-12
    )


def test_block_factor_is_bounded_and_saturates_far_from_the_data() -> None:
    descriptor = randomize_attentions(
        DescrptDPA4C(rcut=[3.0, 2.0], n_blocks=2, **BLOCK_CONFIG)
    )
    block = descriptor.attentions[0]
    rng = np.random.default_rng(71)
    moments = 1.0e6 * rng.normal(size=(4, descriptor.degree_offsets[-1]))
    direction = rng.normal(size=(9, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    basis = build_angular_basis(direction, 3)
    distance = np.linspace(0.5, 2.8, 9)
    src = rng.integers(0, 4, size=9)

    def factor(invariants: np.ndarray) -> np.ndarray:
        return block.call(
            *block.node_features(moments, invariants),
            np.ones((9, 32)),
            basis,
            np.ones(9),
            descriptor.block_envelopes[0].call(distance),
            src,
            np.zeros(9, dtype=np.int64),
        )[0]

    far = 1.0e6 * rng.normal(size=(4, block.descriptor_dim))
    value = factor(far)
    # The factor lies in [0, 2] whatever its inputs, and equals one on
    # every edge beyond the cutoff of the block.
    assert value.shape == (9, 32)
    assert np.all((value >= 0.0) & (value <= 2.0))
    np.testing.assert_array_equal(value[distance >= 2.0], 1.0)

    # The saturation acts per component: a component far beyond the knee
    # loses its slope, while one near the data keeps it.
    moments = np.zeros_like(moments)
    near = 0.3 * rng.normal(size=(4, block.descriptor_dim))
    far = 100.0 * rng.normal(size=(4, block.descriptor_dim))

    def slopes(invariants: np.ndarray) -> np.ndarray:
        base = factor(invariants)
        step = 1.0e-6
        result = []
        for component in range(block.descriptor_dim):
            shifted = invariants.copy()
            shifted[:, component] += step
            result.append(np.max(np.abs(factor(shifted) - base)) / step)
        return np.asarray(result)

    outside = np.all(np.abs(far) > 50.0, axis=0)
    assert outside.sum() > 0
    assert slopes(far)[outside].max() < 1e-3 * slopes(near).mean()


def test_further_block_reads_the_second_shell() -> None:
    # Atom 2 lies within the cutoff of atom 1 only, so the descriptor of
    # atom 0 sees it through the second block alone.
    coord = np.array([[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.9, 0.3, 0.0]]])
    moved = coord.copy()
    moved[0, 2] += [0.0, 0.2, 0.1]
    atype = np.zeros((1, 3), dtype=np.int64)
    config = {**BLOCK_CONFIG, "ntypes": 1, "channels": 16, "lmax": 2}
    single = DescrptDPA4C(rcut=2.5, **config)
    multi_block = randomize_attentions(
        DescrptDPA4C(rcut=[2.5, 2.5], n_blocks=2, **config)
    )
    assert not single.has_message_passing()
    assert multi_block.has_message_passing()
    assert multi_block.has_message_passing_across_ranks()

    def change(descriptor: DescrptDPA4C) -> float:
        return np.max(
            np.abs(
                evaluate(descriptor, moved, atype)[0, 0]
                - evaluate(descriptor, coord, atype)[0, 0]
            )
        )

    assert change(single) == 0.0
    assert change(multi_block) > 1e-6


def test_block_attention_record_roundtrip_preserves_state_and_gradients() -> None:
    """Portable records preserve multi-block outputs, checkpoint state and gradients."""
    import torch

    from deepmd.execution.descriptors.dpa4c import DescrptDPA4C as PTDescrptDPA4C
    from deepmd.execution.descriptors.dpa4c_nn import BlockAttention as PTBlockAttention
    from deepmd.train.update.hybrid_muon import (
        parameter_roles,
    )

    config = {
        "rcut": [3.0, 2.5],
        "n_blocks": 2,
        "ntypes": 2,
        "channels": 16,
        "lmax": 2,
        "n_radial": 4,
        "precision": "float64",
        "seed": 17,
    }
    descriptor = randomize_attentions(DescrptDPA4C(**config))
    record = descriptor.serialize()
    dp_restored = DescrptDPA4C.deserialize(record)
    pt_restored = PTDescrptDPA4C.deserialize(record)
    pt_loaded = PTDescrptDPA4C(**{**config, "seed": 99})
    pt_loaded.load_state_dict(pt_restored.state_dict(), strict=True)

    expected = evaluate(descriptor)
    np.testing.assert_array_equal(evaluate(dp_restored), expected)

    device = pt_restored.mean.device
    coord = torch.tensor(COORD, device=device, requires_grad=True)
    atype = torch.tensor(ATYPE, device=device)
    actual = evaluate(pt_restored, coord, atype)
    np.testing.assert_allclose(
        actual.detach().cpu().numpy(), expected, atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(
        evaluate(pt_loaded, coord.detach(), atype).detach().cpu().numpy(),
        expected,
        atol=1e-12,
        rtol=1e-12,
    )

    # Second-order force loss reaches every parameter of the restored block.
    attn_params = dict(pt_restored.attentions[0].named_parameters())
    assert attn_params
    (force_grad,) = torch.autograd.grad(actual.square().sum(), coord, create_graph=True)
    param_grads = torch.autograd.grad(
        force_grad.square().mean(), tuple(attn_params.values())
    )
    for name, grad in zip(attn_params, param_grads, strict=True):
        assert torch.isfinite(grad).all(), name
        assert torch.count_nonzero(grad), name

    # Checkpoint key order, trainability split and optimizer roles survive round-trip.
    for trainable in (True, False):
        fresh = PTBlockAttention(
            [8, 6, 4], 16, precision="float64", trainable=trainable, seed=11
        )
        restored = PTBlockAttention.deserialize(fresh.serialize())
        assert list(restored.state_dict()) == list(fresh.state_dict())
        for key, tensor in fresh.state_dict().items():
            assert torch.equal(restored.state_dict()[key], tensor), key
        assert [
            (name, tuple(p.shape), p.dtype, p.requires_grad)
            for name, p in restored.named_parameters()
        ] == [
            (name, tuple(p.shape), p.dtype, p.requires_grad)
            for name, p in fresh.named_parameters()
        ]
        assert [
            (name, tuple(b.shape), b.dtype) for name, b in restored.named_buffers()
        ] == [(name, tuple(b.shape), b.dtype) for name, b in fresh.named_buffers()]
        assert parameter_roles(restored) == parameter_roles(fresh)


def test_block_attention_deserialize_rejects_malformed_dimensions() -> None:
    """Malformed layer rosters, list lengths and key weight dimensions are rejected."""
    from deepmd.execution.descriptors.dpa4c_nn import BlockAttention as PTBlockAttention

    base = BlockAttention([8, 6, 4], 16, precision="float64", seed=17).serialize()

    def mutate(edit: Callable[[dict[str, Any]], Any]) -> dict[str, Any]:
        payload = copy.deepcopy(base)
        edit(payload)
        return payload

    def change_bias(name: str, value: np.ndarray | None) -> dict[str, Any]:
        payload = copy.deepcopy(base)
        layer = payload["layers"][name]
        layer["bias"] = value is not None
        layer["@variables"]["b"] = value
        return payload

    def shrink_state_encoder(payload: dict[str, Any]) -> None:
        encoder = payload["layers"]["state_encoder"]
        encoder["mlp_layers"] = [12, 16, 8]
        encoder["@variables"]["0.matrix"] = np.zeros((12, 32), dtype=np.float64)

    cases = [
        (
            "adam_field_gain",
            mutate(
                lambda d: d["@variables"].__setitem__(
                    "adam_field_gain", np.zeros((1, 2), dtype=np.float64)
                )
            ),
        ),
        ("Invalid layers", mutate(lambda d: d["layers"].pop("null_mass"))),
        ("key_projections", mutate(lambda d: d["layers"]["key_projections"].pop())),
        (
            r"hidden_state\.w",
            mutate(
                lambda d: d["layers"]["hidden_state"]["@variables"].__setitem__(
                    "w", np.zeros((9, 8), dtype=np.float64)
                )
            ),
        ),
        (
            r"key_projections\.0\.w",
            mutate(
                lambda d: d["layers"]["key_projections"][0]["@variables"].__setitem__(
                    "w", np.zeros((9, 2), dtype=np.float64)
                )
            ),
        ),
        ("hidden_state", change_bias("hidden_state", np.zeros(8, dtype=np.float64))),
        ("null_mass", change_bias("null_mass", None)),
        ("Output width", change_bias("null_mass", np.zeros(3, dtype=np.float64))),
        ("mlp_layers", mutate(shrink_state_encoder)),
        (
            r"0\.matrix",
            mutate(
                lambda d: d["layers"]["state_encoder"]["@variables"].pop("0.matrix")
            ),
        ),
    ]

    for cls in (BlockAttention, PTBlockAttention):
        for pattern, payload in cases:
            with pytest.raises(ValueError, match=pattern):
                cls.deserialize(payload)


def test_half_precision_transport_stays_finite_for_small_null_mass() -> None:
    """Float16 transport promotes softmax weights and avoids 1/denom NaN gradients."""
    import torch

    from deepmd.execution.descriptors.dpa4c_nn import BlockAttention as PTBlockAttention

    grads_by_precision = {}
    for precision, dtype in (("float16", torch.float16), ("float32", torch.float32)):
        block = PTBlockAttention([8, 4, 4], 16, precision=precision, seed=17).cpu()
        gen = torch.Generator().manual_seed(99)
        with torch.no_grad():
            for param in block.parameters():
                if param.abs().max() == 0:
                    param.copy_(
                        torch.randn(param.shape, generator=gen, dtype=torch.float32).to(
                            dtype
                        )
                        * 0.2
                    )
            block.null_mass.b.fill_(-12.0)
        torch.manual_seed(0)
        moments = (
            torch.randn((2, block.degree_offsets[-1]), dtype=torch.float32)
            .to(dtype)
            .requires_grad_(True)
        )
        invariants = (
            torch.randn((2, 16), dtype=torch.float32).to(dtype).requires_grad_(True)
        )
        sources, centers = block.node_features(moments, invariants)
        amplitude = (
            torch.randn((1, 8), dtype=torch.float32).to(dtype).requires_grad_(True)
        )
        basis = torch.ones((1, 9), dtype=dtype)
        env = torch.tensor([0.01], dtype=dtype, requires_grad=True)
        block_env = torch.tensor([0.01], dtype=dtype, requires_grad=True)
        src = torch.tensor([0], dtype=torch.int64)
        dst = torch.tensor([0], dtype=torch.int64)
        rescaled, transport = block(
            sources, centers, amplitude, basis, env, block_env, src, dst
        )
        assert transport.dtype == dtype
        grads = torch.autograd.grad(
            transport.sum() + rescaled.sum(), (centers, env, moments)
        )
        assert all(torch.isfinite(g).all() for g in grads)
        grads_by_precision[precision] = grads[1].float()

    torch.testing.assert_close(
        grads_by_precision["float16"],
        grads_by_precision["float32"],
        rtol=5e-2,
        atol=0,
    )
