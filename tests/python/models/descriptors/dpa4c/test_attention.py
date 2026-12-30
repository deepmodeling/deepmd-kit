# SPDX-License-Identifier: LGPL-3.0-or-later
"""Message passing, equivariant transport and block cutoffs."""

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa4c import (
    DescrptDPA4C,
)
from deepmd.dpmodel.descriptor.dpa4c_nn import (
    build_angular_basis,
)

from .support import (
    COORD,
    evaluate,
    randomize_attentions,
)

pytestmark = pytest.mark.cpu_ci

BLOCK_CONFIG = {
    "ntypes": 2,
    "channels": 32,
    "lmax": 3,
    "precision": "float64",
    "seed": 61,
}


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
        rotation, upper = np.linalg.qr(rng.normal(size=(3, 3)))
        rotation = rotation * np.sign(np.diag(upper))
        if np.linalg.det(rotation) * determinant < 0.0:
            rotation[:, 0] *= -1.0
        np.testing.assert_allclose(
            evaluate(multi_block, COORD @ rotation.T),
            reference,
            atol=1e-11,
            rtol=1e-11,
        )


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
        block.source_features(moments, invariants),
        block.center_features(invariants),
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
        # The SiLU of the state encoder overflows its exponential at the
        # largest inputs and saturates exactly, which is the limit tested.
        with np.errstate(over="ignore"):
            return block.call(
                block.source_features(moments, invariants),
                block.center_features(invariants),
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


def test_multi_block_descriptor_roundtrips_and_rejects_invalid_cutoffs() -> None:
    descriptor = randomize_attentions(
        DescrptDPA4C(rcut=[3.0, 2.5, 2.0], n_blocks=3, **BLOCK_CONFIG)
    )
    data = descriptor.serialize()
    assert data["rcut"] == [3.0, 2.5, 2.0]
    assert data["n_blocks"] == 3
    restored = DescrptDPA4C.deserialize(data)
    assert restored.block_rcut == [3.0, 2.5, 2.0]
    # One cutoff applies to every block and serializes as one value.
    uniform = DescrptDPA4C(rcut=3.0, n_blocks=2, **BLOCK_CONFIG)
    assert uniform.block_rcut == [3.0, 3.0]
    assert uniform.serialize()["rcut"] == 3.0
    assert DescrptDPA4C.deserialize(uniform.serialize()).block_rcut == [3.0, 3.0]
    # A record of format 2 carries one cutoff and one block.
    legacy = DescrptDPA4C(rcut=3.0, **BLOCK_CONFIG).serialize()
    assert legacy["rcut"] == 3.0
    assert not DescrptDPA4C.deserialize(legacy).attentions
    legacy["@version"] = 2
    del legacy["attentions"], legacy["n_blocks"]
    assert not DescrptDPA4C.deserialize(legacy).attentions
    assert restored.get_rcut() == 3.0
    np.testing.assert_array_equal(evaluate(restored), evaluate(descriptor))
    with pytest.raises(ValueError, match="must not increase"):
        DescrptDPA4C(rcut=[2.5, 3.0], n_blocks=2, **BLOCK_CONFIG)
    for radius in (0.0, float("nan")):
        with pytest.raises(ValueError, match="positive"):
            DescrptDPA4C(rcut=[3.0, radius], n_blocks=2, **BLOCK_CONFIG)
    with pytest.raises(ValueError, match=r"lists 2 cutoff\(s\)"):
        DescrptDPA4C(rcut=[3.0, 2.5], n_blocks=3, **BLOCK_CONFIG)
    with pytest.raises(ValueError, match=r"lists 2 cutoff\(s\)"):
        DescrptDPA4C(rcut=[3.0, 2.5], **BLOCK_CONFIG)
    for invalid in (0, 1.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            DescrptDPA4C(rcut=3.0, n_blocks=invalid, **BLOCK_CONFIG)
    # A record whose blocks disagree with its block count is rejected.
    mismatched = data.copy()
    mismatched["n_blocks"] = 2
    mismatched["rcut"] = [3.0, 2.5]
    with pytest.raises(ValueError, match="further blocks"):
        DescrptDPA4C.deserialize(mismatched)
