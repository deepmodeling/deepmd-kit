# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame-dependent type and pair features for charged molecules."""

import math

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from tests.cases.data.cluster import (
    five_atom_cluster,
)
from tests.python.models.descriptors.dpa4c.features.descriptor_inputs import (
    CONFIG,
    build_graph,
    dense_inputs,
    make_charge_descriptor,
)

pytestmark = pytest.mark.cpu_ci

#: Frame conditions exercised by the charge-state tests, as
#: ``[charge, multiplicity]`` pairs.
NEUTRAL_SINGLET = np.array([[0.0, 1.0]])
CATION_TRIPLET = np.array([[2.0, 3.0]])


def evaluate_conditioned(
    descriptor: DescrptDPA4C,
    charge_spin: np.ndarray | None,
    coord: np.ndarray | None = None,
    atype: np.ndarray | None = None,
) -> torch.Tensor:
    """Evaluate a charge-conditioned descriptor on the graph interface."""
    graph, atype_local = build_graph(descriptor, coord, atype)
    condition = None if charge_spin is None else descriptor.mean.new_tensor(charge_spin)
    return descriptor.call_graph(graph, atype_local, charge_spin=condition).invariant


def test_an_untrained_condition_head_reproduces_the_plain_descriptor() -> None:
    """A zero-initialized head preserves unconditioned features for both frame states."""
    plain = DescrptDPA4C(**CONFIG)
    assert plain.charge_spin_embedding is None
    assert not plain.supports_charge_spin()
    assert plain.get_dim_chg_spin() == 0
    assert not plain.has_default_chg_spin()

    conditioned = make_charge_descriptor(activate=False)
    reference = evaluate_conditioned(plain, None)
    for condition in (NEUTRAL_SINGLET, CATION_TRIPLET):
        assert torch.equal(
            evaluate_conditioned(conditioned, condition),
            reference,
        )


@torch.no_grad()
def test_each_condition_route_reaches_the_descriptor() -> None:
    """The single-block type and pair routes change disjoint feature columns."""
    descriptor = make_charge_descriptor()
    weight = descriptor.charge_spin_embedding.network.layers[-1].w
    original = weight.clone()
    geometry, types = (
        slice(None, -descriptor.channels),
        slice(-descriptor.channels, None),
    )
    for changed, fixed, route in (
        (types, geometry, slice(None, descriptor.channels)),
        (geometry, types, slice(descriptor.channels, None)),
    ):
        weight.zero_()
        weight[:, route] = original[:, route]
        neutral = evaluate_conditioned(descriptor, NEUTRAL_SINGLET)
        # Perturb charge and multiplicity independently at fixed geometry.
        for condition in ([[2.0, 1.0]], [[0.0, 3.0]]):
            result = evaluate_conditioned(descriptor, np.array(condition))
            assert not torch.allclose(neutral[:, changed], result[:, changed])
            assert torch.equal(neutral[:, fixed], result[:, fixed])


def test_frames_carry_independent_conditions() -> None:
    """A batched evaluation must agree with per-frame evaluations.

    Each frame occupies one contiguous block of the flat node axis and an
    edge inherits the frame of the centre it reduces onto, so a batch of
    mixed charge states is only correct if that map is exact.
    """
    positions, site_types = five_atom_cluster()
    descriptor = make_charge_descriptor()
    shifted = positions.copy()
    shifted[0, 1] += 0.05
    batched = evaluate_conditioned(
        descriptor,
        np.concatenate([NEUTRAL_SINGLET, CATION_TRIPLET], axis=0),
        np.concatenate([positions, shifted], axis=0),
        np.concatenate([site_types, site_types], axis=0),
    )
    torch.testing.assert_close(
        batched,
        torch.cat(
            [
                evaluate_conditioned(descriptor, NEUTRAL_SINGLET, positions),
                evaluate_conditioned(descriptor, CATION_TRIPLET, shifted),
            ],
            dim=0,
        ),
        atol=1e-12,
        rtol=1e-12,
    )


def test_a_frame_condition_preserves_rotation_invariance() -> None:
    # The condition is a pair of scalars, so it may not disturb the O(3)
    # invariance the readout establishes.
    positions, _ = five_atom_cluster()
    descriptor = make_charge_descriptor()
    angle = 0.7
    rotation = np.array(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    torch.testing.assert_close(
        evaluate_conditioned(descriptor, CATION_TRIPLET, positions @ rotation.T),
        evaluate_conditioned(descriptor, CATION_TRIPLET),
        atol=1e-12,
        rtol=1e-12,
    )


def test_a_missing_condition_falls_back_to_the_configured_default() -> None:
    descriptor = make_charge_descriptor()
    assert torch.equal(
        evaluate_conditioned(descriptor, None),
        evaluate_conditioned(descriptor, NEUTRAL_SINGLET),
    )


def test_a_missing_condition_without_a_default_is_an_error() -> None:
    descriptor = make_charge_descriptor(default_chg_spin=None)
    with pytest.raises(ValueError, match="requires a frame `charge_spin`"):
        evaluate_conditioned(descriptor, None)


def test_the_dense_interface_conditions_on_the_frame_state() -> None:
    # The dense adapter is the reference path of the common descriptor ABI;
    # dropping the condition there would be silent.
    descriptor = make_charge_descriptor()
    coord_ext, atype_ext, mapping, nlist = dense_inputs(descriptor)
    dense = descriptor(
        coord_ext,
        atype_ext,
        nlist,
        mapping=mapping,
        charge_spin=descriptor.mean.new_tensor(CATION_TRIPLET),
    )[0]
    torch.testing.assert_close(
        dense.reshape(-1, descriptor.get_dim_out()),
        evaluate_conditioned(descriptor, CATION_TRIPLET),
        atol=1e-12,
        rtol=1e-12,
    )


def test_serialization_preserves_the_conditioned_descriptor() -> None:
    descriptor = make_charge_descriptor()
    data = descriptor.serialize()
    restored = DescrptDPA4C.deserialize(data)
    assert restored.get_default_chg_spin() == descriptor.get_default_chg_spin()
    torch.testing.assert_close(
        evaluate_conditioned(restored, CATION_TRIPLET),
        evaluate_conditioned(descriptor, CATION_TRIPLET),
        atol=1e-14,
        rtol=1e-12,
    )
    with pytest.raises(ValueError, match=r"missing.*charge_spin_embedding"):
        DescrptDPA4C.deserialize({**data, "charge_spin_embedding": None})
    with pytest.raises(ValueError, match=r"unexpected.*charge_spin_embedding"):
        DescrptDPA4C.deserialize({**data, "add_chg_spin_ebd": False})


def test_the_frozen_pair_cache_reproduces_the_per_edge_route() -> None:
    """At fixed charge and spin, the pair cache reproduces per-edge conditioning."""
    descriptor = make_charge_descriptor()
    type_embedding = descriptor.type_embedding()
    _type_shift, pair_hidden_bias = descriptor.charge_spin_embedding(
        descriptor.mean.new_tensor(CATION_TRIPLET)
    )
    folded = descriptor.pair_film(type_embedding, hidden_bias=pair_hidden_bias[0])
    pre_activation, base_shift = descriptor.pair_film.pair_latent(type_embedding)
    pair_index = torch.arange(pre_activation.shape[0], device=pre_activation.device)
    per_edge = descriptor.build_pair_conditioning(
        (pre_activation, base_shift),
        pair_index,
        pair_hidden_bias.expand(len(pair_index), -1),
    )
    for cache, edge in zip(folded, per_edge, strict=True):
        if cache is None:
            assert edge is None
        else:
            torch.testing.assert_close(edge, cache, atol=1e-14, rtol=1e-12)


def test_the_padding_type_keeps_its_zero_centre_features() -> None:
    """The condition shifts only the real rows of the centre type table.

    Compressed inference conditions a frozen table whose padding row stays
    zero. The per-edge route must preserve that row as well.
    """
    descriptor = make_charge_descriptor()
    type_embedding = descriptor.type_embedding()
    atype = torch.tensor([0, 1, descriptor.ntypes], device=type_embedding.device)
    type_shift, _pair_hidden_bias = descriptor.charge_spin_embedding(
        descriptor.mean.new_tensor(CATION_TRIPLET)
    )
    features = descriptor.build_center_type_features(
        type_embedding,
        atype,
        type_shift.expand(len(atype), -1),
    )
    assert not torch.count_nonzero(features[2])
    assert not torch.allclose(features[0], type_embedding[0])
