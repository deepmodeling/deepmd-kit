# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame-dependent type and pair features for charged molecules."""

import math

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa4c import (
    DescrptDPA4C,
)

from .support import (
    ATYPE,
    CONFIG,
    COORD,
    build_graph,
    dense_inputs,
    evaluate,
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
    coord: np.ndarray = COORD,
    atype: np.ndarray = ATYPE,
) -> np.ndarray:
    """Evaluate a charge-conditioned descriptor on the graph interface."""
    graph, atype_local = build_graph(descriptor, coord, atype)
    return descriptor.call_graph(graph, atype_local, charge_spin=charge_spin).invariant


def charge_route_heads(descriptor: DescrptDPA4C) -> tuple[np.ndarray, np.ndarray]:
    """Split the condition output head into its two routes.

    Returns
    -------
    type_route
        Head restricted to the centre type-embedding columns.
    pair_route
        Head restricted to the ordered pair encoder columns.
    """
    weight = descriptor.charge_spin_embedding.network.layers[-1].w
    type_route, pair_route = weight.copy(), weight.copy()
    type_route[:, descriptor.channels :] = 0.0
    pair_route[:, : descriptor.channels] = 0.0
    return type_route, pair_route


def test_an_untrained_condition_head_reproduces_the_plain_descriptor() -> None:
    """The zero-initialized condition projection leaves calibration unchanged."""
    plain = DescrptDPA4C(**CONFIG)
    assert plain.charge_spin_embedding is None
    assert not plain.supports_charge_spin()
    assert plain.get_dim_chg_spin() == 0
    assert not plain.has_default_chg_spin()

    conditioned = make_charge_descriptor(activate=False)
    reference = evaluate(plain).reshape(-1, plain.get_dim_out())
    for condition in (NEUTRAL_SINGLET, CATION_TRIPLET):
        np.testing.assert_array_equal(
            evaluate_conditioned(conditioned, condition),
            reference,
        )


def test_each_condition_route_reaches_the_descriptor() -> None:
    """Both injection points must be live.

    The centre type route alone would be indistinguishable from handing the
    condition to the fitting network as a frame parameter. Only the ordered
    pair route changes how a given geometry maps to the degree-wise moments,
    so the two are asserted separately rather than through their sum.
    """
    descriptor = make_charge_descriptor()
    head = descriptor.charge_spin_embedding.network.layers[-1]
    for route in charge_route_heads(descriptor):
        head.w = route
        assert not np.allclose(
            evaluate_conditioned(descriptor, NEUTRAL_SINGLET),
            evaluate_conditioned(descriptor, CATION_TRIPLET),
        )


def test_frames_carry_independent_conditions() -> None:
    """A batched evaluation must agree with per-frame evaluations.

    Each frame occupies one contiguous block of the flat node axis and an
    edge inherits the frame of the centre it reduces onto, so a batch of
    mixed charge states is only correct if that map is exact.
    """
    descriptor = make_charge_descriptor()
    shifted = COORD.copy()
    shifted[0, 1] += 0.05
    batched = evaluate_conditioned(
        descriptor,
        np.concatenate([NEUTRAL_SINGLET, CATION_TRIPLET], axis=0),
        np.concatenate([COORD, shifted], axis=0),
        np.concatenate([ATYPE, ATYPE], axis=0),
    )
    np.testing.assert_allclose(
        batched,
        np.concatenate(
            [
                evaluate_conditioned(descriptor, NEUTRAL_SINGLET, COORD),
                evaluate_conditioned(descriptor, CATION_TRIPLET, shifted),
            ],
            axis=0,
        ),
        atol=1e-12,
    )


def test_a_frame_condition_preserves_rotation_invariance() -> None:
    # The condition is a pair of scalars, so it may not disturb the O(3)
    # invariance the readout establishes.
    descriptor = make_charge_descriptor()
    angle = 0.7
    rotation = np.array(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    np.testing.assert_allclose(
        evaluate_conditioned(descriptor, CATION_TRIPLET, COORD @ rotation.T),
        evaluate_conditioned(descriptor, CATION_TRIPLET),
        atol=1e-12,
    )


def test_a_missing_condition_falls_back_to_the_configured_default() -> None:
    descriptor = make_charge_descriptor()
    np.testing.assert_array_equal(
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
        charge_spin=CATION_TRIPLET,
    )[0]
    np.testing.assert_allclose(
        dense.reshape(-1, descriptor.get_dim_out()),
        evaluate_conditioned(descriptor, CATION_TRIPLET),
        atol=1e-12,
    )


def test_serialization_preserves_the_conditioned_descriptor() -> None:
    descriptor = make_charge_descriptor()
    data = descriptor.serialize()
    restored = DescrptDPA4C.deserialize(data)
    assert restored.get_default_chg_spin() == descriptor.get_default_chg_spin()
    np.testing.assert_allclose(
        evaluate_conditioned(restored, CATION_TRIPLET),
        evaluate_conditioned(descriptor, CATION_TRIPLET),
        atol=1e-14,
    )
    with pytest.raises(ValueError, match=r"missing.*charge_spin_embedding"):
        DescrptDPA4C.deserialize({**data, "charge_spin_embedding": None})
    with pytest.raises(ValueError, match=r"unexpected.*charge_spin_embedding"):
        DescrptDPA4C.deserialize({**data, "add_chg_spin_ebd": False})


def test_the_frozen_pair_cache_reproduces_the_per_edge_route() -> None:
    """Compression folds the condition into the ordered pair cache.

    Training evaluates the conditioning heads on the edge axis, because the
    product of the frame and ordered-pair axes exceeds the edge count for the
    molecular systems a charge state describes. Compression evaluates the
    same heads once over the finite pair table. The compressed artifact is
    only valid because the two agree exactly.
    """
    descriptor = make_charge_descriptor()
    type_embedding = descriptor.type_embedding.call()
    _type_shift, pair_hidden_bias = descriptor.charge_spin_embedding.call(
        CATION_TRIPLET
    )
    folded = descriptor.pair_film.call(type_embedding, hidden_bias=pair_hidden_bias[0])
    pre_activation, base_shift = descriptor.pair_film.pair_latent(type_embedding)
    pair_index = np.arange(pre_activation.shape[0])
    per_edge = descriptor.build_pair_conditioning(
        (pre_activation, base_shift),
        pair_index,
        np.broadcast_to(
            pair_hidden_bias, (pair_index.size, pair_hidden_bias.shape[-1])
        ),
    )
    for cache, edge in zip(folded, per_edge, strict=True):
        if cache is None:
            assert edge is None
        else:
            np.testing.assert_allclose(edge, cache, atol=1e-14)


def test_the_padding_type_keeps_its_zero_centre_features() -> None:
    """The condition shifts only the real rows of the centre type table.

    Compressed inference conditions a frozen table whose padding row stays
    zero, so shifting that row on the portable path would break the parity
    between the two.
    """
    descriptor = make_charge_descriptor()
    type_embedding = descriptor.type_embedding.call()
    atype = np.array([0, 1, descriptor.ntypes], dtype=np.int64)
    type_shift, _pair_hidden_bias = descriptor.charge_spin_embedding.call(
        CATION_TRIPLET
    )
    features = descriptor.build_center_type_features(
        type_embedding,
        atype,
        np.broadcast_to(type_shift, (atype.size, descriptor.channels)),
    )
    np.testing.assert_array_equal(features[2], np.zeros(descriptor.channels))
    assert not np.allclose(features[0], type_embedding[0])
