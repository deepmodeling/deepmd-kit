# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph neighborhoods, conditions and historical DPA4 descriptor values."""

import dataclasses

import numpy as np
import pytest
import torch

from deepmd.dpmodel.atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.descriptor.dpa4 import (
    DescrptDPA4,
)
from deepmd.dpmodel.descriptor.hybrid import (
    DescrptHybrid,
)
from deepmd.dpmodel.fitting.dpa4_ener import (
    SeZMEnergyFittingNet,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.neighbor.nlist import (
    extend_input_and_build_neighbor_list,
)
from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.execution.programs.graph import (
    forward_graph,
)

from .....cases.data.cluster import (
    build_neighbor_list_np,
    make_inputs,
)
from .....cases.models.dpa4 import (
    jitter_zero_arrays,
    nio_model_config,
)
from ....support.dpa4_parity import (
    message_sensitive_descriptor,
)


def make_descriptor(**overrides: object) -> DescrptDPA4:
    config = {
        "ntypes": 3,
        "sel": 8,
        "rcut": 4.0,
        "channels": 16,
        "n_radial": 8,
        "lmax": 2,
        "mmax": 1,
        "n_blocks": 2,
        "precision": "float64",
        "seed": 7,
        "random_gamma": False,
    }
    config.update(overrides)
    return DescrptDPA4(**config).cpu().eval()


def make_graph_from_nlist(coord: torch.Tensor, nlist: torch.Tensor) -> NeighborGraph:
    """Pack real neighbors in frame, center and slot order with local node offsets."""
    nf, nloc, _ = coord.shape
    frame, center, slot = torch.where(nlist >= 0)
    neighbor = nlist[frame, center, slot]
    offset = frame * nloc
    return NeighborGraph(
        n_node=nlist.new_full((nf,), nloc),
        edge_index=torch.stack((neighbor + offset, center + offset)),
        edge_vec=coord[frame, neighbor] - coord[frame, center],
        edge_mask=torch.ones_like(frame, dtype=torch.bool),
    )


def cluster() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    coord, atype, nlist = make_inputs(seed=7)
    return torch.from_numpy(coord), torch.from_numpy(atype), torch.from_numpy(nlist)


@pytest.mark.parametrize("condition", ["spin", "charge_spin"])
def test_conditioned_features_match_dense(condition: str) -> None:
    """Per-atom spin and per-frame charge/spin retain their respective axes."""
    coord, atype, nlist = cluster()
    nf, nloc = atype.shape
    graph = make_graph_from_nlist(coord, nlist)
    if condition == "spin":
        descriptor = message_sensitive_descriptor(
            make_descriptor(use_spin=[True, False, False])
        )
        values = torch.from_numpy(np.random.default_rng(3).normal(size=(nf, nloc, 3)))
        flat = values.reshape(-1, 3)
        control = {}
    else:
        descriptor = message_sensitive_descriptor(
            make_descriptor(add_chg_spin_ebd=True)
        )
        values = coord.new_tensor([[0.0, 1.0], [1.0, 2.0]])
        flat = values
        control = {"charge_spin": values + values.new_tensor([1.0, 0.0])}
    expected = torch.cat(
        [
            descriptor(
                coord[i : i + 1],
                atype[i : i + 1],
                nlist[i : i + 1],
                **{condition: values[i : i + 1]},
            )[0]
            for i in range(nf)
        ]
    )
    actual = descriptor.call_graph(
        graph, atype.reshape(-1), **{condition: flat}
    ).invariant
    plain = descriptor.call_graph(graph, atype.reshape(-1), **control).invariant
    assert not torch.allclose(actual, plain)
    torch.testing.assert_close(
        actual.reshape_as(expected), expected, rtol=1e-12, atol=1e-12
    )


def test_call_graph_matches_dense() -> None:
    """The flat graph reproduces the historical features in either edge order."""
    dd = message_sensitive_descriptor(make_descriptor())
    coord, atype, nlist = cluster()
    expected = dd(coord, atype, nlist)[0]
    torch.testing.assert_close(
        expected, torch.from_numpy(_GOLDEN_CALL_DENSE_A), rtol=1e-10, atol=1e-12
    )
    graph = make_graph_from_nlist(coord, nlist)
    perm = torch.randperm(
        len(graph.edge_vec), generator=torch.Generator().manual_seed(31)
    )
    shuffled = dataclasses.replace(
        graph,
        edge_index=graph.edge_index[:, perm],
        edge_vec=graph.edge_vec[perm],
        edge_mask=graph.edge_mask[perm],
    )
    for edges in (graph, shuffled):
        features = dd.call_graph(edges, atype.flatten())
        assert features.rot_mat is None
        torch.testing.assert_close(
            features.invariant, expected.flatten(0, 1), rtol=1e-10, atol=1e-12
        )
    masked = dataclasses.replace(graph, edge_mask=torch.zeros_like(graph.edge_mask))
    isolated = dd.call_graph(masked, atype.flatten()).invariant
    assert (expected.flatten(0, 1) - isolated).abs().max() > 1e-6


def test_call_graph_excludes_both_directions() -> None:
    """An excluded pair has the same effect as removing both directed edges."""
    dd = message_sensitive_descriptor(make_descriptor())
    dd.reinit_exclude([(0, 1)])
    coord, atype, nlist = cluster()
    graph = make_graph_from_nlist(coord, nlist)
    actual = dd.call_graph(graph, atype.flatten()).invariant
    dense = dd(coord, atype, nlist)[0].flatten(0, 1)
    torch.testing.assert_close(actual, dense, rtol=1e-10, atol=1e-12)
    dd.reinit_exclude([])
    center = atype[:, :, None]
    neighbor = atype[torch.arange(len(atype))[:, None, None], nlist]
    excluded = ((center == 0) & (neighbor == 1)) | ((center == 1) & (neighbor == 0))
    filtered = make_graph_from_nlist(coord, nlist.masked_fill(excluded, -1))
    expected = dd.call_graph(filtered, atype.flatten()).invariant
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
    assert not torch.allclose(dense, dd(coord, atype, nlist)[0].flatten(0, 1))


def test_capability_flags() -> None:
    dd = make_descriptor()
    assert dd.requires_full_neighbors()
    assert dd.uses_full_neighbors() is True
    assert dd.graph_type_embedding_table() is None
    with pytest.raises(NotImplementedError, match="full neighbor list"):
        dd.select_ranked_neighbors()
    assert dd.uses_full_neighbors()
    for count, seed, exchange in (
        (0, True, False),
        (1, False, False),
        (1, True, True),
        (2, False, True),
    ):
        descriptor = make_descriptor(n_blocks=count, use_env_seed=seed)
        assert descriptor.has_message_passing() is exchange
        assert descriptor.has_message_passing_across_ranks() is exchange


def test_unnamed_types_use_the_hybrid_element_order() -> None:
    order = ["O", "H", "C"]
    hybrid = DescrptHybrid(list=[make_descriptor(), make_descriptor(type_map=order)])
    assert hybrid.get_type_map() == order
    with pytest.raises(ValueError, match="type_map"):
        make_descriptor(type_map=[])


@pytest.mark.parametrize("magnetic", [False, True])
@pytest.mark.parametrize("charged", [False, True])
def test_descriptor_conditions(magnetic: bool, charged: bool) -> None:
    """Per-node moments and frame conditions are independent model inputs."""
    dd = make_descriptor(
        use_spin=[True, False, True] if magnetic else None,
        add_chg_spin_ebd=charged,
    )
    assert dd.accepts_native_spin
    assert dd.supports_native_spin() is magnetic
    assert dd.supports_charge_spin() is charged
    ft = SeZMEnergyFittingNet(
        ntypes=3,
        dim_descrpt=dd.get_dim_out(),
        neuron=[16],
        precision="float64",
        seed=5,
    )
    dpa4_model = DPAtomicModel(dd, ft, type_map=["A", "B", "C"])
    assert dpa4_model.supports_native_spin() is magnetic
    assert dpa4_model.add_spin_ebd is magnetic
    assert dpa4_model.supports_charge_spin is charged


def make_bridging_descriptor() -> DescrptDPA4:
    return message_sensitive_descriptor(
        make_descriptor(ntypes=2, type_map=["Ni", "O"], contact_clamp=0.75)
    )


def _closing_pair_descriptor_outputs(
    dd: DescrptDPA4, separations: np.ndarray
) -> torch.Tensor:
    """3-atom probe (A, B, C) with the A-B pair closing along a fixed axis.

    A sits at the origin, B on the x axis at each separation, and C is an
    ordinary neighbor of both. Returns the flat call_graph descriptor reshaped
    to ``(len(separations), 3, channels)``.
    """
    n_points = separations.shape[0]
    coord = np.zeros((n_points, 3, 3), dtype=np.float64)
    coord[:, 1, 0] = separations
    coord[:, 2, :] = np.array([0.3, 2.4, 0.2])
    atype = np.tile(np.array([[0, 1, 0]], dtype=np.int64), (n_points, 1))
    nlist = build_neighbor_list_np(coord, dd.get_rcut(), nnei=4)
    graph = make_graph_from_nlist(torch.from_numpy(coord), torch.from_numpy(nlist))
    out = dd.call_graph(graph, torch.from_numpy(atype.reshape(-1))).invariant
    return out.reshape(n_points, 3, -1)


def test_call_graph_clamp_freezes_every_descriptor_below_the_freeze() -> None:
    """Below the frozen read separation, no descriptor depends on the pair.

    Only the two edges of the A-B pair are shortened, along their own
    directions, while every other edge of the graph stays as it is. The clamp
    freezes what every message reads of that separation, so the descriptors of
    the pair and of the third atom, which hears of it only through messages,
    stop changing with it; above the freeze they still follow it.
    """
    dd = make_bridging_descriptor()
    edge = dd.contact_clamp.edges[0, 1].item()
    coord = np.array([[[0.0, 0.0, 0.0], [edge, 0.0, 0.0], [0.3, 2.4, 0.2]]])
    atype = torch.tensor([0, 1, 0])
    nlist = build_neighbor_list_np(coord, dd.get_rcut(), nnei=4)
    graph = make_graph_from_nlist(torch.from_numpy(coord), torch.from_numpy(nlist))
    src, dst = graph.edge_index
    pair = ((src == 0) & (dst == 1)) | ((src == 1) & (dst == 0))
    assert pair.sum() == 2

    def descriptor_at(separation: float) -> torch.Tensor:
        edge_vec = graph.edge_vec.clone()
        edge_vec[pair] *= separation / edge
        out = dd.call_graph(
            dataclasses.replace(graph, edge_vec=edge_vec), atype
        ).invariant
        return out

    frozen = [descriptor_at(f * edge) for f in (0.2, 0.4, 0.6, 0.75)]
    span = max((out - frozen[0]).abs().max() for out in frozen)
    assert span < 1e-12, span
    assert (descriptor_at(0.9 * edge) - frozen[0]).abs().max() > 1e-8


def test_call_graph_clamp_is_the_identity_above_the_edge() -> None:
    """At and above the data edge the bridged descriptor is the unbridged one."""
    bridged = make_bridging_descriptor()
    plain_data = bridged.serialize()
    plain_data["config"]["contact_clamp"] = None
    plain_data["@variables"].pop("contact_clamp.edges")
    plain = DescrptDPA4.deserialize(plain_data).cpu().eval()
    edge = bridged.contact_clamp.edges[0, 1].item()
    separations = edge * np.array([1.0, 1.2, 1.6])
    assert torch.equal(
        _closing_pair_descriptor_outputs(bridged, separations),
        _closing_pair_descriptor_outputs(plain, separations),
    )
    # Inside the ramp the two differ.
    inside = edge * np.array([0.85])
    assert not torch.allclose(
        _closing_pair_descriptor_outputs(bridged, inside),
        _closing_pair_descriptor_outputs(plain, inside),
    )


def test_charge_spin_model_routes_through_graph_lower() -> None:
    """The graph lower evaluates DPA4 once and responds to the frame charge."""
    from unittest.mock import (
        patch,
    )

    from deepmd.dpmodel import (
        build,
    )
    from deepmd.dpmodel.neighbor.default import (
        DefaultNeighborList,
    )

    config = nio_model_config()
    config["descriptor"]["add_chg_spin_ebd"] = True
    del config["fitting_net"]["precision"], config["fitting_net"]["seed"]
    model = build(config)
    data = model.serialize()
    data = jitter_zero_arrays(data, np.random.default_rng(17))
    model = type(model).deserialize(data).cpu().eval()

    rng = np.random.default_rng(23)
    nf, nloc = 1, 6
    coord = torch.from_numpy(rng.uniform(0.5, 3.5, size=(nf, nloc, 3)))
    atype = torch.from_numpy(rng.integers(0, 2, size=(nf, nloc)))
    box = 8.0 * torch.eye(3, dtype=coord.dtype)[None]
    cs0 = coord.new_tensor([[0.0, 1.0]])
    cs1 = coord.new_tensor([[1.0, 1.0]])
    reference = forward_graph(model, coord, atype, box, charge_spin=cs0, method="dense")
    data["descriptor"]["config"]["sel"] = [1]
    model = type(model).deserialize(data).cpu().eval()
    assert model.get_sel() == [1]

    descriptor = model.atomic_model.descriptor
    with patch.object(
        descriptor,
        "call_graph",
        wraps=descriptor.call_graph,
    ) as spy:
        out0 = forward_graph(model, coord, atype, box, charge_spin=cs0)
        spy.assert_called_once()
    torch.testing.assert_close(
        out0["atom_energy"], reference["atom_energy"], rtol=1e-12, atol=1e-12
    )
    out1 = forward_graph(model, coord, atype, box, charge_spin=cs1)
    assert not torch.allclose(out0["energy"], out1["energy"])
    with pytest.raises(NotImplementedError, match="neighbor_list"):
        forward_graph(model, coord, atype, box, neighbor_list=DefaultNeighborList())


# The regression arrays in cc6ee7a1b were evaluated by the dense DPA4 call
# on the descriptor with projection seed 99. The local cluster uses seed 7
# and the periodic cell uses seed 3 with explicit image ownership.
_GOLDEN_CALL_DENSE_A = np.array(
    [
        -0.08188957220398312,
        -1.640109878466157,
        0.8980097395843406,
        0.6061720338823796,
        0.0369348802764473,
        -0.4605616073317207,
        0.2663720748033271,
        -1.0019825204289972,
        0.9408144687458523,
        -0.6099639089284248,
        2.4055685430467664,
        0.6359644283661099,
        0.6903588394569702,
        -0.9224964930776121,
        0.4990734769035464,
        -1.0289550441210629,
        -0.052560049562915594,
        -1.17182802800252,
        -0.4399327261943537,
        0.9966067341202732,
        1.5687440250412155,
        -3.0306808891197763,
        1.3242653552348236,
        -0.9019250803105836,
        1.252395311571487,
        -0.514322347326694,
        3.040128995033731,
        0.45798849935105596,
        -1.3940405513593772,
        0.8850637923045088,
        1.0372907246516128,
        -0.4515792038039226,
        -1.6828699160972829,
        -0.01753501653910832,
        1.3975042415458003,
        0.8305783891840123,
        0.017013409258949445,
        -0.047541417689215784,
        1.7317295338479273,
        0.2646210000936154,
        1.7083324210702961,
        -0.458134646915977,
        2.59754428069986,
        -0.12463014845722649,
        -0.6443660208642956,
        -2.071356246344078,
        2.5475184391276517,
        -3.261424696743016,
        0.7055742966569417,
        0.5939618410270757,
        -0.56485826918787,
        1.0694437511308956,
        0.37928349246064613,
        -1.5092229530421246,
        1.693119227855766,
        -0.11732801749609194,
        -0.3825884526212911,
        -0.4160475055486212,
        0.6259876087807682,
        0.7919342525125217,
        -0.927223820144914,
        -0.5152672801477078,
        -0.23177697201360192,
        -0.6026480324401201,
        -0.7302717757588707,
        -2.0898379534230243,
        -0.24268458779685936,
        1.0001761022724518,
        1.6824564427885655,
        -2.6335349596487907,
        0.8333379970412093,
        -1.10986823930664,
        1.96965257621882,
        -1.2096194291700268,
        3.8541594037592026,
        0.6124194446383112,
        -0.9192570952710638,
        0.6938046842943415,
        1.846103645926,
        -1.0138859880807036,
        -0.28339562628465337,
        -1.217166056202735,
        1.1321978569539521,
        0.3540199393504897,
        -0.010795152497377874,
        -0.43097091905968254,
        -0.17835626273011676,
        -0.5311505123026412,
        1.3411564031588632,
        -0.6627921275277259,
        1.943570693424962,
        0.4319364830723235,
        1.255200508583198,
        -1.3657297839233669,
        -0.01336199019878765,
        -0.3393069462873377,
        0.10884694751201296,
        -0.8166380331391334,
        -0.3706884901668285,
        0.573737624799559,
        0.8648002171342688,
        -0.03232429463294054,
        0.5307183066940667,
        -0.8630078781729218,
        0.6021562424905322,
        -0.8453025461956412,
        1.82658398151856,
        0.5628498724685331,
        0.2439306013273806,
        -0.07366398394503038,
        1.2700613621652759,
        -0.6369663434120979,
        0.7182610420412423,
        -1.2498111948276467,
        0.11839550585559121,
        0.6732055094305546,
        0.8361026952993864,
        0.060824890674981126,
        -0.6875845134943815,
        -0.7631834108102469,
        0.9760045290068342,
        -0.7764955885467189,
        1.7629330045268279,
        -0.35504472682736055,
        0.21253553542145115,
        -1.0526008881405187,
        -0.16656267846511705,
        0.4292512537198382,
        1.0647348591723098,
        -0.7031255947553559,
        0.0727618965092522,
        0.30766412122713804,
        1.3224517746204512,
        -1.3962031323934576,
        0.3726355110942625,
        -0.3339235817057772,
        -0.16595633888865696,
        0.040995004058702995,
        1.898240920028487,
        1.0099610840499202,
        -1.4778201749113464,
        1.3871987975207034,
        -1.02136875967816,
        0.6860076952082405,
        -0.43995605826138,
        0.114212679611265,
        -0.07694607628767526,
        0.6033915854223885,
        0.2905546252040811,
        -0.3512251163848229,
        0.423545494803197,
        0.34984439544936924,
        0.6192799614319217,
        -0.12000594508590802,
        0.37638481745100344,
        -0.07361656093975473,
        0.1594170731485163,
        -1.1853656577148597,
        0.425584449110405,
        -0.3040611152369916,
        -0.3007913065612787,
        -0.5506951605940389,
        0.36012535729977696,
        0.5901188186270819,
        -0.11362249148148017,
        0.06574730424045437,
        -0.03934096367717334,
        -0.20957253183767113,
        0.5284990952855384,
        0.3279675860082166,
        0.6123515557513174,
        0.5328126070541334,
        0.32746026978870224,
        -0.7679342108202849,
        -0.032789070637326424,
        0.2027203335513228,
        -0.4361103109207129,
        -1.611606821198701,
        0.22342666473445216,
        0.7715215838425302,
        -0.14594054046534827,
        -1.241469779704863,
        -0.09136738204622909,
        -1.2382383210774293,
        1.5411714827503882,
        -0.6890339762040898,
        2.1760693406110523,
        0.6673206230235658,
        -0.1835656432982903,
        1.0249648846349062,
        -0.21393771509994333,
        0.3847415726849628,
    ],
    dtype=GLOBAL_NP_FLOAT_PRECISION,
).reshape((2, 6, 16))

_GOLDEN_CALL_DENSE_B = np.array(
    [
        -0.048464349831002264,
        0.12578814100862684,
        -0.5023540889336157,
        0.10237461495825154,
        0.9474244082687194,
        0.6389273077690177,
        -0.3750687372458193,
        0.09538392495089612,
        0.2057911146693594,
        -0.32761325570956845,
        -0.8137945977073056,
        0.058104558306177854,
        0.6878261146120073,
        0.12799479249653034,
        -0.13265034854586666,
        -0.24167290953944234,
        0.011129002879949498,
        -1.2673340880838346,
        0.21422018979845414,
        0.2376226530727919,
        1.0463862207314913,
        0.19242216959898456,
        -0.49840404243215153,
        -0.6985139237420458,
        0.6156564351614421,
        -0.24904728503654996,
        1.7735818867149378,
        0.9364818091277682,
        -0.10997363505719217,
        0.5498063302746796,
        0.24344482865921666,
        -0.18352683867020564,
        -0.5207070541287808,
        -0.0005716822472628322,
        0.43636630351918926,
        0.5333429921068772,
        -0.263417441450637,
        -0.026220016900765974,
        0.3660861465815261,
        0.0543480783146649,
        0.9332986431668936,
        -0.3892111895434158,
        0.9892755313166647,
        -0.3914065926656158,
        0.628957621557961,
        -1.2955038838182076,
        0.8427745190841428,
        -0.11360380972926276,
        -0.2606945801433464,
        -0.2262084619051,
        0.18969605423739705,
        0.2615142011677701,
        0.7136884709209146,
        0.5763061230504399,
        -0.7738108644417824,
        0.49581954056878286,
        0.21465715021208298,
        0.2416302457608278,
        -0.6015687398551549,
        0.32567380127953915,
        0.16315710937654773,
        -0.02032387835522999,
        -0.6476449833730196,
        -0.1611926657032835,
    ],
    dtype=GLOBAL_NP_FLOAT_PRECISION,
).reshape((1, 4, 16))


def test_periodic_dense_call() -> None:
    """Check dense periodic predictions and the masking of invalid owners."""
    descriptor = message_sensitive_descriptor(make_descriptor())
    box = torch.eye(3, dtype=torch.float64)[None] * 6.0
    rng = np.random.default_rng(3)
    coord_b = torch.from_numpy(rng.uniform(0.0, 6.0, size=(1, 4, 3)))
    atype_b = torch.tensor([[0, 1, 2, 0]])
    ext_coord, ext_atype, mapping, nlist_b = extend_input_and_build_neighbor_list(
        coord_b,
        atype_b,
        descriptor.get_rcut(),
        descriptor.get_sel(),
        mixed_types=descriptor.mixed_types(),
        box=box,
    )
    nloc = nlist_b.shape[1]
    ghost = nlist_b >= nloc
    assert ghost.any()
    actual = descriptor(ext_coord, ext_atype, nlist_b, mapping=mapping)[0]
    torch.testing.assert_close(
        actual, torch.from_numpy(_GOLDEN_CALL_DENSE_B), rtol=1e-10, atol=1e-12
    )

    # Invalid owners have the same effect as padding the image slots.
    padded = nlist_b.masked_fill(ghost, -1)
    reference = descriptor(ext_coord, ext_atype, padded, mapping=mapping)[0]
    assert (reference - actual).abs().max() > 1e-6
    for owner in (-1, nloc):
        broken = mapping.clone()
        broken[:, nloc:] = owner
        result = descriptor(ext_coord, ext_atype, nlist_b, mapping=broken)[0]
        assert torch.equal(result, reference)
    assert torch.equal(descriptor(coord_b, atype_b, padded)[0], reference)


def test_dense_call_comm_dict_raises() -> None:
    """Only a graph with explicit halo ownership can exchange features."""
    dd = make_descriptor()
    with pytest.raises(NotImplementedError, match="halo features"):
        dd(*cluster(), comm_dict={"dummy": None})
