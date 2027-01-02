# SPDX-License-Identifier: LGPL-3.0-or-later
"""Eligibility, frozen tables and charge state of compressed descriptors."""

from copy import (
    deepcopy,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c.compression.profile import (
    SUPPORTED_CHANNELS,
    SUPPORTED_LMAX,
    descriptor_profile,
    supports_compression_profile,
)
from deepmd.dpmodel.descriptor.dpa4c.compression.tables import (
    compression_ineligibility_reason,
)
from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from deepmd.dpmodel.descriptor.representation.hybrid import (
    DescrptHybrid,
)
from deepmd.execution.geometry.csr import (
    attach_edge_csr,
)
from deepmd.execution.kernels.dpa4c.tables import (
    operator_profile,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.python.models.descriptors.dpa4c.features.descriptor_inputs import (
    CONFIG,
    SPIN_CONFIG,
    active_descriptor,
    build_graph,
    dense_inputs,
    evaluate,
    tensor_cluster,
)


def test_compression_preserves_center_features(monkeypatch: pytest.MonkeyPatch) -> None:
    """A type-only transformation is tabulated independently of pair features."""

    class BoundedCenter(DescrptDPA4C):
        def build_center_type_features(
            self,
            type_embedding: torch.Tensor,
            atype: torch.Tensor,
            type_shift: torch.Tensor | None,
        ) -> torch.Tensor:
            centers = super().build_center_type_features(
                type_embedding, atype, type_shift
            )
            return torch.tanh(centers)

    monkeypatch.setenv("DP_CUDA_INFER", "1")
    descriptor = BoundedCenter(**{**CONFIG, "precision": "float32"}).to(
        default_device()
    )
    descriptor.eval()
    graph, types = build_graph(descriptor, *tensor_cluster())
    graph = attach_edge_csr(graph, len(types))
    expected = descriptor.call_graph(graph, types).invariant
    descriptor.enable_compression(0.5)
    actual = descriptor.call_graph(graph, types).invariant
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)


def test_extension_can_decline_compression() -> None:
    """One validation hook governs automatic and explicit tabulation."""

    class CustomReadout(DescrptDPA4C):
        def validate_compression(self) -> None:
            raise NotImplementedError("This readout requires the original moments.")

    class CustomHybrid(DescrptHybrid):
        def validate_compression(self) -> None:
            raise NotImplementedError("This combination requires the original moments.")

    custom = CustomReadout(**{**CONFIG, "precision": "float32"})
    sibling = active_descriptor(precision="float32")
    hybrid = DescrptHybrid(list=[sibling, custom])
    for descriptor in (custom, hybrid, CustomHybrid(list=[sibling])):
        with pytest.raises(NotImplementedError, match="original moments"):
            descriptor.enable_compression(0.5)
    assert not sibling.compress and not custom.compress


def test_compression_rejects_conflicting_states_before_binding() -> None:
    """Distinct defaults still allow a shared explicit state before compression."""
    children = [
        active_descriptor(
            precision="float32", add_chg_spin_ebd=True, default_chg_spin=state
        )
        for state in ([0, 1], [2, 3])
    ]
    hybrid = DescrptHybrid(list=children)
    with pytest.raises(ValueError, match="conflicting"):
        hybrid.enable_compression(0.5)
    assert not any(child.compress for child in children)


def test_compression_rejects_excluded_pairs() -> None:
    """The fused path lacks a type-exclusion branch."""
    excluded = active_descriptor(precision="float32", exclude_types=[[0, 1]])
    with pytest.raises(ValueError, match="exclude_types"):
        excluded.enable_compression(0.5)
    # The exclusion is the only thing standing in the way.
    included = active_descriptor(precision="float32")
    included.enable_compression(0.5)
    assert included.compress


def test_compression_round_trip_preserves_frozen_descriptor() -> None:
    """A frozen descriptor retains its tables without acquiring trainable weights."""
    frozen = active_descriptor(precision="float32", trainable=False)
    assert not any(p.requires_grad for p in frozen.radial_embedding.parameters())

    frozen.enable_compression(0.5, table_stride_1=0.2)
    record = frozen.serialize()
    expected = {
        name: table.copy() for name, table in record["compress"]["@variables"].items()
    }
    assert expected
    restored = DescrptDPA4C.deserialize(record).to(default_device())
    for snapshot in (frozen, restored):
        assert not snapshot.training
        with pytest.raises(RuntimeError, match="training"):
            snapshot.train()
    actual = restored.serialize()["compress"]["@variables"]
    assert actual.keys() == expected.keys()
    for name, table in expected.items():
        np.testing.assert_array_equal(actual[name], table, err_msg=name)

    assert restored.trainable is False
    assert restored.compress
    assert tuple(restored.radial_embedding.parameters())
    assert not any(parameter.requires_grad for parameter in restored.parameters())


def test_compressed_fallback_keeps_the_applied_charge_state() -> None:
    descriptor = active_descriptor(
        precision="float32",
        n_blocks=2,
        add_chg_spin_ebd=True,
        default_chg_spin=[0.0, 1.0],
    ).eval()
    head = descriptor.charge_spin_embedding.network.layers[-1]
    with torch.no_grad():
        head.w.fill_(0.1)
    reference = (
        DescrptDPA4C.deserialize(descriptor.serialize()).to(default_device()).eval()
    )
    reference.default_chg_spin = [2.0, 3.0]
    cluster = tensor_cluster()
    expected = evaluate(reference, *cluster)
    assert not torch.allclose(expected, evaluate(descriptor, *cluster))
    descriptor.enable_compression(0.5)
    descriptor.apply_charge_state([2.0, 3.0])
    restored = (
        DescrptDPA4C.deserialize(descriptor.serialize()).to(default_device()).eval()
    )
    # A tensor snapshot must also restore the condition used by untabulated
    # vector features when the same module has evaluated a different state.
    snapshot = deepcopy(descriptor.state_dict())
    with torch.inference_mode():
        descriptor.apply_charge_state([0.0, 1.0])
    descriptor.load_state_dict(snapshot)
    graph, types = build_graph(reference, *cluster)
    vectors = descriptor.call_graph(graph, types, return_l1=True)
    assert vectors.l1 is not None
    torch.testing.assert_close(
        vectors.l1, reference.call_graph(graph, types, return_l1=True).l1
    )
    for table, original in zip(
        descriptor.charge_state_constants(),
        restored.charge_state_constants(),
        strict=True,
    ):
        torch.testing.assert_close(table, original, atol=0, rtol=0)
    for candidate in (descriptor, restored):
        assert candidate.get_default_chg_spin() == [2.0, 3.0]
        # The descriptor computes in fp32 before the dense ABI casts its output.
        torch.testing.assert_close(
            evaluate(candidate, *cluster), expected, rtol=1.3e-6, atol=1e-5
        )
        coord, atype, mapping, nlist = dense_inputs(candidate, *cluster)
        actual = candidate(
            coord,
            atype,
            nlist,
            mapping=mapping,
            charge_spin=torch.tensor([[2.0, 3.0]], device=default_device()),
        )[0]
        torch.testing.assert_close(actual, expected, rtol=1.3e-6, atol=1e-5)
        other = torch.tensor([[0.0, 1.0]], device=default_device())
        with pytest.raises(ValueError, match="folded"):
            candidate(coord, atype, nlist, mapping=mapping, charge_spin=other)
        with pytest.raises(ValueError, match="folded"):
            candidate.call_graph(graph, types, charge_spin=other)


def test_explicit_embedding_overrides_frozen_tables() -> None:
    descriptor = (
        active_descriptor(
            channels=8,
            precision="float32",
            add_chg_spin_ebd=True,
            default_chg_spin=[0.0, 1.0],
        )
        .eval()
        .requires_grad_(False)
    )
    # One neighbor per center isolates the embedding from reduction order.
    coord, types = tensor_cluster()
    graph, types = build_graph(descriptor, coord[:, :2], types[:, :2])
    graph = attach_edge_csr(graph, len(types))
    embedding = descriptor.type_embedding().detach().clone()
    embedding[0] += 1.0
    expected = descriptor.call_graph(graph, types, type_embedding=embedding).invariant
    assert not torch.equal(expected, descriptor.call_graph(graph, types).invariant)
    descriptor.enable_compression(0.5)
    for vectors in (False, True):
        actual = descriptor.call_graph(
            graph, types, type_embedding=embedding, return_l1=vectors
        )
        torch.testing.assert_close(actual.invariant, expected, atol=0.0, rtol=0.0)


def test_compression_packs_further_blocks() -> None:
    """A descriptor with further blocks compresses, one record per block."""
    descriptor = DescrptDPA4C(
        **{**CONFIG, "rcut": [3.0, 2.5], "precision": "float32", "seed": 23},
        n_blocks=2,
    ).to(default_device())
    assert supports_compression_profile(descriptor)
    assert compression_ineligibility_reason(descriptor) is None
    training = active_descriptor(
        precision="float32", rcut=[3.0, 2.5], n_blocks=2, channels=8
    )
    descriptor.share_params(training, 0)
    with torch.inference_mode():
        descriptor.enable_compression(0.5)
    assert descriptor.compress_blocks.shape[0] == 1
    assert not any(p.requires_grad for p in descriptor.parameters())
    weight = training.type_embedding.adam_type_embedding
    assert weight.requires_grad
    original = weight.detach().clone()
    with torch.no_grad():
        weight.add_(1.0)
    torch.testing.assert_close(descriptor.type_embedding.adam_type_embedding, original)
    torch.testing.assert_close(descriptor.compress_type_embedding, original)


def test_compressed_readouts_are_independent_of_shared_training_state() -> None:
    """Restoring the source task cannot invalidate folded spin or charge tables."""
    config = {
        **SPIN_CONFIG,
        "precision": "float32",
        "trainable": False,
        "add_chg_spin_ebd": True,
        "default_chg_spin": [0.0, 1.0],
    }
    source = active_descriptor(**config)
    source.spin.spin_gate.fill_(1)
    snapshot = active_descriptor(**config)
    snapshot.share_params(source, 0)
    snapshot.enable_compression(0.5)
    graph, types = build_graph(snapshot, *tensor_cluster())
    graph = attach_edge_csr(graph, len(types), canonicalize=True)
    spin = torch.ones(len(types), 3, device=default_device())
    expected = snapshot.call_graph(graph, types, spin=spin).invariant
    state = deepcopy(source.state_dict())
    state["spin.spin_reference"][0] = 3
    state["radial_embedding.layers.0.w"].zero_()
    state["type_embedding.adam_type_embedding"].zero_()
    source.load_state_dict(state)
    snapshot.apply_charge_state([0.0, 1.0])
    for vectors in (False, True):
        actual = snapshot.call_graph(graph, types, spin=spin, return_l1=vectors)
        torch.testing.assert_close(actual.invariant, expected, rtol=2e-5, atol=1e-5)


def test_compression_covers_the_spin_families() -> None:
    """The compressed spin layout matches the descriptor and its ordered pair table."""
    single = DescrptDPA4C(**{**SPIN_CONFIG, "precision": "float32"}).to(
        default_device()
    )
    assert supports_compression_profile(single)
    profile = operator_profile(
        single.channels, single.lmax, has_spin=True, output_width=single.get_dim_out()
    )
    assert profile.spin is not None
    assert profile.spin.spin_mode == single.spin_mode
    assert profile.moment_width == single.degree_offsets[-1] + single.spin.moment_width
    single.enable_compression(0.5)
    assert single.compress
    assert single.compress_spin_pair.shape == (
        (single.ntypes + 1) ** 2,
        single.spin_channels,
        2,
    )
    assert single.compress_spin_type.shape == (single.ntypes + 1, 4)


@pytest.mark.cpu_ci
def test_descriptor_profile_zero_width_collisions() -> None:
    """The descriptor width uniquely identifies the spin layout of each profile."""
    for channels in SUPPORTED_CHANNELS:
        for lmax in SUPPORTED_LMAX:
            plain = descriptor_profile(channels, lmax, has_spin=False)
            widths = {plain.output_width}
            for mode in ("exchange", "orbit"):
                profile = descriptor_profile(
                    channels, lmax, has_spin=True, spin_mode=mode
                )
                widths.add(profile.output_width)
                resolved = operator_profile(
                    channels, lmax, has_spin=True, output_width=profile.output_width
                )
                assert resolved.spin is not None and resolved.spin.spin_mode == mode
                assert resolved.moment_width == profile.moment_width
            assert len(widths) == 3, (channels, lmax, widths)
