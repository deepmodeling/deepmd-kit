# SPDX-License-Identifier: LGPL-3.0-or-later

import dataclasses
import os
from typing import (
    Any,
)
from unittest import (
    mock,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c import DescrptDPA4C as DPDescrptDPA4C
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    graph_from_dense_quartet,
)
from deepmd.dpmodel.neighbor.nlist import (
    extend_input_and_build_neighbor_list,
)
from deepmd.pt_expt.descriptor.dpa4c import (
    DescrptDPA4C,
)
from deepmd.pt_expt.runtime import (
    env,
)

# Data edge in Å that every pair of types takes in the descriptors of the
# contract tests that carry a contact clamp, and the inner fraction of that
# clamp. With the five-atom test cluster of ``TestDPA4C.setup_method`` they put
# four bonds in the frozen zone, four in the transition zone and two beyond the
# data edge.
CLAMP_EDGE = 1.8
CLAMP = {"contact_clamp": 0.75, "type_map": ["O", "H"]}

# Structural variants exercised by the backend-agnostic contracts. They span
# both angular profiles and both radial function classes, one contact clamp
# whose three zones hold bonds of the test cluster, and two and three
# message-passing blocks with and without that clamp.
STRUCTURES = [
    {"channels": 16, "lmax": 2, "radial_modes": 0},
    {"channels": 32, "lmax": 4, "radial_modes": 0},
    {"channels": 16, "lmax": 3, "radial_modes": 3, **CLAMP},
    {
        "channels": 16,
        "lmax": 3,
        "radial_modes": 3,
        "rcut": [3.0, 2.5],
        "n_blocks": 2,
        **CLAMP,
    },
    {
        "channels": 16,
        "lmax": 3,
        "radial_modes": 3,
        "rcut": 3.0,
        "n_blocks": 3,
    },
]


def test_two_probe_cubic_derivatives() -> None:
    """The closed form preserves all probe permutations and mixed gradients."""
    readout = (
        DescrptDPA4C(
            ntypes=2,
            channels=8,
            lmax=2,
            n_radial=4,
            rcut=3.0,
            precision="float64",
            seed=17,
        )
        .to(env.DEVICE)
        .readout
    )
    generator = torch.Generator().manual_seed(17)

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator, dtype=torch.float64).to(
            env.DEVICE
        )

    vector = sample(7, 3, 4)
    tensor = sample(7, 5, 2)
    tensor[0].zero_()
    tensor[1, :, 1] = tensor[1, :, 0]
    tensor.requires_grad_()
    direction = sample(*tensor.shape)

    import array_api_compat

    xp = array_api_compat.array_namespace(tensor)

    def derivatives(fuse: bool) -> tuple[torch.Tensor, ...]:
        readout.fuse_222 = fuse
        parts, _ = readout.build_bispectrum([vector, tensor], xp)
        cubic = parts[readout.degree_triples.index((2, 2, 2))]
        weights = torch.arange(1, cubic.numel() + 1, device=cubic.device).reshape_as(
            cubic
        )
        (first,) = torch.autograd.grad(
            cubic, tensor, weights.to(cubic), create_graph=True
        )
        (mixed,) = torch.autograd.grad(first, tensor, direction)
        return cubic, first, mixed

    for actual, reference in zip(derivatives(True), derivatives(False), strict=True):
        torch.testing.assert_close(actual, reference, rtol=1e-12, atol=1e-12)


def test_soft_saturation_preserves_float16_values_and_derivatives() -> None:
    from deepmd.dpmodel.descriptor.dpa4c_nn.attention import (
        soft_saturate,
    )
    from deepmd.pt_expt.kernels.dpa4c.attention import (
        _soft_saturate,
    )

    for saturate in (soft_saturate, _soft_saturate):
        value = torch.tensor(
            [-65504.0, -600.0, -2.0, -1.0, 0.0, 1.0, 2.0, 600.0, 65504.0],
            dtype=torch.float16,
            device=env.DEVICE,
            requires_grad=True,
        )
        result = saturate(value, 2.0)
        (first,) = torch.autograd.grad(result.sum(), value, create_graph=True)
        (second,) = torch.autograd.grad(first.sum(), value)
        reference = value.detach().double().requires_grad_(True)
        expected = reference / torch.sqrt(1.0 + (reference / 2.0) ** 2)
        (expected_first,) = torch.autograd.grad(
            expected.sum(), reference, create_graph=True
        )
        (expected_second,) = torch.autograd.grad(expected_first.sum(), reference)
        for actual, target in zip(
            (result, first, second),
            (expected, expected_first, expected_second),
            strict=True,
        ):
            torch.testing.assert_close(
                actual, target.to(torch.float16), rtol=3e-3, atol=5e-4
            )


class TestDPA4C:
    def setup_method(self) -> None:
        self.descriptor = self.build()
        self.coord = torch.tensor(
            [
                [
                    [0.0, 0.0, 0.0],
                    [1.1, 0.2, -0.1],
                    [-0.4, 0.9, 0.3],
                    [0.2, -0.5, 1.2],
                    [-0.7, -0.3, -0.8],
                ]
            ],
            dtype=torch.float64,
            device=env.DEVICE,
        )
        self.atype = torch.tensor(
            [[0, 1, 0, 1, 0]],
            dtype=torch.long,
            device=env.DEVICE,
        )

    @staticmethod
    def build(**structure: Any) -> DescrptDPA4C:
        """Build a descriptor on the backend device.

        The default precision is double, which the numerical contracts need.
        Mixed-precision tests must override it, because CUDA autocast ignores
        double operands and would otherwise leave the region untouched. A
        descriptor with a contact clamp takes ``CLAMP_EDGE`` as the data edge of
        every pair, and applies the clamp in evaluation mode only, as the
        clamp is the identity in training.
        """
        descriptor = DescrptDPA4C(
            ntypes=2,
            n_radial=4,
            seed=17,
            **{
                "rcut": 3.0,
                "channels": 16,
                "lmax": 2,
                "precision": "float64",
                **structure,
            },
        ).to(env.DEVICE)
        if descriptor.contact_clamp is not None:
            descriptor.contact_clamp.edges.fill_(CLAMP_EDGE)
        # The output maps of the further blocks start at zero, which makes
        # every block the identity, so the contracts would not reach them.
        # Every zero map is drawn at random to exercise the blocks.
        generator = torch.Generator().manual_seed(17)
        with torch.no_grad():
            for block in descriptor.attentions:
                for weight in block.parameters():
                    if not torch.any(weight):
                        weight.copy_(
                            torch.randn(
                                weight.shape, generator=generator, dtype=weight.dtype
                            ).to(weight.device)
                        )
        return descriptor

    def _inputs(
        self,
        coord: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return extend_input_and_build_neighbor_list(
            coord,
            self.atype,
            self.descriptor.get_rcut(),
            [8],
            mixed_types=True,
            box=None,
        )

    def _evaluate(
        self,
        descriptor: DescrptDPA4C,
        coord: torch.Tensor,
    ) -> torch.Tensor:
        coord_ext, atype_ext, mapping, nlist = self._inputs(coord)
        return descriptor(coord_ext, atype_ext, nlist, mapping=mapping)[0]

    def _dimer_probe(
        self,
        descriptor: DescrptDPA4C,
        distance: torch.Tensor,
        *,
        active: bool = True,
    ) -> torch.Tensor:
        """Contract the descriptor of one undirected dimer into a scalar."""
        zero = torch.zeros_like(distance)
        edge_vec = torch.stack(
            [
                torch.stack([distance, zero, zero]),
                torch.stack([-distance, zero, zero]),
            ]
        )
        graph = NeighborGraph(
            n_node=torch.tensor([2], dtype=torch.long, device=env.DEVICE),
            edge_index=torch.tensor(
                [[1, 0], [0, 1]],
                dtype=torch.long,
                device=env.DEVICE,
            ),
            edge_vec=edge_vec,
            edge_mask=torch.full(
                (2,),
                active,
                dtype=torch.bool,
                device=env.DEVICE,
            ),
        )
        atype = torch.zeros(2, dtype=torch.long, device=env.DEVICE)
        output = descriptor.call_graph(graph, atype).invariant
        cotangent = torch.linspace(
            -0.7,
            1.3,
            output.numel(),
            dtype=output.dtype,
            device=output.device,
        ).reshape_as(output)
        return (output * cotangent).sum()

    def _dimer_derivatives(
        self,
        descriptor: DescrptDPA4C,
        distance: float,
        order: int = 3,
    ) -> list[torch.Tensor]:
        """Return radial derivatives from the value through the requested order."""
        radius = torch.tensor(
            distance,
            dtype=torch.float64,
            device=env.DEVICE,
            requires_grad=True,
        )
        derivatives = [self._dimer_probe(descriptor, radius)]
        for _ in range(order):
            derivatives.append(
                torch.autograd.grad(
                    derivatives[-1],
                    radius,
                    create_graph=True,
                )[0]
            )
        return derivatives

    # === Backend equivalence ===

    @pytest.mark.parametrize("structure", STRUCTURES)
    def test_numpy_pytorch_parity_and_parameter_gradients(
        self,
        structure: dict[str, int],
    ) -> None:
        descriptor = self.build(**structure).eval()
        coord_ext, atype_ext, mapping, nlist = self._inputs(self.coord)
        result = descriptor(coord_ext, atype_ext, nlist, mapping=mapping)[0]
        reference = DPDescrptDPA4C.deserialize(descriptor.serialize())(
            coord_ext.cpu().numpy(),
            atype_ext.cpu().numpy(),
            nlist.cpu().numpy(),
            mapping=mapping.cpu().numpy(),
        )[0]
        np.testing.assert_allclose(
            result.detach().cpu().numpy(),
            reference,
            atol=3e-12,
            rtol=3e-12,
        )

        # Every trainable array must remain reachable from the loss.
        result.square().mean().backward()
        for name, parameter in descriptor.named_parameters():
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name

    def test_sharing_keeps_the_branch_local_exclusion_mask(self) -> None:
        """Sharing must not carry the pair-exclusion mask across replicas.

        ``exclude_types`` is absent from the structural signature because each
        branch of a multitask model configures it separately. The mask is a
        submodule, so a backend that rebinds the whole submodule table would
        capture it and silently make the replica evaluate excluded pairs.
        """
        base = self.build(exclude_types=[])
        replica = self.build(exclude_types=[[0, 1]])
        expected = replica.emask.type_mask.detach().clone()
        replica.share_params(base, 0)
        torch.testing.assert_close(replica.emask.type_mask, expected)
        assert replica.exclude_types == [[0, 1]]
        assert replica.readout is base.readout

    def test_compression_rejects_excluded_pairs(self) -> None:
        """The fused kernel has no type-exclusion branch.

        Compression must refuse rather than emit an artifact that can never
        reach the fused path: the re-export would fall back to the plain graph
        lower, which the Kokkos spin pair style in turn refuses to load.
        """
        excluded = self.build(precision="float32", exclude_types=[[0, 1]])
        with pytest.raises(ValueError, match="type-exclusion branch"):
            excluded.enable_compression(0.5)
        # The exclusion is the only thing standing in the way.
        included = self.build(precision="float32")
        included.enable_compression(0.5)
        assert included.compress

    def test_compression_round_trip_preserves_frozen_descriptor(self) -> None:
        """Compression must depend on tensor values, not optimizer registration."""
        frozen = self.build(precision="float32", trainable=False).eval()
        assert not tuple(frozen.radial_embedding.parameters())
        reference = self._evaluate(frozen, self.coord)

        frozen.enable_compression(0.5, table_stride_1=0.2)
        restored = DescrptDPA4C.deserialize(frozen.serialize()).to(env.DEVICE).eval()

        assert restored.trainable is False
        assert restored.compress
        assert not tuple(restored.radial_embedding.parameters())
        assert not any(parameter.requires_grad for parameter in restored.parameters())
        # The descriptor computes in single precision, so the comparison takes
        # the single-precision tolerances whatever the dtype of the output.
        torch.testing.assert_close(
            self._evaluate(restored, self.coord), reference, rtol=1.3e-6, atol=1e-5
        )

    def test_compressed_fallback_keeps_the_applied_charge_state(self) -> None:
        descriptor = self.build(
            precision="float32",
            n_blocks=2,
            add_chg_spin_ebd=True,
            default_chg_spin=[0.0, 1.0],
        ).eval()
        head = descriptor.charge_spin_embedding.network.layers[-1]
        with torch.no_grad():
            head.w.fill_(0.1)
        reference = (
            DescrptDPA4C.deserialize(descriptor.serialize()).to(env.DEVICE).eval()
        )
        reference.default_chg_spin = [2.0, 3.0]
        expected = self._evaluate(reference, self.coord)
        assert not torch.allclose(expected, self._evaluate(descriptor, self.coord))
        descriptor.enable_compression(0.5)
        descriptor.apply_charge_state([2.0, 3.0])
        restored = (
            DescrptDPA4C.deserialize(descriptor.serialize()).to(env.DEVICE).eval()
        )
        for candidate in (descriptor, restored):
            assert candidate.get_default_chg_spin() == [2.0, 3.0]
            # The descriptor computes in fp32 before the dense ABI casts its output.
            torch.testing.assert_close(
                self._evaluate(candidate, self.coord), expected, rtol=1.3e-6, atol=1e-5
            )
            coord, atype, mapping, nlist = self._inputs(self.coord)
            actual = candidate(
                coord,
                atype,
                nlist,
                mapping=mapping,
                charge_spin=torch.tensor([[0.0, 1.0]], device=env.DEVICE),
            )[0]
            torch.testing.assert_close(actual, expected, rtol=1.3e-6, atol=1e-5)

    def test_complete_source_neighborhoods_do_not_require_ownership(self) -> None:
        descriptor = self.build(n_blocks=2).eval()
        coord, atype, mapping, nlist = self._inputs(self.coord)
        graph, atype = graph_from_dense_quartet(coord, atype, nlist, mapping)
        reference = descriptor.call_graph(graph, atype).invariant
        subset = dataclasses.replace(graph, n_local=graph.n_node - 1)
        actual = descriptor.call_graph(subset, atype).invariant
        # CUDA node reductions may accumulate the same edges in another order.
        torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-12)

    def test_dense_adapter_rejects_cross_rank_communication(self) -> None:
        descriptor = self.build(n_blocks=2).eval()
        coord, atype, mapping, nlist = self._inputs(self.coord)
        assert not descriptor.dense_lower_supports_comm()
        with pytest.raises(NotImplementedError, match="graph lower"):
            descriptor(coord, atype, nlist, mapping=mapping, comm_dict={})

    def test_serialization_preserves_parameters(self) -> None:
        restored = DescrptDPA4C.deserialize(self.descriptor.serialize()).to(env.DEVICE)
        original_parameters = dict(self.descriptor.named_parameters())
        restored_parameters = dict(restored.named_parameters())
        assert original_parameters.keys() == restored_parameters.keys()
        for name in original_parameters:
            torch.testing.assert_close(
                restored_parameters[name],
                original_parameters[name],
            )

    def test_state_dict_of_version_3_2_loads(self) -> None:
        """A checkpoint holding the gather tables of DeePMD-kit 3.2 loads strictly."""
        state = self.descriptor.state_dict()
        width = 32
        state["angular_channel_index"] = torch.arange(width)
        state["angular_harmonic_index"] = torch.arange(width)
        restored = self.build()
        restored.load_state_dict(state)
        torch.testing.assert_close(
            self._evaluate(restored, self.coord),
            self._evaluate(self.descriptor, self.coord),
        )
        state["unknown"] = torch.zeros(1)
        with pytest.raises(RuntimeError, match="unknown"):
            restored.load_state_dict(state)

    def test_deserialization_preserves_version_one_raw_radial_basis(self) -> None:
        data = self.descriptor.serialize()
        radial_basis = data["radial_basis"]
        radial_basis["@version"] = 1
        radial_basis["config"]["exponent"] = 5
        radial_basis["config"]["apply_envelope"] = False
        restored = DescrptDPA4C.deserialize(data).to(env.DEVICE)

        assert restored.radial_basis.envelope is None
        torch.testing.assert_close(
            self._evaluate(restored, self.coord),
            self._evaluate(self.descriptor, self.coord),
        )

    @pytest.mark.parametrize("structure", STRUCTURES)
    def test_torch_export_matches_eager(self, structure: dict[str, int]) -> None:
        descriptor = self.build(**structure).eval()
        coord_ext, atype_ext, mapping, nlist = self._inputs(self.coord)
        exported = torch.export.export(
            descriptor,
            (coord_ext, atype_ext, nlist),
            kwargs={"mapping": mapping},
            strict=False,
        )
        torch.testing.assert_close(
            exported.module()(coord_ext, atype_ext, nlist, mapping=mapping)[0],
            descriptor(coord_ext, atype_ext, nlist, mapping=mapping)[0],
        )

    # === Differentiability ===

    def test_coordinate_gradient_matches_finite_difference(self) -> None:
        coord = self.coord.detach().clone().requires_grad_(True)
        output = self._evaluate(self.descriptor, coord)
        cotangent = torch.linspace(
            -0.8,
            1.1,
            output.numel(),
            dtype=output.dtype,
            device=output.device,
        ).reshape_as(output)
        (gradient,) = torch.autograd.grad((output * cotangent).sum(), coord)

        epsilon = 1e-6
        finite_difference = torch.empty_like(coord)
        flat = coord.detach().reshape(-1)
        for index in range(flat.numel()):
            shifted = []
            for sign in (1.0, -1.0):
                probe = flat.clone()
                probe[index] += sign * epsilon
                shifted.append(
                    (
                        self._evaluate(self.descriptor, probe.reshape_as(coord))
                        * cotangent
                    ).sum()
                )
            finite_difference.reshape(-1)[index] = (shifted[0] - shifted[1]) / (
                2.0 * epsilon
            )
        torch.testing.assert_close(
            gradient,
            finite_difference,
            atol=3e-8,
            rtol=3e-8,
        )

    @pytest.mark.parametrize("structure", STRUCTURES)
    def test_force_loss_double_backward(self, structure: dict[str, int]) -> None:
        descriptor = self.build(**structure).eval()
        coord = self.coord.detach().clone().requires_grad_(True)
        output = self._evaluate(descriptor, coord)
        (force_gradient,) = torch.autograd.grad(
            output.square().sum(),
            coord,
            create_graph=True,
        )
        named_parameters = list(descriptor.named_parameters())
        registered = dict(named_parameters)
        for index, block in enumerate(descriptor.attentions):
            name = f"attentions.{index}.adam_field_gain"
            assert name in registered
            assert registered[name] is block.adam_field_gain
            assert registered[name].requires_grad
        parameter_gradients = torch.autograd.grad(
            force_gradient.square().mean(),
            tuple(parameter for _, parameter in named_parameters),
            allow_unused=True,
        )
        for (name, _), gradient in zip(
            named_parameters,
            parameter_gradients,
            strict=True,
        ):
            assert gradient is not None, name
            assert torch.isfinite(gradient).all(), name

    # === Mixed precision ===

    @pytest.mark.skipif(
        env.DEVICE.type != "cuda",
        reason="autocast only engages on CUDA",
    )
    @pytest.mark.parametrize("training", [True, False])
    @pytest.mark.parametrize(("amp_infer", "use_amp"), [(False, True), (True, False)])
    def test_amp_spans_the_edge_stage_and_stops_at_its_boundary(
        self,
        use_amp: bool,
        amp_infer: bool,
        training: bool,
    ) -> None:
        """Autocast must cover the per-edge stage exactly, and only when asked.

        Training follows ``use_amp`` and evaluation follows ``DP_AMP_INFER``;
        the two are independent because mixed precision at inference is a
        throughput choice that must not require the model to have been trained
        with it. Where autocast does engage it has to survive both the radial
        trunk and the mode head, which restore the dtype of their input unless
        the descriptor opts out, and it must not escape into the destination
        reduction or the readout.

        The precision is single because CUDA autocast ignores double operands,
        which would make every assertion below vacuous.
        """
        with mock.patch.dict(
            os.environ,
            {"DP_AMP_INFER": "1" if amp_infer else "0"},
            clear=False,
        ):
            descriptor = self.build(
                channels=32,
                radial_modes=4,
                precision="float32",
                use_amp=use_amp,
            )
        descriptor.train(training)
        coord_ext, atype_ext, mapping, nlist = self._inputs(self.coord)
        graph, atype_local = graph_from_dense_quartet(
            coord_ext,
            atype_ext,
            nlist,
            mapping,
        )
        graph = dataclasses.replace(
            graph,
            edge_vec=graph.edge_vec.to(torch.float32),
        )

        observed: list[torch.dtype] = []
        handles = [
            layer.register_forward_hook(
                lambda module, args, output: observed.append(output.dtype)
            )
            for layer in (
                *descriptor.radial_embedding.layers,
                descriptor.radial_mode_head,
            )
        ]
        try:
            features = descriptor.build_edge_features(
                graph,
                atype_local,
                descriptor.pair_film.pair_latent(descriptor.type_embedding.call()),
            )[:3]
        finally:
            for handle in handles:
                handle.remove()

        active = use_amp if training else amp_infer
        expected = torch.bfloat16 if active else torch.float32
        assert observed and all(dtype is expected for dtype in observed)
        for feature in features:
            assert feature.dtype == torch.float32
            assert torch.isfinite(feature).all()

    # === Cutoff and regularization ===

    def test_cutoff_is_c3_continuous(self) -> None:
        descriptor = self.build(channels=16, lmax=4).eval()
        inside = self._dimer_derivatives(descriptor, descriptor.rcut - 1.0e-5)
        boundary = self._dimer_derivatives(descriptor, descriptor.rcut)
        outside = self._dimer_derivatives(descriptor, descriptor.rcut + 1.0e-5)
        for order in range(4):
            torch.testing.assert_close(
                boundary[order],
                outside[order],
                atol=1e-14,
                rtol=0.0,
            )
        # The value and its first three derivatives approach the cutoff from
        # inside at the rate set by the p=5 envelope.
        assert inside[1].abs() < 1e-12
        assert inside[2].abs() < 2e-8
        assert inside[3].abs() < 5e-4

    def test_block_cutoff_is_c3_continuous(self) -> None:
        """The factor of a further block relaxes to one at its own cutoff."""
        descriptor = self.build(channels=16, lmax=3, rcut=[3.0, 2.0], n_blocks=2).eval()
        single = self.build(channels=16, lmax=3).eval()
        below = self._dimer_derivatives(descriptor, 2.0 - 1.0e-5)
        boundary = self._dimer_derivatives(descriptor, 2.0)
        beyond = self._dimer_derivatives(descriptor, 2.0 + 1.0e-5)
        reference = self._dimer_derivatives(single, 2.0 + 1.0e-5)
        # Beyond the block cutoff the descriptor is the single-block one, and
        # the value and first three derivatives join it continuously.
        for order in range(4):
            torch.testing.assert_close(beyond[order], reference[order])
            torch.testing.assert_close(
                boundary[order], below[order], atol=2e-4, rtol=0.0
            )

    def test_cutoff_edge_matches_removed_topology(self) -> None:
        descriptor = self.build().eval()
        radius = torch.tensor(
            descriptor.rcut,
            dtype=torch.float64,
            device=env.DEVICE,
        )
        torch.testing.assert_close(
            self._dimer_probe(descriptor, radius, active=True),
            self._dimer_probe(descriptor, radius, active=False),
            atol=1e-14,
            rtol=0.0,
        )

    def test_contact_clamp_is_c4_continuous(self) -> None:
        # The data edge of the dimer is 0.8 Å and the clamp freezes the
        # separation at and below 0.5 Å. The septic smootherstep that is the
        # slope of the read separation has a triple zero at both ends, so the
        # separation is C^4 at the edge, where it joins the plain descriptor,
        # and flat to the same order at the inner radius, where the probe
        # joins a constant. Probe either side close enough to distinguish
        # the limiting fourth derivative from a finite jump.
        descriptor = self.build(channels=16, lmax=4, **CLAMP | {"contact_clamp": 0.625})
        descriptor.contact_clamp.edges.fill_(0.8)
        descriptor.eval()
        plain = self.build(channels=16, lmax=4).eval()
        for offset in (-1e-11, 1e-11):
            inner = self._dimer_derivatives(descriptor, 0.5 + offset, order=4)
            for order, value in enumerate(inner[1:], start=1):
                torch.testing.assert_close(
                    value,
                    torch.zeros_like(value),
                    atol=1e-6 if order == 4 else 1e-8,
                    rtol=0,
                )
            outer = self._dimer_derivatives(descriptor, 0.8 + offset, order=4)
            reference = self._dimer_derivatives(plain, 0.8 + offset, order=4)
            assert reference[3].abs() > 1e-3
            for order, (value, target) in enumerate(zip(outer, reference, strict=True)):
                torch.testing.assert_close(
                    value, target, atol=1e-6 if order == 4 else 1e-8, rtol=0
                )

    def test_frozen_bond_reads_one_separation(self) -> None:
        descriptor = self.build(**CLAMP | {"contact_clamp": 0.625})
        descriptor.contact_clamp.edges.fill_(0.8)
        descriptor.eval()
        plain = self.build().eval()
        near = torch.tensor(0.2, dtype=torch.float64, device=env.DEVICE)
        far = torch.tensor(0.5, dtype=torch.float64, device=env.DEVICE)
        # The plain descriptor must see the difference, or the comparison is
        # vacuous.
        assert (
            self._dimer_probe(plain, near) - self._dimer_probe(plain, far)
        ).abs() > 1e-3
        # The bond keeps its direction, which the regularization moves by
        # 1e-14 between the two lengths.
        torch.testing.assert_close(
            self._dimer_probe(descriptor, near),
            self._dimer_probe(descriptor, far),
            atol=1e-12,
            rtol=0.0,
        )

    def test_coincident_edge_has_finite_third_derivative(self) -> None:
        descriptor = self.build(lmax=3).eval()
        derivatives = self._dimer_derivatives(descriptor, 0.0)
        for derivative in derivatives:
            assert torch.isfinite(derivative)
        # Direction regularization makes the probe even in the separation, so
        # every odd radial derivative vanishes at coincidence.
        for order in (1, 3):
            torch.testing.assert_close(
                derivatives[order],
                torch.zeros_like(derivatives[order]),
                atol=1e-12,
                rtol=0.0,
            )


@pytest.mark.parametrize(
    ("precision", "channels", "node_count", "n_blocks"),
    [
        ("float32", 8, 0, 1),
        ("float32", 32, 2, 2),
        ("float64", 32, 0, 2),
        ("float64", 8, 2, 1),
    ],
)
def test_native_spin_graph_without_edges(
    precision: str, channels: int, node_count: int, n_blocks: int
) -> None:
    """The reference spin path supports zero nodes as well as isolated atoms."""
    descriptor = TestDPA4C.build(
        precision=precision,
        channels=channels,
        n_blocks=n_blocks,
        use_spin=[True, False],
    ).eval()
    with torch.no_grad():
        descriptor.spin.spin_gate.fill_(1.0)
    dtype = getattr(torch, precision)
    graph = NeighborGraph(
        n_node=torch.tensor([node_count], dtype=torch.int64, device=env.DEVICE),
        n_local=torch.tensor([node_count], dtype=torch.int64, device=env.DEVICE),
        edge_index=torch.empty((2, 0), dtype=torch.int64, device=env.DEVICE),
        edge_vec=torch.empty((0, 3), dtype=dtype, device=env.DEVICE),
        edge_mask=torch.empty((0,), dtype=torch.bool, device=env.DEVICE),
    )
    spin = torch.ones(
        (node_count, 3), dtype=dtype, device=env.DEVICE, requires_grad=True
    )
    features = descriptor.call_graph(
        graph,
        torch.arange(node_count, dtype=torch.int64, device=env.DEVICE) % 2,
        spin=spin,
    )
    output, rot_mat = features.invariant, features.rot_mat
    assert output.shape == (node_count, descriptor.get_dim_out())
    assert output.dtype == dtype
    assert output.device == spin.device
    assert torch.isfinite(output).all()
    assert rot_mat is None
    output.sum().backward()
    assert spin.grad is not None
    assert spin.grad.shape == spin.shape
    assert torch.isfinite(spin.grad).all()


class TestDPA4CSpinGate:
    """Torch-side contracts of the spin branch gate."""

    def make_descriptor(self) -> DescrptDPA4C:
        return DescrptDPA4C(
            rcut=3.0,
            ntypes=2,
            channels=8,
            lmax=2,
            n_radial=4,
            precision="float64",
            seed=23,
            use_spin=[True, False],
        ).to(env.DEVICE)

    def test_fresh_descriptor_starts_spin_free(self) -> None:
        assert float(self.make_descriptor().spin.spin_gate.detach()) == 0.0

    def test_closed_gate_still_receives_a_gradient(self) -> None:
        """Zero is a starting point, not a fixed point.

        The invariants are linear in the gate, so its gradient there is the
        branch itself. A factor on the conditioned moment would reach the
        Grams at second and fourth order and could never reopen.
        """
        descriptor = self.make_descriptor()
        generator = torch.Generator(device="cpu").manual_seed(7)
        coord = (
            torch.randn(1, 6, 3, dtype=torch.float64, generator=generator).to(
                env.DEVICE
            )
            * 1.4
        )
        atype = torch.tensor([[0, 1, 0, 1, 0, 1]], dtype=torch.long, device=env.DEVICE)
        spin = torch.randn(6, 3, dtype=torch.float64, generator=generator).to(
            env.DEVICE
        )
        from deepmd.dpmodel.neighbor.graph import (
            build_neighbor_graph,
        )

        graph = build_neighbor_graph(coord, atype, None, 3.0)
        output = descriptor.call_graph(graph, atype.reshape(-1), spin=spin).invariant
        output.sum().backward()
        gradient = descriptor.spin.spin_gate.grad
        assert gradient is not None
        assert float(gradient.abs().max()) > 1e-8

    def test_a_stored_gate_round_trips(self) -> None:
        descriptor = self.make_descriptor()
        with torch.no_grad():
            descriptor.spin.spin_gate.fill_(0.37)
        restored = self.make_descriptor()
        restored.load_state_dict(descriptor.state_dict())
        assert float(restored.spin.spin_gate.detach()) == pytest.approx(0.37)


class TestDPA4CSpin:
    """Torch-side contracts of the native spin branch."""

    def setup_method(self) -> None:
        self.descriptor = DescrptDPA4C(
            rcut=3.0,
            ntypes=2,
            channels=8,
            lmax=2,
            n_radial=4,
            precision="float64",
            seed=23,
            use_spin=[True, False],
        ).to(env.DEVICE)
        self.descriptor.eval()
        # A fresh descriptor starts spin-free by design; these tests are about
        # the branch behind the gate, which ``TestDPA4CSpinGate`` covers.
        with torch.no_grad():
            self.descriptor.spin.spin_gate.fill_(1.0)
        generator = torch.Generator(device="cpu").manual_seed(5)
        self.coord = (
            torch.randn(1, 6, 3, dtype=torch.float64, generator=generator).to(
                env.DEVICE
            )
            * 1.4
        )
        self.atype = torch.tensor(
            [[0, 1, 0, 1, 0, 1]], dtype=torch.long, device=env.DEVICE
        )
        self.spin = torch.randn(6, 3, dtype=torch.float64, generator=generator).to(
            env.DEVICE
        )
        from deepmd.dpmodel.neighbor.graph import (
            build_neighbor_graph,
        )

        self.graph = build_neighbor_graph(self.coord, self.atype, None, 3.0)
        self.flat_atype = self.atype.reshape(-1)

    def probe(self, spin: torch.Tensor) -> torch.Tensor:
        """Reduce the descriptor with fixed weights into a scalar probe."""
        output = self.descriptor.call_graph(
            self.graph, self.flat_atype, spin=spin
        ).invariant
        weights = torch.arange(
            1, output.shape[1] + 1, dtype=output.dtype, device=output.device
        )
        return (output * weights).sum()

    def test_spin_arrays_are_optimizer_visible(self) -> None:
        names = {name for name, _ in self.descriptor.named_parameters()}
        assert "spin.adam_spin_vector_weight" in names
        assert "spin.adam_spin_quadrupole_weight" in names
        assert "spin.spin_gate" in names
        # The per-type mask and the reference magnitudes are state, not
        # learned quantities.
        buffers = {name for name, _ in self.descriptor.named_buffers()}
        assert {"spin.spin_mask", "spin.spin_reference"} <= buffers

    def test_magnetic_force_matches_finite_differences(self) -> None:
        # The magnetic force is the spin gradient of the energy, so the whole
        # spin branch is validated against numerical differentiation rather
        # than against stored values.
        def descriptor_of_spin(spin: torch.Tensor) -> torch.Tensor:
            return self.descriptor.call_graph(
                self.graph, self.flat_atype, spin=spin
            ).invariant

        assert torch.autograd.gradcheck(
            descriptor_of_spin,
            (self.spin.clone().requires_grad_(True),),
        )

    def onsite_weights(self) -> list[torch.Tensor]:
        """Return the two per-type on-site spin weights.

        These are the only parameters indexed by atom type that read the
        moment value; the ordered spin tables are shared across types and are
        also weighted by the moment-independent magnetic coordination family.
        """
        return [
            self.descriptor.spin.adam_spin_vector_weight,
            self.descriptor.spin.adam_spin_quadrupole_weight,
        ]

    def test_non_magnetic_types_carry_no_magnetic_degree_of_freedom(self) -> None:
        spin = self.spin.clone().requires_grad_(True)
        (gradient,) = torch.autograd.grad(self.probe(spin), spin, create_graph=True)
        assert torch.equal(
            gradient[self.flat_atype == 1],
            torch.zeros_like(gradient[self.flat_atype == 1]),
        )
        # The force loss differentiates the magnetic force again, which probes
        # the spin direction even where the value vanishes. A multiplicative
        # gate is what keeps that second derivative exactly zero as well.
        self.descriptor.zero_grad()
        gradient.pow(2).sum().backward()
        for weight in self.onsite_weights():
            assert weight.grad is not None
            assert float(weight.grad[1].abs().max()) == 0.0

    def test_zero_spin_leaves_no_magnetic_force(self) -> None:
        spin = torch.zeros_like(self.spin).requires_grad_(True)
        (gradient,) = torch.autograd.grad(self.probe(spin), spin)
        assert torch.equal(gradient, torch.zeros_like(gradient))
        # Every route that reads the moment value is even in it, so the
        # on-site weights stay dormant in the demagnetized limit.
        self.descriptor.zero_grad()
        self.probe(torch.zeros_like(self.spin)).backward()
        for weight in self.onsite_weights():
            assert weight.grad is None or float(weight.grad.abs().max()) == 0.0

    def test_a_missing_moment_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="requires a per-node magnetic"):
            self.descriptor.call_graph(self.graph, self.flat_atype)

    def test_mixed_precision_never_engages(self) -> None:
        # Spin families are quadratic in the moment and feed a fourth-order
        # readout, so the branch stays in compute precision unconditionally.
        for layer in self.descriptor.radial_embedding.layers:
            assert layer.autocast_output is False
        self.descriptor.use_amp = True
        self.descriptor.use_amp_infer = True
        self.descriptor._apply_autocast_policy()
        for layer in self.descriptor.radial_embedding.layers:
            assert layer.autocast_output is False

    def test_compression_packs_further_blocks(self) -> None:
        """A descriptor with further blocks compresses, one record per block."""
        from deepmd.pt_expt.kernels.dpa4c.graph_compress import (
            compression_ineligibility_reason,
            mega_eligible,
        )

        descriptor = DescrptDPA4C(
            rcut=[3.0, 2.5],
            n_blocks=2,
            ntypes=2,
            channels=8,
            lmax=2,
            n_radial=4,
            precision="float32",
            seed=23,
        ).to(env.DEVICE)
        assert mega_eligible(descriptor)
        assert compression_ineligibility_reason(descriptor) is None
        descriptor.enable_compression(0.5)
        assert descriptor.compress_blocks.shape[0] == 1

    def test_compression_covers_the_spin_families(self) -> None:
        """Spin follows the degree profile, so compression covers it.

        Every spin width follows the degree profile rather than a parameter of
        its own, so a spin-conditioned descriptor is covered by the same
        structural set as a spin-free one and its frozen tables are built
        alongside the geometric caches.

        Whether a device can consume them is a separate question, answered by
        ``op_available``: the CUDA kernels carry the magnetic backward and the
        CPU kernels do not, so a spin-conditioned descriptor keeps the
        reference path on a CPU host while the tables are built either way.
        """
        from deepmd.pt_expt.kernels.dpa4c.graph_compress import (
            mega_eligible,
            op_available,
        )
        from deepmd.pt_expt.kernels.utils import (
            backend_device_type,
        )

        single = DescrptDPA4C(
            rcut=3.0,
            ntypes=2,
            channels=8,
            lmax=2,
            n_radial=4,
            precision="float32",
            seed=23,
            use_spin=[True, False],
        ).to(env.DEVICE)
        assert mega_eligible(single)
        assert op_available(spin=True) == (
            op_available() and backend_device_type() == "cuda"
        )
        single.enable_compression(0.5)
        assert single.compress
        assert single.compress_spin_pair.shape == (
            (single.ntypes + 1) ** 2,
            single.spin_channels,
            2,
        )
        assert single.compress_spin_type.shape == (single.ntypes + 1, 4)


def test_exchange_mode_spin_rotation_and_magnetic_gradient() -> None:
    from deepmd.dpmodel.neighbor.graph import (
        build_neighbor_graph,
    )

    descriptor = DescrptDPA4C(
        rcut=3.0,
        ntypes=1,
        channels=8,
        lmax=2,
        n_radial=4,
        precision="float64",
        seed=23,
        use_spin=[True],
        spin_mode="exchange",
    ).to(env.DEVICE)
    with torch.no_grad():
        descriptor.spin.spin_gate.fill_(1.0)
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.2, 0.3], [0.1, 1.1, -0.4]]],
        dtype=torch.float64,
        device=env.DEVICE,
    )
    atype = torch.zeros((1, 3), dtype=torch.int64, device=env.DEVICE)
    graph = build_neighbor_graph(coord, atype, None, descriptor.get_rcut())
    spin = torch.tensor(
        [[0.3, 0.4, 0.5], [-0.5, 0.1, 0.6], [0.2, -0.3, 0.1]],
        dtype=torch.float64,
        device=env.DEVICE,
        requires_grad=True,
    )
    rotation = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
        device=env.DEVICE,
    )
    output = descriptor.call_graph(graph, atype.reshape(-1), spin=spin).invariant
    gradient = torch.autograd.grad(output.sum(), spin)[0]
    rotated_spin = (spin.detach() @ rotation.T).requires_grad_()
    rotated = descriptor.call_graph(
        graph, atype.reshape(-1), spin=rotated_spin
    ).invariant
    rotated_gradient = torch.autograd.grad(rotated.sum(), rotated_spin)[0]
    torch.testing.assert_close(rotated, output, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(
        rotated_gradient, gradient @ rotation.T, atol=1e-12, rtol=1e-12
    )
    assert gradient.abs().max() > 1e-8


@pytest.mark.parametrize("spin_mode", ["exchange", "orbit"])
def test_tetrahedral_spin_quadrupole_distinguishes_zero_total_moments(
    spin_mode: str,
) -> None:
    """Neighbour quadrupoles distinguish equal-magnitude compensated moments."""
    from deepmd.dpmodel.model.base_model import (
        BaseModel,
    )
    from deepmd.dpmodel.neighbor.graph import (
        build_neighbor_graph,
    )
    from deepmd.pt_expt.model import (
        get_model,
    )

    from ...dpa4_fixtures import (
        tetrahedral_spin_configurations,
    )

    coord, atype, spin_a, spin_b = tetrahedral_spin_configurations()
    model = (
        get_model(
            {
                "type_map": ["Fe", "C"],
                "descriptor": {
                    "type": "dpa4c",
                    "rcut": 4.0,
                    "channels": 8,
                    "lmax": 2,
                    "n_radial": 4,
                    "precision": "float64",
                    "seed": 17,
                },
                "fitting_net": {
                    "type": "ener",
                    "neuron": [8],
                    "precision": "float64",
                    "seed": 19,
                },
                "spin": {"scheme": f"native:{spin_mode}", "use_spin": [True, False]},
            }
        )
        .to("cpu")
        .eval()
    )
    generator = torch.Generator().manual_seed(37)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(
                0.1
                * torch.randn(
                    parameter.shape,
                    generator=generator,
                    dtype=parameter.dtype,
                )
            )
        model.atomic_model.descriptor.spin.spin_gate.fill_(1.0)
    portable = BaseModel.deserialize(model.serialize())
    descriptor = model.atomic_model.descriptor
    portable_descriptor = portable.atomic_model.descriptor
    torch_coord = torch.from_numpy(coord)
    torch_atype = torch.from_numpy(atype)
    graph = build_neighbor_graph(coord, atype, None, 4.0)
    torch_graph = build_neighbor_graph(torch_coord, torch_atype, None, 4.0)
    assert np.count_nonzero(graph.edge_mask) == 8

    outputs = []
    energies = []
    for spin in (spin_a, spin_b):
        output = portable_descriptor.call_graph(
            graph,
            atype.reshape(-1),
            spin=spin.reshape(-1, 3),
        ).invariant
        torch_spin = torch.from_numpy(spin)
        torch_output = descriptor.call_graph(
            torch_graph,
            torch_atype.reshape(-1),
            spin=torch_spin.reshape(-1, 3),
        ).invariant
        np.testing.assert_allclose(torch_output.detach().numpy(), output, atol=1e-12)
        energy = portable.call(coord, atype, spin)["energy"]
        torch_energy = model(torch_coord, torch_atype, spin=torch_spin)["energy"]
        np.testing.assert_allclose(torch_energy.detach().numpy(), energy, atol=1e-12)
        outputs.append(output)
        energies.append(energy)

    # The retained neighbour self-Gram follows the on-site/neighbour cross
    # Gram. Its equal radial weights give 4 rho^2 and 16 rho^2, respectively.
    quadrupole_self = (
        descriptor.readout.get_dim_out()
        + descriptor.spin.vector_gram_index.shape[0]
        + 1
    )
    assert outputs[0][0, quadrupole_self] > 1e-8
    np.testing.assert_allclose(
        outputs[1][0, quadrupole_self],
        4.0 * outputs[0][0, quadrupole_self],
        atol=1e-12,
        rtol=1e-12,
    )
    assert np.max(np.abs(outputs[0][0] - outputs[1][0])) > 1e-8
    np.testing.assert_allclose(outputs[0][1:], outputs[1][1:], atol=1e-12, rtol=0)
    assert np.max(np.abs(energies[0] - energies[1])) > 1e-8


def test_descriptor_profile_zero_width_collisions() -> None:
    """All 15 (channels, lmax) profiles x 3 layouts (free, exchange, orbit) have distinct widths."""
    from deepmd.pt_expt.kernels.dpa4c.profile import (
        SUPPORTED_CHANNELS,
        SUPPORTED_LMAX,
        descriptor_profile,
    )

    for channels in SUPPORTED_CHANNELS:
        for lmax in SUPPORTED_LMAX:
            widths = {
                "free": descriptor_profile(channels, lmax, has_spin=False).output_width,
                "exchange": descriptor_profile(
                    channels, lmax, has_spin=True, spin_mode="exchange"
                ).output_width,
                "orbit": descriptor_profile(
                    channels, lmax, has_spin=True, spin_mode="orbit"
                ).output_width,
            }
            assert len(set(widths.values())) == 3, (
                f"Collision at C0={channels} L={lmax}: {widths}"
            )
            for mode in ("exchange", "orbit"):
                prof = descriptor_profile(channels, lmax, has_spin=True, spin_mode=mode)
                resolved = descriptor_profile(
                    channels, lmax, has_spin=True, output_width=prof.output_width
                )
                assert resolved.spin_mode == mode
                assert resolved.moment_width == prof.moment_width


def test_inline_spin_preset_round_trip_trains_the_spin_gate() -> None:
    """A serialized inline spin model keeps its compression profile and trainable gate."""
    from deepmd.pt_expt.kernels.dpa4c.graph_compress import (
        mega_eligible,
    )
    from deepmd.pt_expt.model import (
        get_model,
    )

    model = get_model(
        {
            "preset": "dpa4c-air-v20261111",
            "type_map": ["Fe", "C"],
            "descriptor": {"seed": 3},
            "fitting_net": {"seed": 5},
            "spin": {"scheme": "native:orbit", "use_spin": [True, False]},
        }
    ).to("cpu")
    assert model.atomic_model.descriptor.serialize()["@version"] == 5
    restored = type(model).deserialize(model.serialize()).to("cpu")
    descriptor = restored.atomic_model.descriptor
    assert mega_eligible(descriptor)
    coord = torch.tensor([[[0.0, 0.0, 0.0], [2.1, 0.0, 0.0]]], dtype=torch.float32)
    atype = torch.tensor([[0, 1]], dtype=torch.int64)
    spin = torch.tensor([[[1.5, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=torch.float32)
    out = restored(coord, atype, spin=spin)
    (out["energy"].sum() + out["force"].square().sum()).backward()
    gradient = descriptor.spin.spin_gate.grad
    assert gradient is not None and torch.isfinite(gradient).all()
