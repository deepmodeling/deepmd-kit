# SPDX-License-Identifier: LGPL-3.0-or-later
from unittest import (
    mock,
)

import numpy as np
import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
    DescrptDPA4,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.execution.kernels.dpa4.selection import (
    select_functions,
)
from deepmd.execution.runtime.precision import (
    evaluation_amp,
    precision_scope,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.cluster import (
    make_inputs,
)
from tests.cases.data.neighbor_lists import (
    DPA4Frame,
)
from tests.cases.model_inputs.dpa4 import (
    message_sensitive_descriptor,
)
from tests.python.models.descriptors.dpa4.representation.inputs import (
    active_descriptor,
    excluded_descriptor,
    make_descriptor,
)


class TestExcludedPairs:
    @pytest.mark.parametrize("so3_grid", [False, True])
    def test_geometric_symmetries_and_padding(self, so3_grid: bool) -> None:
        """Check invariance on a descriptor with nonzero message projections."""
        descriptor = excluded_descriptor(
            message_node_so3=so3_grid,
            ffn_so3_grid=so3_grid,
            n_focus=2 if so3_grid else 1,
        )
        dd = message_sensitive_descriptor(descriptor)
        coord, atype, nlist = (torch.from_numpy(value) for value in make_inputs())
        nf, nloc = atype.shape
        output = dd(coord, atype, nlist)
        assert output[1:] == (None, None, None, None)
        expected = output[0]
        assert expected.shape == (nf, nloc, dd.get_dim_out())
        isolated = dd(coord, atype, torch.full_like(nlist, -1))[0]
        assert (expected - isolated).abs().max() > 1e-6

        perm = torch.randperm(nloc, generator=torch.Generator().manual_seed(11))
        neighbors = nlist[:, perm]
        remapped = torch.where(neighbors >= 0, perm.argsort()[neighbors], -1)
        permuted = dd(coord[:, perm], atype[:, perm], remapped)[0]
        torch.testing.assert_close(permuted, expected[:, perm], rtol=1e-10, atol=1e-12)

        rotation, _ = np.linalg.qr(np.random.default_rng(13).normal(size=(3, 3)))
        if np.linalg.det(rotation) < 0:
            rotation[:, 0] *= -1
        rotated = dd(coord @ torch.from_numpy(rotation.T), atype, nlist)[0]
        torch.testing.assert_close(rotated, expected, rtol=1e-10, atol=1e-12)

        order = np.random.default_rng(7).permutation(nlist.shape[-1])
        shuffled = dd(coord, atype, nlist[:, :, order])[0]
        torch.testing.assert_close(shuffled, expected, rtol=1e-10, atol=1e-12)
        padded = torch.nn.functional.pad(nlist, (0, 1), value=-1)
        torch.testing.assert_close(
            dd(coord, atype, padded)[0], expected, rtol=1e-12, atol=1e-14
        )


class TestDescrptDPA4(DPA4Frame):
    @pytest.mark.parametrize(
        "options",  # edge-local grid and Cartesian configurations
        [
            {"node_wise_s2": True},
            {"node_wise_so3": True},
            {"s2_activation": [True, False]},
            {"edge_cartesian": True, "lmax": 1},
            {"edge_cartesian": True, "lmax": 2},
        ],
    )
    @pytest.mark.parametrize("training", [False, True])  # inference vs force training
    def test_empty_edge_paths(self, options: dict, training: bool) -> None:
        """Empty graph edges and fully masked neighbors give the same descriptors."""
        descriptor = make_descriptor(2, 2, 3.0, channels=4, **options).to(self.device)
        descriptor.train(training)
        graph = NeighborGraph(
            n_node=torch.tensor([2], dtype=torch.int64, device=self.device),
            edge_index=torch.empty((2, 0), dtype=torch.int64, device=self.device),
            edge_vec=torch.empty(
                (0, 3), dtype=torch.float64, device=self.device, requires_grad=True
            ),
            edge_mask=torch.empty(0, dtype=torch.bool, device=self.device),
        )
        atype = torch.tensor([0, 1], dtype=torch.int64, device=self.device)
        actual = descriptor.call_graph(graph, atype).invariant
        coord = torch.zeros((1, 2, 3), dtype=torch.float64, device=self.device)
        nlist = torch.full((1, 2, 2), -1, dtype=torch.int64, device=self.device)
        padded = descriptor(coord, atype[None, :], nlist)[0]
        torch.testing.assert_close(actual, padded[0], rtol=1e-10, atol=1e-12)
        edge_grad = torch.autograd.grad(
            actual.sum(), graph.edge_vec, create_graph=training
        )[0]
        assert edge_grad.shape == (0, 3)
        if training:
            (actual.square().sum() + edge_grad.square().sum()).backward()
            assert all(
                torch.isfinite(parameter.grad).all()
                for parameter in descriptor.parameters()
                if parameter.grad is not None
            )

    @pytest.mark.parametrize(
        ("precision", "options"),
        [
            ("float16", {"node_wise_so3": True, "message_node_so3": True}),
            (
                "bfloat16",
                {
                    "edge_cartesian": True,
                    "n_focus": 2,
                    "focus_dim": 8,
                    "atten_f_mix": True,
                },
            ),
        ],
    )
    def test_low_precision_messages(self, precision: str, options: dict) -> None:
        """Explicit low-precision maps support evaluation and force gradients."""
        descriptor = active_descriptor(
            self.nt, self.sel_mix, self.rcut, precision=precision, **options
        ).to(self.device)
        coord, *neighbors = self.inputs()
        output = descriptor(coord.requires_grad_(), *neighbors)[0]
        # Lift the quantized weights to FP32 so both derivatives use the same model.
        lifted = make_descriptor(
            self.nt, self.sel_mix, self.rcut, precision="float32", **options
        ).to(self.device)
        lifted.load_state_dict(descriptor.state_dict())
        probe = torch.linspace(
            -1, 1, output.numel(), device=self.device, dtype=output.dtype
        ).view_as(output)
        (gradient,) = torch.autograd.grad(output, coord, probe)
        expected = lifted(coord, *neighbors)[0]
        (expected_gradient,) = torch.autograd.grad(expected, coord, probe)
        peak = expected_gradient.abs().max()
        assert peak > 1e-3
        epsilon = torch.finfo(getattr(torch, precision)).eps
        assert (gradient - expected_gradient).abs().max() < 4 * epsilon * peak
        torch.testing.assert_close(
            output.float(), expected.float(), rtol=0.05, atol=0.05
        )

    @pytest.mark.parametrize("readout_kmax", [None, 1])  # follow kmax or set it
    def test_readout_kmax_sets_the_readout_frames(
        self, readout_kmax: int | None
    ) -> None:
        """Blocks keep ``kmax`` while the read-out takes its own frame order."""
        dd0 = make_descriptor(
            self.nt,
            self.sel_mix,
            self.rcut,
            kmax=0,
            readout_kmax=readout_kmax,
            so3_readout="mlp",
            ffn_so3_grid=True,
        )
        assert all(ffn.kmax == 0 for block in dd0.blocks for ffn in block.ffns)
        assert dd0.output_ffn.kmax == (0 if readout_kmax is None else 1)
        assert dd0.serialize()["config"]["readout_kmax"] == readout_kmax

    def test_default_charge_spin_uses_model_namespace(self) -> None:
        """A device buffer supplies the default without a NumPy round trip."""
        descriptor = active_descriptor(
            self.nt,
            self.sel_mix,
            self.rcut,
            add_chg_spin_ebd=True,
            default_chg_spin=[-1.0, 3.0],
        ).to(self.device)
        inputs = self.inputs()

        with mock.patch.object(
            torch.Tensor,
            "numpy",
            side_effect=TypeError("direct conversion is unavailable"),
        ):
            output = descriptor(*inputs)[0]

        assert output.device == self.device
        explicit = inputs[0].new_tensor([[-1.0, 3.0]])
        expected = descriptor(*inputs, charge_spin=explicit)[0]
        alternate = descriptor(*inputs, charge_spin=inputs[0].new_tensor([[0.0, 1.0]]))[
            0
        ]
        torch.testing.assert_close(output, expected)
        assert not torch.allclose(output, alternate)

    @pytest.mark.cuda_ci
    @pytest.mark.skipif(
        default_device().type != "cuda", reason="Autocast requires CUDA."
    )
    @pytest.mark.parametrize("infer_amp", [False, True])
    def test_train_and_eval_amp_switches_are_independent(self, infer_amp: bool) -> None:
        """Only the interaction blocks use the active training or inference precision."""
        descriptor = make_descriptor(
            self.nt,
            self.sel_mix,
            self.rcut,
            precision="float32",
            so3_readout="none",
        ).to(self.device)
        functions = select_functions(descriptor, device=self.device)
        inputs = self.inputs(torch.float32)
        modes = []

        def observe(module: torch.nn.Module, args: tuple) -> None:
            modes.append(
                torch.get_autocast_dtype("cuda")
                if torch.is_autocast_enabled("cuda")
                else None
            )

        layers = [descriptor.blocks[0], descriptor.output_ffn]
        handles = [layer.register_forward_pre_hook(observe) for layer in layers]
        try:
            for training, train_amp in (
                (True, True),
                (True, False),
                (False, True),
                (False, False),
            ):
                descriptor.train(training)
                modes.clear()
                with (
                    precision_scope(torch.bfloat16 if train_amp else torch.float32),
                    evaluation_amp(infer_amp),
                ):
                    output = descriptor(*inputs, functions=functions)[0]
                assert torch.isfinite(output).all()
                assert modes == [
                    torch.bfloat16 if (train_amp if training else infer_amp) else None,
                    None,
                ]
        finally:
            for handle in handles:
                handle.remove()

    @pytest.mark.usefixtures("deterministic_reductions")
    def test_random_gamma_draw_obeys_torch_rng_state(self) -> None:
        """The train-mode roll must be drawn by torch, on the edge device.

        Replaying the seed must reproduce the edge quaternions. The
        roll-equivariant descriptor output alone cannot detect a frozen draw.
        """
        import deepmd.dpmodel.descriptor.dpa4.convolution.edge_cache as ec_mod

        dd0 = active_descriptor(self.nt, self.sel_mix, self.rcut, random_gamma=True).to(
            self.device
        )
        dd0.train()
        inputs = self.inputs()

        def _rolled_quat() -> torch.Tensor:
            """One train-mode forward's post-roll edge quaternion."""
            captured: list[torch.Tensor] = []
            orig = ec_mod.quaternion_multiply

            def spy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                out = orig(a, b)
                captured.append(out)
                return out

            with mock.patch.object(ec_mod, "quaternion_multiply", spy):
                dd0(*inputs)
            assert captured, "the random roll never ran"
            return captured[0].detach().clone()

        with torch.random.fork_rng():
            torch.manual_seed(20260725)
            q_a = _rolled_quat()
            torch.manual_seed(20260725)
            q_b = _rolled_quat()
            torch.testing.assert_close(q_a, q_b, rtol=0.0, atol=0.0)

            # A second seed distinguishes a replayable draw from a fixed angle.
            torch.manual_seed(20260726)
            assert not torch.allclose(q_a, _rolled_quat())
            assert q_a.device.type == self.device.type
        with mock.patch.object(
            ec_mod, "quaternion_multiply", wraps=ec_mod.quaternion_multiply
        ) as roll:
            dd0.eval()
            first = dd0(*inputs)[0]
            assert torch.equal(first, dd0(*inputs)[0])
            assert not roll.called

    def test_exported_features_and_traced_gradients(self) -> None:
        """Graph capture preserves both a geometry-dependent readout and its derivative."""
        descriptor = (
            active_descriptor(self.nt, self.sel_mix, self.rcut).to(self.device).eval()
        )
        inputs = self.inputs()

        def evaluate(
            coord: torch.Tensor, *neighbors: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            coord = coord.detach().requires_grad_(True)
            features = descriptor(coord, *neighbors)[0]
            return features, torch.autograd.grad(features.sum(), coord)[0]

        eager = evaluate(*inputs)
        assert torch.count_nonzero(eager[1])
        exported = torch.export.export(descriptor, inputs)
        torch.testing.assert_close(
            exported.module()(*inputs)[0], eager[0], rtol=1e-12, atol=1e-12
        )
        traced = make_fx(evaluate)(*inputs)
        torch.testing.assert_close(traced(*inputs), eager, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize(
        "options",  # learned pseudo-query vs input-dependent query
        [{"block_attn_res": "independent"}, {"full_attn_res": "dependent"}],
    )
    def test_depth_attention_residual_keeps_symbolic_node_count(
        self, options: dict
    ) -> None:
        """A depth-attention residual exported at one node count serves another."""
        descriptor = make_descriptor(self.nt, self.sel_mix, self.rcut, **options)
        attention = (
            descriptor.final_block_attn_res
            if "block_attn_res" in options
            else descriptor.final_full_attn_res
        ).cpu()
        generator = torch.Generator().manual_seed(17)
        with torch.no_grad():
            for parameter in attention.parameters():
                parameter.copy_(
                    torch.randn(
                        parameter.shape, generator=generator, dtype=torch.float64
                    )
                )

        class Aggregate(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attention = attention

            def forward(
                self, first: torch.Tensor, second: torch.Tensor, third: torch.Tensor
            ) -> torch.Tensor:
                return self.attention(
                    sources=[first, second, third],
                    scalar_extractor=lambda value: value[:, 0, 0, :],
                    current_x=third,
                )

        def values(n_node: int) -> tuple[torch.Tensor, ...]:
            return tuple(
                torch.randn(n_node, 9, 1, 16, generator=generator, dtype=torch.float64)
                for _ in range(3)
            )

        n_node = torch.export.Dim("n_node", min=2)
        exported = torch.export.export(
            Aggregate(),
            values(7),
            dynamic_shapes=tuple({0: n_node} for _ in range(3)),
            strict=False,
        )
        replay = values(5)
        torch.testing.assert_close(
            exported.module()(*replay), Aggregate()(*replay), rtol=1e-12, atol=1e-12
        )

    def test_trainable_parameters(self) -> None:
        """The descriptor owns learned parameters and fixed geometric buffers."""
        dd0 = make_descriptor(self.nt, self.sel_mix, self.rcut, use_env_seed=True).to(
            self.device
        )
        param_names = dict(dd0.named_parameters())
        buffer_names = dict(dd0.named_buffers())
        for name in (
            "type_embedding.adam_type_embedding",
            "radial_basis.adam_freqs",
            "film_scale_strength_log",
            "blocks.0.so2_conv.so2_linears.0.weight_m0",
            "blocks.0.so2_conv.so2_linears.0.weight_m.0",
            "blocks.0.so2_conv.non_linearities.0.gate_linear.weight",
            "blocks.0.post_so2_norm.adam_scale",
            "blocks.0.ffns.0.act.grid_op.left_proj.weight",
            "output_ffn.so3_linear_1.weight",
        ):
            assert name in param_names, f"Missing parameter {name}"
            assert param_names[name].requires_grad
        for name in (
            "mean",
            "stddev",
            "blocks.0.post_so2_norm.balance_weight",
            "blocks.0.so2_conv.rotate_inv_rescale_full",
        ):
            assert name in buffer_names, f"{name} should stay a buffer"
            assert name not in param_names
        assert not any("wigner" in n.lower() for n in param_names)
        # Declared weights remain parameters when their owning module freezes them.
        for name, p in param_names.items():
            assert p.is_floating_point(), name
            owner = dd0.get_submodule(name.rpartition(".")[0])
            assert p.requires_grad == bool(getattr(owner, "trainable", True)), name

    @pytest.mark.parametrize(
        "via_deserialize", [False, True]
    )  # constructor vs round-trip
    def test_trainable_false_freezes_all_parameters(
        self, via_deserialize: bool
    ) -> None:
        """Freezing includes the per-order SO(2) weight lists on load and creation."""
        dd0 = make_descriptor(
            self.nt, self.sel_mix, self.rcut, use_env_seed=True, trainable=False
        ).to(self.device)
        if via_deserialize:
            dd0 = DescrptDPA4.deserialize(dd0.serialize())
        params = dict(dd0.named_parameters())
        assert any(".weight_m." in n for n in params)  # mmax>=1 exercised
        frozen = [n for n, p in params.items() if not p.requires_grad]
        assert frozen == list(params), (
            f"trainable=False left parameters trainable: "
            f"{sorted(set(params) - set(frozen))}"
        )
