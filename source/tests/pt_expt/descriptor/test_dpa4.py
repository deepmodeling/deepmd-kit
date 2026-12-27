# SPDX-License-Identifier: LGPL-3.0-or-later

import copy
import os
from contextlib import (
    nullcontext,
)
from unittest import (
    mock,
)

import numpy as np
import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.config.presets import (
    get_model_preset,
)
from deepmd.dpmodel.descriptor.dpa4 import DescrptDPA4 as DPDescrptDPA4
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.pt_expt.descriptor.dpa4 import (
    DescrptDPA4,
)
from deepmd.pt_expt.runtime import (
    env,
)
from deepmd.pt_expt.runtime.env import (
    PRECISION_DICT,
)

from ...common.test_mixins import (
    TestCaseSingleFrameWithNlist,
)
from ...dpa4_fixtures import (
    jitter_zero_arrays,
)


def make_descriptor(nt, sel, rcut, **overrides) -> DescrptDPA4:
    kwargs = {
        "ntypes": nt,
        "sel": sel,
        "rcut": rcut,
        "channels": 16,
        "n_radial": 8,
        "lmax": 2,
        "mmax": 1,
        "n_blocks": 2,
        "grid_branch": [1, 1, 1],
        "s2_activation": [False, True],
        "random_gamma": False,
        "precision": "float64",
        "seed": 7,
    }
    kwargs.update(overrides)
    return DescrptDPA4(**kwargs)


def active_descriptor(nt, sel, rcut, **overrides) -> DescrptDPA4:
    """Return a descriptor whose zero-initialized residual projections are set.

    A fresh descriptor reads out the type embedding alone, so outputs that
    depend on the geometry and the options need populated projections.
    """
    data = make_descriptor(nt, sel, rcut, **overrides).serialize()
    return DescrptDPA4.deserialize(jitter_zero_arrays(data, np.random.default_rng(29)))


def preset_descriptor_options(preset: str, **overrides: object) -> dict:
    """Use a preset without model-level contact scaling or frame conditions."""
    options = get_model_preset(preset)["descriptor"]
    for key in (
        "type",
        "add_chg_spin_ebd",
        "default_chg_spin",
        "use_element_prior",
    ):
        options.pop(key, None)
    options.update(basis_type="gaussian/fix", n_radial=8, **overrides)
    return options


def descriptor_cluster(
    seed: int, n_atoms: int, nsel: int, rcut: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A two-element cluster with every neighbor within the cutoff."""
    rng = np.random.default_rng(seed)
    coord = rng.uniform(0.0, 3.2, size=(n_atoms, 3))
    atype = rng.integers(0, 2, size=n_atoms)
    dist = np.linalg.norm(coord[:, None] - coord[None], axis=-1)
    nlist = np.full((n_atoms, nsel), -1, dtype=np.int64)
    for i in range(n_atoms):
        order = [j for j in np.argsort(dist[i]) if j != i and dist[i, j] < rcut]
        nlist[i, : len(order)] = order
    return coord.reshape(1, -1), atype.reshape(1, -1), nlist.reshape(1, n_atoms, nsel)


# Descriptor options of DPA4.5, alone and combined with the configurations
# that inversion symmetry reaches through its own code paths.
DPA45_OPTIONS = [
    pytest.param({"l_schedule": [1, 2], "so3_readout": "glu"}, id="rising_l_schedule"),
    pytest.param({"density_floor": 8.0}, id="density_floor"),
    pytest.param({"mixing_layers": [1, 3]}, id="mixing_schedule"),
    pytest.param({"ffn_blocks": [1, 2]}, id="ffn_block_schedule"),
    pytest.param({"readout_norm": True, "so3_readout": "glu"}, id="readout_norm"),
    pytest.param({"rcut": [1.6, 2.2]}, id="block_cutoffs"),
    pytest.param(
        {"kmax": 0, "readout_kmax": 1, "so3_readout": "mlp", "ffn_so3_grid": True},
        id="readout_kmax",
    ),
    pytest.param({"parity": True}, id="o3"),
    pytest.param({"parity": True, "use_env_seed": False}, id="o3_no_env_seed"),
    pytest.param({"parity": True, "ffn_so3_grid": True, "kmax": 1}, id="o3_ffn_so3"),
    pytest.param(
        {"parity": True, "so3_readout": "mlp", "readout_layers": 2}, id="o3_readout"
    ),
    pytest.param({"parity": True, "node_wise_so3": True}, id="o3_node_wise_so3"),
    pytest.param({"parity": True, "message_node_so3": True}, id="o3_message_so3"),
    pytest.param(
        {"parity": True, "l_schedule": [1, 2], "extra_node_l": 1}, id="o3_extra_node_l"
    ),
    pytest.param(
        {"parity": True, "edge_cartesian": True, "l_schedule": [1, 2]},
        id="o3_edge_cartesian",
    ),
    pytest.param(
        {"parity": True, "node_cartesian": "default:2", "l_schedule": [1, 2]},
        id="o3_node_cartesian",
    ),
]


class TestDescrptDPA4(TestCaseSingleFrameWithNlist):
    def setup_method(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)
        self.device = env.DEVICE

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
        graph_data = {
            "n_node": np.array([2], dtype=np.int64),
            "edge_index": np.empty((2, 0), dtype=np.int64),
            "edge_vec": np.empty((0, 3), dtype=np.float64),
            "edge_mask": np.empty((0,), dtype=bool),
        }
        graph = NeighborGraph(
            **{
                key: torch.as_tensor(value, device=self.device)
                for key, value in graph_data.items()
            }
        )
        graph.edge_vec.requires_grad_(True)
        atype = torch.tensor([0, 1], dtype=torch.int64, device=self.device)
        actual = descriptor.call_graph(graph, atype).invariant
        reference = (
            DPDescrptDPA4.deserialize(descriptor.serialize())
            .call_graph(NeighborGraph(**graph_data), atype.cpu().numpy())
            .invariant
        )
        np.testing.assert_allclose(
            actual.detach().cpu().numpy(), reference, rtol=1e-10, atol=1e-12
        )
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

    @pytest.mark.parametrize("use_env_seed", [True, False])  # env seed feature
    @pytest.mark.parametrize("use_mapping", [True, False])  # pass mapping vs None
    def test_consistency(self, use_env_seed, use_mapping) -> None:
        dd0 = make_descriptor(
            self.nt,
            self.sel_mix,
            self.rcut,
            use_env_seed=use_env_seed,
        ).to(self.device)
        self._assert_consistent(
            dd0, use_mapping, f"use_env_seed={use_env_seed} use_mapping={use_mapping}"
        )

    @pytest.mark.parametrize("options", DPA45_OPTIONS)
    def test_consistency_with_options(self, options: dict) -> None:
        """Each option matches dpmodel, survives the record and changes the output."""
        options = {"rcut": self.rcut, **options}
        dd0 = active_descriptor(self.nt, self.sel_mix, **options).to(self.device)
        config = dd0.serialize()["config"]
        for key, value in options.items():
            assert config[key] == value, key
        self._assert_consistent(dd0, True, str(options))
        plain = active_descriptor(self.nt, self.sel_mix, self.rcut).to(self.device)
        dtype = PRECISION_DICT["float64"]
        inputs = (
            torch.tensor(self.coord_ext, dtype=dtype, device=self.device),
            torch.tensor(self.atype_ext, dtype=int, device=self.device),
            torch.tensor(self.nlist, dtype=int, device=self.device),
        )
        difference = dd0(*inputs)[0] - plain(*inputs)[0]
        assert difference.abs().max() > 1e-6

    def test_environment_seed_width_is_independent_of_node_width(self) -> None:
        """The environment seed keeps its FiLM output width with a narrower edge MLP."""
        descriptor = active_descriptor(
            self.nt, self.sel_mix, self.rcut, channels=48, env_seed_embed_dim=32
        ).to(self.device)
        seed = descriptor.env_seed_embedding
        assert (seed.embed_dim, seed.type_dim, seed.hidden_dim) == (32, 8, 64)
        assert seed.output_proj.w.shape[-1] == 96
        self._assert_consistent(descriptor, True, "independent environment seed width")

    @pytest.mark.parametrize("readout_kmax", [None, 1])  # follow kmax or set it
    def test_readout_kmax_sets_the_readout_frames(self, readout_kmax) -> None:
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

    @pytest.mark.parametrize("native", [False, True])  # native spin or not
    def test_record_without_parity_follows_native_spin(self, native: bool) -> None:
        """A record written before ``parity`` existed preserves inversion with spin."""
        dd0 = make_descriptor(
            self.nt, self.sel_mix, self.rcut, use_spin=[True, False] if native else None
        )
        record = dd0.serialize()
        record["config"].pop("parity")
        for cls in (DescrptDPA4, DPDescrptDPA4):
            assert cls.deserialize(copy.deepcopy(record)).parity == native

    def _assert_consistent(self, dd0, use_mapping: bool, err_msg: str) -> None:
        """Compare a descriptor with its round-trip copy and the dpmodel one."""
        dtype = PRECISION_DICT["float64"]
        coord_ext = torch.tensor(self.coord_ext, dtype=dtype, device=self.device)
        atype_ext = torch.tensor(self.atype_ext, dtype=int, device=self.device)
        nlist = torch.tensor(self.nlist, dtype=int, device=self.device)
        mapping = (
            torch.tensor(self.mapping, dtype=int, device=self.device)
            if use_mapping
            else None
        )
        rd0 = dd0(coord_ext, atype_ext, nlist, mapping)[0]
        # serialization round-trip within pt_expt
        dd1 = DescrptDPA4.deserialize(dd0.serialize())
        rd1 = dd1(coord_ext, atype_ext, nlist, mapping)[0]
        np.testing.assert_allclose(
            rd0.detach().cpu().numpy(),
            rd1.detach().cpu().numpy(),
            rtol=1e-12,
            atol=1e-14,
            err_msg=err_msg,
        )
        # dpmodel (numpy) impl
        dd2 = DPDescrptDPA4.deserialize(dd0.serialize())
        rd2 = dd2.call(
            self.coord_ext,
            self.atype_ext,
            self.nlist,
            mapping=self.mapping if use_mapping else None,
        )[0]
        # CPU: strict same-math parity; CUDA: ULP / nondeterministic reduction slack
        if self.device == "cpu" or str(self.device) == "cpu":
            rtol, atol = 1e-12, 1e-14
        else:
            rtol, atol = 1e-10, 1e-12
        np.testing.assert_allclose(
            rd0.detach().cpu().numpy(),
            rd2,
            rtol=rtol,
            atol=atol,
            err_msg=err_msg,
        )

    def test_default_charge_spin_uses_model_namespace(self) -> None:
        """A device buffer supplies the default without a NumPy round trip."""
        dtype = PRECISION_DICT["float64"]
        descriptor = make_descriptor(
            self.nt,
            self.sel_mix,
            self.rcut,
            add_chg_spin_ebd=True,
            default_chg_spin=[-1.0, 3.0],
        ).to(self.device)
        coord_ext = torch.tensor(self.coord_ext, dtype=dtype, device=self.device)
        atype_ext = torch.tensor(self.atype_ext, dtype=int, device=self.device)
        nlist = torch.tensor(self.nlist, dtype=int, device=self.device)

        with mock.patch.object(
            torch.Tensor,
            "numpy",
            side_effect=TypeError("direct conversion is unavailable"),
        ):
            output = descriptor(coord_ext, atype_ext, nlist)[0]

        assert output.device == self.device
        assert torch.isfinite(output).all()

    def test_train_and_eval_amp_switches_are_independent(self) -> None:
        """Training follows ``use_amp``, evaluation follows ``DP_AMP_INFER``.

        The block implementation is stubbed so a CUDA-device test double can
        exercise the policy on CPU without constructing or executing a CUDA
        tensor. Neither switch may leak into the other's mode.
        """
        block_input = mock.Mock(device=mock.Mock(type="cuda"))
        block_output = object()

        for amp_infer in (False, True):
            with mock.patch.dict(
                os.environ, {"DP_AMP_INFER": "1" if amp_infer else "0"}, clear=False
            ):
                for use_amp in (False, True):
                    dd = make_descriptor(
                        self.nt, self.sel_mix, self.rcut, use_amp=use_amp
                    )
                    for training in (False, True):
                        dd.train(training)
                        expected = use_amp if training else amp_infer
                        with (
                            mock.patch.object(
                                DPDescrptDPA4,
                                "_forward_blocks",
                                return_value=block_output,
                            ),
                            mock.patch(
                                "torch.autocast", return_value=nullcontext()
                            ) as autocast_mock,
                        ):
                            actual = dd._forward_blocks(block_input)
                        assert actual is block_output
                        assert autocast_mock.called is expected, (
                            f"amp_infer={amp_infer} use_amp={use_amp} "
                            f"training={training}"
                        )

    def test_random_gamma_train_eval_gate(self) -> None:
        """``random_gamma`` mirrors pt: rolled in train mode, fixed otherwise.

        The ``_in_training_mode`` runtime hook must forward
        ``random_gamma=True`` to the edge-cache builder only for a
        train-mode pt_expt forward; eval-mode forwards and the dpmodel
        reference (no training mode) always forward ``False``. Spy-based:
        the model is roll-equivariant, so an output-difference check would
        have no deterministic teeth.
        """
        import deepmd.dpmodel.descriptor.dpa4 as dpa4_mod

        dtype = PRECISION_DICT["float64"]
        dd0 = make_descriptor(
            self.nt,
            self.sel_mix,
            self.rcut,
            random_gamma=True,  # the default in production configs
        ).to(self.device)
        coord_ext = torch.tensor(self.coord_ext, dtype=dtype, device=self.device)
        atype_ext = torch.tensor(self.atype_ext, dtype=int, device=self.device)
        nlist = torch.tensor(self.nlist, dtype=int, device=self.device)

        captured: list[bool] = []
        orig = dpa4_mod._edge_cache_from_arrays

        def spy(*args, **kwargs):
            captured.append(kwargs["random_gamma"])
            return orig(*args, **kwargs)

        with mock.patch.object(dpa4_mod, "_edge_cache_from_arrays", spy):
            # Train mode: the augmentation is on (and the numpy gamma draw
            # runs against torch tensors -- eager smoke).
            dd0.train()
            dd0(coord_ext, atype_ext, nlist)
            assert captured[-1] is True
            # Eval mode: fixed gamma, deterministic forwards.
            dd0.eval()
            r1 = dd0(coord_ext, atype_ext, nlist)[0]
            r2 = dd0(coord_ext, atype_ext, nlist)[0]
            assert captured[-1] is False
            assert torch.equal(r1, r2)
            # dpmodel reference: no training mode, never rolls even with
            # random_gamma=True.
            dd2 = DPDescrptDPA4.deserialize(dd0.serialize())
            assert dd2._in_training_mode() is False
            dd2.call(self.coord_ext, self.atype_ext, self.nlist)
            assert captured[-1] is False

    def test_random_gamma_draw_obeys_torch_rng_state(self) -> None:
        """The train-mode roll must be drawn by torch, on the edge device.

        pt draws it with ``torch.rand``, so ``torch.manual_seed`` replays it.
        A host numpy draw would answer to no seed and freeze to a constant
        under tracing. Replay is the only property separating the two: the
        descriptor is roll-equivariant, so comparing outputs has no teeth.
        """
        import deepmd.dpmodel.descriptor.dpa4_nn.edge_cache as ec_mod

        dtype = PRECISION_DICT["float64"]
        dd0 = make_descriptor(self.nt, self.sel_mix, self.rcut, random_gamma=True).to(
            self.device
        )
        dd0.train()
        coord_ext = torch.tensor(self.coord_ext, dtype=dtype, device=self.device)
        atype_ext = torch.tensor(self.atype_ext, dtype=int, device=self.device)
        nlist = torch.tensor(self.nlist, dtype=int, device=self.device)

        def _rolled_quat() -> torch.Tensor:
            """One train-mode forward's post-roll edge quaternion."""
            captured: list[torch.Tensor] = []
            orig = ec_mod.quaternion_multiply

            def spy(a, b):
                out = orig(a, b)
                captured.append(out)
                return out

            with mock.patch.object(ec_mod, "quaternion_multiply", spy):
                dd0(coord_ext, atype_ext, nlist)
            assert captured, "the random roll never ran"
            return captured[0].detach().clone()

        torch.manual_seed(20260725)
        q_a = _rolled_quat()
        torch.manual_seed(20260725)
        q_b = _rolled_quat()
        torch.testing.assert_close(q_a, q_b, rtol=0.0, atol=0.0)

        # anti-vacuity: a constant gamma would satisfy the replay check alone
        torch.manual_seed(20260726)
        assert not torch.allclose(q_a, _rolled_quat())
        # drawn on the edge device, no host round-trip
        assert q_a.device.type == self.device.type

    @pytest.mark.parametrize("prec", ["float64"])  # precision
    def test_exportable(self, prec) -> None:
        dtype = PRECISION_DICT[prec]
        dd0 = make_descriptor(self.nt, self.sel_mix, self.rcut, precision=prec).to(
            self.device
        )
        dd0 = dd0.eval()
        inputs = (
            torch.tensor(self.coord_ext, dtype=dtype, device=self.device),
            torch.tensor(self.atype_ext, dtype=int, device=self.device),
            torch.tensor(self.nlist, dtype=int, device=self.device),
        )
        torch.export.export(dd0, inputs)

    @pytest.mark.parametrize("prec", ["float64"])  # precision
    def test_make_fx(self, prec) -> None:
        dtype = PRECISION_DICT[prec]
        dd0 = make_descriptor(self.nt, self.sel_mix, self.rcut, precision=prec).to(
            self.device
        )
        dd0 = dd0.eval()
        coord_ext = torch.tensor(self.coord_ext, dtype=dtype, device=self.device)
        atype_ext = torch.tensor(self.atype_ext, dtype=int, device=self.device)
        nlist = torch.tensor(self.nlist, dtype=int, device=self.device)

        def fn(coord_ext, atype_ext, nlist):
            coord_ext = coord_ext.detach().requires_grad_(True)
            rd = dd0(coord_ext, atype_ext, nlist)[0]
            grad = torch.autograd.grad(rd.sum(), coord_ext, create_graph=False)[0]
            return rd, grad

        rd_eager, grad_eager = fn(coord_ext, atype_ext, nlist)
        traced = make_fx(fn)(coord_ext, atype_ext, nlist)
        rd_traced, grad_traced = traced(coord_ext, atype_ext, nlist)
        np.testing.assert_allclose(
            rd_eager.detach().cpu().numpy(),
            rd_traced.detach().cpu().numpy(),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            grad_eager.detach().cpu().numpy(),
            grad_traced.detach().cpu().numpy(),
            rtol=1e-12,
            atol=1e-12,
        )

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
        # `promote_trainable_tree` promotes every learned weight to a trainable
        # nn.Parameter while keeping structural constants as buffers.
        dd0 = make_descriptor(self.nt, self.sel_mix, self.rcut, use_env_seed=True).to(
            self.device
        )
        param_names = dict(dd0.named_parameters())
        buffer_names = dict(dd0.named_buffers())
        # spot-check known trainable weights are Parameters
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
            assert name in param_names, f"{name} not promoted to Parameter"
            assert param_names[name].requires_grad
        # spot-check constants stay buffers (pt registers them as buffers)
        for name in (
            "mean",
            "stddev",
            "blocks.0.post_so2_norm.balance_weight",
            "blocks.0.so2_conv.rotate_inv_rescale_full",
        ):
            assert name in buffer_names, f"{name} should stay a buffer"
            assert name not in param_names
        # wigner tables must never be trainable
        assert not any("wigner" in n.lower() for n in param_names)
        # Declared weights remain parameters when their owning module freezes them.
        for name, p in param_names.items():
            assert p.is_floating_point(), name
            owner = dd0.get_submodule(name.rpartition(".")[0])
            assert p.requires_grad == bool(getattr(owner, "trainable", True)), name

    @pytest.mark.parametrize(
        "via_deserialize", [False, True]
    )  # constructor vs round-trip
    def test_trainable_false_freezes_all_parameters(self, via_deserialize) -> None:
        # trainable=False must freeze every parameter, including ParameterList
        # entries such as SO2Linear.weight_m (mmax>=1) that dpmodel_setattr
        # converts with requires_grad=True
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
