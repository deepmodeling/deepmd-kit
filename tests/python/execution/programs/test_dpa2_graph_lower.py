# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA2 neighborhoods, image derivatives and graph programs."""

import dataclasses

import pytest
import torch

from deepmd.dpmodel.descriptor.dpa2 import (
    RepformerArgs,
    RepinitArgs,
)
from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.execution.bindings.models import (
    EnergyModel,
)
from deepmd.execution.bindings.records import (
    deserialize_export_model,
    serialize_model,
)
from deepmd.execution.descriptors.dpa2 import (
    DescrptDPA2,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
)
from deepmd.execution.graph import (
    GraphInputs,
)
from deepmd.execution.heads import (
    EnergyFittingNet,
    InvarFitting,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.cxx_op import (
    ENABLE_CUSTOMIZED_OP,
)
from deepmd.export.graph import (
    trace_graph,
)

from ....cases.data.exchange import (
    _self_comm_dict,
)
from ....cases.seed import (
    GLOBAL_SEED,
)
from ...export.export_helpers import (
    graph_example,
    graph_from_sample,
)
from .bounded_graph import (
    _assert_bounded_physics,
    _energy_model,
    _slot_prediction,
)
from .compile_utils import (
    REQUIRES_SUPPORTED_COMPILE,
)


def _make_dpa2_descriptor(
    ntypes: int = 2,
    repinit_rcut: float = 4.0,
    repinit_nsel: int = 200,
    repformer_rcut: float = 2.0,
    repformer_nsel: int = 150,
    repformer_attn: bool = False,
    nlayers: int = 2,
    g1_dim: int = 8,
    g2_dim: int = 4,
    repinit_zero_mean: bool = True,
) -> DescrptDPA2:
    """Build a DPA2 descriptor with optional Repformer attention."""
    repinit = RepinitArgs(
        rcut=repinit_rcut,
        rcut_smth=0.5,
        nsel=repinit_nsel,
        neuron=[3, 6],
        axis_neuron=2,
        tebd_dim=4,
        set_davg_zero=repinit_zero_mean,
    )
    repformer = RepformerArgs(
        rcut=repformer_rcut,
        rcut_smth=0.5,
        nsel=repformer_nsel,
        nlayers=nlayers,
        g1_dim=g1_dim,
        g2_dim=g2_dim,
        axis_neuron=2,
        update_g1_has_attn=repformer_attn,
        update_g2_has_attn=repformer_attn,
        attn1_hidden=4,
        attn1_nhead=2,
        attn2_hidden=4,
        attn2_nhead=2,
    )
    return DescrptDPA2(
        ntypes=ntypes,
        repinit=repinit,
        repformer=repformer,
        precision="float64",
        seed=GLOBAL_SEED,
    )


class TestDpa2GraphLower:
    def setup_method(self) -> None:
        self.device = env.DEVICE
        self.natoms = 6
        self.nt = 2
        self.type_map = ["foo", "bar"]

        generator = torch.Generator(device=self.device).manual_seed(GLOBAL_SEED)
        cell = torch.rand(
            [3, 3], dtype=torch.float64, device=self.device, generator=generator
        )
        cell = (cell + cell.T) + 5.0 * torch.eye(3, device=self.device)
        self.cell = cell.unsqueeze(0)  # [1, 3, 3]
        coord = torch.rand(
            [self.natoms, 3],
            dtype=torch.float64,
            device=self.device,
            generator=generator,
        )
        coord = torch.matmul(coord, cell)
        self.coord = coord.unsqueeze(0).to(self.device)  # [1, natoms, 3]
        self.atype = torch.tensor(
            [[0, 0, 0, 1, 1, 1]], dtype=torch.int64, device=self.device
        )

    def _make_model(
        self,
        repformer_nsel: int = 150,
        repinit_nsel: int = 200,
        repformer_attn: bool = False,
        numb_fparam: int = 0,
        numb_aparam: int = 0,
        repinit_zero_mean: bool = True,
    ) -> EnergyModel:
        ds = _make_dpa2_descriptor(
            ntypes=self.nt,
            repinit_nsel=repinit_nsel,
            repformer_nsel=repformer_nsel,
            repformer_attn=repformer_attn,
            repinit_zero_mean=repinit_zero_mean,
        ).to(self.device)
        ft = InvarFitting(
            "energy",
            self.nt,
            ds.get_dim_out(),
            1,
            mixed_types=ds.mixed_types(),
            numb_fparam=numb_fparam,
            numb_aparam=numb_aparam,
            precision="float64",
            seed=GLOBAL_SEED,
        ).to(self.device)
        return EnergyModel(ds, ft, type_map=self.type_map).to(self.device)

    @pytest.mark.parametrize("hessian", [False, True])
    def test_padded_derivatives(self, hessian: bool) -> None:
        """Padded and unpadded graphs share a Cartesian response on real atoms."""
        model = self._make_model().eval()
        if hessian:
            model.enable_hessian()
        assert not model_uses_bounded_neighbors(model)
        real = self.natoms - 2
        padded = self.atype.clone()
        padded[:, real:] = -1

        graph = model(self.coord, padded, box=self.cell, do_atomic_virial=True)
        # Each prefix contains every real image in this system.
        coord = self.coord.clone().requires_grad_(hessian)
        expected = _slot_prediction(model, coord, padded, self.cell)
        unpadded = model(self.coord[:, :real], self.atype[:, :real], box=self.cell)
        tol = {"rtol": 1e-10, "atol": 1e-10}
        for key in ("atom_energy", "energy", "force", "virial"):
            torch.testing.assert_close(graph[key], expected[key], **tol)
        # Full graphs assign each edge to its source. Only their sum is
        # independent of the site convention for multiple message layers.
        torch.testing.assert_close(
            graph["atom_virial"].sum(1), expected["virial"], **tol
        )
        for key in ("energy", "virial"):
            torch.testing.assert_close(graph[key], unpadded[key], **tol)
        for key in ("atom_energy", "force"):
            torch.testing.assert_close(graph[key][:, :real], unpadded[key], **tol)
            assert torch.count_nonzero(graph[key][:, real:]) == 0

        if hessian:
            matrix = graph["hessian"]
            assert matrix.shape == (1, self.natoms * 3, self.natoms * 3)
            tol = {"rtol": 1e-9, "atol": 1e-9}
            torch.testing.assert_close(matrix, matrix.transpose(-1, -2), **tol)
            torch.testing.assert_close(
                matrix[:, : 3 * real, : 3 * real], unpadded["hessian"], **tol
            )
            assert torch.count_nonzero(matrix[:, 3 * real :]) == 0
            assert torch.count_nonzero(matrix[:, :, 3 * real :]) == 0

            # Differentiate the explicit image forces through their owners
            # independently of the model's edge-space Hessian.
            direct = torch.stack(
                [
                    torch.autograd.grad(-f, coord, retain_graph=True)[0]
                    for f in expected["force"].flatten()
                ]
            )
            torch.testing.assert_close(direct.reshape_as(matrix), matrix, **tol)
            model.get_descriptor().disable_graph_lower()
            assert model_uses_bounded_neighbors(model)
            ranked = model(self.coord, padded, box=self.cell, do_atomic_virial=True)
            torch.testing.assert_close(ranked["hessian"], matrix, **tol)
            torch.testing.assert_close(
                ranked["atom_virial"], expected["atom_virial"], rtol=1e-10, atol=1e-10
            )

    def test_hessian_model_rejects_a_ragged_axis(self) -> None:
        """A flat node axis cannot encode per-frame Hessian pair dimensions."""
        model = self._make_model().eval()
        model.enable_hessian()
        box = self.cell.reshape(1, 9)
        n_node = torch.tensor([self.natoms], dtype=torch.int64, device=self.device)

        with pytest.raises(NotImplementedError, match="rectangular atom axis"):
            model.forward_ragged(
                self.coord.reshape(-1, 3).requires_grad_(True),
                self.atype.reshape(-1),
                n_node,
                box=box,
            )

    @pytest.mark.parametrize("attention", [False, True])
    def test_binding_sel_diverges(self, attention: bool) -> None:
        """Only the full graph retains neighbors beyond the Repformer prefix."""
        generator = torch.Generator(device=self.device).manual_seed(GLOBAL_SEED)
        nloc = 12
        box_size = 3.0
        coord = (
            torch.rand(
                [nloc, 3], dtype=torch.float64, device=self.device, generator=generator
            )
            * box_size
        ).unsqueeze(0)
        atype = torch.tensor(
            [[ii % self.nt for ii in range(nloc)]],
            dtype=torch.int64,
            device=self.device,
        )
        box = (
            torch.eye(3, dtype=torch.float64, device=self.device) * box_size
        ).reshape(1, 9)

        model = self._make_model(repformer_nsel=3, repformer_attn=attention)
        model.eval()

        assert not model_uses_bounded_neighbors(model)
        full = model(coord, atype, box=box)
        model.get_descriptor().disable_graph_lower()
        bounded = model(coord, atype, box=box)
        for key in ("energy", "force"):
            diff = (full[key] - bounded[key]).abs().max().item()
            scale = bounded[key].abs().max().item()
            bound = scale if key == "energy" else max(scale, 1.0)
            assert 1e-8 < diff < bound, (key, diff, bound)
        _assert_bounded_physics(model.train(), coord, atype, box)

    @pytest.mark.parametrize("attention", [False, True])
    def test_graph_lower_symbolic_trace(self, attention: bool) -> None:
        """Trace compact attention pairs and frame-conditioned energies."""
        model = (
            self._make_model(repformer_attn=attention, numb_fparam=2).to("cpu").eval()
        )
        sample = graph_example(
            model,
            capacity=175,
            nframes=2,
            nloc=7,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )
        inputs = graph_from_sample(sample)
        traced = trace_graph(model, sample, do_atomic_virial=True)
        baseline = traced(*sample.args)
        inputs.fparam.fill_(1.0)
        out = traced(*sample.args)
        ref = inputs.evaluate(model, {}, do_atomic_virial=True)
        torch.testing.assert_close(out, ref, rtol=1e-12, atol=1e-12)
        assert not torch.allclose(out["energy"], baseline["energy"])

    @REQUIRES_SUPPORTED_COMPILE
    @pytest.mark.parametrize("numb_fparam", [0, 2])
    def test_compiled_graph(self, numb_fparam: int) -> None:
        """Compiling with the actual inputs preserves ownership and frame parameters."""
        from deepmd.execution.programs.tracing import (
            compile_graph,
        )

        model = (
            self._make_model(repinit_nsel=10, repformer_nsel=6, numb_fparam=numb_fparam)
            .to("cpu")
            .eval()
        )
        sample = graph_example(
            model,
            capacity=97,
            nframes=3,
            nloc=5,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )
        inputs = graph_from_sample(sample)
        compiled = compile_graph(model, inputs)
        if numb_fparam:
            inputs.fparam.fill_(1.0)
        out = compiled(*inputs.tensor_args())
        ref = inputs.evaluate(model, {})
        torch.testing.assert_close(out, ref, rtol=1e-10, atol=1e-10)

    def test_checkpoint_and_portable_selection(self) -> None:
        """Recover the same neighborhood with a binding Repformer quota."""

        def build() -> EnergyModel:
            descriptor = _make_dpa2_descriptor(repformer_nsel=1)
            fitting = EnergyFittingNet(
                self.nt,
                descriptor.get_dim_out(),
                neuron=[8],
                mixed_types=True,
                precision="float64",
                seed=GLOBAL_SEED,
            )
            return (
                EnergyModel(descriptor, fitting, type_map=self.type_map)
                .to(self.device)
                .eval()
            )

        model = build()
        coord = self.coord * 0.15
        full = model(coord, self.atype)
        model.atomic_model.descriptor.disable_graph_lower()
        bounded = model(coord, self.atype)
        assert not torch.allclose(full["force"], bounded["force"], rtol=1e-7, atol=1e-9)

        state = model.state_dict()
        target = build()
        target.load_state_dict(state, strict=True)
        # A graph program can consume ranked neighbors without changing
        # the physical cutoff or the Repformer quota.
        record = serialize_model(model, None)
        assert record["lower_input_kind"] == "graph"
        assert record["bounded_neighbors"]
        restored = deserialize_export_model(record).to(self.device).eval()
        for recovered in (target, restored):
            assert model_uses_bounded_neighbors(recovered)
            torch.testing.assert_close(
                recovered(coord, self.atype), bounded, rtol=1e-12, atol=1e-12
            )

        # A checkpoint without an explicit preference uses the target layout.
        del state["atomic_model.descriptor.graph_lower_disabled"]
        target = build()
        target.load_state_dict(state, strict=True)
        torch.testing.assert_close(
            target(coord, self.atype), full, rtol=1e-12, atol=1e-12
        )

    def test_nonzero_mean_vacancies(self) -> None:
        """Bounded neighborhoods preserve the nonzero mean of vacant slots."""
        model = self._make_model(
            repinit_nsel=12, repformer_nsel=8, repinit_zero_mean=False
        )
        sample = {
            "coord": self.coord.clone(),
            "atype": self.atype.clone(),
            "box": self.cell.clone(),
        }
        model.atomic_model.descriptor.compute_input_stats([sample])
        assert torch.any(model.atomic_model.descriptor.repinit.mean != 0)

        _assert_bounded_physics(model, self.coord, self.atype, self.cell)

        # The same statistics have no vacant rows on a full neighborhood.
        twin = self._make_model(repinit_nsel=12, repformer_nsel=8)
        twin.load_state_dict(model.state_dict())
        assert not model_uses_bounded_neighbors(twin)
        full = twin.eval()(self.coord, self.atype, box=self.cell)
        bounded = model.eval()(self.coord, self.atype, box=self.cell)
        assert (full["energy"] - bounded["energy"]).abs().max() > 1e-8

    @pytest.mark.parametrize(
        ("mode", "g1_dim", "compress"),
        [
            pytest.param("concat", 12, False, id="projected"),
            pytest.param(
                "strip",
                16,
                True,
                id="identity-compressed",
                marks=pytest.mark.skipif(
                    not ENABLE_CUSTOMIZED_OP, reason="Custom OP library not built"
                ),
            ),
        ],
    )
    def test_three_body_bounded_graph(
        self, mode: str, g1_dim: int, compress: bool
    ) -> None:
        """Restore the three-body channels and apply each block's own prefix."""
        # RepInit contributes 12 radial and 4 three-body channels. Only
        # the combined width determines whether Repformer needs a projection.
        descriptor = DescrptDPA2(
            self.nt,
            repinit=RepinitArgs(
                rcut=3.0,
                rcut_smth=0.5,
                nsel=5,
                neuron=[3, 6],
                axis_neuron=2,
                tebd_dim=4,
                tebd_input_mode=mode,
                set_davg_zero=False,
                use_three_body=True,
                three_body_neuron=[2, 4],
                three_body_rcut=2.5,
                three_body_sel=3,
            ),
            repformer=RepformerArgs(
                rcut=2.0,
                rcut_smth=0.5,
                nsel=2,
                nlayers=2,
                g1_dim=g1_dim,
                g2_dim=4,
                axis_neuron=2,
                attn1_hidden=4,
                attn1_nhead=2,
                attn2_hidden=4,
                attn2_nhead=2,
                update_h2=True,
                set_davg_zero=False,
            ),
            exclude_types=[(1, 1)],
            precision="float64",
            seed=GLOBAL_SEED,
        ).to(self.device)
        # Model exclusions compact the candidates before taking the block
        # prefixes. Descriptor exclusions leave holes within those prefixes.
        coord = self.coord.new_tensor(
            [
                [0, 0, 0],
                [0.6, 0.1, 0],
                [0.2, 0.9, 0.3],
                [1.1, 0.4, 0.2],
                [0.7, 1.4, 0.6],
                [2.2, 0, 0],
            ]
        ).unsqueeze(0)
        atype = self.atype.new_tensor([[0, 0, 1, 0, 1, 1]])
        means, scales = descriptor.get_stat_mean_and_stddev()
        for mean, scale in zip(means, scales, strict=True):
            values = torch.linspace(
                0.05, 0.2, mean.numel(), dtype=mean.dtype, device=self.device
            )
            mean.copy_(values.reshape_as(mean))
            scale.add_(mean)
        if compress:
            descriptor.enable_compression(0.5)
        model = _energy_model(descriptor, self.type_map, [[0, 0]])
        restored = EnergyModel.deserialize(model.serialize()).to(self.device)
        assert restored.atomic_model.descriptor.compress == compress
        torch.testing.assert_close(
            restored(coord, atype), model(coord, atype), rtol=1e-12, atol=1e-12
        )
        _assert_bounded_physics(restored, coord, atype)

    @REQUIRES_SUPPORTED_COMPILE
    def test_compiled_graph_property(self) -> None:
        """The compiled property loss updates both the descriptor and the head."""
        from copy import (
            deepcopy,
        )

        from deepmd.execution.bindings.models import (
            DPModel,
        )
        from deepmd.execution.heads import (
            PropertyFittingNet,
        )
        from deepmd.execution.programs.contract import (
            model_exports_graph_lower,
        )
        from deepmd.execution.programs.executor import (
            ModelExecutor,
        )
        from deepmd.train.loss import (
            PropertyLoss,
        )

        ds = _make_dpa2_descriptor(ntypes=self.nt, repinit_nsel=4, repformer_nsel=2).to(
            self.device
        )
        ft = PropertyFittingNet(
            self.nt,
            ds.get_dim_out(),
            task_dim=2,
            mixed_types=ds.mixed_types(),
            seed=GLOBAL_SEED,
        ).to(self.device)
        model = DPModel(ds, ft, type_map=self.type_map).to(self.device)
        assert not model_uses_bounded_neighbors(model)
        assert model_exports_graph_lower(model)

        compiled_model = deepcopy(model)
        compiled = ModelExecutor(compiled_model)
        inputs = (self.coord, self.atype, self.cell.reshape(1, 9))
        objective = PropertyLoss(task_dim=2, var_name="property")
        labels = {"property": self.coord.new_tensor([[0.25, -0.5]])}
        request = objective.required_outputs
        expected = model(*inputs, request=request)
        actual = compiled(*inputs, request=request)
        assert compiled._graphs
        assert actual.keys() == expected.keys() == {"property", "mask"}
        torch.testing.assert_close(actual, expected)

        def step(network: DPModel, prediction: dict[str, torch.Tensor]) -> torch.Tensor:
            loss, _ = objective(1.0, self.natoms, prediction, labels)
            loss.backward()
            torch.optim.SGD(network.parameters(), lr=1e-2).step()
            return loss.detach()

        parameters = dict(model.named_parameters())
        initial = {p: p.detach().clone() for p in parameters.values()}
        tol = {"rtol": 1e-10, "atol": 1e-12}
        expected_loss = step(model, expected)
        actual_loss = step(compiled_model, actual)
        torch.testing.assert_close(actual_loss, expected_loss, **tol)
        for name, p in compiled_model.named_parameters():
            ref = parameters[name]
            torch.testing.assert_close(
                p.grad,
                ref.grad,
                msg=lambda message, name=name: f"{name} {message}",
                **tol,
            )
            torch.testing.assert_close(p - initial[ref], ref - initial[ref], **tol)
        for layer in (ds, ft):
            assert any(not torch.equal(p, initial[p]) for p in layer.parameters())

        expected = model(*inputs)
        actual = compiled(*inputs)
        for key in ("property", "atom_property", "mask"):
            torch.testing.assert_close(actual[key], expected[key])

    @pytest.mark.parametrize("paired", [False, True])
    @pytest.mark.parametrize("local", [False, True])
    def test_graph_exchange(self, paired: bool, local: bool) -> None:
        """Each real or virtual ghost returns its gradient to its own site."""
        from deepmd.execution.geometry.communication import (
            exchange_graph_rows,
        )

        if local:
            comm = {"owner_index": torch.tensor([0, 1, 1, 0, 1], device=self.device)}
        else:
            owners = torch.tensor([1, 0, 1], dtype=torch.int32, device="cpu")
            comm = _self_comm_dict(owners, nlocal=2)
        if paired:
            # Owned real, owned virtual, ghost real, ghost virtual.
            comm["site_index"] = torch.tensor(
                [[0, 2], [1, 3], [4, 7], [5, 8], [6, 9]], device=self.device
            )
            source = [0, 1, 2, 3, 1, 0, 1, 3, 2, 3]
        else:
            source = [0, 1, 1, 0, 1]
        # Isolated vacuum references follow the halo and stay on this rank.
        source.extend([len(source), len(source) + 1])
        rows = torch.arange(
            len(source) * 4, dtype=torch.float64, device=self.device
        ).reshape(-1, 4)
        rows.requires_grad_()
        actual = exchange_graph_rows(rows, comm)
        expected = rows[source]
        torch.testing.assert_close(actual, expected)
        upstream = rows.detach()
        torch.testing.assert_close(
            torch.autograd.grad(actual, rows, upstream),
            torch.autograd.grad(expected, rows, upstream),
        )

    def test_graph_exchange_rejects_spin_comm(self) -> None:
        """A physical atom exchange plan alone cannot address virtual sites."""
        from deepmd.execution.geometry.communication import (
            exchange_graph_rows,
        )

        block = _make_dpa2_descriptor().repformers.to(self.device)
        g1 = torch.rand(
            [self.natoms, block.get_dim_out()],
            dtype=torch.float64,
            device=self.device,
        )
        comm_dict = {"has_spin": torch.ones(1)}
        with pytest.raises(NotImplementedError):
            exchange_graph_rows(g1, comm_dict)

    def _domain_inputs(self, model: EnergyModel) -> GraphInputs:
        """The first four atoms are owned and the last two are ghosts."""
        batch = build_batch_graph(
            model, "dense", self.coord, self.atype, self.cell, None
        )
        return GraphInputs.from_graph(
            batch.graph, batch.atype, n_local=batch.graph.n_node.new_tensor([4])
        )

    def test_owned_mask_energy_reduction(self) -> None:
        """Differentiate only owned energies, retaining forces on ghost sources."""
        model = self._make_model().eval()
        inputs = self._domain_inputs(model)
        graph = dataclasses.replace(inputs.graph, n_local=inputs.graph.n_node)
        full = inputs._replace(graph=graph).evaluate(model, {})
        local = inputs.evaluate(model, {})
        owned = 4
        atomic = full["atom_energy"]
        torch.testing.assert_close(full["energy"].squeeze(), atomic.sum())
        torch.testing.assert_close(local["atom_energy"][:owned], atomic[:owned])
        assert torch.count_nonzero(local["atom_energy"][owned:]) == 0
        torch.testing.assert_close(local["energy"].squeeze(), atomic[:owned].sum())

        # Differentiate the owned subset of an all-owned system independently.
        delta = self.coord.new_zeros((self.natoms, 3), requires_grad=True)
        src, dst = graph.edge_index
        perturbed = inputs._replace(
            graph=dataclasses.replace(
                graph, edge_vec=graph.edge_vec + delta[src] - delta[dst]
            )
        )
        prediction = perturbed.evaluate(model, {}, request=frozenset({"atom_energy"}))
        owned_energy = prediction["atom_energy"][:owned].sum()
        expected = -torch.autograd.grad(owned_energy, delta)[0]
        torch.testing.assert_close(local["force"], expected, rtol=1e-12, atol=1e-12)
        assert not torch.allclose(expected[owned:], torch.zeros_like(expected[owned:]))
        assert not torch.allclose(expected, full["force"])

    def test_extended_aparam(self) -> None:
        """Only the owned prefix of the atomic parameters enters the energy."""
        model = self._make_model(numb_aparam=1).eval()
        inputs = self._domain_inputs(model)
        base = torch.linspace(
            0.1, 0.6, self.natoms, dtype=torch.float64, device=self.device
        ).reshape(self.natoms, 1)

        def energy(parameters: torch.Tensor) -> torch.Tensor:
            return inputs._replace(aparam=parameters).evaluate(model, {})["energy"]

        expected = energy(base)
        owned = 4
        halo_bump = base.clone()
        halo_bump[owned:] += 7.5
        torch.testing.assert_close(energy(halo_bump), expected)
        owned_bump = base.clone()
        owned_bump[0] += 7.5
        assert not torch.allclose(energy(owned_bump), expected)

        # Rectangular per-frame parameters are expanded to the node axis.
        # Flat parameters already address all nodes, including ghosts.
        torch.testing.assert_close(energy(base[None]), expected)
        torch.testing.assert_close(energy(base[None, :owned]), expected)
        with pytest.raises((RuntimeError, ValueError)):
            energy(base[:owned])
