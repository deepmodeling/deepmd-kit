# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA2 neighborhoods, image derivatives and graph programs."""

import dataclasses

import pytest
import torch

from deepmd import (
    execution,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel.composition.evaluation.model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.dpmodel.descriptor.dpa2.descriptor import (
    DescrptDPA2,
    RepformerArgs,
    RepinitArgs,
)
from deepmd.dpmodel.fitting.heads.energy import (
    EnergyFittingNet,
)
from deepmd.dpmodel.fitting.projection.invariant import (
    InvarFitting,
)
from deepmd.execution.binding.executor import (
    ModelExecutor,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
)
from deepmd.execution.geometry.frames import (
    GraphCall,
    GraphInputs,
    evaluate_graph,
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.periodic import (
    periodic_geometry,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.python.execution.graph_inputs.slots import (
    _assert_bounded_physics,
    _assert_compressed_physics,
    _assert_full_neighbors,
    _energy_model,
    _set_slot_statistics,
    _slot_prediction,
)
from tests.support.execution.tracing import (
    graph_example,
    trace_graph,
)


def _make_dpa2_descriptor(
    repinit_nsel: int = 200,
    repformer_nsel: int = 150,
    repformer_attn: bool = False,
    repinit_zero_mean: bool = True,
) -> DescrptDPA2:
    """Build a DPA2 descriptor with optional Repformer attention."""
    repinit = RepinitArgs(
        rcut=4.0,
        rcut_smth=0.5,
        nsel=repinit_nsel,
        neuron=[3, 6],
        axis_neuron=2,
        tebd_dim=4,
        set_davg_zero=repinit_zero_mean,
    )
    repformer = RepformerArgs(
        rcut=2.0,
        rcut_smth=0.5,
        nsel=repformer_nsel,
        nlayers=2,
        g1_dim=8,
        g2_dim=4,
        axis_neuron=2,
        update_g1_has_attn=repformer_attn,
        update_g2_has_attn=repformer_attn,
        attn1_hidden=4,
        attn1_nhead=2,
        attn2_hidden=4,
        attn2_nhead=2,
    )
    return DescrptDPA2(
        ntypes=2,
        repinit=repinit,
        repformer=repformer,
        precision="float64",
        seed=GLOBAL_SEED,
    )


class TestDpa2GraphLower:
    def setup_method(self) -> None:
        self.device = default_device()
        self.natoms = 6
        self.nt = 2
        self.type_map = ["foo", "bar"]

        self.coord, self.atype, self.cell = periodic_geometry(
            [0, 0, 0, 1, 1, 1], self.device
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
        assert not model_uses_bounded_neighbors(model)
        real = self.natoms - 2
        padded = self.atype.clone()
        padded[:, real:] = -1

        graph = forward_graph(
            model,
            self.coord,
            padded,
            box=self.cell,
            do_atomic_virial=True,
            compute_hessian=hessian,
        )
        # Each prefix contains every real image in this system.
        coord = self.coord.clone().requires_grad_(hessian)
        expected, _ = _slot_prediction(model, coord, padded, self.cell)
        unpadded = forward_graph(
            model,
            self.coord[:, :real],
            self.atype[:, :real],
            box=self.cell,
            compute_hessian=hessian,
        )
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
            model.get_descriptor().select_ranked_neighbors()
            assert model_uses_bounded_neighbors(model)
            ranked = forward_graph(
                model,
                self.coord,
                padded,
                box=self.cell,
                do_atomic_virial=True,
                compute_hessian=True,
            )
            torch.testing.assert_close(ranked["hessian"], matrix, **tol)
            torch.testing.assert_close(
                ranked["atom_virial"], expected["atom_virial"], rtol=1e-10, atol=1e-10
            )

    def test_bound_virial_gradients(self) -> None:
        """The sum of site virials and its gradients match the strain response."""
        model = self._make_model(repinit_nsel=12, repformer_nsel=8)
        model.get_descriptor().select_ranked_neighbors()
        fields = ("atom_virial", "virial")
        request = execution.Request(fields, parameter_gradients=fields)
        frames = AtomicFrames(self.coord, self.atype, cell=self.cell, pbc=True)
        result = execution.bind(model, request, execution.Target(self.device))(frames)
        slots, _ = _slot_prediction(model, self.coord, self.atype, self.cell)
        sites = result["atom_virial"]
        expected = slots["atom_virial"].unflatten(-1, (3, 3))
        parameters = tuple(p for p in model.parameters() if p.requires_grad)
        # A site can have an asymmetric virial even when the frame is symmetric.
        components = torch.arange(1, 10, device=self.device).reshape(3, 3)
        atoms = torch.arange(1, self.natoms + 1, device=self.device)[:, None, None]
        tol = {"rtol": 1e-12, "atol": 1e-12}
        for actual, reference, weights in (
            (sites, expected, atoms * components),
            (sites.sum(1), result["virial"], components),
        ):
            torch.testing.assert_close(actual, reference, **tol)
            gradients = [
                torch.autograd.grad(
                    (value * weights).mean(),
                    parameters,
                    allow_unused=True,
                    retain_graph=True,
                )
                for value in (actual, reference)
            ]
            torch.testing.assert_close(*gradients, **tol)

    def test_hessian_model_rejects_a_ragged_axis(self) -> None:
        """A flat node axis cannot encode per-frame Hessian pair dimensions."""
        model = self._make_model().eval()
        box = self.cell.reshape(1, 9)
        n_node = torch.tensor([self.natoms], dtype=torch.int64, device=self.device)

        with pytest.raises(ValueError, match="rectangular atom axis"):
            forward_graph(
                model,
                self.coord.reshape(-1, 3).requires_grad_(True),
                self.atype.reshape(-1),
                n_node=n_node,
                box=box,
                compute_hessian=True,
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
        full = forward_graph(model, coord, atype, box=box)
        graph = _assert_full_neighbors(model, coord, atype, box, full)
        inside = graph.edge_vec.norm(dim=-1) < 2.0
        assert torch.bincount(graph.edge_index[1, inside]).max() > 3
        model.get_descriptor().select_ranked_neighbors()
        bounded = forward_graph(model, coord, atype, box=box)
        for key in ("energy", "force"):
            assert (full[key] - bounded[key]).abs().max() > 1e-8
        _assert_bounded_physics(model.train(), coord, atype, box)

    def test_repformer_cutoff_tail_is_frame_local(self) -> None:
        """Two weak keys share the second slot regardless of the preceding frame."""
        model = self._make_model(repformer_attn=True, repformer_nsel=2).eval()
        coord = self.coord.new_tensor(
            [
                [[0, 0, 0], [1.55, 0, 0], [0, 10, 0], [0, -10, 0]],
                [[0, 0, 0], [1.7, 0, 0], [0, 1.9999, 0], [0, -1.9999, 0]],
            ]
        )
        types = self.atype.new_tensor([[0, 1, 1, 0]] * 2)
        solo = forward_graph(model, coord[1:], types[1:])
        batch = forward_graph(model, coord, types)
        for key in ("energy", "force", "virial"):
            torch.testing.assert_close(
                batch[key][1], solo[key][0], rtol=1e-10, atol=1e-12
            )

    @pytest.mark.parametrize("attention", [False, True])
    def test_graph_lower_symbolic_trace(self, attention: bool) -> None:
        """Trace compact attention pairs and frame-conditioned energies."""
        model = (
            self._make_model(repformer_attn=attention, numb_fparam=2).to("cpu").eval()
        )
        inputs = graph_example(
            model,
            capacity=175,
            nframes=2,
            nloc=7,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )
        traced = trace_graph(model, inputs, do_atomic_virial=True)
        baseline = traced(*inputs.tensor_args(magnetic=False))
        inputs.fparam[1] = inputs.fparam.new_tensor([0.5, -1.0])
        out = traced(*inputs.tensor_args(magnetic=False))
        ref = inputs.evaluate(model, {}, do_atomic_virial=True)
        torch.testing.assert_close(out, ref, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(out["energy"][0], baseline["energy"][0])
        assert not torch.allclose(out["energy"][1], baseline["energy"][1])

    @pytest.mark.parametrize("numb_fparam", [0, 2])
    def test_compiled_graph(self, numb_fparam: int) -> None:
        """The compiled graph uses the frame parameters supplied at each call."""
        model = (
            self._make_model(repinit_nsel=10, repformer_nsel=6, numb_fparam=numb_fparam)
            .to("cpu")
            .eval()
        )
        inputs = graph_example(
            model,
            capacity=97,
            nframes=3,
            nloc=5,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )
        executor = ModelExecutor(model)
        call = GraphCall.from_model(model)
        out = evaluate_graph(call, inputs, {}, executor=executor)
        if numb_fparam:
            baseline = out["energy"]
            inputs.fparam[1, 0] = 0.5
            out = evaluate_graph(call, inputs, {}, executor=executor)
            torch.testing.assert_close(out["energy"][::2], baseline[::2])
            assert not torch.allclose(out["energy"][1], baseline[1])
        assert len(executor._graphs) == 1
        ref = inputs.evaluate(model, {})
        torch.testing.assert_close(out, ref, rtol=1e-10, atol=1e-10)

    def test_checkpoint_selection(self) -> None:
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
        full = forward_graph(model, coord, self.atype)
        model.atomic_model.descriptor.select_ranked_neighbors()
        bounded = forward_graph(model, coord, self.atype)
        assert not torch.allclose(full["force"], bounded["force"], rtol=1e-7, atol=1e-9)

        state = model.state_dict()
        target = build()
        target.load_state_dict(state, strict=True)
        assert model_uses_bounded_neighbors(target)
        torch.testing.assert_close(
            forward_graph(target, coord, self.atype), bounded, rtol=1e-12, atol=1e-12
        )

        # A checkpoint without an explicit preference uses the target layout.
        del state["atomic_model.descriptor.graph_lower_disabled"]
        target = build()
        target.load_state_dict(state, strict=True)
        torch.testing.assert_close(
            forward_graph(target, coord, self.atype), full, rtol=1e-12, atol=1e-12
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
        full = forward_graph(twin.eval(), self.coord, self.atype, box=self.cell)
        bounded = forward_graph(model.eval(), self.coord, self.atype, box=self.cell)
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
        _set_slot_statistics(descriptor)
        if compress:
            descriptor.enable_compression(0.5)
        model = _energy_model(descriptor, self.type_map, [[0, 0]])
        restored = EnergyModel.deserialize(model.serialize()).to(self.device)
        assert restored.atomic_model.descriptor.compress == compress
        torch.testing.assert_close(
            forward_graph(restored, coord, atype),
            forward_graph(model, coord, atype),
            rtol=1e-12,
            atol=1e-12,
        )
        if compress:
            _assert_compressed_physics(restored, coord, atype)
        else:
            _assert_bounded_physics(restored, coord, atype)

    def test_compiled_graph_property(self) -> None:
        """The compiled property loss updates both the descriptor and the head."""
        from copy import (
            deepcopy,
        )

        from deepmd.dpmodel.composition.evaluation.selection import (
            DPModel,
        )
        from deepmd.dpmodel.fitting.heads.property import (
            PropertyFittingNet,
        )
        from deepmd.execution.kernels.matching.compact import (
            can_export_selected_graph,
        )
        from deepmd.train.loss.properties.frame import (
            PropertyLoss,
        )

        ds = _make_dpa2_descriptor(repinit_nsel=4, repformer_nsel=2).to(self.device)
        ft = PropertyFittingNet(
            self.nt,
            ds.get_dim_out(),
            task_dim=2,
            mixed_types=ds.mixed_types(),
            seed=GLOBAL_SEED,
        ).to(self.device)
        model = DPModel(ds, ft, type_map=self.type_map).to(self.device)
        assert not model_uses_bounded_neighbors(model)
        assert can_export_selected_graph(model)

        compiled_model = deepcopy(model)
        compiled = ModelExecutor(compiled_model)
        inputs = (self.coord, self.atype, self.cell.reshape(1, 9))
        objective = PropertyLoss(task_dim=2, var_name="property")
        labels = {"property": self.coord.new_tensor([[0.25, -0.5]])}
        request = objective.required_outputs
        expected = forward_graph(model, *inputs, request=request)
        actual = forward_graph(
            compiled_model, *inputs, request=request, executor=compiled
        )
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

        expected = forward_graph(model, *inputs)
        actual = forward_graph(compiled_model, *inputs, executor=compiled)
        for key in ("property", "atom_property", "mask"):
            torch.testing.assert_close(actual[key], expected[key])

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
        for short in (base[:1], base[:owned], base.expand(-1, 2)):
            with pytest.raises(ValueError, match="aparam"):
                energy(short)
