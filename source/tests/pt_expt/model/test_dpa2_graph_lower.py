# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA2 graph execution, derivative parity, compilation and export.

The descriptor selects the graph lower through ``uses_graph_lower()``.
Repformer layers refresh ghost features through ``deepmd_export::border_op``.
"""

import pytest
import torch

from deepmd.dpmodel.descriptor.dpa2 import (
    RepformerArgs,
    RepinitArgs,
)
from deepmd.pt_expt.descriptor.dpa2 import (
    DescrptDPA2,
)
from deepmd.pt_expt.execution.graph import (
    GraphInputs,
)
from deepmd.pt_expt.export.graph import (
    trace_graph,
)
from deepmd.pt_expt.export.serialization import (
    deserialize_model,
    serialize_model,
)
from deepmd.pt_expt.fitting import (
    EnergyFittingNet,
    InvarFitting,
)
from deepmd.pt_expt.model import (
    EnergyModel,
)
from deepmd.pt_expt.runtime import (
    env,
)

from ...seed import (
    GLOBAL_SEED,
)
from ..export_helpers import (
    graph_example,
)
from .test_export_with_comm import (
    _self_comm_dict,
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
            precision="float64",
            seed=GLOBAL_SEED,
        ).to(self.device)
        return EnergyModel(ds, ft, type_map=self.type_map).to(self.device)

    def test_force_virial_parity_vs_legacy(self) -> None:
        """The compact graph path matches dense and unpadded evaluation.

        A padded input exercises the graph path's compact-gather-scatter
        round trip. At non-binding ``sel`` with repformer attention disabled,
        it must match both the legacy dense route on the padded input and the
        graph route on the equivalent input with the phantom suffix removed.
        """
        model = self._make_model()  # non-binding sel, attention off
        model.eval()
        box = self.cell.reshape(1, 9)
        padded_atype = self.atype.clone()
        padded_atype[:, -2:] = -1
        nreal = self.natoms - 2

        graph = model.forward_common(
            self.coord.clone().requires_grad_(True), padded_atype, box
        )
        legacy = model.forward_common(
            self.coord.clone().requires_grad_(True),
            padded_atype,
            box,
            neighbor_graph_method="legacy",
        )
        unpadded = model.forward_common(
            self.coord[:, :nreal].clone().requires_grad_(True),
            self.atype[:, :nreal],
            box,
        )
        tol = {"rtol": 1e-10, "atol": 1e-10}
        torch.testing.assert_close(graph["energy_redu"], legacy["energy_redu"], **tol)
        torch.testing.assert_close(
            graph["energy_derv_r"], legacy["energy_derv_r"], **tol
        )
        torch.testing.assert_close(
            graph["energy_derv_c_redu"], legacy["energy_derv_c_redu"], **tol
        )
        torch.testing.assert_close(graph["energy_redu"], unpadded["energy_redu"], **tol)
        torch.testing.assert_close(
            graph["energy_derv_r"][:, :nreal],
            unpadded["energy_derv_r"],
            **tol,
        )
        torch.testing.assert_close(
            graph["energy_derv_r"][:, nreal:],
            torch.zeros_like(graph["energy_derv_r"][:, nreal:]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            graph["energy_derv_c_redu"], unpadded["energy_derv_c_redu"], **tol
        )

    def test_graph_native_hessian_matches_dense(self) -> None:
        """Check that graph and dense Hessians agree in FP64.

        Both routes differentiate the same energy at non-binding repformer
        selection and fixed cell. The graph uses compact local coordinates,
        while the dense result folds the Hessian of the extended system.
        """
        from deepmd.pt_expt.model.graph_lower import (
            model_uses_graph_lower as _model_uses_graph_lower,
        )

        model = self._make_model()  # non-binding sel, attention off
        model.eval()
        assert model.atomic_model.descriptor.uses_graph_lower() is True
        model.enable_hessian()
        # a Hessian model stays graph-routed: the graph now produces the Hessian.
        assert _model_uses_graph_lower(model) is True

        box = self.cell.reshape(1, 9)
        padded_atype = self.atype.clone()
        padded_atype[:, -2:] = -1
        nreal = self.natoms - 2
        nreal_coord = nreal * 3
        # ``EnergyModel.forward`` exposes the Hessian under the ``"hessian"``
        # key (translated from ``energy_derv_r_derv_r``); it would KeyError if
        # the graph route failed to produce it.
        graph_out = model.forward(
            self.coord.clone().requires_grad_(True), padded_atype, box=box
        )
        assert "hessian" in graph_out
        assert graph_out["hessian"].shape == (1, self.natoms * 3, self.natoms * 3)

        unpadded_out = model.forward(
            self.coord[:, :nreal].clone().requires_grad_(True),
            self.atype[:, :nreal],
            box=box,
        )
        torch.testing.assert_close(
            graph_out["hessian"][:, :nreal_coord, :nreal_coord],
            unpadded_out["hessian"],
            rtol=1e-9,
            atol=1e-9,
        )
        torch.testing.assert_close(
            graph_out["hessian"][:, nreal_coord:],
            torch.zeros_like(graph_out["hessian"][:, nreal_coord:]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            graph_out["hessian"][:, :, nreal_coord:],
            torch.zeros_like(graph_out["hessian"][:, :, nreal_coord:]),
            rtol=0,
            atol=0,
        )

        # dense reference on the SAME weights via the escape hatch.
        ref_model = self._make_model()
        ref_model.eval()
        ref_model.load_state_dict(model.state_dict(), strict=False)
        ref_model.atomic_model.descriptor.disable_graph_lower()
        ref_model.enable_hessian()
        assert _model_uses_graph_lower(ref_model) is False
        dense_out = ref_model.forward(
            self.coord.clone().requires_grad_(True), padded_atype, box=box
        )
        torch.testing.assert_close(
            graph_out["hessian"], dense_out["hessian"], rtol=1e-9, atol=1e-9
        )
        # Hessian symmetry (a genuine second derivative, not a shape artifact).
        h = graph_out["hessian"][0]
        torch.testing.assert_close(h, h.transpose(-1, -2), rtol=1e-9, atol=1e-9)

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
        """Disabling graph execution restores the Repformer neighbor limit."""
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

        assert model.atomic_model.descriptor.uses_graph_lower()
        graph = model.forward_common(coord.clone().requires_grad_(True), atype, box)
        legacy = model.forward_common(
            coord.clone().requires_grad_(True),
            atype,
            box,
            neighbor_graph_method="legacy",
        )
        for key in ("energy_redu", "energy_derv_r"):
            diff = (graph[key] - legacy[key]).abs().max().item()
            scale = legacy[key].abs().max().item()
            bound = scale if key == "energy_redu" else max(scale, 1.0)
            assert 1e-8 < diff < bound, (key, diff, bound)

        model.atomic_model.descriptor.disable_graph_lower()
        assert not model.atomic_model.descriptor.uses_graph_lower()
        bounded = model.forward_common(coord.clone().requires_grad_(True), atype, box)
        torch.testing.assert_close(
            bounded["energy_redu"], legacy["energy_redu"], rtol=0, atol=0
        )
        # CUDA scatter reductions in the backward pass may reorder additions.
        torch.testing.assert_close(
            bounded["energy_derv_r"], legacy["energy_derv_r"], rtol=1e-10, atol=1e-12
        )

    def test_graph_lower_symbolic_trace(self) -> None:
        """Repformer attention computes the segment sizes from runtime data."""
        model = self._make_model(repformer_attn=True).to("cpu")
        model.eval()
        sample = graph_example(
            model,
            capacity=175,
            nframes=2,
            nloc=7,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )
        traced = trace_graph(model, sample, do_atomic_virial=True)
        out = traced(*sample.args)
        ref = model.forward_common_lower_graph(
            **sample.named(), destination_sorted=True, do_atomic_virial=True
        )
        tol = {"rtol": 1e-12, "atol": 1e-12}
        torch.testing.assert_close(out["energy"], ref["energy_redu"], **tol)
        torch.testing.assert_close(
            out["force"], ref["energy_derv_r"].reshape(out["force"].shape), **tol
        )
        torch.testing.assert_close(
            out["virial"], ref["energy_derv_c_redu"].reshape(out["virial"].shape), **tol
        )

    def test_compiled_training_graph_smoke(self) -> None:
        """Compiled training preserves energy, forces and virials at small selection."""
        from deepmd.pt_expt.execution.tracing import (
            compile_graph,
        )

        model = self._make_model(repinit_nsel=10, repformer_nsel=6).to("cpu")
        model.eval()

        sample = graph_example(
            model,
            capacity=97,
            nframes=3,
            nloc=5,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )
        inputs = GraphInputs(**sample.named())
        compiled_lower = compile_graph(model, inputs, destination_sorted=True)
        compiled_out = compiled_lower(*inputs.tensor_args())
        eager = model.forward_common_lower_graph(
            **sample.named(), destination_sorted=True, do_atomic_virial=False
        )
        tol = {"rtol": 1e-10, "atol": 1e-10}
        torch.testing.assert_close(compiled_out["energy"], eager["energy_redu"], **tol)
        torch.testing.assert_close(
            compiled_out["force"],
            eager["energy_derv_r"].reshape(compiled_out["force"].shape),
            **tol,
        )
        torch.testing.assert_close(
            compiled_out["virial"],
            eager["energy_derv_c_redu"].reshape(compiled_out["virial"].shape),
            **tol,
        )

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
        restored = (
            deserialize_model(serialize_model(model, None)).to(self.device).eval()
        )
        for recovered in (target, restored):
            assert not recovered.atomic_model.descriptor.uses_graph_lower()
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

    def test_nonzero_mean_stays_on_legacy_route(self) -> None:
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

        assert model.atomic_model.descriptor.uses_graph_lower() is False
        model.eval()
        box = self.cell.reshape(1, 9)
        out_default = model.forward_common(
            self.coord.clone().requires_grad_(True), self.atype, box
        )
        out_legacy = model.forward_common(
            self.coord.clone().requires_grad_(True),
            self.atype,
            box,
            neighbor_graph_method="legacy",
        )
        torch.testing.assert_close(
            out_default["energy_redu"], out_legacy["energy_redu"], rtol=0.0, atol=0.0
        )

        # With identical nonzero statistics the graph omits normalized vacant
        # slots, even when every real neighbor fits inside the selection.
        twin = self._make_model(repinit_nsel=12, repformer_nsel=8)
        twin.load_state_dict(model.state_dict(), strict=True)
        assert twin.atomic_model.descriptor.uses_graph_lower() is True
        twin.eval()
        out_graph = twin.forward_common(
            self.coord.clone().requires_grad_(True),
            self.atype,
            box,
            neighbor_graph_method="dense",
        )
        out_dense = twin.forward_common(
            self.coord.clone().requires_grad_(True),
            self.atype,
            box,
            neighbor_graph_method="legacy",
        )
        diff = (out_graph["energy_redu"] - out_dense["energy_redu"]).abs().max()
        assert diff > 1e-8

    def test_compiled_graph_property(self) -> None:
        """The compiled property loss updates both the descriptor and the head."""
        from copy import (
            deepcopy,
        )

        from deepmd.dpmodel.loss import (
            PropertyLoss,
        )
        from deepmd.pt_expt.execution.model import (
            ModelExecutor,
        )
        from deepmd.pt_expt.fitting import (
            PropertyFittingNet,
        )
        from deepmd.pt_expt.model import (
            PropertyModel,
        )
        from deepmd.pt_expt.model.graph_lower import (
            model_exports_graph_lower,
            model_uses_graph_lower,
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
        model = PropertyModel(ds, ft, type_map=self.type_map).to(self.device)
        assert model_uses_graph_lower(model)
        assert not model_exports_graph_lower(model)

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

        def step(
            network: PropertyModel, prediction: dict[str, torch.Tensor]
        ) -> torch.Tensor:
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
            torch.testing.assert_close(p.grad, ref.grad, **tol)
            torch.testing.assert_close(p - initial[ref], ref - initial[ref], **tol)
        for layer in (ds, ft):
            assert any(not torch.equal(p, initial[p]) for p in layer.parameters())

        expected = model(*inputs)
        actual = compiled(*inputs)
        for key in ("property", "atom_property", "mask"):
            torch.testing.assert_close(actual[key], expected[key])

    def test_graph_lower_fparam_symbolic_trace_and_compile(self) -> None:
        """Frame parameters reach both the symbolic trace and compiled training."""
        from deepmd.pt_expt.execution.tracing import (
            compile_graph,
        )

        model = self._make_model(numb_fparam=2).to("cpu")
        model.eval()
        assert model.atomic_model.descriptor.uses_graph_lower() is True

        sample = graph_example(
            model,
            capacity=175,
            nframes=2,
            nloc=7,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )
        fp = sample.named()["fparam"]
        fp.fill_(1.0)

        traced = trace_graph(model, sample, do_atomic_virial=True)
        out = traced(*sample.args)
        ref = model.forward_common_lower_graph(
            **sample.named(), destination_sorted=True, do_atomic_virial=True
        )
        tol = {"rtol": 1e-12, "atol": 1e-12}
        torch.testing.assert_close(out["energy"], ref["energy_redu"], **tol)
        torch.testing.assert_close(
            out["force"], ref["energy_derv_r"].reshape(out["force"].shape), **tol
        )

        torch.testing.assert_close(
            out["virial"], ref["energy_derv_c_redu"].reshape(out["virial"].shape), **tol
        )

        inputs = GraphInputs(**sample.named())
        compiled_lower = compile_graph(model, inputs, destination_sorted=True)
        compiled_out = compiled_lower(*inputs.tensor_args())
        ctol = {"rtol": 1e-10, "atol": 1e-10}
        torch.testing.assert_close(compiled_out["energy"], ref["energy_redu"], **ctol)

    @pytest.mark.parametrize("paired", [False, True])
    @pytest.mark.parametrize("local", [False, True])
    def test_graph_exchange(self, paired: bool, local: bool) -> None:
        """Each real or virtual ghost returns its gradient to its own site."""
        from deepmd.pt_expt.execution.communication import (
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
        from deepmd.pt_expt.execution.communication import (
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


class TestOwnedNodeMaskEnergyReduction:
    """``n_local`` (owned-node mask) must exclude ghost rows from the
    DIFFERENTIATED per-frame energy (each ghost atom is owned -- and counted
    -- on another rank), while ``atom_energy`` itself stays FULL and the
    mask is applied BEFORE ``edge_energy_deriv`` differentiates the summed
    energy (so ``grad(energy, edge_vec)`` only carries owned-energy terms).
    """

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

    def _make_model(self) -> EnergyModel:
        ds = _make_dpa2_descriptor(ntypes=self.nt).to(self.device)
        ft = InvarFitting(
            "energy",
            self.nt,
            ds.get_dim_out(),
            1,
            mixed_types=ds.mixed_types(),
            precision="float64",
            seed=GLOBAL_SEED,
        ).to(self.device)
        return EnergyModel(ds, ft, type_map=self.type_map).to(self.device)

    def _build_graph(self, model: EnergyModel):
        from deepmd.dpmodel.neighbor.graph import (
            build_neighbor_graph,
        )

        box = self.cell.reshape(1, 9)
        return build_neighbor_graph(self.coord, self.atype, box, model.get_rcut())

    def test_owned_mask_energy_reduction(self) -> None:
        """``energy_redu`` with ``n_local`` == sum(atom_energy[:n_local]);
        ghost rows of the per-node output are masked to zero (#5758
        convention -- each ghost atom's fitting output is owned by another
        rank); ghost rows [n_local:) of the assembled force are NOT all zero
        (they still receive src-scatter contributions from OWNED centers'
        edges).
        """
        model = self._make_model()
        model.eval()
        ng = self._build_graph(model)
        atype_flat = self.atype.reshape(-1)
        n_local_val = 4

        out_full = model.forward_common_lower_graph(
            atype_flat,
            ng.n_node,
            ng.n_node.clone(),
            ng.edge_index,
            ng.edge_vec,
            ng.edge_mask,
        )
        n_local = torch.tensor([n_local_val], dtype=torch.int64, device=self.device)
        out_masked = model.forward_common_lower_graph(
            atype_flat,
            ng.n_node,
            n_local,
            ng.edge_index,
            ng.edge_vec,
            ng.edge_mask,
        )

        # per-node output: owned rows unchanged, ghost rows masked to zero.
        torch.testing.assert_close(
            out_masked["energy"].reshape(-1)[:n_local_val],
            out_full["energy"].reshape(-1)[:n_local_val],
        )
        halo_energy = out_masked["energy"].reshape(-1)[n_local_val:]
        torch.testing.assert_close(halo_energy, torch.zeros_like(halo_energy))

        atom_energy = out_full["energy"].reshape(-1)
        owned_sum = atom_energy[:n_local_val].sum()
        torch.testing.assert_close(
            out_masked["energy_redu"].reshape(-1), owned_sum.reshape(1)
        )

        # ghost-row partial forces survive (src-side scatter from owned edges).
        force = out_masked["energy_derv_r"].reshape(self.natoms, 3)
        halo_force = force[n_local_val:]
        assert not torch.allclose(halo_force, torch.zeros_like(halo_force)), (
            "expected nonzero ghost-row partial force from owned-center edges"
        )

        # ordering check: the masked force must differ from the unmasked
        # (full-graph) force -- if the mask were applied AFTER
        # edge_energy_deriv (or not at all), both runs would produce the
        # identical force since the autograd leaf (edge_vec) is unchanged.
        force_full = out_full["energy_derv_r"].reshape(self.natoms, 3)
        assert not torch.allclose(force, force_full), (
            "masked force must differ from the unmasked force -- the "
            "owned-node mask must be applied BEFORE edge_energy_deriv"
        )

    def test_n_local_full_ownership_is_unmasked(self) -> None:
        """``n_local == n_node`` (every node owned, the single-rank case)
        reproduces the unmasked reduction exactly: ``energy_redu`` equals the
        sum of the (unmasked) per-node energies.
        """
        model = self._make_model()
        model.eval()
        ng = self._build_graph(model)
        atype_flat = self.atype.reshape(-1)

        out = model.forward_common_lower_graph(
            atype_flat,
            ng.n_node,
            ng.n_node.clone(),
            ng.edge_index,
            ng.edge_vec,
            ng.edge_mask,
        )
        torch.testing.assert_close(
            out["energy_redu"].reshape(-1),
            out["energy"].reshape(-1).sum().reshape(1),
        )


class TestGraphAparamExtendedAxis:
    """aparam contract on the (extended-region) graph route.

    The graph ABI carries atomic parameters FLAT on the node axis --
    ``(N, nda)`` with ``N = sum(n_node)``, the same axis as ``atype``. On
    extended-region graphs (the multi-rank C++ routes: ``N == nall_real``,
    owned prefix first, then ghost) the caller must therefore supply an
    extended-axis aparam with the ghost rows padded -- their fitting outputs
    are discarded by the owned-node mask, so the padded values are inert.
    This pins the contract the C++ runtime's ``extend_graph_aparam``
    (DeepPotPTExpt.cc) implements: an owned-only (nloc-row) aparam and a
    rectangular ``(nf, nloc, nda)`` aparam must both fail loudly rather
    than silently misalign parameter rows with nodes.
    """

    def setup_method(self) -> None:
        self.device = env.DEVICE
        self.natoms = 6
        self.n_local_val = 4
        self.nt = 2
        generator = torch.Generator(device=self.device).manual_seed(GLOBAL_SEED)
        cell = torch.rand(
            [3, 3], dtype=torch.float64, device=self.device, generator=generator
        )
        cell = (cell + cell.T) + 5.0 * torch.eye(3, device=self.device)
        self.cell = cell.unsqueeze(0)
        coord = torch.rand(
            [self.natoms, 3],
            dtype=torch.float64,
            device=self.device,
            generator=generator,
        )
        self.coord = torch.matmul(coord, cell).unsqueeze(0).to(self.device)
        self.atype = torch.tensor(
            [[0, 0, 0, 1, 1, 1]], dtype=torch.int64, device=self.device
        )

    def _make_model(self) -> EnergyModel:
        ds = _make_dpa2_descriptor(ntypes=self.nt).to(self.device)
        ft = InvarFitting(
            "energy",
            self.nt,
            ds.get_dim_out(),
            1,
            mixed_types=ds.mixed_types(),
            numb_aparam=1,
            precision="float64",
            seed=GLOBAL_SEED,
        ).to(self.device)
        return EnergyModel(ds, ft, type_map=["foo", "bar"]).to(self.device)

    def _forward(self, model, aparam):
        from deepmd.dpmodel.neighbor.graph import (
            build_neighbor_graph,
        )

        ng = build_neighbor_graph(
            self.coord, self.atype, self.cell.reshape(1, 9), model.get_rcut()
        )
        n_local = torch.tensor(
            [self.n_local_val], dtype=torch.int64, device=self.device
        )
        return model.forward_common_lower_graph(
            self.atype.reshape(-1),
            ng.n_node,
            n_local,
            ng.edge_index,
            ng.edge_vec,
            ng.edge_mask,
            aparam=aparam,
        )

    def test_extended_axis_accepted_halo_rows_inert(self) -> None:
        """Flat extended-axis aparam (``(N, nda)``) runs; ghost-row values are
        inert for the owned (masked) energy, owned-row values are not.
        """
        model = self._make_model()
        model.eval()
        base = torch.linspace(
            0.1, 0.6, self.natoms, dtype=torch.float64, device=self.device
        ).reshape(self.natoms, 1)
        out = self._forward(model, base)

        # ghost rows [n_local:) changed -> owned energy identical
        halo_bump = base.clone()
        halo_bump[self.n_local_val :, :] += 7.5
        out_ghost = self._forward(model, halo_bump)
        torch.testing.assert_close(out_ghost["energy_redu"], out["energy_redu"])

        # an OWNED row changed -> owned energy must change
        owned_bump = base.clone()
        owned_bump[0, :] += 7.5
        out_owned = self._forward(model, owned_bump)
        assert not torch.allclose(out_owned["energy_redu"], out["energy_redu"]), (
            "owned-row aparam change must reach the owned energy"
        )

    def test_owned_only_axis_fails_loudly(self) -> None:
        """A flat aparam with only the OWNED rows (``(nloc, nda)`` instead of
        ``(N, nda)``) must raise -- silently misaligning parameter rows with
        the N-node axis is the bug the extended-axis contract prevents.
        """
        model = self._make_model()
        model.eval()
        owned_only = torch.linspace(
            0.1, 0.4, self.n_local_val, dtype=torch.float64, device=self.device
        ).reshape(self.n_local_val, 1)
        with pytest.raises((RuntimeError, ValueError)):
            self._forward(model, owned_only)

    def test_rectangular_aparam_extends_consistently(self) -> None:
        """A rectangular ``(nf, nloc, nda)`` aparam on the EXTENDED-region
        route (``n_local`` present) is expanded by the ragged
        ``_extend_graph_aparam`` gather (#5758) and must give the same owned
        energy as the equivalent flat ``(N, nda)`` input; the flat layout
        stays the canonical trace/export ABI (a rectangular sample would
        hand ``torch.export`` an unprovable ``N == nf * nloc`` relation --
        the root cause of the aparam graph-freeze failures).
        """
        model = self._make_model()
        model.eval()
        flat = torch.linspace(
            0.1, 0.6, self.natoms, dtype=torch.float64, device=self.device
        ).reshape(self.natoms, 1)
        rectangular = flat.reshape(1, self.natoms, 1)
        out_rect = self._forward(model, rectangular)
        out_flat = self._forward(model, flat)
        torch.testing.assert_close(out_rect["energy_redu"], out_flat["energy_redu"])
