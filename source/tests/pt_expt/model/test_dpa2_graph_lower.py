# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA2 graph execution, derivative parity, compilation and export.

The descriptor selects the graph lower through ``uses_graph_lower()``.
Repformer layers refresh ghost features through ``deepmd_export::border_op``.
"""

import numpy as np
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
from deepmd.pt_expt.fitting import (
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
) -> DescrptDPA2:
    """Build a graph-eligible DPA2 descriptor with optional repformer attention."""
    repinit = RepinitArgs(
        rcut=repinit_rcut,
        rcut_smth=0.5,
        nsel=repinit_nsel,
        neuron=[3, 6],
        axis_neuron=2,
        tebd_dim=4,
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
    ) -> EnergyModel:
        ds = _make_dpa2_descriptor(
            ntypes=self.nt,
            repinit_nsel=repinit_nsel,
            repformer_nsel=repformer_nsel,
            repformer_attn=repformer_attn,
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

    def test_disable_graph_lower_escape_hatch(self) -> None:
        """``descriptor.disable_graph_lower()`` is the documented legacy-dense
        escape hatch: it flips ``uses_graph_lower()`` to ``False`` so the
        default (``neighbor_graph_method=None``) eager forward takes the DENSE
        route -- bit-identical to explicitly requesting ``"legacy"``.

        Uses a BINDING repformer sel so graph and dense genuinely differ: with
        the hatch engaged, the default must match dense (not graph), which a
        binding sel makes an unambiguous (non-bit-tight) distinction.
        """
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

        model = self._make_model(repformer_nsel=3, repformer_attn=True)
        model.eval()
        assert model.atomic_model.descriptor.uses_graph_lower() is True

        # engage the escape hatch
        model.atomic_model.descriptor.disable_graph_lower()
        assert model.atomic_model.descriptor.uses_graph_lower() is False

        default_after = model.forward_common(
            coord.clone().requires_grad_(True), atype, box
        )
        legacy = model.forward_common(
            coord.clone().requires_grad_(True),
            atype,
            box,
            neighbor_graph_method="legacy",
        )
        # With the hatch on, default (None) takes the same dense path as legacy,
        # so the energy is bit-identical. The force goes through a scatter/index_add
        # in the backward, which is non-deterministic on CUDA across two separate
        # passes, so it matches only to reduction-order noise (~1e-18), far below
        # any real route divergence (>=1e-8, cf. test_binding_sel_diverges).
        torch.testing.assert_close(
            default_after["energy_redu"], legacy["energy_redu"], rtol=0, atol=0
        )
        torch.testing.assert_close(
            default_after["energy_derv_r"],
            legacy["energy_derv_r"],
            rtol=1e-10,
            atol=1e-12,
        )

    @pytest.mark.parametrize("attention", [False, True])
    def test_binding_sel_diverges(self, attention: bool) -> None:
        """Graph execution retains in-cutoff neighbors beyond the dense selection."""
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

        compiled_lower = compile_graph(model, None, None, None, None)

        sample = graph_example(
            model,
            capacity=97,
            nframes=3,
            nloc=5,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )
        compiled_out = compiled_lower(*GraphInputs(**sample.named()))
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

    def test_graph_lower_hatch_state_dict_roundtrip_and_backcompat(self) -> None:
        """``disable_graph_lower()`` is persisted state: it round-trips a
        ``state_dict`` save/load (the ``graph_lower_disabled`` buffer), and a
        PRE-knob checkpoint (no buffer key) still strict-loads, defaulting to
        the graph route.
        """
        model = self._make_model()
        model.atomic_model.descriptor.disable_graph_lower()
        sd = model.state_dict()
        assert any("graph_lower_disabled" in k for k in sd), (
            "the hatch must ride the state_dict"
        )

        fresh = self._make_model()
        assert fresh.atomic_model.descriptor.uses_graph_lower() is True
        fresh.load_state_dict(sd)
        assert fresh.atomic_model.descriptor.uses_graph_lower() is False, (
            "restored buffer must re-disable the graph route"
        )

        # back-compat: a checkpoint written before the knob was persisted
        # lacks the buffer key -- the strict load must still succeed and
        # keep the default (graph) route.
        old_sd = {
            k: v
            for k, v in self._make_model().state_dict().items()
            if "graph_lower_disabled" not in k
        }
        fresh2 = self._make_model()
        fresh2.load_state_dict(old_sd)
        assert fresh2.atomic_model.descriptor.uses_graph_lower() is True

    def test_nonzero_mean_stays_on_legacy_route(self) -> None:
        """Only the dense path includes the nonzero mean of padded neighbors."""

        def _build(set_davg_zero: bool) -> EnergyModel:
            repinit = RepinitArgs(
                rcut=4.0,
                rcut_smth=0.5,
                nsel=12,  # NON-binding for the 6-atom fixture
                neuron=[3, 6],
                axis_neuron=2,
                tebd_dim=4,
                set_davg_zero=set_davg_zero,
            )
            repformer = RepformerArgs(
                rcut=2.0,
                rcut_smth=0.5,
                nsel=8,  # NON-binding
                nlayers=2,
                g1_dim=8,
                g2_dim=4,
                axis_neuron=2,
                update_g1_has_attn=False,
                update_g2_has_attn=False,
            )
            ds = DescrptDPA2(
                ntypes=self.nt,
                repinit=repinit,
                repformer=repformer,
                precision="float64",
                seed=GLOBAL_SEED,
            ).to(self.device)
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

        model = _build(set_davg_zero=False)
        # NORMAL computed statistics (not a hand-written mean).
        sample = {
            "coord": self.coord.clone(),
            "atype": self.atype.clone(),
            "box": self.cell.clone(),
        }
        model.atomic_model.descriptor.compute_input_stats([sample])
        davg = np.asarray(model.atomic_model.descriptor.repinit.mean.detach().cpu())
        assert np.abs(davg).max() > 0, "computed statistics must be nonzero"

        # 1. the gate: nonzero-mean configs stay on the legacy route.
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

        # 2. anti-vacuity: transplant the computed stats into a graph-eligible
        # twin -- the graph route genuinely diverges from dense at NON-binding
        # sel once davg != 0, which is what the gate protects against.
        twin = _build(set_davg_zero=True)
        twin.load_state_dict(model.state_dict(), strict=False)
        twin.atomic_model.descriptor.repinit.mean = (
            model.atomic_model.descriptor.repinit.mean
        )
        twin.atomic_model.descriptor.repinit.stddev = (
            model.atomic_model.descriptor.repinit.stddev
        )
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
        diff = float((out_graph["energy_redu"] - out_dense["energy_redu"]).abs().max())
        assert diff > 1e-8, (
            f"expected a genuine graph-vs-dense divergence for nonzero davg "
            f"(the reason for the gate); got {diff:.3e}"
        )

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

        compiled_lower = compile_graph(model, fp, None, None, None)
        compiled_out = compiled_lower(*GraphInputs(**sample.named()))
        ctol = {"rtol": 1e-10, "atol": 1e-10}
        torch.testing.assert_close(compiled_out["energy"], ref["energy_redu"], **ctol)

    def test_graph_exchange_border_op_self_communication(self) -> None:
        """A live border exchange gathers ghost rows from their local owners."""
        from deepmd.pt_expt.execution.communication import (
            ensure_comm_registered,
        )

        ensure_comm_registered()
        block = _make_dpa2_descriptor().repformers.to(self.device)
        nlocal, nghost = 4, 3
        n_total = nlocal + nghost
        dim = block.get_dim_out()
        g1_local = torch.rand([nlocal, dim], dtype=torch.float64, device=self.device)
        g1_ghost_junk = torch.full(
            [nghost, dim], -999.0, dtype=torch.float64, device=self.device
        )
        g1 = torch.cat([g1_local, g1_ghost_junk], dim=0)

        owners = torch.tensor([1, 0, 2], dtype=torch.int32, device="cpu")
        comm_dict = _self_comm_dict(owners, nlocal)
        out = block._exchange_ghosts_graph(g1, comm_dict, n_total)

        torch.testing.assert_close(out[:nlocal], g1_local)
        expected_ghosts = g1_local[owners.to(self.device, dtype=torch.int64)]
        torch.testing.assert_close(out[nlocal:], expected_ghosts)

    def test_graph_exchange_rejects_spin_comm(self) -> None:
        """A ``comm_dict`` describing a spin system raises ``NotImplementedError``
        -- spin models never route the graph lower (``disable_graph_lower``),
        so a ``has_spin`` comm_dict reaching the graph exchange seam is a
        programming error, not a supported configuration.
        """
        block = _make_dpa2_descriptor().repformers.to(self.device)
        g1 = torch.rand(
            [self.natoms, block.get_dim_out()],
            dtype=torch.float64,
            device=self.device,
        )
        comm_dict = {"has_spin": torch.ones(1)}
        with pytest.raises(NotImplementedError):
            block._exchange_ghosts_graph(g1, comm_dict, self.natoms)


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
