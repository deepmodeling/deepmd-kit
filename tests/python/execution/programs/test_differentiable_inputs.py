# SPDX-License-Identifier: LGPL-3.0-or-later
"""Differentiable inputs, custom readouts, empty batches and mixed derivatives."""

from __future__ import (
    annotations,
)

from types import (
    SimpleNamespace,
)
from typing import (
    Any,
)
from unittest.mock import (
    Mock,
)

import pytest
import torch

from deepmd import (
    execution,
)
from deepmd.config.presets import (
    expand_model_preset,
)
from deepmd.dpmodel.neighbor.graph import (
    K_GRID,
    canonicalize_neighbor_graph,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.models import (
    EnergyModel,
)
from deepmd.execution.contract import (
    ModelParts,
    ReadoutMode,
    resolve_canonical_lower,
)
from deepmd.execution.descriptors import (
    DescrptSeR,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
)
from deepmd.execution.heads import (
    EnergyFittingNet,
    InvarFitting,
    LatentChargeFitting,
    PropertyFittingNet,
)
from deepmd.execution.interactions import (
    BaseLongRange,
)
from deepmd.execution.kernels.dispatch import (
    torch_operators_only,
)
from deepmd.execution.layers.radial import (
    LESKernel,
)
from deepmd.execution.programs.compiler import (
    CompiledRegion,
)
from deepmd.execution.programs.executor import (
    ModelExecutor,
)
from deepmd.execution.programs.gpu.nv.engine import (
    CUDATrainingEngine,
)
from deepmd.execution.programs.gpu.nv.engine import bind_training as bind_cuda_training
from deepmd.execution.programs.gpu.nv.step import (
    Batch,
    CudaModelFunction,
    Derivative,
    Head,
    Layout,
    Outputs,
    Terms,
    supports_invariant_head,
)
from deepmd.execution.programs.graph import (
    GraphInputs,
    forward_graph,
)
from deepmd.execution.programs.long_range import (
    prepare_long_range,
)
from deepmd.execution.programs.property import (
    evaluate_property,
)
from deepmd.execution.programs.samples import (
    build_synthetic_topologies,
)
from deepmd.execution.programs.tracing import (
    needs_joint_trace,
)
from deepmd.execution.programs.training import (
    CompileScope,
    TrainingRequest,
    resolve_training_engine,
)
from deepmd.structures import (
    AtomicFrames,
)


def _fx_identity(graph: torch.fx.GraphModule, **kwargs: Any) -> torch.fx.GraphModule:
    return graph


class _NoGradReadout(InvarFitting):
    """Custom fitting with an intentional no_grad factor."""

    def call_graph(self, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        values = super().call_graph(*args, **kwargs)
        with torch.no_grad():
            factor = values["energy"] * 0.01
        values["energy"] = values["energy"] * (factor + 1.0)
        return values


def _ser_model(
    *,
    custom: bool = False,
    numb_fparam: int = 1,
    numb_aparam: int = 0,
) -> EnergyModel:
    descriptor = DescrptSeR(
        3.0, 0.5, [4], ntypes=1, neuron=[4, 8], precision="float64", seed=123
    )
    fitting_cls = _NoGradReadout if custom else InvarFitting
    fitting = fitting_cls(
        "energy",
        1,
        descriptor.get_dim_out(),
        1,
        neuron=[4],
        mixed_types=descriptor.mixed_types(),
        precision="float64",
        seed=124,
        numb_fparam=numb_fparam,
        numb_aparam=numb_aparam,
    )
    return EnergyModel(descriptor, fitting, type_map=["H"]).cpu()


def _h3() -> tuple[torch.Tensor, torch.Tensor]:
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.1]]], dtype=torch.float64
    )
    return coord, torch.zeros((1, 3), dtype=torch.int64)


def test_joint_readout_fparam_energy_force_and_weights() -> None:
    """Custom readouts preserve first-order and mixed condition derivatives."""
    model = _ser_model(custom=True, numb_fparam=1)
    coord, atype = _h3()
    compiler = Mock(side_effect=_fx_identity)
    executor = ModelExecutor(model, compile_eval=True, compiler=compiler)
    assert executor.joint
    request = frozenset({"energy", "force"})
    weights = torch.arange(1, 10, dtype=torch.float64).reshape(1, 3, 3)
    fp0 = torch.tensor([[0.13]], dtype=torch.float64)
    eps = 1e-6

    for is_train in (True, False):
        model.train(is_train)
        with torch.no_grad():
            plus = forward_graph(model, coord, atype, fparam=fp0 + eps, request=request)
            minus = forward_graph(
                model, coord, atype, fparam=fp0 - eps, request=request
            )
        fd_e = (plus["energy"].sum() - minus["energy"].sum()) / (2 * eps)
        fd_f = ((plus["force"] - minus["force"]) * weights).sum() / (2 * eps)

        paired = {}
        for tag, eng in (("eager", None), ("compiled", executor)):
            fp_e = fp0.clone().requires_grad_(True)
            out_e = forward_graph(
                model, coord, atype, fparam=fp_e, request=request, executor=eng
            )
            (ge,) = torch.autograd.grad(out_e["energy"].sum(), fp_e, allow_unused=True)

            fp_f = fp0.clone().requires_grad_(True)
            out_f = forward_graph(
                model, coord, atype, fparam=fp_f, request=request, executor=eng
            )
            (gf,) = torch.autograd.grad(
                (out_f["force"] * weights).sum(), fp_f, allow_unused=True
            )
            assert ge is not None and gf is not None
            # The intentional no_grad factor makes both derivatives differ from
            # the total finite difference through the detached branch.
            assert (ge.reshape(()) - fd_e).abs().item() > 1e-4
            assert (gf.reshape(()) - fd_f).abs().item() > 1e-4
            paired[tag] = (out_e["energy"].detach(), out_e["force"].detach(), ge, gf)
            if is_train:
                fp_w = fp0.clone().requires_grad_(True)
                out_w = forward_graph(
                    model, coord, atype, fparam=fp_w, request=request, executor=eng
                )
                params = tuple(p for p in model.parameters() if p.requires_grad)
                paired[f"{tag}_w"] = torch.autograd.grad(
                    out_w["energy"].square().sum() + out_w["force"].square().sum(),
                    params,
                )
        torch.testing.assert_close(paired["compiled"], paired["eager"])
        if is_train:
            torch.testing.assert_close(paired["compiled_w"], paired["eager_w"])


def test_eval_mixed_fparam_and_aparam_match_finite_difference() -> None:
    """Eval mode keeps mixed force derivatives for cast fparam and aparam."""
    model = _ser_model(custom=False, numb_fparam=1, numb_aparam=1).eval()
    coord, atype = _h3()
    executor = ModelExecutor(model, compile_eval=True, compiler=_fx_identity)
    assert not executor.joint
    request = frozenset({"energy", "force"})
    weights = torch.arange(1, 10, dtype=torch.float64).reshape(1, 3, 3)
    fp0 = torch.tensor([[0.25]], dtype=torch.float32)
    ap0 = torch.tensor([[[0.1], [-0.2], [0.3]]], dtype=torch.float64)
    eps = 1e-5

    with torch.no_grad():
        ep = forward_graph(
            model, coord, atype, fparam=fp0.double() + eps, aparam=ap0, request=request
        )
        em = forward_graph(
            model, coord, atype, fparam=fp0.double() - eps, aparam=ap0, request=request
        )
        fd_e_fp = (ep["energy"].sum() - em["energy"].sum()) / (2 * eps)
        fd_f_fp = ((ep["force"] - em["force"]) * weights).sum() / (2 * eps)
        ap_p, ap_m = ap0.clone(), ap0.clone()
        ap_p[0, 1, 0] += eps
        ap_m[0, 1, 0] -= eps
        aep = forward_graph(
            model, coord, atype, fparam=fp0.double(), aparam=ap_p, request=request
        )
        aem = forward_graph(
            model, coord, atype, fparam=fp0.double(), aparam=ap_m, request=request
        )
        fd_f_ap = ((aep["force"] - aem["force"]) * weights).sum() / (2 * eps)

    for engine in (None, executor):
        fp = fp0.clone().requires_grad_(True)
        ap = ap0.clone().requires_grad_(True)
        out = forward_graph(
            model, coord, atype, fparam=fp, aparam=ap, request=request, executor=engine
        )
        ge_fp, ge_ap = torch.autograd.grad(
            out["energy"].sum(), (fp, ap), retain_graph=True
        )
        gf_fp, gf_ap = torch.autograd.grad((out["force"] * weights).sum(), (fp, ap))
        torch.testing.assert_close(
            ge_fp.double().reshape(()), fd_e_fp, rtol=1e-4, atol=1e-5
        )
        torch.testing.assert_close(
            gf_fp.double().reshape(()), fd_f_fp, rtol=1e-4, atol=1e-5
        )
        torch.testing.assert_close(gf_ap[0, 1, 0], fd_f_ap, rtol=1e-4, atol=1e-5)
        assert ge_ap.abs().max() > 0


@pytest.mark.parametrize("custom", [False, True])
def test_dynamic_mode_and_grad_switching(custom: bool) -> None:
    """Inference-mode, no_grad and train/eval switches keep distinct valid caches."""
    model = _ser_model(custom=custom, numb_fparam=1).train()
    coord, atype = _h3()
    executor = ModelExecutor(model, compile_eval=True, compiler=_fx_identity)
    request = frozenset({"energy", "force"})
    fp0 = torch.tensor([[0.2]], dtype=torch.float64)

    # First trace under inference_mode (energy-only, no derivatives) and no_grad.
    model.eval()
    with torch.inference_mode():
        inf_e = forward_graph(
            model,
            coord,
            atype,
            fparam=fp0,
            request=frozenset({"energy"}),
            executor=executor,
        )
    assert not inf_e["energy"].requires_grad

    model.train()
    with torch.no_grad():
        detached = forward_graph(
            model,
            coord,
            atype,
            fparam=fp0.clone().requires_grad_(True),
            request=request,
            executor=executor,
        )
    assert not detached["energy"].requires_grad
    assert not detached["force"].requires_grad

    # Switch back to trainable mode with differentiable fparam and multi-frame batch.
    coord2 = torch.cat((coord, coord + 0.05), dim=0)
    atype2 = torch.cat((atype, atype), dim=0)
    fp2 = torch.tensor([[0.2], [-0.1]], dtype=torch.float64)
    params = tuple(p for p in model.parameters() if p.requires_grad)

    fp_c = fp2.clone().requires_grad_(True)
    out_c = forward_graph(
        model, coord2, atype2, fparam=fp_c, request=request, executor=executor
    )
    fp_e = fp2.clone().requires_grad_(True)
    out_e = forward_graph(model, coord2, atype2, fparam=fp_e, request=request)
    gc = torch.autograd.grad(
        out_c["energy"].square().sum() + out_c["force"].square().sum(), (fp_c, *params)
    )
    ge = torch.autograd.grad(
        out_e["energy"].square().sum() + out_e["force"].square().sum(), (fp_e, *params)
    )
    torch.testing.assert_close(gc, ge)

    # Dynamic parameter freeze/unfreeze updates cache signature cleanly.
    params[0].requires_grad_(False)
    try:
        model.zero_grad(set_to_none=True)
        out_f = forward_graph(
            model, coord, atype, fparam=fp0.clone(), request=request, executor=executor
        )
        out_f["energy"].sum().backward()
        assert params[0].grad is None
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in params[1:])
    finally:
        params[0].requires_grad_(True)
        model.zero_grad(set_to_none=True)
    out_u = forward_graph(
        model, coord, atype, fparam=fp0.clone(), request=request, executor=executor
    )
    (g_unfrozen,) = torch.autograd.grad(out_u["energy"].sum(), params[0])
    out_u_ref = forward_graph(model, coord, atype, fparam=fp0.clone(), request=request)
    (g_ref,) = torch.autograd.grad(out_u_ref["energy"].sum(), params[0])
    assert g_unfrozen.abs().max() > 0
    torch.testing.assert_close(g_unfrozen, g_ref)


def test_differentiable_spin_and_mixed_precision_bounded_geometry() -> None:
    """Spin, virtual-site spin and mixed-precision bounded coords retain gradients."""
    cfg = expand_model_preset(
        {
            "preset": "dpa4.5-nano-v20261111",
            "type_map": ["O", "H"],
            "descriptor": {
                "rcut": 4.0,
                "sel": 4,
                "channels": 8,
                "n_radial": 8,
                "l_schedule": [1],
                "mixing_layers": [1],
                "focus_dim": 8,
                "add_chg_spin_ebd": False,
                "random_gamma": False,
                "precision": "float64",
                "seed": 42,
            },
            "fitting_net": {"neuron": [8], "precision": "float64", "seed": 42},
            "spin": {"scheme": "native", "use_spin": ["O"]},
        }
    )
    cfg["descriptor"].pop("default_chg_spin", None)
    native = get_model(cfg).cpu().eval()
    gen = torch.Generator().manual_seed(312)
    with torch.no_grad():
        for name, param in native.named_parameters():
            if "spin" in name:
                param.add_(
                    torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.1
                )
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.2]]], dtype=torch.float64
    )
    atype = torch.tensor([[0, 1, 0]], dtype=torch.int64)
    spin0 = torch.tensor(
        [[[0.4, -0.3, 0.2], [0.0, 0.0, 0.0], [-0.2, 0.5, 0.1]]], dtype=torch.float64
    )
    weights = torch.arange(1, 10, dtype=torch.float64).reshape(1, 3, 3)
    native_exec = ModelExecutor(native, compile_eval=True, compiler=_fx_identity)
    for req in (frozenset({"energy"}), frozenset({"energy", "force", "force_mag"})):
        got = {}
        for tag, eng in (("eager", None), ("compiled", native_exec)):
            s = spin0.clone().requires_grad_(True)
            out = forward_graph(
                native, coord, atype, spin=s * 1.3, request=req, executor=eng
            )
            (ge,) = torch.autograd.grad(out["energy"].sum(), s, retain_graph=True)
            assert ge.abs().max() > 0
            if "force_mag" in req:
                (gm,) = torch.autograd.grad(
                    (out["force"] * weights).sum() + (out["force_mag"] * weights).sum(),
                    s,
                )
                assert gm.abs().max() > 0
                got[tag] = (ge, gm)
            else:
                got[tag] = (ge,)
        torch.testing.assert_close(got["compiled"], got["eager"])

    # Mixed-precision virtual-site SpinModel: stop_gradient keeps spin variations
    # alive in make_fx and keeps multihop edge centers detached.
    vcfg = {
        "type_map": ["Fe"],
        "descriptor": {
            "type": "se_e2_a",
            "sel": [4],
            "rcut": 4.0,
            "rcut_smth": 0.5,
            "neuron": [4, 8],
            "axis_neuron": 2,
            "precision": "float32",
            "seed": 42,
        },
        "fitting_net": {"neuron": [8], "precision": "float32", "seed": 42},
        "spin": {"use_spin": [True], "virtual_scale": [0.2]},
    }
    vmodel = get_model(vcfg).cpu().train()
    vcoord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.2, 0.1, 0.0], [0.2, 1.3, 0.1]]], dtype=torch.float64
    )
    vatype = torch.zeros((1, 3), dtype=torch.int64)
    vspin0 = torch.tensor(
        [[[0.4, -0.3, 0.2], [-0.1, 0.5, -0.2], [0.2, 0.1, 0.4]]], dtype=torch.float64
    )
    vexec = ModelExecutor(vmodel, compile_eval=True, compiler=_fx_identity)
    ve = forward_graph(
        vmodel,
        vcoord,
        vatype,
        spin=vspin0.clone().requires_grad_(True),
        do_atomic_virial=True,
    )
    vc = forward_graph(
        vmodel,
        vcoord,
        vatype,
        spin=vspin0.clone().requires_grad_(True),
        do_atomic_virial=True,
        executor=vexec,
    )
    torch.testing.assert_close(vc["force_mag"], ve["force_mag"])
    torch.testing.assert_close(vc["atom_virial"], ve["atom_virial"])
    assert vc["force_mag"].abs().max() > 0

    # Mixed-precision bounded model: bind_edge_geometry keeps coord gradients.
    bcfg = {
        "type_map": ["H"],
        "descriptor": {
            "type": "se_e2_a",
            "sel": [4],
            "rcut": 4.0,
            "rcut_smth": 0.5,
            "neuron": [4, 8],
            "axis_neuron": 2,
            "precision": "float32",
            "seed": 42,
        },
        "fitting_net": {"neuron": [8], "precision": "float32", "seed": 42},
    }
    bmodel = get_model(bcfg).cpu().eval()
    bexec = ModelExecutor(bmodel, compile_eval=True, compiler=_fx_identity)
    bcoord0, btype = _h3()
    req = frozenset({"energy", "force"})
    bgot = {}
    for tag, eng in (("eager", None), ("compiled", bexec)):
        c = bcoord0.clone().requires_grad_(True)
        out = forward_graph(bmodel, c, btype, request=req, executor=eng)
        (gc,) = torch.autograd.grad(out["energy"].sum(), c, retain_graph=True)
        (gfc,) = torch.autograd.grad((out["force"] * weights).sum(), c)
        assert gc.abs().max() > 0 and gfc.abs().max() > 0
        bgot[tag] = (out["force"].detach(), gc, gfc)
    for actual, expected in zip(bgot["compiled"], bgot["eager"], strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


def test_direct_edge_vec_and_topology_gradients() -> None:
    """Direct lower calls keep differentiable edge_vec and non-detached topology fields."""
    cfg = expand_model_preset(
        {
            "preset": "dpa4c-nano-v20261111",
            "type_map": ["O", "H"],
            "descriptor": {"rcut": 4.0, "precision": "float64", "seed": 42},
            "fitting_net": {"neuron": [8], "precision": "float64", "seed": 42},
            "long_range": {
                "type": "latent_charge",
                "kernel": {"type": "les", "alpha": 0.5},
                "charge_net": {"neuron": [4], "precision": "float64", "seed": 42},
                "periodic": True,
                "k_grid_mode": "ragged",
            },
        }
    )
    model = get_model(cfg).cpu().eval()
    gen = torch.Generator().manual_seed(42)
    with torch.no_grad():
        for param in model.parameters():
            param.add_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.1)
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.2]]], dtype=torch.float64
    )
    atype = torch.tensor([[0, 1, 0]], dtype=torch.int64)
    box = torch.eye(3, dtype=torch.float64).reshape(1, 9) * 8.0
    batch = build_batch_graph(model, "dense", coord, atype, box, None)
    base_topos = batch.topologies(model.atomic_model, coord, box)
    executor = ModelExecutor(model, compile_eval=True, compiler=_fx_identity)

    for req in (frozenset({"energy"}), frozenset({"energy", "force"})):
        got = {}
        for tag, use_exec in (("eager", False), ("compiled", True)):
            ev = batch.graph.edge_vec.detach().clone().requires_grad_(True)
            graph = type(batch.graph)(**{**vars(batch.graph), "edge_vec": ev})
            kgrid = base_topos[K_GRID]
            k_coord = kgrid.coord.detach().clone().requires_grad_(True)
            k_vol = kgrid.volume.detach().clone().requires_grad_(True)
            topos = {
                **base_topos,
                K_GRID: type(kgrid)(
                    **{**vars(kgrid), "coord": k_coord, "volume": k_vol}
                ),
            }
            inp = GraphInputs(graph, batch.atype)
            out = (
                executor.compiled_graph_lower(inp, topos, None, request=req)
                if use_exec
                else inp.evaluate(model, topos, request=req)
            )
            loss = out["energy"].sum()
            if "force" in req:
                loss = loss + out["force"].square().sum()
            grads = torch.autograd.grad(loss, (ev, k_coord, k_vol), allow_unused=True)
            assert grads[0] is not None and grads[0].abs().max() > 1e-4
            assert grads[2] is not None and grads[2].abs().max() > 1e-4
            if "force" in req:
                assert grads[1] is None
            else:
                assert grads[1] is not None and grads[1].abs().max() > 1e-4
            got[tag] = grads
        for a, b in zip(got["compiled"], got["eager"], strict=True):
            assert (a is None) == (b is None)
            if a is not None:
                torch.testing.assert_close(a, b)


@pytest.mark.parametrize("custom", [False, True])
def test_hvp_and_joint_hessian_mixed_derivatives(custom: bool) -> None:
    """HVP and bounded joint Hessian retain derivatives w.r.t. probes and fparam."""
    model = _ser_model(custom=custom, numb_fparam=1)
    coord, atype = _h3()
    executor = ModelExecutor(model, compile_eval=True, compiler=_fx_identity)
    fp0 = torch.tensor([[0.15]], dtype=torch.float64)
    probes0 = torch.randn(1, 3, 3, 2, dtype=torch.float64)

    for is_train in (True, False):
        model.train(is_train)
        hvp_got = {}
        for tag, eng in (("eager", None), ("compiled", executor)):
            fp = fp0.clone().requires_grad_(True)
            pr = probes0.clone().requires_grad_(True)
            out = forward_graph(
                model,
                coord,
                atype,
                fparam=fp,
                probes=pr,
                request=frozenset({"energy", "force", "hvp"}),
                executor=eng,
            )
            g_fp, g_pr = torch.autograd.grad(out["hvp"].square().sum(), (fp, pr))
            hvp_got[tag] = (out["hvp"].detach(), g_fp, g_pr)
        torch.testing.assert_close(hvp_got["compiled"], hvp_got["eager"])

        if custom:
            hess_got = {}
            for tag, eng in (("eager", None), ("compiled", executor)):
                fp = fp0.clone().requires_grad_(True)
                out = forward_graph(
                    model,
                    coord,
                    atype,
                    fparam=fp,
                    compute_hessian=True,
                    request=frozenset({"energy", "hessian"}),
                    executor=eng,
                )
                (g_fp,) = torch.autograd.grad(out["hessian"].square().sum(), fp)
                hess_got[tag] = (out["hessian"].detach(), g_fp)
            torch.testing.assert_close(hess_got["compiled"], hess_got["eager"])


def test_compiled_region_tied_weights_empty_topologies_and_no_grad() -> None:
    """CompiledRegion handles tied weights, empty topologies, and no_grad calls."""

    class TiedNoTopoLR(BaseLongRange):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = torch.nn.Parameter(torch.tensor(1.5, dtype=torch.float64))
            self.w2 = self.w1

        def required_topologies(self) -> tuple[str, ...]:
            return ()

        def uses_charge_spin(self) -> bool:
            return False

        def serialize(self) -> dict[str, Any]:
            return {"type": "tied_no_topo_lr"}

        def call(
            self,
            descriptor: torch.Tensor,
            atype: torch.Tensor,
            node_mask: torch.Tensor,
            n_node: torch.Tensor,
            topologies: dict[str, Any],
            **kwargs: object,
        ) -> torch.Tensor:
            return (self.w1 + self.w2) * descriptor.sum(dim=-1, keepdim=True)

    model = _ser_model(custom=False, numb_fparam=0).train()
    model.atomic_model.long_range = TiedNoTopoLR()
    coord, atype = _h3()
    batch = build_batch_graph(model, "dense", coord, atype, None, None)
    region = CompiledRegion(_fx_identity)
    x0 = torch.randn(3, 8, dtype=torch.float64)

    for no_grad in (True, False):
        eager_b = prepare_long_range(
            model.atomic_model,
            batch.graph,
            batch.atype,
            batch.atype >= 0,
            None,
            None,
            None,
            {},
            force=False,
            virial=False,
        )
        comp_b = prepare_long_range(
            model.atomic_model,
            batch.graph,
            batch.atype,
            batch.atype >= 0,
            None,
            None,
            None,
            {},
            force=False,
            virial=False,
            compiler=region,
        )
        assert len(eager_b.parameters) == 1
        ctx = torch.no_grad() if no_grad else torch.enable_grad()
        with ctx:
            xe = x0.clone().requires_grad_(not no_grad)
            pe = tuple(
                p.detach().requires_grad_(not no_grad) for p in eager_b.parameters
            )
            re = eager_b.evaluate(xe, None, *pe)
            xc = x0.clone().requires_grad_(not no_grad)
            pc = tuple(
                p.detach().requires_grad_(not no_grad) for p in comp_b.parameters
            )
            rc = comp_b.evaluate(xc, None, *pc)
        torch.testing.assert_close(rc.energy, re.energy)
        if not no_grad:
            ge = torch.autograd.grad(re.energy.sum(), (xe, pe[0]))
            gc = torch.autograd.grad(rc.energy.sum(), (xc, pc[0]))
            torch.testing.assert_close(gc, ge)
            torch.testing.assert_close(gc[1], 2.0 * x0.sum())

    # LongRangeBatch with force=True under torch.no_grad() must also succeed.
    class GridLR(BaseLongRange):
        def required_topologies(self) -> tuple[str, ...]:
            return (K_GRID,)

        def uses_charge_spin(self) -> bool:
            return False

        def serialize(self) -> dict[str, Any]:
            return {"type": "grid_lr"}

        def call(
            self,
            descriptor: torch.Tensor,
            atype: torch.Tensor,
            node_mask: torch.Tensor,
            n_node: torch.Tensor,
            topologies: dict[str, Any],
            **kwargs: object,
        ) -> torch.Tensor:
            return descriptor.sum(dim=-1, keepdim=True) * topologies[
                K_GRID
            ].coord.square().sum(dim=1, keepdim=True)

    model.atomic_model.long_range = GridLR()
    ktopo = build_synthetic_topologies(
        (K_GRID,), 3, 11, dtype=torch.float64, device=torch.device("cpu"), nframes=1
    )
    # LongRangeBatch with force=True must succeed under no_grad and inference_mode.
    grid_region = CompiledRegion(_fx_identity)
    for ctx in (torch.no_grad(), torch.inference_mode()):
        with ctx:
            x_in = x0.clone()
            ktopo_in = {
                K_GRID: type(ktopo[K_GRID])(
                    **{k: v.clone() for k, v in vars(ktopo[K_GRID]).items()}
                )
            }
            gb_e = prepare_long_range(
                model.atomic_model,
                batch.graph,
                batch.atype.clone(),
                (batch.atype >= 0).clone(),
                None,
                None,
                None,
                ktopo_in,
                force=True,
                virial=False,
            )
            gb_c = prepare_long_range(
                model.atomic_model,
                batch.graph,
                batch.atype.clone(),
                (batch.atype >= 0).clone(),
                None,
                None,
                None,
                ktopo_in,
                force=True,
                virial=False,
                compiler=grid_region,
            )
            res_e = gb_e.evaluate(x_in, None)
            res_c = gb_c.evaluate(x_in, None)
        torch.testing.assert_close(res_c.force, res_e.force)
        assert not res_c.force.requires_grad

    # Property readout with differentiable fparam and inference_mode -> enable_grad switch.
    pcfg = expand_model_preset(
        {
            "preset": "dpa4c-nano-v20261111",
            "type_map": ["H"],
            "descriptor": {"rcut": 4.0, "precision": "float64", "seed": 42},
            "fitting_net": {
                "type": "property",
                "task_dim": 2,
                "neuron": [4],
                "numb_fparam": 1,
                "precision": "float64",
                "seed": 42,
            },
        }
    )
    pmodel = get_model(pcfg).cpu().train()
    learned = pmodel.atomic_model
    pbatch = build_batch_graph(pmodel, "dense", coord, atype, None, None)
    pregion = CompiledRegion(_fx_identity)
    desc0 = torch.randn(3, learned.descriptor.get_dim_out(), dtype=torch.float64)
    fp0 = torch.tensor([[0.4]], dtype=torch.float64)
    for mode in ("inference", "no_grad", "grad"):
        ctx = (
            torch.inference_mode()
            if mode == "inference"
            else (torch.no_grad() if mode == "no_grad" else torch.enable_grad())
        )
        with ctx:
            de = desc0.clone().requires_grad_(mode == "grad")
            fe = fp0.clone().requires_grad_(mode == "grad")
            re = evaluate_property(
                learned, de, pbatch.graph, pbatch.atype, pbatch.atype >= 0, fe, None
            )
            dc = desc0.clone().requires_grad_(mode == "grad")
            fc = fp0.clone().requires_grad_(mode == "grad")
            rc = evaluate_property(
                learned,
                dc,
                pbatch.graph,
                pbatch.atype,
                pbatch.atype >= 0,
                fc,
                None,
                compiler=pregion,
            )
        for k in re:
            torch.testing.assert_close(rc[k], re[k])
        if mode == "grad":
            name = learned.fitting_net.var_name
            ge = torch.autograd.grad(re[name].square().sum(), (de, fe))
            gc = torch.autograd.grad(rc[name].square().sum(), (dc, fc))
            torch.testing.assert_close(gc, ge)


def test_hooks_custom_lr_and_cuda_engine_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hooks, custom readouts, empty batches and differentiable inputs bypass fused CUDA."""
    cfg = expand_model_preset(
        {
            "preset": "dpa4c-nano-v20261111",
            "type_map": ["O", "H"],
            "descriptor": {"rcut": 4.0, "precision": "float64", "seed": 42},
            "fitting_net": {"neuron": [8], "precision": "float64", "seed": 42},
            "long_range": {
                "type": "latent_charge",
                "kernel": {"type": "les", "alpha": 0.5},
                "charge_net": {"neuron": [4], "precision": "float64", "seed": 42},
            },
        }
    )
    model = get_model(cfg).cpu().train()
    assert not needs_joint_trace(model)

    # Backward hook triggers joint trace and blocks resolve_training_engine.
    handle = model.get_descriptor().register_full_backward_hook(lambda m, gi, go: go)
    try:
        assert needs_joint_trace(model)
        called = Mock()
        monkeypatch.setattr(
            model.get_descriptor(),
            "training_engine",
            lambda: SimpleNamespace(bind_training=called),
            raising=False,
        )
        fields = model.atomic_output_def().request(None, "ener")
        assert (
            resolve_training_engine(
                model, torch.device("cpu"), "ener", None, fields, False
            )
            is None
        )
        called.assert_not_called()
    finally:
        handle.remove()

    # Custom charge_net and custom kernel both trigger joint trace.
    class CustomCharge(LatentChargeFitting):
        pass

    class CustomKernel(LESKernel):
        pass

    orig_cn = model.atomic_model.long_range.charge_net
    orig_k = model.atomic_model.long_range.kernel
    model.atomic_model.long_range.charge_net = CustomCharge.deserialize(
        orig_cn.serialize()
    ).cpu()
    assert needs_joint_trace(model)
    model.atomic_model.long_range.charge_net = orig_cn
    model.atomic_model.long_range.kernel = CustomKernel.deserialize(
        orig_k.serialize()
    ).cpu()
    assert needs_joint_trace(model)
    model.atomic_model.long_range.kernel = orig_k
    assert not needs_joint_trace(model)

    # CUDATrainingEngine.accepts rejects empty batches and differentiable inputs.
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.2]]], dtype=torch.float64
    )
    atype = torch.tensor([[0, 1, 0]], dtype=torch.int64)
    batch = build_batch_graph(model, "dense", coord, atype, None, None)
    topos = batch.topologies(model.atomic_model, coord, None)
    parts = ModelParts.resolve(model.atomic_model)
    assert parts is not None
    fields = model.atomic_output_def().request(None, "ener")
    task = TrainingRequest(
        model, parts, torch.device("cpu"), "ener", None, fields, True, False
    )
    engine = CUDATrainingEngine(
        task,
        SimpleNamespace(),
        Outputs(Head.ENERGY, False, True, Derivative.FORCE, False),
        CompileScope.LONG_RANGE,
        frozenset(topos),
        0,
    )
    base_inputs = GraphInputs(batch.graph, batch.atype)
    assert engine.accepts(base_inputs, topos, probes=None, hessian_layout=None)
    assert not engine.accepts(
        base_inputs._replace(atype=batch.atype[:0]),
        topos,
        probes=None,
        hessian_layout=None,
    )
    ev_grad = batch.graph.edge_vec.detach().clone().requires_grad_(True)
    grad_graph = type(batch.graph)(**{**vars(batch.graph), "edge_vec": ev_grad})
    assert not engine.accepts(
        GraphInputs(grad_graph, batch.atype), topos, probes=None, hessian_layout=None
    )
    fp_grad = torch.tensor([[0.1]], dtype=torch.float64, requires_grad=True)
    assert not engine.accepts(
        base_inputs._replace(fparam=fp_grad), topos, probes=None, hessian_layout=None
    )

    # Custom energy fitting is rejected by bind_cuda_training even if engine claims support.
    custom_model = _ser_model(custom=True, numb_fparam=0).train()
    custom_parts = ModelParts.resolve(custom_model.atomic_model)
    assert custom_parts is not None
    monkeypatch.setattr(
        "deepmd.execution.programs.gpu.nv.engine.is_nvidia", lambda _d: True
    )
    monkeypatch.setattr(
        "deepmd.execution.programs.gpu.nv.engine.cuda_train_level", lambda: 2
    )
    monkeypatch.setattr(
        "deepmd.execution.programs.gpu.nv.engine.supports_weight", lambda _w, _d: True
    )
    monkeypatch.setattr(
        "deepmd.execution.programs.gpu.nv.engine.model_uses_bounded_neighbors",
        lambda _m: False,
    )
    monkeypatch.setattr(
        custom_parts.learned.descriptor, "uses_full_neighbors", lambda: True
    )
    fake_backend = SimpleNamespace(
        NAMESPACE="fake",
        supports_descriptor=lambda _d: True,
        supports_energy=lambda _f: True,
    )
    custom_task = TrainingRequest(
        custom_model,
        custom_parts,
        torch.device("cpu"),
        "ener",
        None,
        custom_model.atomic_output_def().request(None, "ener"),
        True,
        False,
    )
    assert bind_cuda_training(fake_backend, custom_task) is None


def test_forward_graph_empty_batches_folded_charge_spin_and_shapes() -> None:
    """Empty batches work cleanly; folded charge_spin mismatches and bad shapes fail fast."""
    cfg = expand_model_preset(
        {
            "preset": "dpa4c-nano-v20261111",
            "type_map": ["O", "H"],
            "descriptor": {
                "rcut": 4.0,
                "add_chg_spin_ebd": True,
                "default_chg_spin": [0.0, 1.0],
                "precision": "float32",
                "seed": 42,
            },
            "fitting_net": {"neuron": [8], "precision": "float32", "seed": 42},
        }
    )
    uncompressed = get_model(cfg).cpu().eval()
    compiler = Mock(side_effect=_fx_identity)
    ex = ModelExecutor(uncompressed, compile_eval=True, compiler=compiler)
    # Empty frames and empty atoms bypass compilation cleanly, including charge_spin.
    empty_atoms = forward_graph(
        uncompressed,
        torch.empty(2, 0, 3, dtype=torch.float64),
        torch.empty(2, 0, dtype=torch.int64),
        charge_spin=torch.tensor([[0.0, 1.0], [0.0, 1.0]], dtype=torch.float64),
        executor=ex,
    )
    assert empty_atoms["energy"].shape == (2, 1)
    assert empty_atoms["force"].shape == (2, 0, 3)
    empty_frames = forward_graph(
        uncompressed,
        torch.empty(0, 3, 3, dtype=torch.float64),
        torch.empty(0, 3, dtype=torch.int64),
        charge_spin=torch.empty(0, 2, dtype=torch.float64),
        executor=ex,
    )
    assert empty_frames["energy"].shape == (0, 1)
    assert empty_frames["force"].shape == (0, 3, 3)
    empty_public = uncompressed(
        torch.empty(0, 3, 3, dtype=torch.float64),
        torch.empty(0, 3, dtype=torch.int64),
        charge_spin=torch.empty(0, 2, dtype=torch.float64),
    )
    assert empty_public["energy"].shape == (0, 1)
    compiler.assert_not_called()

    model = get_model(cfg).cpu().eval()
    model.enable_compression(0.5)
    empty_folded = forward_graph(
        model,
        torch.empty(0, 3, 3, dtype=torch.float64),
        torch.empty(0, 3, dtype=torch.int64),
        charge_spin=torch.empty(0, 2, dtype=torch.float64),
    )
    assert empty_folded["energy"].shape == (0, 1)
    empty_folded_public = model(
        torch.empty(0, 3, 3, dtype=torch.float64),
        torch.empty(0, 3, dtype=torch.int64),
        charge_spin=torch.empty(0, 2, dtype=torch.float64),
    )
    assert empty_folded_public["energy"].shape == (0, 1)
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.2]]], dtype=torch.float64
    )
    atype = torch.tensor([[0, 1, 0]], dtype=torch.int64)
    with pytest.raises(ValueError, match="folded"):
        forward_graph(model, coord, atype, charge_spin=torch.tensor([[1.0, 1.0]]))

    ser = _ser_model(custom=False, numb_fparam=0).eval()
    c, t = _h3()
    with pytest.raises(ValueError, match="fparam"):
        forward_graph(ser, c, t, fparam=torch.tensor([[0.1]]))
    with pytest.raises(ValueError, match="probes"):
        forward_graph(ser, c, t, probes=torch.ones(1, 2, 3, 1))
    with pytest.raises(ValueError, match="probes"):
        forward_graph(ser, c, t, probes=torch.ones(1, 9, 2))
    with pytest.raises(ValueError, match="probes"):
        forward_graph(
            ser,
            torch.empty(1, 0, 3, dtype=torch.float64),
            torch.empty(1, 0, dtype=torch.int64),
            probes=torch.empty(1, 0, 5, 2, dtype=torch.float64),
        )


def test_eval_mixed_derivatives_bypass_first_order_fused_operators() -> None:
    """Eval mixed derivatives avoid first-order-only fitting and compressed kernels."""
    cfg = expand_model_preset(
        {
            "preset": "dpa4c-nano-v20261111",
            "type_map": ["O", "H"],
            "descriptor": {
                "rcut": 4.0,
                "add_chg_spin_ebd": True,
                "default_chg_spin": [0.0, 1.0],
                "precision": "float32",
                "seed": 42,
            },
            "fitting_net": {"neuron": [16, 16], "precision": "float32", "seed": 42},
            "spin": {"scheme": "native", "use_spin": ["O"]},
        }
    )
    model = get_model(cfg).cpu().eval()
    gen = torch.Generator().manual_seed(42)
    with torch.no_grad():
        for param in model.parameters():
            param.add_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.3)
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.2]]], dtype=torch.float64
    )
    atype = torch.tensor([[0, 1, 0]], dtype=torch.int64)
    spin0 = torch.tensor(
        [[[0.4, -0.3, 0.2], [0.0, 0.0, 0.0], [-0.2, 0.5, 0.1]]], dtype=torch.float64
    )
    weights = torch.arange(1, 10, dtype=torch.float64).reshape(1, 3, 3)
    req = frozenset({"energy", "force", "force_mag"})
    eps = 1e-3
    sp, sm = spin0.clone(), spin0.clone()
    sp[0, 0, 0] += eps
    sm[0, 0, 0] -= eps
    with torch.no_grad():
        op = forward_graph(model, coord, atype, spin=sp, request=req)
        om = forward_graph(model, coord, atype, spin=sm, request=req)
    fd_force = ((op["force"] - om["force"]) * weights).sum() / (2 * eps)

    executor = ModelExecutor(model, compile_eval=True, compiler=_fx_identity)
    for engine in (None, executor):
        s = spin0.clone().requires_grad_(True)
        out = forward_graph(model, coord, atype, spin=s, request=req, executor=engine)
        (g_force,) = torch.autograd.grad((out["force"] * weights).sum(), s)
        torch.testing.assert_close(g_force[0, 0, 0], fd_force, rtol=1e-2, atol=5e-3)

    # A model can use deterministic evaluation behavior and still need
    # gradients through the force and the output projection.
    frames = AtomicFrames(coord, atype, conditions={"spin": spin0})
    evaluate = execution.bind(
        model,
        execution.Request(("energy", "force"), parameter_gradients=("energy", "force")),
        coord.device,
    )

    def parameter_gradients() -> tuple[torch.Tensor | None, ...]:
        result = evaluate(frames)
        loss = result["energy"].sum() + (result["force"] * weights).sum()
        return torch.autograd.grad(
            loss,
            tuple(p for p in model.parameters() if p.requires_grad),
            allow_unused=True,
        )

    with torch_operators_only():
        expected = parameter_gradients()
    torch.testing.assert_close(parameter_gradients(), expected)
    assert not model.training

    # Compressed folded DPA4C retains second-order d(force)/d(edge_vec) via portable spline.
    cfg_nospin = expand_model_preset(
        {
            "preset": "dpa4c-nano-v20261111",
            "type_map": ["O", "H"],
            "descriptor": {
                "rcut": 4.0,
                "add_chg_spin_ebd": True,
                "default_chg_spin": [0.0, 1.0],
                "precision": "float32",
                "seed": 42,
            },
            "fitting_net": {"neuron": [8, 8], "precision": "float32", "seed": 42},
        }
    )
    compressed = get_model(cfg_nospin).cpu().eval()
    compressed.enable_compression(0.5)
    batch = build_batch_graph(compressed, "dense", coord, atype, None, None)
    graph = canonicalize_neighbor_graph(batch.graph, batch.atype.shape[0])
    graph.edge_vec = graph.edge_vec.to(torch.float32)
    graph.n_local = graph.n_node.clone()
    ev = graph.edge_vec.detach().clone().requires_grad_(True)
    w_ev = torch.arange(1, 10, dtype=torch.float32).reshape(3, 1, 3)
    out_c = compressed.forward_common_lower_graph(
        GraphInputs(type(graph)(**{**vars(graph), "edge_vec": ev}), batch.atype),
        request=frozenset({"energy", "force"}),
    )
    (g_ev,) = torch.autograd.grad((out_c["energy_derv_r"] * w_ev).sum(), ev)
    ev_p, ev_m = graph.edge_vec.detach().clone(), graph.edge_vec.detach().clone()
    ev_p[0, 0] += eps
    ev_m[0, 0] -= eps
    with torch.no_grad():
        op_c = compressed.forward_common_lower_graph(
            GraphInputs(type(graph)(**{**vars(graph), "edge_vec": ev_p}), batch.atype),
            request=frozenset({"energy", "force"}),
        )
        om_c = compressed.forward_common_lower_graph(
            GraphInputs(type(graph)(**{**vars(graph), "edge_vec": ev_m}), batch.atype),
            request=frozenset({"energy", "force"}),
        )
    fd_ev = ((op_c["energy_derv_r"] - om_c["energy_derv_r"]) * w_ev).sum() / (2 * eps)
    torch.testing.assert_close(g_ev[0, 0], fd_ev, rtol=1e-2, atol=1e-3)


def test_fused_inference_canonical_and_cuda_step_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Custom fittings, hooks, zero references and magnetic LR steps stay accurate."""

    class DoubleEnergyFitting(EnergyFittingNet):
        def call(self, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
            ret = super().call(*args, **kwargs)
            ret["energy"] = ret["energy"] * 2.0 + 1.5
            return ret

    cfg = expand_model_preset(
        {
            "preset": "dpa4c-nano-v20261111",
            "type_map": ["O", "H"],
            "descriptor": {
                "rcut": 4.0,
                "add_chg_spin_ebd": False,
                "precision": "float32",
                "seed": 42,
            },
            "fitting_net": {"neuron": [8, 8], "precision": "float32", "seed": 42},
        }
    )
    cfg["descriptor"].pop("default_chg_spin", None)
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.2]]], dtype=torch.float64
    )
    atype = torch.tensor([[0, 1, 0]], dtype=torch.int64)

    # Custom EnergyFittingNet subclass is never bypassed by graph_fitting or fused EF.
    model = get_model(cfg).cpu().eval()
    base_out = forward_graph(model, coord, atype)
    model.atomic_model.fitting_net = (
        DoubleEnergyFitting.deserialize(model.atomic_model.fitting_net.serialize())
        .cpu()
        .eval()
    )
    custom_out = forward_graph(model, coord, atype)
    torch.testing.assert_close(
        custom_out["energy"], base_out["energy"] * 2.0 + 4.5, rtol=1e-4, atol=1e-4
    )

    model.enable_compression(0.5)
    batch = build_batch_graph(model, "dense", coord, atype, None, None)
    graph = canonicalize_neighbor_graph(batch.graph, batch.atype.shape[0])
    graph.edge_vec = graph.edge_vec.to(torch.float32)
    graph.n_local = graph.n_node.clone()
    comp_custom = model.forward_common_lower_graph(GraphInputs(graph, batch.atype))
    torch.testing.assert_close(
        comp_custom["energy_redu"], custom_out["energy"], rtol=1e-3, atol=1e-3
    )

    # Canonical layout never fuses a custom fitting subclass.
    monkeypatch.setattr(
        "deepmd.execution.kernels.dpa4c.canonical.op_available", lambda: True
    )
    monkeypatch.setattr(
        "deepmd.execution.kernels.dpa4c.profile.cuda_shape_available", lambda _d: True
    )
    route = resolve_canonical_lower(
        model, device=torch.device("cuda:0"), as_compressed=True, live=True
    )
    assert route.engine is None or route.fitting is not ReadoutMode.FUSED

    # Forward hooks on atomic_model bypass _fused_energy_force_graph cleanly.
    hooked = get_model(cfg).cpu().eval()
    hooked.enable_compression(0.5)
    ref_e = hooked.forward_common_lower_graph(GraphInputs(graph, batch.atype))[
        "energy_redu"
    ]
    calls: list[str] = []
    handle = hooked.atomic_model.register_forward_hook(
        lambda _m, _i, out: (
            calls.append("atomic"),
            {k: v + 3.0 if k == "energy" else v for k, v in out.items()},
        )[1]
    )
    try:
        got_e = hooked.forward_common_lower_graph(GraphInputs(graph, batch.atype))[
            "energy_redu"
        ]
    finally:
        handle.remove()
    assert calls == ["atomic"]
    torch.testing.assert_close(got_e, ref_e + 9.0, rtol=1e-4, atol=1e-4)

    # supports_invariant_head rejects zero_reference_mask.
    prop = PropertyFittingNet(
        1,
        8,
        1,
        neuron=[8],
        mixed_types=True,
        precision="float32",
        activation_function="silu",
        resnet_dt=False,
        seed=42,
    )
    prop.zero_reference_mask = (True,)
    assert not supports_invariant_head(prop)

    # bind_cuda_training rejects training_readout when long_range has custom charge_net.
    cfg_lr = expand_model_preset(
        {
            "preset": "dpa4c-nano-v20261111",
            "type_map": ["O", "H"],
            "descriptor": {"rcut": 4.0, "precision": "float32", "seed": 42},
            "fitting_net": {"neuron": [8, 8], "precision": "float32", "seed": 42},
            "long_range": {
                "type": "latent_charge",
                "kernel": {"type": "les", "alpha": 0.5},
                "charge_net": {"neuron": [4], "precision": "float32", "seed": 42},
            },
        }
    )
    lr_model = get_model(cfg_lr).cpu().train()

    class CustomCharge(LatentChargeFitting):
        pass

    lr_model.atomic_model.long_range.charge_net = CustomCharge.deserialize(
        lr_model.atomic_model.long_range.charge_net.serialize()
    ).cpu()
    monkeypatch.setattr(
        lr_model.atomic_model.long_range,
        "training_readout",
        lambda: object(),
        raising=False,
    )
    monkeypatch.setattr(
        "deepmd.execution.programs.gpu.nv.engine.is_nvidia", lambda _d: True
    )
    monkeypatch.setattr(
        "deepmd.execution.programs.gpu.nv.engine.cuda_train_level", lambda: 2
    )
    monkeypatch.setattr(
        "deepmd.execution.programs.gpu.nv.engine.supports_weight", lambda _w, _d: True
    )
    monkeypatch.setattr(
        "deepmd.execution.programs.gpu.nv.engine.missing_operators", lambda *a, **k: ()
    )
    lr_parts = ModelParts.resolve(lr_model.atomic_model)
    assert lr_parts is not None
    lr_fields = lr_model.atomic_output_def().request(
        frozenset({"energy", "force"}), "ener"
    )
    lr_task = TrainingRequest(
        lr_model,
        lr_parts,
        torch.device("cpu"),
        "ener",
        frozenset({"energy", "force"}),
        lr_fields,
        True,
        False,
    )
    fake_backend = SimpleNamespace(
        NAMESPACE="fake",
        supports_descriptor=lambda _d: True,
        supports_energy=lambda _f: True,
    )
    bound = bind_cuda_training(fake_backend, lr_task)
    assert bound is not None
    assert bound.readout is None and bound.scope is CompileScope.LONG_RANGE

    # Frozen short-range + force_mag-only loss must still invoke coupled_bwd for LR grads.
    lr_param = torch.tensor([2.0], dtype=torch.float64, requires_grad=True)
    short_w = torch.tensor([1.0], dtype=torch.float32, requires_grad=False)
    step_calls: list[str] = []

    class FakeSession:
        def physical(
            self, sg: torch.Tensor, vg: torch.Tensor | None
        ) -> tuple[torch.Tensor, ...]:
            step_calls.append("physical")
            return (
                torch.zeros(2, 1, dtype=torch.float64),
                torch.zeros(2, 3, dtype=torch.float64),
                torch.zeros(1, 9, dtype=torch.float64),
                sg.sum() * torch.ones(2, 3, dtype=torch.float64),
                torch.zeros(1),
                torch.zeros(1),
            )

    class FakeOps:
        def coupled_fwd(self, *args: Any) -> tuple[Any, ...]:
            step_calls.append("coupled_fwd")
            return torch.ones(2, 4, dtype=torch.float64), None, FakeSession()

        def coupled_bwd(self, *args: Any) -> tuple[Any, ...]:
            step_calls.append("coupled_bwd")
            return torch.ones(2, 4, dtype=torch.float64) * args[-1].sum(), None, None

    class FakeLR:
        def evaluate(
            self, inv: torch.Tensor, l1: torch.Tensor | None, p: torch.Tensor
        ) -> tuple[Any, ...]:
            return (
                inv.sum(dim=-1, keepdim=True) * p,
                torch.ones_like(inv) * p,
                None,
                torch.zeros(2, 3, dtype=torch.float64),
                torch.zeros(1, 9, dtype=torch.float64),
            )

    outputs = Outputs(Head.DESCRIPTOR, True, False, Derivative.ALL, False)
    layout = Layout(
        SimpleNamespace(ntypes=1, add_chg_spin_ebd=False, rcut=4.0),
        None,
        1,
        False,
        1e-6,
        outputs,
    )
    layout.weight(short_w)
    batch_st = Batch(
        torch.zeros(2, dtype=torch.int64),
        torch.zeros(2, dtype=torch.int64),
        torch.tensor([2], dtype=torch.int64),
        torch.zeros(2, 3, dtype=torch.float64),
        torch.ones(2, dtype=torch.float64),
        torch.empty(0, dtype=torch.float32),
        torch.zeros(2, 2, dtype=torch.int64),
        torch.ones(2, dtype=torch.bool),
    )
    _, _, _, _, force_mag = CudaModelFunction.apply(
        FakeOps(), batch_st, None, layout, FakeLR(), short_w, lr_param
    )
    (g_lr,) = torch.autograd.grad(force_mag.sum(), lr_param, allow_unused=True)
    assert step_calls == ["coupled_fwd", "physical", "coupled_bwd"]
    assert g_lr is not None and g_lr.item() == 48.0

    # CudaModelFunction with real eager and compiled long-range evaluation must
    # respect layout.record=False under no_grad and inference_mode for both
    # value-only and force requests.
    dim_lr = lr_model.atomic_model.descriptor.get_dim_out()
    lr_batch = build_batch_graph(lr_model, "dense", coord, atype, None, None)
    lr_topos = lr_batch.topologies(lr_model.atomic_model, coord, None)
    lr_region = CompiledRegion(_fx_identity)

    class FakeNoGradSession:
        def physical(
            self, sg: torch.Tensor | None, vg: torch.Tensor | None
        ) -> tuple[Any, ...]:
            assert sg is not None and sg.abs().max() > 0
            return (
                torch.zeros(3, 1, dtype=torch.float64),
                torch.zeros(3, 3, dtype=torch.float64),
                None,
                None,
                torch.zeros(1),
                torch.zeros(1),
            )

    class FakeNoGradOps:
        def value_fwd(self, *args: Any) -> tuple[Any, ...]:
            return (
                torch.zeros(3, 1, dtype=torch.float64),
                torch.ones(3, dim_lr, dtype=torch.float32),
                None,
                torch.zeros(1),
                torch.zeros(1),
            )

        def coupled_fwd(self, *args: Any) -> tuple[Any, ...]:
            return (
                torch.ones(3, dim_lr, dtype=torch.float32),
                None,
                FakeNoGradSession(),
            )

    monkeypatch.setattr(
        torch.ops.deepmd_train,
        "assemble",
        lambda *args: (
            args[1] + args[-5],
            (args[1] + args[-5]).sum(0, keepdim=True),
            None,
        ),
        raising=False,
    )
    batch_3 = Batch(
        lr_batch.atype,
        torch.zeros(3, dtype=torch.int64),
        torch.tensor([3], dtype=torch.int64),
        torch.zeros(2, 3, dtype=torch.float64),
        torch.ones(3, dtype=torch.float64),
        torch.empty(0, dtype=torch.float32),
        torch.zeros(2, 2, dtype=torch.int64),
        torch.ones(2, dtype=torch.bool),
    )
    lr_terms = Terms(
        torch.zeros(2, dtype=torch.float64),
        torch.zeros(2, dtype=torch.float64),
        None,
        None,
        None,
        False,
        False,
    )
    for mode_ctx in (torch.no_grad(), torch.inference_mode()):
        with mode_ctx:
            for compiler in (None, lr_region):
                for deriv, force_flag in (
                    (Derivative.NONE, False),
                    (Derivative.FORCE, True),
                ):
                    lr_eval = prepare_long_range(
                        lr_model.atomic_model,
                        lr_batch.graph,
                        lr_batch.atype,
                        lr_batch.atype >= 0,
                        None,
                        None,
                        None,
                        lr_topos,
                        force=force_flag,
                        virial=False,
                        compiler=compiler,
                    )
                    out_spec = Outputs(Head.ENERGY, True, True, deriv, False)
                    lay = Layout(
                        SimpleNamespace(ntypes=2, add_chg_spin_ebd=True, rcut=4.0),
                        None,
                        1,
                        False,
                        1e-6,
                        out_spec,
                    )
                    lay.weight(short_w)
                    atomic_e, total_e, f_out, _, _ = CudaModelFunction.apply(
                        FakeNoGradOps(),
                        batch_3,
                        lr_terms,
                        lay,
                        lr_eval,
                        short_w,
                        *lr_eval.parameters,
                    )
                    assert atomic_e is not None and not atomic_e.requires_grad
                    assert total_e is not None and torch.isfinite(total_e).all()
                    if force_flag:
                        assert f_out is not None and not f_out.requires_grad
                        assert torch.isfinite(f_out).all()
                    else:
                        assert f_out is None
