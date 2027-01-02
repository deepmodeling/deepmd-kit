# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)
from unittest.mock import (
    Mock,
)

import pytest
import torch

from deepmd import (
    execution,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.definition.presets import (
    expand_model_preset,
)
from deepmd.dpmodel.neighbor.topology.reciprocal import (
    K_GRID,
)
from deepmd.execution.binding.executor import (
    ModelExecutor,
)
from deepmd.execution.binding.outputs import (
    evaluate_graph_outputs,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
)
from deepmd.execution.geometry.csr import (
    canonicalize_neighbor_graph,
)
from deepmd.execution.geometry.frames import (
    GraphCall,
    GraphInputs,
    evaluate_graph,
    forward_graph,
)
from deepmd.execution.kernels.matching.registration import (
    torch_operators_only,
)
from tests.cases.model_inputs.dpa4c import (
    _compressed_config,
)
from tests.python.execution.graph_inputs.differentiable import (
    _fx_identity,
    _h3,
    _ser_model,
)

if TYPE_CHECKING:
    from deepmd.execution.binding.evaluator import (
        Evaluator,
    )


def test_joint_readout_fparam_energy_force_and_weights() -> None:
    """Custom readouts preserve first-order and mixed condition derivatives."""
    model = _ser_model(custom=True, numb_fparam=1)
    coord, atype = _h3()
    compiler = Mock(side_effect=_fx_identity)
    executor = ModelExecutor(model, compiler=compiler)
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
    executor = ModelExecutor(model, compiler=_fx_identity)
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
    executor = ModelExecutor(model, compiler=_fx_identity)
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
    native = build(cfg).cpu().eval()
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
    native_exec = ModelExecutor(native, compiler=_fx_identity)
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
    vmodel = build(vcfg).cpu().train()
    vcoord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.2, 0.1, 0.0], [0.2, 1.3, 0.1]]], dtype=torch.float64
    )
    vatype = torch.zeros((1, 3), dtype=torch.int64)
    vspin0 = torch.tensor(
        [[[0.4, -0.3, 0.2], [-0.1, 0.5, -0.2], [0.2, 0.1, 0.4]]], dtype=torch.float64
    )
    vexec = ModelExecutor(vmodel, compiler=_fx_identity)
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
    bmodel = build(bcfg).cpu().eval()
    bexec = ModelExecutor(bmodel, compiler=_fx_identity)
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
    model = build(cfg).cpu().eval()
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
    executor = ModelExecutor(model, compiler=_fx_identity)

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
                evaluate_graph(
                    GraphCall.from_model(model, request=req),
                    inp,
                    topos,
                    executor=executor,
                )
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
    executor = ModelExecutor(model, compiler=_fx_identity)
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


@pytest.mark.parametrize(
    ("method", "compile"), [(None, False), ("dense", False), ("auto", True)]
)
def test_force_difference_geometry_precision(
    method: str | None, compile: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resolved FP64 probe can disappear in the FP32 edge calculation."""
    model = build(_compressed_config()).cpu().eval()
    coord = torch.zeros((1, 4, 3), dtype=torch.float64)
    coord[0, :, 0] = coord.new_tensor([0, 0, 1, 9])
    frames = AtomicFrames(coord, torch.tensor([[0, -1, 1, 0]]))
    target = execution.Target(coord.device, geometry_dtype=coord.dtype)
    probe = coord.new_zeros((3, 3, 1))
    probe[:, 0, 0] = coord.new_tensor([-1, 1, -1])

    def bind(step: float) -> Evaluator:
        request = execution.Request(
            ("hvp",),
            hvp_method="finite_difference",
            step=step,
            parameter_gradients=("hvp",),
        )
        evaluate = execution.bind(
            model, request, target, graph_method=method, compile=compile
        )
        if compile:
            monkeypatch.setattr(evaluate.executor, "_compiler", _fx_identity)
        return evaluate

    small = bind(1e-9)
    prepared = small.prepare_graph(frames)
    for batch in (None, prepared):
        with pytest.raises(ValueError, match="working geometry precision"):
            small(
                frames,
                hvp_probe=probe,
                prepared_batch=batch,
                geometries=[] if batch is not None else None,
            )
    # Only the isolated atom moves relative to the translating pair.
    rigid = probe.clone()
    rigid[0, 0] = 1
    result = small(frames, hvp_probe=rigid, prepared_batch=prepared)
    torch.testing.assert_close(result["hvp"], torch.zeros_like(result["hvp"]))

    records = []
    resolved = bind(1e-3)(frames, hvp_probe=probe, geometries=records)
    assert len(records) == 3
    weights = tuple(p for p in model.parameters() if p.requires_grad)
    gradients = torch.autograd.grad(
        resolved["hvp"].square().sum(), weights, allow_unused=True
    )
    assert any(g is not None and g.abs().max() > 0 for g in gradients)


def test_force_difference_across_periodic_images() -> None:
    """Moving by a lattice vector can reproduce a bond with a different image."""
    model = build(_compressed_config()).cpu().eval()
    coord = torch.zeros((1, 2, 3), dtype=torch.float64)
    coord[0, 1, 0] = 5
    frames = AtomicFrames(
        coord, torch.tensor([[0, 1]]), pbc=True, cell=8 * torch.eye(3).double()
    )
    probe = coord.new_zeros((2, 3, 1))
    probe[1, 0] = 1
    evaluate = execution.bind(
        model,
        execution.Request(("hvp",), hvp_method="finite_difference", step=4.0),
        execution.Target(coord.device, geometry_dtype=coord.dtype),
        graph_method="dense",
    )
    result = evaluate(frames, hvp_probe=probe)
    torch.testing.assert_close(result["hvp"], torch.zeros_like(result["hvp"]))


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
    model = build(cfg).cpu().eval()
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

    executor = ModelExecutor(model, compiler=_fx_identity)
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
        execution.Target(coord.device),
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
    compressed = build(cfg_nospin).cpu().eval()
    compressed.enable_compression(0.5)
    batch = build_batch_graph(compressed, "dense", coord, atype, None, None)
    graph = canonicalize_neighbor_graph(batch.graph, batch.atype.shape[0])
    graph.edge_vec = graph.edge_vec.to(torch.float32)
    graph.n_local = graph.n_node.clone()
    ev = graph.edge_vec.detach().clone().requires_grad_(True)
    w_ev = torch.arange(1, 10, dtype=torch.float32).reshape(3, 1, 3)
    out_c = evaluate_graph_outputs(
        compressed,
        GraphInputs(type(graph)(**{**vars(graph), "edge_vec": ev}), batch.atype),
        request=frozenset({"energy", "force"}),
    )
    (g_ev,) = torch.autograd.grad((out_c["energy_derv_r"] * w_ev).sum(), ev)
    ev_p, ev_m = graph.edge_vec.detach().clone(), graph.edge_vec.detach().clone()
    ev_p[0, 0] += eps
    ev_m[0, 0] -= eps
    with torch.no_grad():
        op_c = evaluate_graph_outputs(
            compressed,
            GraphInputs(type(graph)(**{**vars(graph), "edge_vec": ev_p}), batch.atype),
            request=frozenset({"energy", "force"}),
        )
        om_c = evaluate_graph_outputs(
            compressed,
            GraphInputs(type(graph)(**{**vars(graph), "edge_vec": ev_m}), batch.atype),
            request=frozenset({"energy", "force"}),
        )
    fd_ev = ((op_c["energy_derv_r"] - om_c["energy_derv_r"]) * w_ev).sum() / (2 * eps)
    torch.testing.assert_close(g_ev[0, 0], fd_ev, rtol=1e-2, atol=1e-3)
