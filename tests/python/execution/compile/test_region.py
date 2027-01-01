# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

from typing import (
    Any,
)

import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.outputs import (
    evaluate_property,
)
from deepmd.dpmodel.definition.presets import (
    expand_model_preset,
)
from deepmd.dpmodel.long_range import (
    BaseLongRange,
    LESKernel,
)
from deepmd.dpmodel.long_range.charge_net import (
    LatentChargeFitting,
)
from deepmd.dpmodel.neighbor.topology.reciprocal import (
    K_GRID,
)
from deepmd.execution.binding.samples import (
    build_synthetic_topologies,
)
from deepmd.execution.binding.tracing import (
    needs_joint_trace,
)
from deepmd.execution.compile.capture import (
    CompiledRegion,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
)
from deepmd.execution.response.long_range import (
    prepare_long_range,
)
from tests.python.execution.graph_inputs.differentiable import (
    _fx_identity,
    _h3,
    _ser_model,
)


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

        def forward(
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

        def forward(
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
    pmodel = build(pcfg).cpu().train()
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


def test_hooks_and_custom_long_range_require_joint_trace() -> None:
    """Hooks and custom equations require the original module's pullback."""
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
    model = build(cfg).cpu().train()
    assert not needs_joint_trace(model)

    with model.get_descriptor().register_full_backward_hook(lambda m, gi, go: go):
        assert needs_joint_trace(model)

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
