# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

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

if TYPE_CHECKING:
    from deepmd.dpmodel.descriptor.representation.features import (
        GraphFeatures,
    )
    from deepmd.execution.binding.evaluator import (
        Evaluator,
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


def test_compiled_property_readout() -> None:
    """A cached property graph reads live calibration and preserves input gradients."""
    cfg = expand_model_preset(
        {
            "preset": "dpa4c-nano-v20261111",
            "type_map": ["H", "O", "C"],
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
    model = build(cfg).cpu().train()
    learned = model.atomic_model
    positions = torch.arange(12, dtype=torch.float64).reshape(2, 2, 3) / 5
    types = torch.tensor([[0, 1], [-1, 2]])
    live = types >= 0
    fp = positions.new_tensor([[0.4], [-0.25]], requires_grad=True)
    frames = AtomicFrames(positions, types, conditions={"fparam": fp})
    target = execution.Target(positions.device)
    features = execution.Request(
        features=("descriptor",), feature_gradients=("descriptor",)
    )
    describe = execution.bind(model, features, target)
    descriptor = describe(AtomicFrames(positions, types))["descriptor"]

    # Each physical site has a distinct type, so the derivative of its additive
    # offset is exactly the derivative with respect to its descriptor row.
    backbone = learned.descriptor
    backbone.offset = torch.nn.Parameter(positions.new_zeros(4, descriptor.shape[-1]))

    def shift(
        module: torch.nn.Module, args: tuple[Any, ...], values: GraphFeatures
    ) -> GraphFeatures:
        return values._replace(invariant=values.invariant + module.offset[args[1]])

    learned.out_std[0] = positions.new_tensor([[2, 1], [1, 3], [4, 2]])
    hidden, output = learned.fitting_net.nets[0].layers
    inputs = torch.cat((descriptor, fp[:, None].expand(-1, 2, -1)), dim=-1)
    raw = torch.tanh(inputs @ hidden.w + hidden.b) @ output.w + output.b
    sites = torch.where(live[..., None], raw * learned.out_std[0, types], 0.0)
    names = ("atom_property", "property")
    captures = []
    calls = []

    def capture(graph: torch.fx.GraphModule, **kwargs: Any) -> torch.fx.GraphModule:
        training = kwargs["training"]
        captures.append(training)
        graph.register_forward_hook(lambda *args: calls.append(training))
        return graph

    def bind(gradients: tuple[str, ...]) -> tuple[Evaluator, Evaluator]:
        request = execution.Request(names, parameter_gradients=gradients)
        eager = execution.bind(model, request, target, graph_method="dense")
        compiled = execution.bind(
            model, request, target, graph_method="dense", compile=True
        )
        compiled.executor._compiler = capture
        return eager, compiled

    def check(eager: Evaluator, compiled: Evaluator) -> None:
        count = len(calls)
        for evaluate in (eager, compiled):
            result = evaluate(frames)
            assert tuple(result) == names
            torch.testing.assert_close(result.valid("atom_property"), live)
            torch.testing.assert_close(result.contributions("property"), live)
            torch.testing.assert_close(result["atom_property"], sites)
            torch.testing.assert_close(result["property"], sites.sum(1))
            assert result["property"].requires_grad == torch.is_grad_enabled()
        assert len(calls) > count
        assert calls[-1] == torch.is_grad_enabled()

    prediction = bind(())
    for context in (torch.inference_mode(), torch.no_grad()):
        with context:
            check(*prediction)
    assert captures == [False]

    with torch.enable_grad(), backbone.register_forward_hook(shift):
        eager, compiled = bind(names)
        check(eager, compiled)
        assert captures[-1]
        weights = (fp, backbone.type_embedding.adam_type_embedding, hidden.w, output.w)
        expected = torch.autograd.grad(sites.square().sum(), (descriptor, *weights))
        assert all(g.abs().max() > 0 for g in expected)
        for evaluate in (eager, compiled):
            value = evaluate(frames)["atom_property"]
            offsets, *gradients = torch.autograd.grad(
                value.square().sum(), (backbone.offset, *weights)
            )
            torch.testing.assert_close(offsets[:3], expected[0][live])
            torch.testing.assert_close(gradients, list(expected[1:]))

    # Replacing the buffer must affect the cached prediction without recapture.
    learned.out_bias = positions.new_tensor([[[1, -2], [4, 1], [-1, 3]]])
    sites = sites + torch.where(live[..., None], learned.out_bias[0, types], 0.0)
    count = len(captures)
    with torch.no_grad():
        check(*prediction)
    assert len(captures) == count

    single = execution.bind(model, execution.Request(("property",)), target)(frames)
    assert tuple(single) == ("property",)
    torch.testing.assert_close(single["property"], sites.sum(1))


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
