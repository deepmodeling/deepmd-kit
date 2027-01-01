# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

from types import (
    SimpleNamespace,
)
from typing import (
    Any,
)

import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.definition.presets import (
    expand_model_preset,
)
from deepmd.dpmodel.fitting.heads.property import (
    PropertyFittingNet,
)
from deepmd.dpmodel.long_range.charge_net import (
    LatentChargeFitting,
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
from deepmd.execution.kernels.device.nv.train.traversal import (
    Batch,
    CudaModelFunction,
    Derivative,
    Head,
    Layout,
    Outputs,
    Terms,
    supports_invariant_head,
)
from deepmd.execution.response.long_range import (
    prepare_long_range,
)
from tests.python.execution.graph_inputs.differentiable import (
    _fx_identity,
)


@pytest.mark.parametrize(
    ("energy_seed", "force_seed", "frozen"),
    [
        (2.0, None, False),
        (None, 3.0, False),
        (0.0, 3.0, False),
        (2.0, 3.0, True),
        (2.0, 3.0, False),
    ],
)
def test_coupled_step_gradients(
    monkeypatch: pytest.MonkeyPatch,
    energy_seed: float | None,
    force_seed: float | None,
    frozen: bool,
) -> None:
    """Check the mixed feature VJP and the distinction between zero and absent seeds."""
    from types import (
        SimpleNamespace,
    )

    from deepmd.execution.kernels.device.nv.train.traversal import (
        Batch,
        CudaModelFunction,
        Derivative,
        Head,
        Layout,
        Outputs,
        Terms,
    )

    # One coordinate x, short energy u + b and long energy c (uv + x²),
    # with scalar feature u = ax and one vector component v = x².
    x = torch.tensor(0.7, dtype=torch.float64)
    a, b, c = (x.new_tensor(t, requires_grad=True) for t in (1.1, 0.3, 0.8))
    if frozen:
        a.requires_grad_(False)
        b.requires_grad_(False)
    descriptor = SimpleNamespace(ntypes=1, rcut=1.0, add_chg_spin_ebd=False)
    outputs = Outputs(Head.ENERGY, False, True, Derivative.FORCE, True)
    layout = Layout(descriptor, None, 0, False, 0.0, outputs)
    layout.weight(a)
    layout.weight(b, derivatives=Derivative.NONE)
    graph = Batch(*([x] * 8))
    terms = Terms(x, x, None, None, None, False, False)

    def evaluate(u: torch.Tensor, v: torch.Tensor, weight: torch.Tensor) -> tuple:
        return (
            weight * (u * v + x.square()),
            weight * v,
            weight * u,
            -2 * weight * x,
            None,
        )

    def forward(*args: Any) -> tuple:
        u, v = a * x, x.square()

        def physical(du: torch.Tensor, dv: torch.Tensor) -> tuple:
            return u + b, -a * (1 + du) - 2 * x * dv, None, None, du, None

        return u, v, SimpleNamespace(physical=physical)

    def backward(*args: Any) -> tuple:
        du, _, energy, force, _, _ = args[-6:]
        f = 0 if force is None else force

        def pullback(gu: torch.Tensor, gv: torch.Tensor) -> list[torch.Tensor]:
            da = x * gu - f * (1 + du)
            return [da] if energy is None else [da + x * energy, energy]

        tangents = (None, None) if force is None else (-a * f, -2 * x * f)
        return *tangents, SimpleNamespace(pullback=pullback)

    def assemble(*args: Any) -> tuple:
        return None, args[1] + args[-5], None

    def output_seed(*args: Any) -> tuple:
        return args[2], args[2]

    monkeypatch.setattr(torch.ops.deepmd_train, "assemble", assemble, raising=False)
    monkeypatch.setattr(
        torch.ops.deepmd_train, "output_seed", output_seed, raising=False
    )
    ops = SimpleNamespace(coupled_fwd=forward, coupled_bwd=backward)
    _, energy, force, _, _ = CudaModelFunction.apply(
        ops, graph, terms, layout, SimpleNamespace(evaluate=evaluate), a, b, c
    )
    coord = x.clone().requires_grad_()
    reference = a * coord + b + c * (a * coord**3 + coord**2)
    (derivative,) = torch.autograd.grad(reference, coord, create_graph=True)
    torch.testing.assert_close((energy, force), (reference, -derivative))

    def gradients(e: torch.Tensor, f: torch.Tensor) -> tuple:
        loss = sum(
            seed * value
            for seed, value in ((energy_seed, e), (force_seed, f))
            if seed is not None
        )
        weights = (c,) if frozen else (a, b, c)
        return torch.autograd.grad(loss, weights, allow_unused=True)

    torch.testing.assert_close(
        gradients(energy, force), gradients(reference, -derivative)
    )


def test_coupled_step_frozen_short_range_magnetic_only_gradient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A frozen short-range backbone still routes pure magnetic seeds to long range."""
    from types import (
        SimpleNamespace,
    )

    from deepmd.execution.kernels.device.nv.train.traversal import (
        Batch,
        CudaModelFunction,
        Derivative,
        Head,
        Layout,
        Outputs,
        Terms,
    )

    x = torch.tensor(0.7, dtype=torch.float64)
    s = torch.tensor(0.4, dtype=torch.float64)
    a = x.new_tensor(1.1, requires_grad=False)
    c = x.new_tensor(0.8, requires_grad=True)
    descriptor = SimpleNamespace(ntypes=1, rcut=1.0, add_chg_spin_ebd=False)
    outputs = Outputs(
        Head.ENERGY, False, True, Derivative.FORCE | Derivative.MAGNETIC, True
    )
    layout = Layout(descriptor, None, 0, True, 0.0, outputs)
    layout.weight(a)
    graph = Batch(*([x] * 8))
    terms = Terms(x, x, None, None, None, False, False)

    def evaluate(u: torch.Tensor, v: torch.Tensor, weight: torch.Tensor) -> tuple:
        return weight * (u * v), weight * v, weight * u, torch.zeros_like(x), None

    def forward(*args: Any) -> tuple:
        u, v = a * s, x.square()

        def physical(du: torch.Tensor, dv: torch.Tensor) -> tuple:
            return u, -2 * x * dv, None, -a * (1 + du), du, None

        return u, v, SimpleNamespace(physical=physical)

    def backward(*args: Any) -> tuple:
        _, _, force_mag = args[-3:]
        fm = 0 if force_mag is None else force_mag
        return (
            -a * fm,
            torch.zeros_like(x),
            SimpleNamespace(pullback=lambda gu, gv: []),
        )

    monkeypatch.setattr(
        torch.ops.deepmd_train,
        "assemble",
        lambda *args: (None, args[1] + args[-5], None),
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.deepmd_train,
        "output_seed",
        lambda *args: (args[2], args[2]),
        raising=False,
    )
    ops = SimpleNamespace(coupled_fwd=forward, coupled_bwd=backward)
    _, _, _, _, force_mag = CudaModelFunction.apply(
        ops, graph, terms, layout, SimpleNamespace(evaluate=evaluate), a, c
    )
    (grad_c,) = torch.autograd.grad(3.0 * force_mag, (c,), allow_unused=True)
    assert grad_c is not None
    torch.testing.assert_close(grad_c, x.new_tensor(-3.0 * 1.1 * (0.7**2)))


def test_supports_invariant_head_rejects_zero_ref_exclude_and_non_fp32() -> None:
    """Invariant CUDA training head checks zero reference, exclusions and tensor dtype."""
    import copy

    from deepmd.dpmodel.fitting.heads.dpa4_energy import (
        SeZMEnergyFittingNet,
    )
    from deepmd.dpmodel.fitting.heads.energy import (
        EnergyFittingNet,
    )
    from deepmd.execution.kernels.device.nv.train.traversal import (
        supports_invariant_head,
    )

    mlp_ok = EnergyFittingNet(
        ntypes=2,
        dim_descrpt=8,
        neuron=[8, 8],
        precision="float32",
        mixed_types=True,
        resnet_dt=False,
    )
    assert supports_invariant_head(mlp_ok, gated=False)
    mlp_atom_ener = EnergyFittingNet(
        ntypes=2,
        dim_descrpt=8,
        neuron=[8, 8],
        precision="float32",
        mixed_types=True,
        resnet_dt=False,
        atom_ener=[0.0, None],
    )
    assert not supports_invariant_head(mlp_atom_ener, gated=False)
    mlp_case_f64 = EnergyFittingNet(
        ntypes=2,
        dim_descrpt=8,
        neuron=[8, 8],
        precision="float32",
        mixed_types=True,
        resnet_dt=False,
        dim_case_embd=2,
    )
    mlp_case_f64.case_embd.data = mlp_case_f64.case_embd.data.double()
    assert not supports_invariant_head(mlp_case_f64, gated=False)

    glu_ok = SeZMEnergyFittingNet(
        ntypes=2, dim_descrpt=8, neuron=[8], precision="float32", mixed_types=True
    )
    assert supports_invariant_head(glu_ok, gated=True)
    glu_atom_ener = SeZMEnergyFittingNet(
        ntypes=2,
        dim_descrpt=8,
        neuron=[8],
        precision="float32",
        mixed_types=True,
        atom_ener=[0.0, None],
    )
    assert not supports_invariant_head(glu_atom_ener, gated=True)
    glu_exclude = SeZMEnergyFittingNet(
        ntypes=2,
        dim_descrpt=8,
        neuron=[8],
        precision="float32",
        mixed_types=True,
        exclude_types=[0],
    )
    assert not supports_invariant_head(glu_exclude, gated=True)
    assert not supports_invariant_head(copy.deepcopy(glu_ok).double(), gated=True)


def test_magnetic_loss_and_fused_head_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check readout eligibility and gradients with a frozen short-range model."""
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.2]]], dtype=torch.float64
    )
    atype = torch.tensor([[0, 1, 0]], dtype=torch.int64)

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
    assert supports_invariant_head(prop)
    prop.zero_reference_mask = (True,)
    assert not supports_invariant_head(prop)

    # A custom charge network requires the differentiated readout.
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
    lr_model = build(cfg_lr).cpu().train()

    class CustomCharge(LatentChargeFitting):
        pass

    lr_model.atomic_model.long_range.charge_net = CustomCharge.deserialize(
        lr_model.atomic_model.long_range.charge_net.serialize()
    ).cpu()
    assert needs_joint_trace(lr_model)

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
