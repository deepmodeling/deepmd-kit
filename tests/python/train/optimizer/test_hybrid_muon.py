# SPDX-License-Identifier: LGPL-3.0-or-later
"""Delayed Adam clock activation and CUDA graph restart in HybridMuon."""

from __future__ import (
    annotations,
)

from copy import (
    deepcopy,
)
from weakref import (
    ref,
)

import pytest
import torch

from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.execution.kernels.device.nv.launch.policy import (
    triton_available,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.gradients.clipping import (
    prepare_gradient_scale_,
)
from deepmd.train.optimizer.hybrid_muon import (
    HybridMuonOptimizer,
)
from deepmd.train.optimizer.plan import (
    OptimizerPlan,
)

_LR = 0.1
_DECAY = 0.01
_STEP1_ADAMW = 1.0 * (1.0 - _LR * _DECAY) - _LR


def _make(
    *,
    multiple_tasks: bool = False,
    use_cuda_graph: bool = False,
    device: str | torch.device = "cpu",
    source: tuple[list[torch.nn.Parameter], HybridMuonOptimizer] | None = None,
) -> tuple[list[torch.nn.Parameter], HybridMuonOptimizer]:
    params = [
        torch.nn.Parameter(torch.zeros((2, 2), device=device)),
        torch.nn.Parameter(torch.zeros((2,), device=device)),
        torch.nn.Parameter(torch.ones((2, 2), device=device)),
    ]
    opt = HybridMuonOptimizer(
        params, lr=_LR, weight_decay=_DECAY, use_cuda_graph=use_cuda_graph
    )
    opt.bind_parameters(
        params, ("muon", "adam", "adamw"), multiple_tasks=multiple_tasks
    )
    if source is not None:
        with torch.no_grad():
            for dst, src in zip(params, source[0], strict=True):
                dst.copy_(src)
        opt.load_state_dict(deepcopy(source[1].state_dict()))
    return params, opt


def _step(
    params: list[torch.nn.Parameter],
    opt: HybridMuonOptimizer,
    active: slice,
    grad: float = 1.0,
    skip: torch.Tensor | None = None,
) -> None:
    opt.zero_grad(set_to_none=True)
    for param in params[active]:
        param.grad = torch.linspace(
            1.0, grad, param.numel(), dtype=param.dtype, device=param.device
        ).reshape_as(param)
    if skip is not None:
        opt.set_next_grad_scale(None, skip=skip)
    opt.step()


@pytest.mark.parametrize("multiple_tasks", [False, True], ids=["single", "multi"])
def test_delayed_adam_activation_matches_restart(multiple_tasks: bool) -> None:
    """First Adam/AdamW update after a Muon-only step uses step-1 bias correction."""
    params, opt = _make(multiple_tasks=multiple_tasks)
    _step(params, opt, slice(0, 1))
    resumed_p, resumed_opt = _make(multiple_tasks=multiple_tasks, source=(params, opt))

    for grad in (1.0, 2.0):
        _step(params, opt, slice(None), grad)
        _step(resumed_p, resumed_opt, slice(None), grad)
        if grad == 1.0:
            torch.testing.assert_close(
                resumed_p[1], torch.full_like(resumed_p[1], -_LR)
            )
            torch.testing.assert_close(
                resumed_p[2], torch.full_like(resumed_p[2], _STEP1_ADAMW)
            )
        torch.testing.assert_close(resumed_p, params, rtol=0.0, atol=0.0)


def test_adam_clock_split_preserves_adjusted_updates() -> None:
    """Splitting a shared clock preserves the rounding of an adjusted Adam step."""
    params = [torch.nn.Parameter(torch.zeros(2)) for _ in range(3)]
    roles = ("adam", "adam", "adam")
    opt = HybridMuonOptimizer(params, lr=0.037, lr_adjust=1.25)
    opt.bind_parameters(params, roles)
    for _ in range(4):
        _step(params, opt, slice(2))

    resumed = deepcopy(params)
    split = HybridMuonOptimizer(resumed)
    split.bind_parameters(resumed, roles)
    split.load_state_dict(deepcopy(opt.state_dict()))
    _step(params, opt, slice(2))
    _step(resumed, split, slice(None))
    torch.testing.assert_close(resumed[:2], params[:2], rtol=0, atol=0)


def test_adam_rows_keep_independent_clocks_on_restart() -> None:
    """Dense Adam slots share a clock even as AdamW rows enter and leave."""
    device = default_device()
    dense = [torch.nn.Parameter(torch.ones(2, device=device)) for _ in range(2)]
    bank = torch.nn.Parameter(torch.ones(3, 2, device=device))
    params = [*dense, bank]
    rows = {bank: ()}
    opt = HybridMuonOptimizer(params, lr=_LR, weight_decay=_DECAY)
    opt.bind_parameters(params, ("adam", "adam", "adamw"), selected_rows=rows)
    reference = [torch.nn.Parameter(row.detach().clone()) for row in bank]
    adamw = torch.optim.AdamW(
        reference, lr=_LR, betas=(0.9, 0.95), weight_decay=_DECAY, eps=1e-20
    )
    counts = torch.zeros(len(bank), device=device)
    for step, active in enumerate(((2, 0), (1, 2), (), (0, 1)), start=1):
        if step == 3:
            opt.load_state_dict(deepcopy(opt.state_dict()))
        rows[bank] = active
        for param in params:
            param.grad = torch.full_like(param, (-0.8) ** step)
        for index, row in enumerate(reference):
            row.grad = bank.grad[index] if index in active else None
        opt.step()
        adamw.step()
        counts[list(active)] += 1
        state = opt.state[bank]
        torch.testing.assert_close(state["step"], counts, rtol=0, atol=0)
        for index, beta in enumerate((0.9, 0.95), start=1):
            key = f"bias_correction{index}"
            assert all(key not in opt.state[p] for p in dense)
            torch.testing.assert_close(
                opt.param_groups[0][key], counts.new_tensor(1 - beta**step)
            )
            torch.testing.assert_close(state[key], 1 - beta**counts)
        torch.testing.assert_close(bank, torch.stack(reference), rtol=0, atol=1e-6)


@pytest.mark.parametrize("multiple_tasks", [False, True])
def test_large_finite_updates(multiple_tasks: bool) -> None:
    """Scaling an aligned gradient preserves direction and the Adam first step."""
    shapes = ((4, 4), (4, 5), (4,), (4,))
    params = [
        torch.nn.Parameter(torch.zeros(shape, device=default_device()))
        for shape in shapes
    ]
    opt = HybridMuonOptimizer(params, lr=_LR, adam_betas=(0.99999996, 0.95))
    opt.bind_parameters(
        params, ("muon", "muon", "adam", "adamw"), multiple_tasks=multiple_tasks
    )
    for p in params:
        magnitude = torch.finfo(p.dtype).max if p.ndim == 2 else 5e19
        p.grad = torch.full_like(p, magnitude)
    opt.step()
    for p in params[:2]:
        assert torch.isfinite(p).all() and (p < 0).all()
        assert opt.state[p]["magma_score"].item() == pytest.approx(0.55)
    for p in params[2:]:
        torch.testing.assert_close(p, torch.full_like(p, -_LR))
        torch.testing.assert_close(
            opt.state[p]["exp_avg_sq"], torch.full_like(p, 1.25e38)
        )

    # The first reversal changes the momentum sign. The smaller second
    # reversal leaves momentum and gradient opposed.
    for p in params[2:]:
        p.grad = None
    for magnitude, score in ((-torch.finfo(torch.float32).max, 0.595), (1.0, 0.5355)):
        for p in params[:2]:
            p.grad.fill_(magnitude)
        opt.step()
        for p in params[:2]:
            assert torch.isfinite(p).all()
            assert opt.state[p]["magma_score"].item() == pytest.approx(score)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("enable_gram", "false"),
        ("magma_muon", 1),
        ("magma_score", torch.tensor([float("nan")])),
        ("magma_score", torch.tensor([1.1])),
        ("magma_score", None),
    ],
)
def test_reject_invalid_muon_state(field: str, value: object) -> None:
    """Malformed iteration options and active damping scores cannot be resumed."""
    params, optimizer = _make()
    _step(params, optimizer, slice(None))
    saved = deepcopy(optimizer.state_dict())
    if field == "magma_score":
        saved["state"][0][field] = value
    else:
        saved["param_groups"][0][field] = value
    with pytest.raises(ValueError, match=r"Magma|enable_gram|magma_muon"):
        optimizer.load_state_dict(saved)


def test_shared_update_rule_resolved_per_task() -> None:
    """Local declaration priority cannot silently change another task's update."""

    class Projection(torch.nn.Module):
        def __init__(self, weight: torch.nn.Parameter, *roles: str) -> None:
            super().__init__()
            self.weight = weight
            self.roles = roles

        def parameter_roles(self) -> list[tuple[torch.Tensor, str]]:
            return [(self.weight, role) for role in self.roles]

    config = {"type": "HybridMuon", "muon_mode": "slice"}
    column = torch.nn.Parameter(torch.ones(4, 1))
    tasks = TaskModels(
        {
            "left": Projection(column, "sparse", "adam"),
            "right": Projection(column, "sparse"),
        }
    )
    with pytest.raises(ValueError, match=r"left.*adam.*right.*adamw"):
        OptimizerPlan(tasks, config)

    bank = torch.nn.Parameter(torch.ones(2, 3, 4))
    tasks = TaskModels(
        {
            "left": Projection(bank),
            "right": Projection(bank, "sparse"),
        }
    )
    with pytest.raises(ValueError, match=r"left.*muon.*right.*adamw"):
        OptimizerPlan(tasks, config)
    # The 2d mode routes this rank-three tensor to AdamW in both tasks.
    plan = OptimizerPlan(tasks, {**config, "muon_mode": "2d"})
    assert plan.roles == ("adamw",)
    # Even an empty state has a saved update rule for delayed activation.
    saved = HybridMuonOptimizer([bank], muon_mode="2d").state_dict()
    assert OptimizerPlan(tasks, config, checkpoint=saved).roles == ("adamw",)
    saved["param_groups"][0]["muon_mode"] = "slice"
    with pytest.raises(ValueError, match=r"left.*muon.*right.*adamw"):
        OptimizerPlan(tasks, {**config, "muon_mode": "2d"}, checkpoint=saved)


def test_partial_matrix_excludes_unselected_momentum() -> None:
    """A flat bank keeps its matrix scale and uses only active Nesterov rows."""
    value = torch.nn.Parameter(torch.ones(2, 1, 4, device=default_device()))
    reference = deepcopy(value)
    second = deepcopy(value)
    rows = {value: (0, 1), second: (0, 1)}
    optimizers = []
    for p in (value, reference):
        peer = second if p is value else deepcopy(second)
        peer.grad = torch.ones_like(peer)
        opt = HybridMuonOptimizer(
            [p, peer], lr=_LR, weight_decay=_DECAY, use_cuda_graph=False
        )
        opt.bind_parameters(
            [p, peer], ("muon", "muon"), selected_rows=rows if p is value else None
        )
        p.grad = torch.arange(8, dtype=p.dtype, device=p.device).view_as(p)
        opt.step()
        p.grad.zero_()
        optimizers.append(opt)

    before = value.detach().clone()
    state, control = [
        opt.state[p] for opt, p in zip(optimizers, (value, reference), strict=True)
    ]
    momentum = state["momentum_buffer"].clone()
    control["momentum_buffer"][1].zero_()
    rows[value] = (0,)
    for opt in optimizers:
        opt.step()
    assert not torch.equal(value[0], before[0])
    torch.testing.assert_close(value[0], reference[0])
    torch.testing.assert_close(state["magma_score"], control["magma_score"])
    torch.testing.assert_close(value[1], before[1], rtol=0, atol=0)
    torch.testing.assert_close(state["momentum_buffer"][1], momentum[1], rtol=0, atol=0)


def test_half_gradient_clipping_preserves_small_multiplier() -> None:
    """The multiplier can underflow in FP16 even when its product is normal."""
    p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float16, device=default_device()))
    matrix = torch.nn.Parameter(p.new_zeros(2, 2))
    for param in (p, matrix):
        param.grad = torch.full_like(param, 49984)
    opt = HybridMuonOptimizer([p, matrix], lr=_LR)
    _, scale = prepare_gradient_scale_([p, matrix], 1e-3)
    opt.set_next_grad_scale(scale)
    opt.step()
    torch.testing.assert_close(p, torch.full_like(p, -_LR))
    expected = (p.grad.float() * scale).half().float() * 0.1
    torch.testing.assert_close(opt.state[p]["exp_avg"], expected, rtol=1e-5, atol=0)
    momentum = (matrix.grad.float() * scale).half().float() * 0.05
    torch.testing.assert_close(
        opt.state[matrix]["momentum_buffer"], momentum.half(), rtol=0, atol=0
    )


def test_parameter_groups_are_fixed_after_binding() -> None:
    """Appending a group cannot leave a partial update or an invalid routing."""
    p = torch.nn.Parameter(torch.ones(2))
    opt = HybridMuonOptimizer([p], lr=_LR)
    _step([p], opt, slice(None))
    with pytest.raises(RuntimeError, match="parameter group"):
        opt.add_param_group({"params": [torch.nn.Parameter(torch.ones(2))]})
    _step([p], opt, slice(None))
    torch.testing.assert_close(p, torch.full_like(p, 1.0 - 2 * _LR))


def test_adam_bias_correction_constraints() -> None:
    """Finite gradients require nonzero bias correction in FP32."""
    param = torch.nn.Parameter(torch.ones(2))
    for betas in ((1.0, 0.9), (0.0, 0.99999999), (float("nan"), 0.1)):
        with pytest.raises(ValueError, match="Adam betas"):
            HybridMuonOptimizer([param], adam_betas=betas)
    opt = HybridMuonOptimizer([param], lr=_LR, adam_betas=(0.0, 0.0))
    _step([param], opt, slice(None))
    torch.testing.assert_close(param, torch.full_like(param, 1.0 - _LR))
    state = deepcopy(opt.state_dict())
    for name, invalid in (
        ("momentum", float("nan")),
        ("weight_decay", -1.0),
        ("lr_adjust", float("inf")),
        ("lr_adjust_coeff", -1.0),
    ):
        with pytest.raises(ValueError, match=name):
            HybridMuonOptimizer([param], **{name: invalid})
        saved = deepcopy(state)
        saved["param_groups"][0][name] = invalid
        with pytest.raises(ValueError, match=name):
            opt.load_state_dict(saved)
    saved = deepcopy(state)
    saved["state"][0]["exp_avg"] = torch.ones(3)
    with pytest.raises(ValueError, match="exp_avg"):
        opt.load_state_dict(saved)
    assert opt.state_dict()["param_groups"] == state["param_groups"]
    torch.testing.assert_close(
        opt.state_dict()["state"], state["state"], rtol=0, atol=0
    )
    for invalid in (float("nan"), 1.1, -0.01, [0.25]):
        saved = deepcopy(state)
        saved["param_groups"][0]["bias_correction1"] = torch.tensor(invalid)
        with pytest.raises(ValueError, match="bias_correction1"):
            opt.load_state_dict(saved)
    saved = deepcopy(state)
    saved["param_groups"][0].update(beta1_pow_device=0.1, beta2_pow_device=0.9)
    with pytest.raises(ValueError, match="both corrections and powers"):
        opt.load_state_dict(saved)
    state["state"][0]["bias_correction1"] = torch.tensor(1.0)
    with pytest.raises(ValueError, match="incomplete per-parameter Adam correction"):
        opt.load_state_dict(state)


@pytest.fixture
def cuda_replays(
    monkeypatch: pytest.MonkeyPatch,
) -> list[torch.cuda.CUDAGraph]:
    """Record graph launches without replacing their device execution."""
    if not torch.cuda.is_available() or not triton_available(torch.device("cuda")):
        pytest.skip("HybridMuon CUDA graphs require Triton")
    replay = torch.cuda.CUDAGraph.replay
    replays = []

    def record(graph: torch.cuda.CUDAGraph) -> None:
        replay(graph)
        replays.append(graph)

    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", record)
    return replays


@pytest.mark.cuda_ci
def test_fused_matrix_updates_match_strided_gradients(
    cuda_replays: list[torch.cuda.CUDAGraph],
) -> None:
    """Square and rectangular updates match independent momentum and scaling."""
    shapes = ((4, 4), (2, 3, 4), (4, 3), (4,), (4,))
    params = [
        torch.nn.Parameter(torch.full(shape, 0.1 * (i + 1), device="cuda"))
        for i, shape in enumerate(shapes)
    ]
    control = deepcopy(params)
    # Frozen matrices keep their optimizer slots but do not determine
    # the dtype or workspace of the active CUDA update.
    frozen = torch.nn.Parameter(params[0].detach().double(), requires_grad=False)
    fused = HybridMuonOptimizer([frozen, *params], lr=_LR, weight_decay=_DECAY)
    reference = HybridMuonOptimizer(control, lr=_LR, weight_decay=_DECAY)
    roles = ("muon", "muon", "muon", "adam", "adamw")
    fused.bind_parameters([frozen, *params], ("muon", *roles))
    reference.bind_parameters(control, roles)
    generator = torch.Generator(device="cuda").manual_seed(192)
    for _ in range(4):
        for p, q in zip(params, control, strict=True):
            g = torch.randn(p.shape, device="cuda", generator=generator)
            p.grad = g
            # Non-contiguous matrix views select the tensor implementation.
            q.grad = g.mT.contiguous().mT if g.ndim > 1 else g
        fused.step()
        reference.step()
        assert fused._kernels._cuda is not None and reference._kernels._cuda is None
        torch.testing.assert_close(params, control)
        for p, q in zip(params, control, strict=True):
            torch.testing.assert_close(fused.state[p], reference.state[q])
    assert cuda_replays
    assert fused.param_groups[0]["params"][0] is frozen and frozen not in fused.state


@pytest.mark.cuda_ci
def test_cuda_graph_delayed_adam_restart_and_hot_skip(
    cuda_replays: list[torch.cuda.CUDAGraph],
) -> None:
    """CUDA graph capture and hot skip preserve delayed Adam restart parity."""
    device = torch.device("cuda")
    graph_p, graph_opt = _make(use_cuda_graph=True, device=device)
    eager_p, eager_opt = _make(use_cuda_graph=False, device=device)
    skip = torch.zeros((), dtype=torch.bool, device=device)

    for skip_flag, grad in ((False, 1.0), (False, 2.0), (False, 2.0), (True, 10.0)):
        skip.fill_(skip_flag)
        _step(graph_p, graph_opt, slice(0, 1), grad, skip)
        if not skip_flag:
            _step(eager_p, eager_opt, slice(0, 1), grad)

    resumed_p, resumed_opt = _make(
        use_cuda_graph=True, device=device, source=(graph_p, graph_opt)
    )

    schedule = ((False, 1.0), (False, 2.0), (False, 2.0), (True, 10.0), (False, 2.0))
    for step_idx, (skip_flag, grad) in enumerate(schedule):
        skip.fill_(skip_flag)
        _step(graph_p, graph_opt, slice(None), grad, skip)
        before = deepcopy(resumed_opt.state_dict()) if skip_flag else None
        cuda_replays.clear()
        _step(resumed_p, resumed_opt, slice(None), grad, skip)
        if step_idx >= 3:
            assert cuda_replays
        if skip_flag:
            after = resumed_opt.state_dict()
            assert after["param_groups"] == before["param_groups"]
            torch.testing.assert_close(after["state"], before["state"], rtol=0, atol=0)
        if not skip_flag:
            _step(eager_p, eager_opt, slice(None), grad)
        if step_idx == 0:
            torch.testing.assert_close(
                resumed_p[1], torch.full_like(resumed_p[1], -_LR)
            )
            torch.testing.assert_close(
                resumed_p[2], torch.full_like(resumed_p[2], _STEP1_ADAMW)
            )

    torch.testing.assert_close(graph_p, eager_p, rtol=0.0, atol=0.0)
    torch.testing.assert_close(resumed_p, eager_p, rtol=0.0, atol=0.0)


@pytest.mark.cuda_ci
def test_cuda_replay_follows_active_heads(
    cuda_replays: list[torch.cuda.CUDAGraph],
) -> None:
    """Every subset updates only its own weights, moments and clocks."""
    heads = 8
    params = [
        torch.nn.Parameter(torch.full(shape, float(i), device="cuda"))
        for i in range(heads)
        for shape in ((2, 2), (2,))
    ]
    control = deepcopy(params)
    opt = HybridMuonOptimizer(params)
    reference = HybridMuonOptimizer(control, use_cuda_graph=False)
    for optimizer, tensors in ((opt, params), (reference, control)):
        optimizer.bind_parameters(
            tensors, ("muon", "adam") * heads, multiple_tasks=True
        )

    for _ in range(4):
        _step(params, opt, slice(None))
        _step(control, reference, slice(None))
    joint = ref(cuda_replays[-1])
    cuda_replays.clear()

    def update(
        tensors: list[torch.nn.Parameter],
        optimizer: HybridMuonOptimizer,
        mask: int,
        data: torch.Tensor,
    ) -> None:
        optimizer.zero_grad(set_to_none=True)
        errors = [
            tensors[2 * i] @ x + tensors[2 * i + 1] - y
            for i, (x, y) in enumerate(data)
            if mask & (1 << i)
        ]
        torch.stack(errors).square().sum().backward()
        optimizer.step()

    # Each proper subset and its complement update every independent head
    # exactly once. No subset repeats, so replay must bind different owners.
    generator = torch.Generator(device="cuda").manual_seed(7)
    all_heads = (1 << heads) - 1
    for mask in range(1, 1 << (heads - 1)):
        data = torch.randn((heads, 2, 2), device="cuda", generator=generator)
        update(params, opt, mask, data)
        update(params, opt, all_heads ^ mask, data)
        update(control, reference, all_heads, data)
        torch.testing.assert_close(params, control, rtol=0, atol=0)
    assert cuda_replays
    assert joint() is None
    torch.testing.assert_close(
        opt.state_dict()["state"], reference.state_dict()["state"], rtol=0, atol=0
    )
