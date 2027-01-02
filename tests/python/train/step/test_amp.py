# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training precision schedules, optimizer clocks and descriptor boundaries."""

from __future__ import (
    annotations,
)

from contextlib import (
    closing,
    contextmanager,
)
from copy import (
    deepcopy,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import pytest
import torch

from deepmd import (
    execution,
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.execution.runtime.precision import (
    ValidationPolicy,
    hvp_scope,
    validation_policy,
)
from deepmd.tensors.dtypes import (
    interface_dtype,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.progress.sampling import (
    preserve_training_data_progress,
)
from deepmd.train.schedule.precision import (
    TrainingAmpPolicy,
)
from deepmd.train.session import (
    loop,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.data.paths import (
    WATER_TRAIN,
)
from tests.cases.model_inputs.dpa4c import (
    water_model,
)
from tests.cases.model_inputs.se_a import (
    se_a_water_model,
)
from tests.cases.training.config import (
    _make_config,
)
from tests.cases.training.multitask import (
    _descriptor_se_e2_a,
    _make_multitask_config,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )
    from pathlib import (
        Path,
    )

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA AMP training")


def test_trainer_amp_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    """Direct construction rejects unsupported precision before model statistics."""
    cfg = {"model": {}, "training": {"enable_amp": "bf16"}}

    target = torch.device("cuda:1")
    current = 0

    @contextmanager
    def select(device: torch.device) -> Iterator[None]:
        nonlocal current
        assert device == target and device.index is not None
        previous, current = current, device.index
        try:
            yield
        finally:
            current = previous

    def capability(device: torch.device) -> tuple[int, int]:
        assert device == target and current == target.index
        return compute_capability

    compute_capability = (7, 5)
    monkeypatch.setattr(loop, "default_device", lambda: target)
    monkeypatch.setattr(torch.version, "cuda", "12.0")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
    monkeypatch.setattr(torch.cuda, "device", select)
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    with pytest.raises(ValueError, match="fp16"):
        Trainer(cfg)
    assert current == 0
    compute_capability = (6, 0)
    with pytest.raises(ValueError, match="Disable") as exc:
        Trainer(cfg)
    assert "fp16" not in str(exc.value)
    cfg["training"]["enable_amp"] = "fp16"
    with pytest.raises(ValueError, match=r"7\.0"):
        Trainer(cfg)
    assert current == 0


@pytest.mark.parametrize(
    "backend", ["cpu", pytest.param("cuda", marks=(_CUDA, pytest.mark.cuda_ci))]
)
def test_precision_scope(monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    """Training precision follows the schedule and leaves evaluation independent."""
    from torch.utils._python_dispatch import (
        TorchDispatchMode,
    )

    device = torch.device("cuda")
    if backend == "cpu":
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 0))
    elif torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("BF16 requires compute capability 8.0")
    monkeypatch.setenv("DP_AMP_INFER", "1")
    model = build(water_model()).to(backend).eval()
    descriptor = model.get_descriptor()
    frames = AtomicFrames(
        torch.tensor(
            [[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
            dtype=interface_dtype(torch),
            device=backend,
        ),
        torch.tensor([[0, 1]], device=backend),
        pbc=False,
    )
    target = execution.Target(frames.positions.device)
    observed = []
    edge_features = type(descriptor).build_edge_features

    class MatrixProducts(TorchDispatchMode):
        def __init__(self) -> None:
            super().__init__()
            self.dtypes: set[torch.dtype] = set()

        def __torch_dispatch__(
            self, func: Any, types: Any, args: tuple = (), kwargs: dict | None = None
        ) -> Any:
            result = func(*args, **(kwargs or {}))
            if func is torch.ops.aten.mm.default:
                self.dtypes.add(result.dtype)
            return result

    # The session owns a separate module tree. Observe the edge calculation
    # on both trees without changing the graph implementation chosen at bind.
    def record(*args: Any, **kwargs: Any) -> Any:
        dtype = kwargs["dtype"]
        observed.append(dtype)
        with MatrixProducts() as products:
            result = edge_features(*args, **kwargs)
        expected = dtype if backend == "cuda" and dtype is not None else torch.float32
        assert products.dtypes == {expected}
        return result

    monkeypatch.setattr(type(descriptor), "build_edge_features", record)
    request = execution.Request(outputs=("atom_energy",))
    with validation_policy(ValidationPolicy(False, "highest", False)):
        validation = execution.bind(model, request, target)
    with infer.open_session(model, device=backend) as session:
        monkeypatch.setenv("DP_AMP_INFER", "invalid")
        predict = session.prepare(outputs=request.outputs)
        validation(frames)
        predict(frames)
        validation(frames)
        with hvp_scope("exact"):
            predict(frames)
        assert observed == [None, torch.bfloat16, None, None]

    monkeypatch.delenv("DP_AMP_INFER")
    training = execution.bind(
        model.train(),
        execution.Request(outputs=request.outputs, parameter_gradients=request.outputs),
        target,
    )

    def training_precision() -> torch.dtype | None:
        observed.clear()
        energy = training(frames)["atom_energy"].sum()
        weight = descriptor.radial_embedding.layers[0].w
        (gradient,) = torch.autograd.grad(energy, weight)
        assert gradient.isfinite().all() and gradient.any()
        (dtype,) = observed
        return dtype

    assert training_precision() is None
    with TrainingAmpPolicy("bf16", device).applied():
        assert training_precision() is torch.bfloat16
    policy = TrainingAmpPolicy("fp16:0.5", device)
    policy.bind_steps(2)
    with policy.applied():
        assert training_precision() is torch.float16
        with TrainingAmpPolicy(None, device).applied():
            assert training_precision() is None
        assert training_precision() is torch.float16
        with hvp_scope("exact"):
            assert training_precision() is None
    policy.set_step(1)
    with policy.applied():
        assert training_precision() is None
    assert training_precision() is None
    with pytest.warns(UserWarning, match="requires CUDA") as warnings:
        cpu = TrainingAmpPolicy("bf16", torch.device("cpu"))
        cpu.bind_steps(2)
        for step in range(2):
            cpu.set_step(step)
            with cpu.applied():
                assert training_precision() is None
    assert len(warnings) == 1


@pytest.mark.cuda_ci
@_CUDA
def test_fp16_loss_scale_range() -> None:
    """Backing off at the minimum scale fails before an optimizer step."""
    if torch.cuda.get_device_capability()[0] < 7:
        pytest.skip("FP16 requires compute capability 7.0")
    policy = TrainingAmpPolicy("fp16", torch.device("cuda"))
    policy.bind_steps(1)
    policy.set_step(0)
    scaler = policy.scaler
    assert scaler is not None
    tiny = torch.finfo(torch.float32).tiny
    state = scaler.state_dict()
    policy.restore({**state, "scale": tiny})
    with pytest.raises(FloatingPointError, match="loss scale"):
        policy.restore({**state, "scale": tiny / 2})
    assert scaler.get_scale() == tiny

    x = torch.zeros((), device="cuda", requires_grad=True)
    scaler.scale(x).backward()
    x.grad.fill_(5.0)
    with pytest.raises(FloatingPointError, match="after FP16 unscaling"):
        scaler.unscale_gradients_([x])
    x.grad.fill_(float("inf"))
    assert scaler.record_overflow(scaler.unscale_gradients_([x]))
    with pytest.raises(FloatingPointError, match="loss scale"):
        scaler.finish_update()


@pytest.mark.cuda_ci
@_CUDA
def test_fp16_scale_saturation() -> None:
    """A saturated scale stays at the ceiling on success and backs off on overflow."""
    if torch.cuda.get_device_capability()[0] < 7:
        pytest.skip("FP16 requires compute capability 7.0")
    policy = TrainingAmpPolicy("fp16", torch.device("cuda"))
    policy.bind_steps(4)
    policy.set_step(0)
    scaler = policy.scaler
    assert scaler is not None
    state = {**scaler.state_dict(), "scale": 2.0**122, "growth_interval": 1}
    policy.restore(state)
    ceiling = scaler.get_scale()
    assert ceiling == 2.0**20 and state["scale"] == 2.0**122
    x = torch.zeros((), device="cuda", requires_grad=True)
    for finite in (False, True, True, False):
        x.grad = None
        scaler.scale(x * (1.0 if finite else float("inf"))).backward()
        scaler.record_overflow(scaler.unscale_gradients_([x]))
        applied = scaler.finish_update()
        if finite:
            assert x.grad.item() == 1.0
        assert applied is finite
        assert scaler.get_scale() == (ceiling if finite else ceiling / 2)


@pytest.mark.cuda_ci
@_CUDA
def test_fp16_frozen_task_preserves_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A frozen readout and shared backbone leave the other task untouched."""
    monkeypatch.chdir(tmp_path)
    config = _make_multitask_config(_descriptor_se_e2_a)
    config["model"]["shared_dict"]["my_descriptor"]["trainable"] = False
    config["model"]["model_dict"]["model_1"]["fitting_net"]["trainable"] = False
    config["training"].update(enable_amp="fp16", disp_training=False)
    with closing(Trainer(*resolve_training(config))) as trainer:
        trainer.on_train_begin()
        scaler = trainer.training_amp.scaler
        before = scaler.state_dict()
        result = trainer.train_step(trainer.tasks["model_1"], 0)
        assert not result.step_applied
        assert trainer.clock.updates_applied == 0
        assert not trainer.optimizer.state
        assert scaler.state_dict() == before


@pytest.mark.cuda_ci
@_CUDA
@pytest.mark.usefixtures("deterministic_reductions")
@pytest.mark.parametrize("optimizer", ["AdamW", "HybridMuon"])
def test_fp16_skip_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, optimizer: str
) -> None:
    """An overflow consumes a batch while preserving weights, EMA and learning rate."""
    if torch.cuda.get_device_capability()[0] < 7:
        pytest.skip("FP16 requires compute capability 7.0")
    monkeypatch.chdir(tmp_path)
    cfg = _make_config(WATER_TRAIN, numb_steps=4, model=se_a_water_model())
    cfg["training"].pop("validation_data")
    for name in ("descriptor", "fitting_net"):
        cfg["model"][name]["precision"] = "float32"
    cfg["training"].update(
        enable_amp="fp16:0.75",
        enable_tf32=True,
        enable_ema=True,
        gradient_max_norm=2.0,
        disp_avg=True,
    )
    cfg["optimizer"] = {"type": optimizer}
    for bound in ("start", "limit"):
        cfg["loss"].update({f"{bound}_pref_e": 0.001, f"{bound}_pref_f": 0.001})
    cfg = resolve_training(cfg)[0]
    trainer = Trainer(deepcopy(cfg))
    trainer.on_train_begin()
    task = trainer.tasks["Default"]
    model = task.model

    def observe(part: torch.nn.Module) -> list[bool]:
        events = []
        forward = part.call_graph

        def measured(*args: Any, **kwargs: Any) -> Any:
            events.append(torch.is_autocast_enabled("cuda"))
            return forward(*args, **kwargs)

        monkeypatch.setattr(part, "call_graph", measured)
        return events

    descriptor_modes = observe(model.atomic_model.descriptor)
    fitting_modes = observe(model.atomic_model.fitting_net)
    saved = {p: p.detach().clone() for p in model.parameters() if p.requires_grad}
    with preserve_training_data_progress({task.key: task.training_data}):
        first, second = (trainer.next_batch().inputs["coord"] for _ in range(2))
    assert not torch.equal(first, second)
    batches = []

    def record(module: torch.nn.Module, args: tuple, kwargs: dict[str, Any]) -> None:
        batches.append(kwargs["coord"].detach().clone())

    trainer.wrapper.register_forward_pre_hook(record, with_kwargs=True)

    def overflow(grad: torch.Tensor) -> torch.Tensor:
        return torch.full_like(grad, float("inf"))

    shadow = {k: t.clone() for k, t in trainer.model_ema.shadow_params.items()}
    scale = trainer.training_amp.scaler.get_scale()
    with next(iter(saved)).register_hook(overflow):
        skipped = trainer.train_step(task, 0)
        assert not skipped.step_applied and skipped.train_results is None
    assert descriptor_modes and all(descriptor_modes)
    assert fitting_modes and not any(fitting_modes)
    assert trainer.clock.updates_applied == 0
    assert trainer.training_amp.scaler.get_scale() < scale
    for param, initial in saved.items():
        torch.testing.assert_close(param, initial, atol=0, rtol=0)
    assert not trainer.optimizer.state
    torch.testing.assert_close(trainer.model_ema.shadow_params, shadow, atol=0, rtol=0)
    trainer.save_checkpoint(1)
    path = tmp_path / "model.ckpt-1.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert state["scheduler_step"] == 0
    assert not state["optimizer"]["state"]
    source = TrainingSource.load(restart_model=str(path))
    resumed = Trainer(*resolve_training(deepcopy(cfg), source))
    assert resumed.training_amp.scaler.state_dict() == state["grad_scaler"]
    assert resumed.learning_rate == trainer.learning_rate
    resumed.on_train_begin()
    resumed.wrapper.register_forward_pre_hook(record, with_kwargs=True)
    for run in (trainer, resumed):
        assert run.train_step(run.tasks["Default"], 1).step_applied
        assert run.clock.updates_applied == 1
    torch.testing.assert_close(batches, [first, second, second], rtol=0, atol=0)
    assert any(not torch.equal(p, initial) for p, initial in saved.items())

    def check_update() -> None:
        expected = trainer.optimizer.state_dict()
        actual = resumed.optimizer.state_dict()
        assert actual["param_groups"] == expected["param_groups"]
        torch.testing.assert_close(actual["state"], expected["state"], rtol=0, atol=0)
        torch.testing.assert_close(
            trainer.model_ema.shadow_params,
            resumed.model_ema.shadow_params,
            rtol=0,
            atol=0,
        )
        for a, b in zip(
            trainer.wrapper.parameters(), resumed.wrapper.parameters(), strict=True
        ):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    check_update()
    # The second overflow must preserve nonzero moments and distinct shadows.
    assert any(
        not torch.equal(param, trainer.model_ema.shadow_params[name])
        for name, param in model.named_parameters()
    )
    assert any(
        value.count_nonzero()
        for slot in trainer.optimizer.state.values()
        for key, value in slot.items()
        if key in ("exp_avg", "exp_avg_sq", "momentum_buffer")
    )
    scale = resumed.training_amp.scaler.get_scale()
    parameter = next(p for p in resumed.wrapper.parameters() if p.requires_grad)
    with parameter.register_hook(overflow):
        skipped = resumed.train_step(resumed.tasks["Default"], 2)
    assert not skipped.step_applied and skipped.train_results is None
    assert resumed.training_amp.scaler.get_scale() < scale
    assert resumed.clock.updates_applied == 1
    check_update()
    assert resumed.train_step(resumed.tasks["Default"], 3).step_applied
    assert resumed.training_amp.scaler is None
    assert resumed.clock.updates_applied == 2
    resumed.save_checkpoint(4)
    tuned = torch.load(
        tmp_path / "model.ckpt-4.pt", map_location="cpu", weights_only=True
    )
    assert tuned["grad_scaler"] is None and tuned["scheduler_step"] == 2
    resumed.close()

    # The scaled gradient fits in FP32, but its unscaled value does not.
    # Combining unscaling and clipping would silently hide the overflow.
    state = trainer.training_amp.scaler.state_dict() | {"scale": 0.5}
    trainer.training_amp.restore(state)
    with (
        next(iter(saved)).register_hook(lambda g: torch.full_like(g, 2e38)),
        pytest.raises(FloatingPointError, match="after FP16 unscaling"),
    ):
        trainer.train_step(task, 2)
    assert trainer.clock.updates_applied == 1
    assert trainer.training_amp.scaler.state_dict() == state
    trainer.close()


@pytest.mark.cuda_ci
@_CUDA
def test_full_precision_spin_under_fp16_schedule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spin-conditioned features skip autocast and keep the loss scale unchanged."""
    from tests.cases.model_inputs.dpa4c import (
        native_spin_config,
    )
    from tests.cases.training.config import (
        native_spin_training_config,
    )

    monkeypatch.chdir(tmp_path)
    config = native_spin_training_config()
    config["model"] = native_spin_config()
    for name in ("descriptor", "fitting_net"):
        config["model"][name]["precision"] = "float32"
    config["training"].update(enable_amp="fp16", disp_training=False)
    with closing(Trainer(*resolve_training(config))) as trainer:
        trainer.on_train_begin()
        task = trainer.tasks["Default"]
        scaler = trainer.training_amp.scaler
        initial = scaler.state_dict()
        assert trainer.train_step(task, 0).step_applied
        assert scaler.state_dict() == initial

        def overflow(grad: torch.Tensor) -> torch.Tensor:
            return torch.full_like(grad, float("inf"))

        parameter = next(p for p in trainer.wrapper.parameters() if p.grad is not None)
        with parameter.register_hook(overflow), pytest.raises(FloatingPointError):
            trainer.train_step(task, 1)
        assert scaler.state_dict() == initial
