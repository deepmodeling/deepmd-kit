# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit and export-boundary coverage for the folded SO(2) radial head.

The SO(2) convolution's radial head stacks two projections: the
``radial_hidden_proj`` up-projection ``(C -> C_wide)`` followed by the
degree-mixer contraction ``rad_feat.flatten(1) @ mixer.weight``. On the
inference-only Triton value path the two fold into one effective weight
per degree (``weff``), so a single ``(E, (lmax+1)*C) @ ((lmax+1)*C, K)``
contraction replaces the up-projected ``(E, lmax+1, C_wide)`` surface;
the attention path reads only the ``l = 0`` rows, up-projected separately
through ``wh``. The fold rides the value path's inference level
(``DP_TRITON_INFER >= 2``), keeps the two-step math in training, and
resolves its device through the freeze-time pin so a CUDA-target export
traced on CPU still selects it.

The tests cover two boundaries. The unit layer drives the value path
directly on CPU tensors (every operator in the path falls back to an
eager reference off the CUDA fp32 path) and compares the folded head
against the same path with the fold off. The export layer runs the real
freeze entry ``_trace_and_export`` and inspects the traced FX graph: a
CUDA target must bake the folded constants (``weff`` present, the
unfolded ``mixer.weight`` absent), while a CPU target must keep the
unfolded head.
"""

from __future__ import (
    annotations,
)

import copy
from typing import (
    Any,
)

import numpy as np
import pytest
import torch

from deepmd.pt_expt.descriptor.dpa4 import (
    DescrptDPA4,
)
from deepmd.pt_expt.descriptor.dpa4_nn.so2 import (
    SO2Convolution,
)
from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
    SO2_VALUE_PATH_TRITON_AVAILABLE,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.utils import env as _env
from deepmd.pt_expt.utils.serialization import (
    _trace_and_export,
    build_synthetic_graph_inputs,
)

from ...dpa4_fixtures import (
    jitter_zero_arrays,
)

# The foldable test head: channels 48, hidden width 2 * 32 = 64 (n_focus 2
# x focus_dim 32) -- the mismatch is what creates the foldable up-projection.
# mmax 1 at lmax 2 gives degree_kernel_size (lmax+1)^2 + lmax^2 = 13.
_LMAX = 2
_MMAX = 1
_CHANNELS = 48
_N_FOCUS = 2
_FOCUS_DIM = 32
_HIDDEN = _N_FOCUS * _FOCUS_DIM
_RANK = 1
_KERNEL_COLS = sum((_LMAX - m + 1) ** 2 for m in range(_MMAX + 1)) * _RANK
# The folded effective weight: one row per degree * input channel.
_WEFF_SHAPE = ((_LMAX + 1) * _CHANNELS, _KERNEL_COLS)
# The unfolded mixer weight, absent from a folded graph.
_MIXER_SHAPE = ((_LMAX + 1) * _HIDDEN, _KERNEL_COLS)
# The l = 0 up-projection, present in both graphs.
_WH_SHAPE = (_CHANNELS, _HIDDEN)

_TOLERANCE = 1e-5

# The unit layer drives the value-path object directly, so it needs the
# optional Triton dependency: without it the factory never binds the path
# and these tests skip with a reason instead of failing.  The export layer
# keeps its own coverage -- a CPU target never binds the path and the CUDA
# target skips separately.
_REQUIRES_TRITON_VALUE_PATH = pytest.mark.skipif(
    not SO2_VALUE_PATH_TRITON_AVAILABLE,
    reason="the Triton SO(2) value path is unavailable",
)


def _set_infer_env(monkeypatch: pytest.MonkeyPatch, triton_level: str) -> None:
    """Pin every inference gate so the construction-time binding is stable."""
    monkeypatch.setenv("DP_TRITON_INFER", triton_level)
    monkeypatch.setenv("DP_CUDA_INFER", "0")
    monkeypatch.setenv("DP_CUTILE_INFER", "0")
    monkeypatch.setenv("DP_CUTE_INFER", "0")
    monkeypatch.setenv("DP_COMPILE_INFER", "0")
    monkeypatch.setenv("DP_TRITON_TRAIN", "0")
    monkeypatch.setenv("DP_CUDA_TRAIN", "0")


def _descriptor_config() -> dict[str, Any]:
    """Descriptor kwargs for a foldable head with a supported value path."""
    return {
        "ntypes": 2,
        "sel": 20,
        "rcut": 4.0,
        "env_exp": None,
        "channels": _CHANNELS,
        "focus_dim": _FOCUS_DIM,
        "n_focus": _N_FOCUS,
        "n_radial": 8,
        "lmax": _LMAX,
        "mmax": _MMAX,
        "n_blocks": 2,
        "mixing_layers": 3,
        "radial_so2_mode": "degree_channel",
        "radial_so2_rank": _RANK,
        "n_atten_head": 1,
        "random_gamma": False,
        "precision": "float32",
        "seed": 7,
    }


def _model_config() -> dict[str, Any]:
    """Full DPA4 energy-model config for the export-boundary tests."""
    descriptor = {"type": "dpa4", "seed": 1}
    descriptor.update(_descriptor_config())
    descriptor.pop("ntypes")
    return {
        "type": "dpa4",
        "type_map": ["O", "H"],
        "descriptor": descriptor,
        "fitting_net": {
            "type": "dpa4_ener",
            "neuron": [16],
            "precision": "float32",
            "seed": 1,
        },
    }


def _build_conv(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[DescrptDPA4, SO2Convolution]:
    """Build the descriptor at Triton level 2 and grab a foldable conv.

    The default ``DEVICE`` follows the box's accelerator, which would place
    the parameters on CUDA; pin it to CPU so the unit layer stays GPU-free.
    """
    _set_infer_env(monkeypatch, "2")
    monkeypatch.setattr(_env, "DEVICE", torch.device("cpu"))
    descrpt = DescrptDPA4(**_descriptor_config()).eval()
    convs = [
        module
        for module in descrpt.modules()
        if isinstance(module, SO2Convolution)
        and module.radial_hidden_proj is not None
        and module._triton_value_path is not None
    ]
    assert convs, "the test config must bind the value path on a foldable head"
    return descrpt, convs[0]


def _edge_inputs(
    conv: SO2Convolution,
    *,
    n_node: int = 64,
    n_edge: int = 512,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[torch.Tensor, Any, torch.Tensor]:
    """Build synthetic value-path operands: node features, cache, radial."""
    from deepmd.pt_expt.descriptor.dpa4_nn.wignerd import (
        WignerDCalculator,
    )

    generator = torch.Generator(device=device).manual_seed(seed)
    dim = (conv.lmax + 1) ** 2
    c_wide = conv.n_focus * conv.so2_focus_dim
    x = torch.randn(n_node, dim, c_wide, generator=generator, device=device) * 0.5
    src = torch.randint(0, n_node, (n_edge,), generator=generator, device=device)
    radial = (
        torch.randn(
            n_edge, conv.lmax + 1, conv.channels, generator=generator, device=device
        )
        * 0.3
    )
    calculator = WignerDCalculator(conv.lmax, precision="float32").to(device)
    quaternion = torch.randn(n_edge, 4, generator=generator, device=device)
    quaternion = quaternion / quaternion.norm(dim=-1, keepdim=True)
    wigner = calculator(quaternion)[0]

    class _Cache:
        """Minimal edge cache carrying only what the value path reads."""

    cache = _Cache()
    cache.src = src
    cache.dst = torch.randint(0, n_node, (n_edge,), generator=generator, device=device)
    cache.D_full = wigner
    cache.D_to_m_cache = {}
    return x, cache, radial


def _rel_err(actual: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Dimensional relative difference ``||actual - reference|| / ||reference||``."""
    return (actual - reference).norm() / reference.norm().clamp_min(1e-12)


def _drop_packed_buffers(conv: SO2Convolution) -> None:
    """Return the conv to the hook-less state with no packed radial state."""
    conv._buffers.pop("_triton_radial_weff", None)
    conv._buffers.pop("_triton_radial_wh", None)


def _graph_tensor_shapes(exported: Any) -> set[tuple[int, ...]]:
    """Collect the shapes of every tensor reachable from the exported graph.

    Parameters become placeholder nodes, traced locals and non-persistent
    buffers become ``get_attr`` constants; both carry the shape either in
    the node metadata or on the graph module attribute itself.
    """
    shapes: set[tuple[int, ...]] = set()
    graph_module = exported.graph_module
    for node in graph_module.graph.nodes:
        val = node.meta.get("val")
        if isinstance(val, torch.Tensor) and val.dim() >= 2:
            shapes.add(tuple(int(extent) for extent in val.shape))
        if node.op == "get_attr":
            target = getattr(graph_module, node.target, None)
            if isinstance(target, torch.Tensor) and target.dim() >= 2:
                shapes.add(tuple(target.shape))
    return shapes


def _exported_constants_with_shape(
    exported: Any, shape: tuple[int, ...]
) -> list[torch.Tensor]:
    """Return every baked-in state-dict tensor with this shape.

    The export lifts the folded buffers to placeholder inputs whose values
    travel in the exported program's state dict, not as ``get_attr`` nodes.
    """
    return [
        value
        for value in exported.state_dict.values()
        if isinstance(value, torch.Tensor) and tuple(value.shape) == shape
    ]


# ---------------------------------------------------------------------------
# A. Unit layer: the folded head against the two-step math (CPU tensors).
# ---------------------------------------------------------------------------


@_REQUIRES_TRITON_VALUE_PATH
def test_folded_values_match_the_two_step_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The folded head reproduces the two-step head within fp32 noise."""
    _descrpt, conv = _build_conv(monkeypatch)
    fused = conv._triton_value_path
    x, cache, radial = _edge_inputs(conv)

    # The off arm: no pin, no packed state, CPU tensors keep the fold out.
    conv._force_radial_packed = None
    _drop_packed_buffers(conv)
    out_ref, feat_ref = fused(x, cache, radial)
    assert feat_ref.shape[1] == conv.lmax + 1

    # The on arm: the export pin selects the fold on CPU tensors too.
    conv._force_radial_packed = True
    out_packed, feat_packed = fused(x, cache, radial)
    assert feat_packed.shape[1] == 1

    assert _rel_err(out_packed, out_ref) <= _TOLERANCE
    assert _rel_err(feat_packed[:, 0, :], feat_ref[:, 0, :]) <= _TOLERANCE


@_REQUIRES_TRITON_VALUE_PATH
def test_input_gradient_matches_the_two_step_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The packed weights are detached, so gradients flow through the input."""
    _descrpt, conv = _build_conv(monkeypatch)
    fused = conv._triton_value_path
    x, cache, radial = _edge_inputs(conv)

    conv._force_radial_packed = None
    _drop_packed_buffers(conv)
    rad_ref = radial.clone().requires_grad_(True)
    out_ref, feat_ref = fused(x, cache, rad_ref)
    seed_out = torch.randn_like(out_ref)
    seed_feat = torch.randn_like(feat_ref[:, 0, :])
    loss_ref = (out_ref * seed_out).sum() + (feat_ref[:, 0, :] * seed_feat).sum()
    grad_ref = torch.autograd.grad(loss_ref, rad_ref)[0]

    conv._force_radial_packed = True
    rad_packed = radial.clone().requires_grad_(True)
    out_packed, feat_packed = fused(x, cache, rad_packed)
    loss_packed = (out_packed * seed_out).sum() + (
        feat_packed[:, 0, :] * seed_feat
    ).sum()
    grad_packed = torch.autograd.grad(loss_packed, rad_packed)[0]

    assert _rel_err(grad_packed, grad_ref) <= _TOLERANCE


@_REQUIRES_TRITON_VALUE_PATH
def test_training_mode_keeps_the_two_step_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Training never folds, even when the packed buffers are registered."""
    _descrpt, conv = _build_conv(monkeypatch)
    fused = conv._triton_value_path
    fused.prepare_inference_weights()
    assert conv._triton_radial_weff is not None
    assert conv._triton_radial_wh is not None

    conv.train()
    try:
        radial = torch.randn(8, conv.lmax + 1, conv.channels)
        assert fused._radial_packed_weights(radial) is None
    finally:
        conv.eval()


@_REQUIRES_TRITON_VALUE_PATH
def test_guard_rejects_mismatched_operands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every guard condition independently keeps the unfolded head."""
    _descrpt, conv = _build_conv(monkeypatch)
    fused = conv._triton_value_path
    fused.prepare_inference_weights()
    _x, _cache, radial = _edge_inputs(conv, n_node=16, n_edge=64)

    conv._force_radial_packed = True
    # fp64 operand.
    assert fused._radial_packed_weights(radial.to(torch.float64)) is None
    # Last dimension not unit-strided: transpose a wide buffer and slice it
    # back to the head's channel count, keeping shape[-1] == C but a stride
    # of 3 on the last dimension.
    wide = torch.randn(radial.shape[0], 96, conv.lmax + 1)
    strided = wide.transpose(1, 2)[..., : conv.channels]
    assert strided.shape == radial.shape
    assert strided.stride(-1) != 1
    assert fused._radial_packed_weights(strided) is None

    # Accepted counterpart: a truncated-degree slice of a wider surface is
    # exactly what a pyramid ``l_schedule`` hands a block -- non-contiguous
    # with a unit last stride -- and stays on the folded head.
    wider = torch.randn(radial.shape[0], conv.lmax + 2, conv.channels)
    sliced = wider[:, : conv.lmax + 1, :]
    assert not sliced.is_contiguous()
    assert sliced.stride(-1) == 1
    assert fused._radial_packed_weights(sliced) is not None

    # CPU operand without the pin.
    conv._force_radial_packed = None
    assert fused._radial_packed_weights(radial) is None

    # A packed buffer with the wrong dtype (as after a foreign state write).
    conv._force_radial_packed = True
    conv._triton_radial_weff = conv._triton_radial_weff.to(torch.float64)
    assert fused._radial_packed_weights(radial) is None


@_REQUIRES_TRITON_VALUE_PATH
def test_ineligible_inputs_never_pack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Input-only guards run before the lazy pack, not after it."""
    _descrpt, conv = _build_conv(monkeypatch)
    fused = conv._triton_value_path
    _drop_packed_buffers(conv)
    radial = torch.randn(8, conv.lmax + 1, conv.channels)
    wide = torch.randn(radial.shape[0], 96, conv.lmax + 1)
    strided = wide.transpose(1, 2)[..., : conv.channels]

    packs: list[int] = []
    real_pack = type(fused)._pack_radial_weights

    def _spy_pack(path_self: Any) -> Any:
        packs.append(1)
        return real_pack(path_self)

    monkeypatch.setattr(type(fused), "_pack_radial_weights", _spy_pack)
    conv._force_radial_packed = True
    assert fused._radial_packed_weights(radial.to(torch.float64)) is None
    assert fused._radial_packed_weights(strided) is None
    conv._force_radial_packed = None
    assert fused._radial_packed_weights(radial) is None
    assert packs == []

    # The eligible hook-less call packs exactly once.
    conv._force_radial_packed = True
    assert fused._radial_packed_weights(radial) is not None
    assert len(packs) == 1


@_REQUIRES_TRITON_VALUE_PATH
def test_legacy_pt_backend_stays_unfolded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shared value path never folds the legacy PT convolution."""
    from deepmd.pt.model.descriptor.sezm_nn.so2 import (
        SO2Convolution as LegacySO2Convolution,
    )
    from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
        make_triton_value_path,
    )

    _set_infer_env(monkeypatch, "2")
    conv = (
        LegacySO2Convolution(
            lmax=_LMAX,
            mmax=_MMAX,
            channels=_CHANNELS,
            n_focus=_N_FOCUS,
            focus_dim=_FOCUS_DIM,
            mixing_layers=3,
            radial_so2_mode="degree_channel",
            radial_so2_rank=_RANK,
            n_atten_head=1,
            dtype=torch.float32,
            seed=7,
            trainable=False,
        )
        .to("cpu")
        .eval()
    )
    assert conv.radial_hidden_proj is not None
    assert not hasattr(conv, "_force_radial_packed")

    fused = make_triton_value_path(conv)
    assert fused is not None
    fused.prepare_inference_weights()
    # The prepare hook leaves no dead packed buffers on the legacy module.
    assert getattr(conv, "_triton_radial_weff", None) is None
    assert getattr(conv, "_triton_radial_wh", None) is None

    radial = torch.randn(16, conv.lmax + 1, conv.channels)
    assert fused._radial_packed_weights(radial) is None
    if torch.cuda.is_available():
        # Even a CUDA operand cannot fold: the legacy backend never opts in.
        assert fused._radial_packed_weights(radial.cuda()) is None


@_REQUIRES_TRITON_VALUE_PATH
def test_lazy_repack_follows_new_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The hook-less flow packs per call, so ``load_state_dict`` stays live."""
    _descrpt, conv = _build_conv(monkeypatch)
    fused = conv._triton_value_path
    x, cache, radial = _edge_inputs(conv)
    _drop_packed_buffers(conv)
    assert getattr(conv, "_triton_radial_weff", None) is None

    # The hook-less call folds without any prepare hook and leaves no
    # registered state behind.
    conv._force_radial_packed = True
    _out, feat_folded = fused(x, cache, radial)
    assert feat_folded.shape[1] == 1
    assert getattr(conv, "_triton_radial_weff", None) is None

    # Swap the mixer weights through ``load_state_dict``; the fold must
    # follow the new weights.
    state = copy.deepcopy(conv.state_dict())
    mixer_key = next(
        key for key in state if "radial_degree_mixer" in key and key.endswith("weight")
    )
    state[mixer_key] = state[mixer_key] + 0.5
    conv.load_state_dict(state)

    packed = fused._radial_packed_weights(radial)
    assert packed is not None
    weff, wh = packed
    proj_weight = conv.radial_hidden_proj.weight.detach()
    mixer_weight = conv.radial_degree_mixer.weight.detach()
    weff_ref = (
        torch.einsum(
            "io,loj->lij",
            proj_weight,
            mixer_weight.view(
                conv.lmax + 1, proj_weight.shape[1], mixer_weight.shape[1]
            ),
        )
        .reshape((conv.lmax + 1) * proj_weight.shape[0], mixer_weight.shape[1])
        .contiguous()
    )
    assert torch.allclose(weff, weff_ref, rtol=1e-5, atol=1e-6)
    assert torch.equal(wh, proj_weight.contiguous())

    # The folded and unfolded heads still agree on the swapped weights.
    out_folded, _ = fused(x, cache, radial)
    conv._force_radial_packed = None
    out_ref, _ = fused(x, cache, radial)
    assert _rel_err(out_folded, out_ref) <= _TOLERANCE


@_REQUIRES_TRITON_VALUE_PATH
def test_prepare_registers_nonpersistent_buffers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The prepare hook packs both weights as non-persistent buffers."""
    _descrpt, conv = _build_conv(monkeypatch)
    fused = conv._triton_value_path
    fused.prepare_inference_weights()

    weff = conv._triton_radial_weff
    wh = conv._triton_radial_wh
    assert tuple(weff.shape) == _WEFF_SHAPE
    assert tuple(wh.shape) == _WH_SHAPE
    assert "_triton_radial_weff" not in conv.state_dict()
    assert "_triton_radial_wh" not in conv.state_dict()

    # The packed product reproduces the two-step contraction exactly at the
    # weight level.
    radial = torch.randn(33, conv.lmax + 1, conv.channels)
    reference = conv.radial_hidden_proj(radial)
    kc_ref = torch.matmul(
        reference.flatten(1), conv.radial_degree_mixer.weight.detach()
    )
    assert _rel_err(torch.matmul(radial.flatten(1), weff), kc_ref) <= _TOLERANCE


# ---------------------------------------------------------------------------
# B. Export boundary: the real freeze entry decides the fold per target.
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_export_selects_the_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    """A CUDA-target export bakes the folded head into the traced graph."""
    from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
        SO2_VALUE_PATH_TRITON_AVAILABLE,
        _TritonSO2ValuePath,
    )

    if not SO2_VALUE_PATH_TRITON_AVAILABLE:
        pytest.skip("The Triton SO(2) value path is unavailable")

    _set_infer_env(monkeypatch, "2")
    monkeypatch.setattr(_env, "DEVICE", torch.device("cpu"))
    model = get_model(copy.deepcopy(_model_config())).to("cpu").eval()
    data = {"model": model.serialize()}
    data["model"] = jitter_zero_arrays(data["model"], np.random.default_rng(107))

    calls: list[bool] = []
    real_packed = _TritonSO2ValuePath._radial_packed_weights

    def _spy(conv_self: Any, radial_feat: torch.Tensor) -> Any:
        result = real_packed(conv_self, radial_feat)
        calls.append(result is not None)
        return result

    monkeypatch.setattr(_TritonSO2ValuePath, "_radial_packed_weights", _spy)
    monkeypatch.setattr(_env, "DEVICE", torch.device("cuda"))
    exported, _metadata, _json, _keys = _trace_and_export(
        data,
        lower_kind="graph",
        do_atomic_virial=True,
    )

    assert calls, "the export must consult the folded-head guard"
    assert any(calls), "the pin must select the fold at the CUDA boundary"

    shapes = _graph_tensor_shapes(exported)
    assert _WEFF_SHAPE in shapes, "the folded effective weight must be a constant"
    assert _WH_SHAPE in shapes, "the l = 0 up-projection must stay a constant"
    assert _MIXER_SHAPE not in shapes, "the unfolded mixer must not reach the graph"

    # Shape checks prove selection, not correctness: a stale or wrong
    # constant would pass them silently.  Tie the baked weights back to the
    # fold recomputed from a fresh copy of the same serialized model the
    # exporter consumed (not the pre-jitter ``model`` object).
    from deepmd.pt_expt.model.model import (
        BaseModel,
    )

    traced_copy = BaseModel.deserialize(data["model"]).eval()
    conv = next(
        module
        for module in traced_copy.modules()
        if isinstance(module, SO2Convolution)
        and module.radial_hidden_proj is not None
        and module._triton_value_path is not None
    )
    packed = conv._triton_value_path._pack_radial_weights()
    assert packed is not None, "the exported head must stay foldable"
    weff, wh = packed
    baked_weff = _exported_constants_with_shape(exported, _WEFF_SHAPE)
    baked_wh = _exported_constants_with_shape(exported, _WH_SHAPE)
    assert baked_weff and baked_wh, "the folded weights must be baked constants"
    # The freeze-time pack runs on the default accelerator while this
    # recomputation follows the test's tensors, so allow fp32 rounding
    # noise; a stale or corrupted constant is orders of magnitude off.
    assert any(
        torch.allclose(constant.cpu(), weff.cpu(), rtol=_TOLERANCE, atol=_TOLERANCE)
        for constant in baked_weff
    ), "the baked effective weight must equal the fold of the live weights"
    assert any(
        torch.allclose(constant.cpu(), wh.cpu(), rtol=_TOLERANCE, atol=_TOLERANCE)
        for constant in baked_wh
    ), "the baked l = 0 up-projection must equal the live projection"

    sample = build_synthetic_graph_inputs(
        model,
        e_max=None,
        nframes=1,
        nloc=6,
        dtype=torch.float64,
        device=torch.device("cuda"),
    )
    output = exported.module()(*sample)
    assert all(
        value is None or bool(torch.isfinite(value).all()) for value in output.values()
    )
    assert torch.max(torch.abs(output["force"])).item() > 1e-6


def test_cpu_export_keeps_the_unfolded_head(monkeypatch: pytest.MonkeyPatch) -> None:
    """A CPU-target export never binds the value path, so no fold reaches it."""
    from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
        _TritonSO2ValuePath,
    )

    _set_infer_env(monkeypatch, "2")
    monkeypatch.setattr(_env, "DEVICE", torch.device("cpu"))
    model = get_model(copy.deepcopy(_model_config())).to("cpu").eval()
    data = {"model": model.serialize()}
    data["model"] = jitter_zero_arrays(data["model"], np.random.default_rng(109))

    calls: list[bool] = []
    real_packed = _TritonSO2ValuePath._radial_packed_weights

    def _spy(conv_self: Any, radial_feat: torch.Tensor) -> Any:
        result = real_packed(conv_self, radial_feat)
        calls.append(result is not None)
        return result

    monkeypatch.setattr(_TritonSO2ValuePath, "_radial_packed_weights", _spy)
    exported, _metadata, _json, _keys = _trace_and_export(
        data,
        lower_kind="graph",
        do_atomic_virial=True,
    )

    assert not calls, "the CPU target must keep the value path out of the graph"
    shapes = _graph_tensor_shapes(exported)
    assert _MIXER_SHAPE in shapes, "the unfolded mixer weight must stay a constant"
    assert _WEFF_SHAPE not in shapes, "the folded weight must not reach the graph"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_export_fold_matches_unfolded_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Toggling only the fold leaves energy, force and virial unchanged.

    Selection asserts cannot establish numerical parity: two exports of the
    same serialized model, one natural and one with the exporter's pin
    dropped, must agree on every physical output within fp32 summation
    noise.
    """
    from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
        SO2_VALUE_PATH_TRITON_AVAILABLE,
    )

    if not SO2_VALUE_PATH_TRITON_AVAILABLE:
        pytest.skip("The Triton SO(2) value path is unavailable")

    _set_infer_env(monkeypatch, "2")
    monkeypatch.setattr(_env, "DEVICE", torch.device("cpu"))
    model = get_model(copy.deepcopy(_model_config())).to("cpu").eval()
    data = {"model": model.serialize()}
    data["model"] = jitter_zero_arrays(data["model"], np.random.default_rng(113))

    monkeypatch.setattr(_env, "DEVICE", torch.device("cuda"))
    folded = _trace_and_export(
        data,
        lower_kind="graph",
        do_atomic_virial=True,
    )[0]

    original_setattr = SO2Convolution.__setattr__

    def _drop_pin(module_self: Any, name: str, value: Any) -> Any:
        if name == "_force_radial_packed" and value is True:
            value = None
        return original_setattr(module_self, name, value)

    monkeypatch.setattr(SO2Convolution, "__setattr__", _drop_pin)
    unfolded = _trace_and_export(
        data,
        lower_kind="graph",
        do_atomic_virial=True,
    )[0]

    sample = build_synthetic_graph_inputs(
        model,
        e_max=None,
        nframes=1,
        nloc=6,
        dtype=torch.float64,
        device=torch.device("cuda"),
    )
    out_folded = folded.module()(*sample)
    out_unfolded = unfolded.module()(*sample)

    for key in ("energy", "force", "virial", "atom_energy", "atom_virial"):
        reference = out_unfolded[key]
        candidate = out_folded[key]
        assert reference is not None and candidate is not None, key
        scale = reference.double().abs().max().clamp_min(1e-12)
        assert torch.allclose(
            candidate.double(),
            reference.double(),
            rtol=1e-4,
            atol=(1e-4 * scale).item(),
        ), f"folded and unfolded exports disagree on {key}"
