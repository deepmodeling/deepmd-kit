# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
    ClassVar,
)

import torch

from deepmd.dpmodel.common import (
    get_xp_precision,
)
from deepmd.dpmodel.descriptor.dpa4 import DescrptDPA4 as DescrptDPA4DP
from deepmd.dpmodel.descriptor.dpa4_nn.activation import SwiGLU as SwiGLUDP
from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import GridProduct as GridProductDP
from deepmd.dpmodel.descriptor.dpa4_nn.radial import (
    C3CutoffEnvelope as C3CutoffEnvelopeDP,
)
from deepmd.dpmodel.utils.expert_linear import (
    MAP_EXPERT_ATTRS,
)
from deepmd.pt_expt.common import (
    promote_trainable_tree,
    register_dpmodel_mapping,
    torch_module,
)
from deepmd.pt_expt.descriptor.base_descriptor import (
    BaseDescriptor,
)
from deepmd.pt_expt.kernels.utils import (
    cuda_infer_level,
    hvp_method,
    use_amp_infer,
)
from deepmd.pt_expt.utils.amp import (
    resolve_amp_mode,
    supports_block_kernels,
)
from deepmd.pt_expt.utils.aoti import (
    CUDAFreezeProfile,
)
from deepmd.pt_expt.utils.expert_route import (  # noqa: F401
    ConditionRouter,
)
from deepmd.pt_expt.utils.update_sel import (
    UpdateSel,
)


@torch_module
class SwiGLU(SwiGLUDP):
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.call(*args, **kwargs)


# SwiGLU is parameter-free (no serialize); rebuild fresh.
register_dpmodel_mapping(SwiGLUDP, lambda v: SwiGLU())


@torch_module
class C3CutoffEnvelope(C3CutoffEnvelopeDP):
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.call(*args, **kwargs)


# C3CutoffEnvelope carries only scalar configuration (cutoff radius and
# polynomial exponent) and holds no trainable arrays, so it implements no
# serialize()/deserialize() that the generic auto-wrap path relies on; rebuild
# it directly from the stored constructor arguments (``p`` is the exponent).
register_dpmodel_mapping(
    C3CutoffEnvelopeDP,
    lambda v: C3CutoffEnvelope(v.rcut, v.p, precision=v.precision),
)


@torch_module
class GridProduct(GridProductDP):
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.call(*args, **kwargs)


# GridProduct is a parameter-free quadratic grid product with no constructor
# arguments and no serialize()/deserialize(); rebuild a fresh instance.
register_dpmodel_mapping(GridProductDP, lambda v: GridProduct())


# ---------------------------------------------------------------------------
# Trainable-weight promotion
#
# ``dpmodel_setattr`` registers every numpy attribute as a torch *buffer*, so
# the auto-wrapped dpa4_nn sub-modules would otherwise expose their trainable
# weights as non-trainable buffers (no autograd, invisible to the optimizer).
# The table below lists, per dpmodel class name, the attributes that are
# ``torch.nn.Parameter`` in the reference pt SeZM implementation
# (deepmd/pt/model/descriptor/sezm_nn).  ``promote_trainable_tree`` walks the
# fully-built module tree and re-registers those buffers as Parameters.
#
# Constant float buffers (e.g. ``balance_weight``, ``rotate_inv_rescale_full``,
# ``mean``/``stddev``) are intentionally NOT listed: they are buffers in pt
# too.  Lists of weights (e.g. ``SO2Linear.weight_m``) are already converted
# to trainable ``ParameterList`` by ``_try_convert_list``.
# ---------------------------------------------------------------------------
# Element increments and routed experts of an expert map.
_EXPERT_ATTRS = MAP_EXPERT_ATTRS
_TRAINABLE_ATTRS: dict[str, tuple[str, ...]] = {
    # dpa4_nn.norm
    "RMSNorm": ("adam_scale",),
    "EquivariantRMSNorm": ("adam_scale", "bias"),
    "ReducedEquivariantRMSNorm": ("adam_scale", "bias0"),
    "ScalarRMSNorm": ("adam_scale",),
    # dpa4_nn.radial
    "RadialBasis": ("adam_freqs",),
    # dpa4_nn.so3
    "SO3Linear": ("weight", "bias"),
    "ExpertSO3Linear": ("weight", "bias", *_EXPERT_ATTRS),
    "FocusLinear": ("weight", "bias"),
    "ExpertFocusLinear": ("weight", "bias", *_EXPERT_ATTRS),
    "ChannelLinear": ("weight", "bias"),
    "ExpertChannelLinear": ("weight", "bias", *_EXPERT_ATTRS),
    # dpa4_nn.so2
    "SO2Linear": ("weight_m0", "bias0"),
    "DynamicRadialDegreeMixer": ("weight", "channel_basis"),
    "SO2Convolution": (
        "adamw_attn_logit_w",
        "adamw_attn_z_bias_raw",
        "adamw_attn_gate_w",
        "adamw_focus_compete_w",
        "focus_compete_bias",
    ),
    # dpa4_nn.embedding
    "SeZMTypeEmbedding": ("adam_type_embedding",),
    "ElementPrior": ("adamw_element_prior",),
    # dpa4_nn.attn_res
    "DepthAttnRes": ("adamw_pseudo_query",),
    # dpa4_nn.grid_net (residual_scale is None when disabled; promote_buffers
    # skips the missing buffer, so listing both concrete subclasses is safe)
    "S2GridNet": ("residual_scale",),
    "SO3GridNet": ("residual_scale",),
    # dpa4_nn.grid_net frame mixing, built only by ``mode="cross"`` grid nets.
    # Unlike the surrounding projections these are plain numpy arrays rather
    # than NativeLayer objects, so they need an explicit entry here.
    "FrameExpand": ("weight",),
    "FrameContract": ("weight",),
    # descriptor-level FiLM strengths and the task embedding of the router
    "DescrptDPA4": (
        "film_scale_strength_log",
        "film_shift_strength_log",
        "adam_task_embedding",
    ),
}


@BaseDescriptor.register("SeZM")
@BaseDescriptor.register("sezm")
@BaseDescriptor.register("DPA4")
@BaseDescriptor.register("dpa4")
@torch_module
class DescrptDPA4(DescrptDPA4DP):
    manages_amp: ClassVar[bool] = True
    _kernel_policy = staticmethod(supports_block_kernels)
    _update_sel_cls = UpdateSel

    def _use_fused_edge_geometry(self, edge_vec: torch.Tensor) -> bool:
        """Select the eager tensor device or the pinned deployment target."""
        if self._force_fused_geometry is None:
            return edge_vec.is_cuda
        return self._force_fused_geometry

    @torch.autocast("cpu", enabled=False)
    def prepare_cuda_freeze(self) -> CUDAFreezeProfile:
        """Prepare immutable FFN, grid projection, element prior and SO(2) weights.

        The composition of the FFN branch projections is exact for every
        precision and frame order, so it precedes the float32 ``kmax = 0``
        restriction of the remaining preparations.
        """
        from deepmd.dpmodel.descriptor.dpa4_nn.embedding import (
            SeZMTypeEmbedding,
        )
        from deepmd.dpmodel.descriptor.dpa4_nn.ffn import (
            EquivariantFFN,
        )
        from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import (
            BaseGridNet,
        )
        from deepmd.pt_expt.descriptor.dpa4_nn.grid_net import (
            prepare_sphere_grid,
        )

        for module in self.modules():
            if isinstance(module, EquivariantFFN):
                module.prepare_inference_weights()
        # The element prior is a constant per type: composing it into the type
        # tables once is exact and removes the projection from every step. The
        # fold precedes the precision gate below, because it applies to every
        # precision.
        for module in self.modules():
            if isinstance(module, SeZMTypeEmbedding):
                module.fold_element_prior()
        if (
            self.kmax != 0
            or get_xp_precision(torch, self.precision) != torch.float32
            or self.use_amp_infer
        ):
            return CUDAFreezeProfile()
        from deepmd.pt_expt.kernels.utils import (
            triton_infer_level,
        )

        if self._cuda_infer_level >= 2 or triton_infer_level() >= 2:
            for block in self.blocks:
                convolution = block.so2_conv._cuda_conv_fn
                if convolution is not None:
                    convolution.prepare_inference_weights()
        for module in self.modules():
            if isinstance(module, BaseGridNet):
                prepare_sphere_grid(module)

        # The local m=0,+1,-1 stream contains (3L+1) channels per focus
        # feature. At 2048 or more floats per edge, early realization reduces
        # overlapping buffer lifetimes in the coordinate adjoint.
        focus_width = self.focus_dim or self.channels
        edge_width = (3 * self.lmax + 1) * self.n_focus * focus_width
        return CUDAFreezeProfile(
            sample_atoms=127,
            realize_opcount_threshold=0 if edge_width >= 2048 else 30,
            autotune_gemm=True,
        )

    def adam_route_patterns(self) -> list[str]:
        """Route sparse radial, spin, frame-condition and task projections to AdamW."""
        charge_spin = (
            ["charge_spin_embedding.mix_layer."] if self.add_chg_spin_ebd else []
        )
        return [
            "radial_embedding.net.0.",
            "env_seed_embedding.rbf_proj_layer1.",
            *charge_spin,
            *(
                ["env_seed_embedding.spin_output_proj."]
                if self.use_spin is not None
                else []
            ),
            *(
                ["spin_embedding.mag_layer2.", "spin_embedding.pair_layer."]
                if self.spin_embedding is not None
                else []
            ),
            *super().adam_route_patterns(),
        ]

    def __init__(
        self, ntypes: int, sel: list[int] | int = 256, *args: Any, **kwargs: Any
    ) -> None:
        super().__init__(ntypes, sel, *args, **kwargs)
        # The fused inference paths of the value and attention streams consume
        # only the three structural rows of each Wigner degree block, so a block
        # that binds a packed-run provider never needs the dense pair and the
        # descriptor skips building it.
        self._wigner_free_conv = bool(self.blocks) and all(
            getattr(block.so2_conv, "_inference_runs", None) is not None
            for block in self.blocks
        )
        self._has_packed_training = bool(self.blocks) and all(
            getattr(block.so2_conv, "_cuda_value_train", None) is not None
            and block.so2_conv._flash_atten_fn is not None
            and block.so2_conv._flash_atten_trains
            for block in self.blocks
        )

        # The envelope and the radial basis are both functions of the pair
        # distance and are cheap enough that the compiler inlines them into
        # every consumer and re-evaluates them there. Behind an operator
        # boundary the chain runs once per step.
        self._cuda_infer_level = cuda_infer_level()
        self._force_fused_geometry: bool | None = None
        self._bind_radial_kernel()
        self._cuda_wigner_fn = None
        if self._cuda_infer_level >= 1:
            from deepmd.pt_expt.kernels.cuda.dpa4.wigner_dense import (
                make_cuda_wigner_dense,
            )

            # The dense Wigner pair otherwise costs five full-size passes
            # over the (E, D, D) tensors; the fused build pays only the
            # output writes.
            self._cuda_wigner_fn = make_cuda_wigner_dense(
                self.mp_init_lmax,
                get_xp_precision(torch, self.compute_precision),
            )

        # Persisted graph-routing knob (first-class training configuration):
        # ``disable_graph_lower()`` used to flip only the plain dpmodel bool,
        # which a Trainer checkpoint restart silently reset (the fresh model
        # is rebuilt from config before ``load_state_dict``, and neither the
        # state-dict keys nor ``_extra_state.model_params`` carried the
        # choice) -- on a binding-sel system that switched the training
        # equation and gradients without warning.  A persistent buffer rides
        # every pt_expt state_dict, so save/restart round-trips it.
        torch.nn.Module.register_buffer(
            self,
            "graph_lower_disabled",
            torch.zeros((), dtype=torch.bool, device="cpu"),
        )
        # Persisted descriptor version, for the same reason: pt_expt rebuilds
        # the module from config before loading, so without a buffer every
        # checkpoint would come back claiming the semantics of the running
        # code and silently skip ``_migrate_version``.
        torch.nn.Module.register_buffer(
            self,
            "version_tensor",
            torch.tensor(self.version, dtype=torch.float64, device="cpu"),
        )
        self.use_amp_infer = use_amp_infer()
        promote_trainable_tree(self, _TRAINABLE_ATTRS)

    def _bind_radial_kernel(self) -> None:
        """
        Bind the fused radial operator to the current envelope and basis modules.

        The operator reads the basis frequencies from the module it is bound to,
        so it is bound again whenever loading variables replaces that module.
        """
        self._cuda_radial_fn = None
        if self._cuda_infer_level >= 1:
            from deepmd.pt_expt.kernels.cuda.dpa4.edge_radial import (
                make_cuda_edge_radial,
            )

            self._cuda_radial_fn = make_cuda_edge_radial(
                self.edge_envelope, self.radial_basis
            )

    def _load_variables(self, variables: dict[str, Any]) -> None:
        """Load variables and bind the fused radial operator to the loaded basis."""
        super()._load_variables(variables)
        self._bind_radial_kernel()

    def share_params(self, *args: Any, **kwargs: Any) -> None:
        """Share the parameters of a base descriptor and bind the fused radial operator to the shared basis.

        Merging the statistics writes the initial null masses of the shared
        blocks, which are parameters, so the sharing runs without autograd.
        """
        with torch.no_grad():
            super().share_params(*args, **kwargs)
        self._bind_radial_kernel()

    @property
    def _packed_wigner_train(self) -> bool:
        """Follow the device of the rotation table when a model moves between devices."""
        return (
            self._has_packed_training
            and supports_block_kernels(self.training)
            and self.blocks[0].so2_conv._cuda_run_coeff.is_cuda
        )

    def _shared_wigner_runs(self, edge_cache: Any, lmax: int) -> torch.Tensor | None:
        """
        Zonal coupling taken from the packed runs the convolution already builds.

        The active provider -- the fused CUDA convolution, or the packed runs
        the Triton value path reads instead of the dense pair -- stages a
        packed block-diagonal Wigner run per edge whose degree-``l`` ``m = 0``
        row occupies entries ``l ** 2`` to ``(l + 1) ** 2``. That is the same
        quantity as ``Dt_full[:, row(l, m), col(l, 0)]``, so degrees ``1..lmax``
        are one contiguous slice and the rotation algebra runs once per step
        instead of twice. The runs are cached on the edge cache, so whichever
        consumer comes first pays for them.

        Parameters
        ----------
        edge_cache : EdgeCache
            The step's edge feature cache.
        lmax : int
            Highest degree the coupling must cover.

        Returns
        -------
        torch.Tensor or None
            Coupling with shape ``(E, (lmax + 1) ** 2 - 1)``, or ``None`` when
            no convolution supplies runs of at least this degree.
        """
        if edge_cache.csr_cache is None:
            return None
        if self.training:
            if not self._packed_wigner_train:
                return None
            fused = self.blocks[self._widest_block_index].so2_conv._cuda_value_train
        else:
            if not self._wigner_free_conv or not supports_block_kernels(self.training):
                return None
            fused = self.blocks[self._widest_block_index].so2_conv._inference_runs
        if fused is None or lmax > self.lmax:
            return None
        return fused.edge_runs(edge_cache)[:, 1 : (lmax + 1) ** 2]

    @classmethod
    def deserialize(cls, data: dict) -> "DescrptDPA4":
        # deserialize assigns numpy arrays after __init__, which demotes
        # promoted Parameters back to buffers; re-promote at the end.
        obj = super().deserialize(data)
        # The buffer carries the version of the restored variables, not the
        # version the fresh construction started from.
        obj.version_tensor.fill_(obj.version)
        return promote_trainable_tree(obj, _TRAINABLE_ATTRS)

    def compute_input_stats(self, merged: Any, path: Any | None = None) -> None:
        """Measure the density statistics without recording an autograd graph."""
        with torch.no_grad():
            super().compute_input_stats(merged, path)

    def _rotation_angles(self, edge_vec: torch.Tensor) -> torch.Tensor | None:
        """Keep the local frame fixed across displaced force evaluations."""
        if hvp_method() is not None:
            return edge_vec.new_zeros(edge_vec.shape[0])
        return None

    def _in_training_mode(self) -> bool:
        """Torch runtime hook for the training-only random local-Z roll.

        Overrides the dpmodel default (``False``) with the torch module's
        ``training`` flag, restoring pt's ``random_gamma=self.random_gamma
        and self.training`` semantics: train-mode forwards draw a fresh
        gamma per call, eval/export forwards fix gamma (the export path calls
        ``model.eval()`` before tracing).
        """
        return bool(self.training)

    def disable_graph_lower(self) -> None:
        """Persisted variant of the dpmodel escape hatch (see base class).

        The buffer (and the routing bool) are PER-TASK state: multi-task
        ``share_params`` shares network submodules, not this buffer, so
        disabling the graph lower on one task branch does not propagate to
        branches sharing the same descriptor weights -- each branch owns
        its routing decision.
        """
        super().disable_graph_lower()
        self.graph_lower_disabled.fill_(True)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        # Checkpoints written before the knob was persisted lack the buffer;
        # default to the fresh module's value (graph enabled) instead of failing
        # strict loading.
        key = prefix + "graph_lower_disabled"
        if key not in state_dict:
            state_dict[key] = self.graph_lower_disabled.detach().clone()
        else:
            # Re-sync the dpmodel-side routing bool from the RESTORED value
            # here, at load time, where the incoming tensor is real.  The
            # routing predicate itself must stay a plain python bool:
            # ``uses_graph_lower()`` runs inside traced forwards (the dense
            # adapter gate), and reading the buffer there would emit a
            # data-dependent ``bool(FakeTensor)`` guard that breaks
            # torch.export (GuardOnDataDependentSymNode Eq(u0, 1)).
            self._graph_lower_disabled = bool(state_dict[key])

        # Back-compat: checkpoints predating the version buffer were written
        # under version 1.1, the last one released before it existed.
        version_key = prefix + "version_tensor"
        if version_key not in state_dict:
            state_dict[version_key] = self.version_tensor.new_tensor(1.1)
        state_dict[version_key] = self.version_tensor.new_tensor(
            self._migrate_version(float(state_dict[version_key].item()))
        )

        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self.version = float(self.version_tensor.item())

    def train(self, mode: bool = True) -> "DescrptDPA4":
        """Invalidate folded evaluation weights when returning to training mode."""
        if mode:
            from deepmd.dpmodel.descriptor.dpa4_nn.ffn import (
                EquivariantFFN,
            )

            for module in self.modules():
                if isinstance(module, EquivariantFFN):
                    module._clear_folded_weights()
        return super().train(mode)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.call(*args, **kwargs)

    def _forward_blocks(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        """Autocast interaction blocks while retaining geometry, seed and readout precision."""
        dtype = resolve_amp_mode(self)
        if dtype is not None and x.is_cuda:
            with torch.autocast("cuda", dtype=dtype):
                return super()._forward_blocks(x, *args, **kwargs)
        return super()._forward_blocks(x, *args, **kwargs)
