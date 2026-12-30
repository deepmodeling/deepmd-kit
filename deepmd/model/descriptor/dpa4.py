# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Iterator,
)
from functools import (
    partial,
)
from typing import (
    Any,
    ClassVar,
)

import torch

from deepmd.dpmodel.common import (
    get_xp_precision,
)
from deepmd.dpmodel.descriptor.dpa4 import DescrptDPA4 as DescrptDPA4DP
from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import (
    BaseGridNet,
)
from deepmd.execution.neighbor.contact_clamp import (
    ContactClamp,
)
from deepmd.execution.neighbor.exclude_mask import (
    PairExcludeMask,
)
from deepmd.execution.neighbor.selection import (
    UpdateSel,
)
from deepmd.execution.runtime.precision import (
    hvp_method,
    resolve_amp_mode,
    supports_block_kernels,
)
from deepmd.export.aoti import (
    CUDAFreezeProfile,
)
from deepmd.kernels.utils import (
    cuda_infer_level,
    use_amp_infer,
)
from deepmd.model.descriptor.base_descriptor import (
    DescriptorModule,
)
from deepmd.model.nn.expert_route import (
    ConditionRouter,
    expert_parameter_roles,
)

from .dpa4_nn import (
    embedding,
    norm,
    radial,
)
from .dpa4_nn.attn_res import (
    DepthAttnRes,
)
from .dpa4_nn.block import (
    SeZMInteractionBlock,
)
from .dpa4_nn.ffn import (
    EquivariantFFN,
)
from .dpa4_nn.wignerd import (
    WignerDCalculator,
)


class DescrptDPA4(DescriptorModule, DescrptDPA4DP):
    """DPA4 descriptor with trainable modules and device-specific kernels."""

    manages_amp: ClassVar[bool] = True
    _kernel_policy = staticmethod(supports_block_kernels)
    router_cls = ConditionRouter
    _embedding = embedding
    _norm = norm
    _radial = radial
    _attn_res_cls = DepthAttnRes
    _block_cls = SeZMInteractionBlock
    _ffn_cls = EquivariantFFN
    _wigner_cls = WignerDCalculator
    _contact_clamp_cls = ContactClamp
    _pair_exclude_mask_cls = PairExcludeMask
    _update_sel_cls = UpdateSel

    def _use_fused_edge_geometry(self, edge_vec: torch.Tensor) -> bool:
        """Select the eager tensor device or the pinned deployment target."""
        if self._force_fused_geometry is None:
            return edge_vec.is_cuda
        return self._force_fused_geometry

    def _prepare_canonical_csr(self, device: torch.device) -> None:
        """Reuse the compact graph's rows for the bound inference operators."""
        from deepmd.model.descriptor.dpa4_nn.edge_cache import (
            canonical_slot_csr,
        )

        self._canonical_slot_csr = None
        if (
            device.type != "cuda"
            or not self.supports_canonical_graph()
            or self._variable_cutoffs
            or self.exclude_types
        ):
            return
        # The fused convolution consumes both endpoints. Separate operators
        # gather by source in the rotation adjoint and reduce by destination
        # in the embedding and attention. Their bindings depend on the layout
        # as well as the independently selected CUDA and Triton levels.
        source = False
        destination = self.gie is not None and self.gie._cuda_scatter
        for block in self.blocks:
            conv = block.so2_conv
            if conv._cuda_conv_fn is not None:
                source = destination = True
                break
            if conv.triton_infer_level >= 1:
                source |= (
                    conv._triton_value_path is not None
                    or conv._triton_rotate_mix is not None
                )
                destination |= conv._flash_atten_fn is not None
        if source or destination:
            self._canonical_slot_csr = partial(
                canonical_slot_csr, source=source, destination=destination
            )

    @torch.autocast("cpu", enabled=False)
    def prepare_cuda_freeze(self) -> CUDAFreezeProfile:
        """Prepare immutable FFN, grid projection, element prior and SO(2) weights.

        The composition of the FFN branch projections is exact for every
        precision and frame order, so it precedes the float32 ``kmax = 0``
        restriction of the remaining preparations.
        """
        from deepmd.model.descriptor.dpa4_nn.grid_net import (
            prepare_sphere_grid,
        )

        # Both folds are exact in every precision. The element prior depends
        # only on the atom type, so its projection is constant at inference.
        for module in self.modules():
            if isinstance(module, EquivariantFFN):
                module.prepare_inference_weights()
            elif isinstance(module, embedding.SeZMTypeEmbedding):
                module.fold_element_prior()
        if (
            self.kmax != 0
            or get_xp_precision(torch, self.precision) != torch.float32
            or self.use_amp_infer
        ):
            return CUDAFreezeProfile()
        from deepmd.kernels.utils import (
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

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        """Identify projections of sparse inputs and task-specific parameters."""
        sparse = [self.radial_embedding.net[0]]
        if self.env_seed_embedding is not None:
            sparse.append(self.env_seed_embedding.rbf_proj_layer1)
            if self.use_spin is not None:
                sparse.append(self.env_seed_embedding.spin_output_proj)
        if self.charge_spin_embedding is not None:
            sparse.append(self.charge_spin_embedding.mix_layer)
        if self.spin_embedding is not None:
            sparse.extend(
                [self.spin_embedding.mag_layer2, self.spin_embedding.pair_layer]
            )
        for layer in sparse:
            for parameter in layer.parameters():
                yield parameter, "sparse"
        yield from expert_parameter_roles(self)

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
            and block.so2_conv._flash_atten_train_fn is not None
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
            from deepmd.kernels.cuda.dpa4.wigner_dense import (
                make_cuda_wigner_dense,
            )

            # The dense Wigner pair otherwise costs five full-size passes
            # over the (E, D, D) tensors; the fused build pays only the
            # output writes.
            self._cuda_wigner_fn = make_cuda_wigner_dense(
                self.mp_init_lmax,
                get_xp_precision(torch, self.compute_precision),
            )

        # The checkpoint version determines the descriptor semantics when
        # loading weights into a module constructed from the configuration.
        self.register_buffer(
            "version_tensor",
            torch.tensor(self.version, dtype=torch.float64, device="cpu"),
        )
        self.use_amp_infer = use_amp_infer()

    def _bind_radial_kernel(self) -> None:
        """
        Bind the fused radial operator to the current envelope and basis modules.

        The operator reads frequencies from its bound module on each call.
        Parameter sharing replaces that module and requires rebinding.
        """
        self._cuda_radial_fn = None
        if self._cuda_infer_level >= 1:
            from deepmd.kernels.cuda.dpa4.edge_radial import (
                make_cuda_edge_radial,
            )

            self._cuda_radial_fn = make_cuda_edge_radial(
                self.edge_envelope, self.radial_basis
            )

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
        obj = super().deserialize(data)
        # Keep the state dictionary aligned with the portable record header.
        obj.version_tensor.fill_(obj.version)
        return obj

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
        """Allow random local-Z rotations only during training.

        Evaluation and export use a fixed frame because the exporter calls
        ``model.eval()`` before tracing.
        """
        return bool(self.training)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        # A legacy checkpoint's routing flag cannot override the full neighborhood.
        state_dict.pop(prefix + "graph_lower_disabled", None)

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

    def _forward_blocks(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        """Autocast interaction blocks while retaining geometry, seed and readout precision."""
        dtype = resolve_amp_mode(self)
        if dtype is not None and x.is_cuda:
            with torch.autocast("cuda", dtype=dtype):
                return super()._forward_blocks(x, *args, **kwargs)
        return super()._forward_blocks(x, *args, **kwargs)
