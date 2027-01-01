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

from deepmd.dpmodel.descriptor.dpa4 import DescrptDPA4 as DescrptDPA4DP
from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
    EdgeCache,
    _edge_cache_from_arrays,
)
from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import (
    BaseGridNet,
)
from deepmd.dpmodel.fitting.base_fitting import (
    BaseFitting,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.precision import (
    get_xp_precision,
)
from deepmd.execution.contract import (
    CUDAFreezeProfile,
)
from deepmd.execution.descriptors.base_descriptor import (
    DescriptorModule,
    has_trainable_parameters,
)
from deepmd.execution.kernels.dispatch import (
    cuda_infer_level,
)
from deepmd.execution.layers.expert_route import (
    ConditionRouter,
    expert_parameter_roles,
)
from deepmd.execution.layers.module import (
    share_parameters,
)
from deepmd.execution.neighbor.contact_clamp import (
    ContactClamp,
)
from deepmd.execution.neighbor.exclusions import (
    PairExclusions,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.execution.runtime.precision import (
    hvp_method,
    resolve_amp_mode,
    supports_block_kernels,
)
from deepmd.execution.runtime.target import (
    use_amp_infer,
)

from . import (
    type_tables,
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
    router_cls = ConditionRouter
    _embedding = embedding
    _type_tables = type_tables
    _norm = norm
    _radial = radial
    _attn_res_cls = DepthAttnRes
    _block_cls = SeZMInteractionBlock
    _ffn_cls = EquivariantFFN
    _wigner_cls = WignerDCalculator
    _contact_clamp_cls = ContactClamp
    _pair_exclusions_cls = PairExclusions

    def equation_signature(self) -> dict[str, Any]:
        """Identify the physical operations captured with shared weights.

        Version 1.1 changes the normalization floor and radial envelope.
        Two branches can also feed different magnetic species through the
        same embedding weights.
        """
        return {
            **self.structure_signature(),
            "version": self.version,
            "rcut": self.block_rcut,
            "spin_mode": self.spin_mode,
            "use_spin": self.use_spin,
        }

    def may_have_unused_parameters(self, fitting: BaseFitting) -> bool:
        # Without blocks the final depth aggregation is bypassed. The radial
        # basis can still feed the scalar seed without its learned projection.
        if not self.blocks:
            return has_trainable_parameters(
                self.final_full_attn_res,
                self.final_block_attn_res,
                self.radial_embedding if not self.uses_radial_projection else None,
                self.radial_basis if not self.use_env_seed else None,
            )
        # The first attention in each depth history has only one source and
        # returns it unchanged, bypassing the query and key parameters.
        first = self.blocks[0]
        if has_trainable_parameters(first.full_attn_res_so2, first.block_attn_res_so2):
            return True
        for block in self.blocks:
            attention = block.so2_conv.so2_layer_attn_res
            if attention and has_trainable_parameters(attention[0]):
                return True
        return False

    def set_export_device(self, device: torch.device) -> None:
        """Select fused edge geometry for the deployed device during tracing."""
        self._force_fused_geometry = is_nvidia(device)

    def _edge_geometry(
        self, graph: NeighborGraph, *, edge_vec: torch.Tensor, **kwargs: Any
    ) -> EdgeCache:
        """Choose the radial and Wigner operators and prepare any shared CSR views."""
        inference = not self.training and supports_block_kernels(self.training)
        target = self._force_fused_geometry
        fused = inference and (edge_vec.is_cuda if target is None else target)
        wigner = None
        if self._build_full_wigner():
            wigner = (
                self._cuda_wigner_fn
                if fused and self._cuda_wigner_fn is not None
                else self.wigner_calc
            )
        cache = _edge_cache_from_arrays(
            edge_vec=edge_vec,
            wigner_calc=wigner,
            fused_radial=self._cuda_radial_fn if fused else None,
            **kwargs,
        )
        if self._canonical_slot_csr is not None and inference:
            cache.csr_cache = self._canonical_slot_csr(graph)
        return cache

    def prepare_export_weights(self, device: torch.device, *, canonical: bool) -> None:
        """Pack the selected value paths and reuse canonical edge rows when available."""
        for block in self.blocks:
            block.so2_conv.prepare_triton_weights()
        if canonical:
            self._prepare_canonical_csr(device)

    def _prepare_canonical_csr(self, device: torch.device) -> None:
        """Reuse the compact graph's rows for the bound inference operators."""
        from deepmd.execution.descriptors.dpa4_nn.edge_cache import (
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
        source = False
        destination = self.gie is not None and self.gie._cuda_scatter
        for block in self.blocks:
            src, dst = block.so2_conv.inference_csr()
            source |= src
            destination |= dst
            if source and destination:
                break
        if source or destination:
            self._canonical_slot_csr = partial(
                canonical_slot_csr, source=source, destination=destination
            )

    @torch.autocast("cpu", enabled=False)
    def prepare_cuda_freeze(self) -> CUDAFreezeProfile:
        """Prepare immutable FFN, grid projection, element prior and SO(2) weights.

        The branch projections compose algebraically. The product is
        evaluated in float64 and stored at parameter precision. Only the
        remaining grid and SO(2) preparations require float32 and ``kmax = 0``.
        """
        from deepmd.execution.descriptors.dpa4_nn.grid_net import (
            prepare_sphere_grid,
        )

        for module in self.modules():
            if isinstance(module, EquivariantFFN):
                module.prepare_inference_weights()
            elif isinstance(module, type_tables.SeZMTypeEmbedding):
                module.fold_element_prior()
        if (
            self.kmax != 0
            or get_xp_precision(torch, self.precision) != torch.float32
            or self.use_amp_infer
        ):
            return CUDAFreezeProfile()
        for block in self.blocks:
            convolution = block.so2_conv._cuda_conv_fn
            if convolution is not None:
                convolution.prepare_inference_weights()
        for module in self.modules():
            if isinstance(module, BaseGridNet):
                prepare_sphere_grid(module)

        # Estimate the edge width at mmax=1 for all angular schedules. This
        # empirical threshold controls overlapping buffer lifetimes in the
        # coordinate adjoint.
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

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # A dense rotation is needed if any local-frame consumer reads
        # entries outside the packed rows of its degree blocks.
        self._canonical_slot_csr = None
        self._widest_block_index = (
            self.l_schedule.index(self.lmax) if self.l_schedule else 0
        )
        self._wigner_free_conv = bool(self.blocks) and all(
            block.so2_conv.supports_packed_wigner(training=False)
            for block in self.blocks
        )
        self._has_packed_training = bool(self.blocks) and all(
            block.so2_conv.supports_packed_wigner(training=True)
            for block in self.blocks
        )

        # The envelope and the radial basis are both functions of the pair
        # distance and are cheap enough that the compiler inlines them into
        # every consumer and re-evaluates them there. Behind an operator
        # boundary the chain runs once per step.
        self._force_fused_geometry: bool | None = None
        self._cuda_radial_fn = None
        self._cuda_wigner_fn = None
        if cuda_infer_level() >= 1:
            from deepmd.execution.kernels.dpa4.gpu.nv.cuda.edge_radial import (
                make_cuda_edge_radial,
            )
            from deepmd.execution.kernels.dpa4.gpu.nv.cuda.wigner_dense import (
                make_cuda_wigner_dense,
            )

            # The operator reads the resident basis frequencies on each call.
            self._cuda_radial_fn = make_cuda_edge_radial(
                self.edge_envelope, self.radial_basis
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

    @staticmethod
    def _bind_shared_member(
        owner: torch.nn.Module, name: str, source: torch.nn.Module | torch.Tensor
    ) -> None:
        """Bind parameters without transferring the source module's mode or kernels."""
        if isinstance(source, torch.nn.Module):
            share_parameters(getattr(owner, name), source)
        else:
            setattr(owner, name, source)

    @torch.no_grad()
    def share_params(self, *args: Any, **kwargs: Any) -> None:
        """Update shared attention null masses outside the gradient graph."""
        super().share_params(*args, **kwargs)

    @property
    def _packed_wigner_train(self) -> bool:
        """Follow the device of the rotation table when a model moves between devices."""
        return (
            self._has_packed_training
            and supports_block_kernels(self.training)
            and self.blocks[self._widest_block_index].so2_conv.training_wigner_on_cuda
        )

    def _build_full_wigner(self) -> bool:
        """Keep dense blocks when the active kernels cannot share packed rotations."""
        return self._need_full_wigner and self._packed_provider() is None

    def _packed_provider(self) -> Any:
        """Use the widest block only if all consumers support its representation."""
        if self.training:
            if not self._packed_wigner_train:
                return None
        elif not self._wigner_free_conv or not supports_block_kernels(self.training):
            return None
        return self.blocks[self._widest_block_index].so2_conv.wigner_provider()

    def _shared_wigner_runs(
        self, edge_cache: EdgeCache, lmax: int
    ) -> torch.Tensor | None:
        """
        Zonal coupling taken from the packed runs the convolution already builds.

        The packed row for m=0 of degree l spans the half-open interval
        [l², (l + 1)²). It contains the same coefficients as the corresponding
        column of the inverse rotation. Degrees 1 through lmax therefore form
        a single slice of the run cached for the widest convolution.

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
        if edge_cache.wigner_runs is None or lmax > self.lmax:
            return None
        provider = self._packed_provider()
        if provider is None:
            return None
        return provider.edge_runs(edge_cache)[:, 1 : (lmax + 1) ** 2]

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

        # Interpret an absent version_tensor as version 1.1 before migration.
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
