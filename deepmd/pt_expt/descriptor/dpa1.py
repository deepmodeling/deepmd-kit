# SPDX-License-Identifier: LGPL-3.0-or-later
import dataclasses
from functools import (
    partial,
)
from types import (
    ModuleType,
)
from typing import (
    Any,
    NamedTuple,
)

import torch
from typing_extensions import (
    Self,
)

from deepmd.dpmodel.common import (
    cast_precision,
)
from deepmd.dpmodel.descriptor.dpa1 import (
    DescrptBlockSeAtten,
)
from deepmd.dpmodel.descriptor.dpa1 import DescrptDPA1 as DescrptDPA1DP
from deepmd.dpmodel.descriptor.dpa1 import (
    _attention_direction,
    _GraphCompression,
    build_dpa1_degree_weights,
    build_dpa1_moment_basis,
)
from deepmd.dpmodel.descriptor.make_base_descriptor import (
    GraphFeatures,
)
from deepmd.dpmodel.nn.type_embed import (
    remap_atype_to_padding,
)
from deepmd.dpmodel.stats.env_mat import (
    merge_env_stat,
)
from deepmd.pt_expt.common import (
    register_buffer_replacing_slot,
    torch_module,
)
from deepmd.pt_expt.descriptor.base_descriptor import (
    BaseDescriptor,
    GraphLowerState,
)
from deepmd.pt_expt.kernels.cuda.dpa1.graph_compress import (
    dpa1_graph_compress,
)
from deepmd.pt_expt.kernels.cuda.dpa1.graph_compress import (
    op_available as cuda_compress_available,
)
from deepmd.pt_expt.kernels.cuda.dpa1.graph_descriptor import (
    dpa1_graph_descriptor,
)
from deepmd.pt_expt.kernels.cuda.dpa1.graph_descriptor import (
    op_available as cuda_descriptor_available,
)
from deepmd.pt_expt.kernels.tabulate_ops import (
    host_table_info,
    tabulate_points,
)
from deepmd.pt_expt.kernels.triton.dpa1.activation import (
    ACT_CODES,
    TRITON_AVAILABLE,
)
from deepmd.pt_expt.kernels.triton.dpa1.edge_conv import (
    concat_gate_placeholders as edge_concat_gate_placeholders,
)
from deepmd.pt_expt.kernels.triton.dpa1.edge_conv import (
    edge_conv,
)
from deepmd.pt_expt.kernels.triton.dpa1.gemm_fp16x3 import (
    embed_last_gemm,
)
from deepmd.pt_expt.kernels.triton.dpa1.se_conv import (
    concat_gate_placeholders,
    se_conv,
)
from deepmd.pt_expt.kernels.triton.env_mat import edge_env_mat as _edge_env_mat_triton
from deepmd.pt_expt.kernels.triton.env_mat import env_mat as _env_mat_triton
from deepmd.pt_expt.kernels.utils import (
    backend_device_type,
    cuda_infer_level,
    triton_infer_level,
)
from deepmd.pt_expt.neighbor.selection import (
    UpdateSel,
)
from deepmd.pt_expt.runtime.precision import (
    supports_block_kernels,
)


def _has_graph_fields(graph: Any, fields: tuple[str, ...]) -> bool:
    return all(getattr(graph, field, None) is not None for field in fields)


_DESTINATION_CSR_FIELDS = ("destination_order", "destination_row_ptr")
_DUAL_CSR_FIELDS = (
    *_DESTINATION_CSR_FIELDS,
    "source_order",
    "source_row_ptr",
)


class _DenseEnvironment(NamedTuple):
    """Flattened environment rows and the masks used by the attention blocks."""

    rr: torch.Tensor
    basis: torch.Tensor
    sw: torch.Tensor
    indices: torch.Tensor
    allowed: torch.Tensor
    occupied: torch.Tensor


def _env_mat(
    se: DescrptBlockSeAtten,
    coord_ext: torch.Tensor,
    atype_ext: torch.Tensor,
    nlist: torch.Tensor,
    *,
    use_triton: bool,
) -> _DenseEnvironment:
    """Build the moment basis and safe neighbor indices for dense kernels.

    Descriptor exclusions zero normalized rows. An unoccupied slot can retain
    a nonzero normalized row when the mean is nonzero. Its switch is zero.
    """
    nf, nloc, nnei = nlist.shape
    atype_ext_for_env = atype_ext.clamp_min(0)
    if use_triton:
        # Inference-only env-matrix operator, captured opaquely under the pt_expt
        # trace and resolving to the Triton kernel at CUDA runtime; identical
        # outputs to the array-API ``EnvMat.call`` below.
        rr, diff, sw = _env_mat_triton(
            coord_ext,
            nlist,
            atype_ext_for_env[:, :nloc],
            se.mean[...],
            se.stddev[...],
            se.env_mat.rcut,
            se.env_mat.rcut_smth,
            radial_only=False,
            protection=se.env_mat.protection,
            use_exp_switch=se.env_mat.use_exp_switch,
        )
    else:
        rr, diff, sw = se.env_mat.call(
            coord_ext, atype_ext_for_env, nlist, se.mean[...], se.stddev[...]
        )
    nfnl = nf * nloc

    exclude_mask = (
        se.emask.build_type_exclude_mask(nlist, atype_ext)
        .view(nfnl, nnei)
        .to(torch.bool)
    )
    nlist = nlist.reshape(nfnl, nnei)
    nlist_mask = exclude_mask & (nlist != -1)
    nlist_masked = torch.where(nlist_mask, nlist, torch.zeros_like(nlist))
    sw = torch.where(
        nlist_mask[:, :, None],
        sw.view(nfnl, nnei, 1),
        torch.zeros(nfnl, nnei, 1, dtype=sw.dtype, device=sw.device),
    )
    rr = rr.view(nfnl, nnei, 4) * exclude_mask[:, :, None].to(rr.dtype)
    moment_basis = rr
    if se.lmax > 1:
        diff = diff.view(nfnl, nnei, 3)
        radial_stddev = se.stddev[:, :, :1][atype_ext_for_env[:, :nloc]].view(
            nfnl, nnei, 1
        )
        moment_basis = build_dpa1_moment_basis(
            rr,
            diff,
            sw,
            radial_stddev,
            nlist_mask,
            se.lmax,
            se.env_protection,
        )

    return _DenseEnvironment(
        rr,
        moment_basis,
        sw,
        nlist_masked.reshape(nf, nloc, nnei),
        exclude_mask,
        nlist_mask,
    )


def _dense_pair_types(
    atype_ext: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather neighbor types and keep a broadcast dimension for center types."""
    nf, nloc, nnei = indices.shape
    neighbor = torch.gather(atype_ext, dim=1, index=indices.reshape(nf, nloc * nnei))
    return atype_ext[:, :nloc].reshape(nf * nloc, 1), neighbor.view(nf * nloc, nnei)


def _concat_embedding_input(
    se: DescrptBlockSeAtten,
    radial: torch.Tensor,
    center_type: torch.Tensor,
    neighbor_type: torch.Tensor,
    type_embedding: torch.Tensor,
) -> torch.Tensor:
    """Concatenate the radial channel and the neighbor and optional center features."""
    ntypes = type_embedding.shape[0]
    neighbor = type_embedding[remap_atype_to_padding(neighbor_type, ntypes)]
    if se.type_one_side:
        return torch.cat([radial, neighbor], dim=-1)
    center = type_embedding[remap_atype_to_padding(center_type, ntypes)]
    return torch.cat([radial, neighbor, center.expand_as(neighbor)], dim=-1)


def _embedding_preactivation(
    se: DescrptBlockSeAtten, emb_in: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Prepare the final embedding layer for the dense and graph Triton kernels."""
    *head, last = se.embeddings[0].layers
    h = emb_in
    for layer in head:
        h = layer.call(h)
    z2 = embed_last_gemm(h, last.w, last.b)
    h1_dim, out_dim = last.w.shape
    if last.resnet and out_dim == 2 * h1_dim:
        resnet_mult = 2
    elif last.resnet and out_dim == h1_dim:
        resnet_mult = 1
    else:
        resnet_mult = 0
    idt = (
        last.idt
        if last.idt is not None
        else torch.ones(out_dim, dtype=z2.dtype, device=z2.device)
    )
    act = ACT_CODES[str(last.activation_function).lower()]
    return z2, h, idt, resnet_mult, act


def _grrg_from_moment(
    se: DescrptBlockSeAtten,
    moment: torch.Tensor,
    node_shape: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize the moment and contract its degree-weighted Gram matrix."""
    moment = moment / se.nnei
    gr = moment.permute(0, 2, 1)
    axis = moment[:, :, : se.axis_neuron]
    if se.lmax > 1:
        weights = build_dpa1_degree_weights(se.adam_degree_gain_raw, se.lmax, moment)
        axis = axis * weights.view(1, -1, 1)
    result = torch.matmul(gr, axis)
    ng = se.neuron[-1]
    return result.view(*node_shape, ng * se.axis_neuron), gr[:, :, 1:4].view(
        *node_shape, ng, 3
    )


def _without_magnetic_force(
    output: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    """Append the empty magnetic force of a spin-free fused composition.

    Every implementation of ``fused_energy_force_graph`` returns the same six
    outputs, so the caller reads the magnetic force by position rather than by
    probing the arity of the result.

    Parameters
    ----------
    output
        The five spin-free outputs: energy, atom energy, force, virial and
        atom virial.

    Returns
    -------
    tuple of torch.Tensor
        The same outputs followed by an empty magnetic force.
    """
    return (*output, output[2].new_empty(0))


class AttentionCompression(GraphLowerState):
    """Descriptor-owned embedding tables shared by DPA1 and DPA2 RepInit."""

    def _load_compress_data(self, compress: dict) -> None:
        """Restore tables once on the descriptor, as in ``enable_compression``."""
        variables = compress["@variables"]
        self.type_embd_data = variables["type_embd_data"]
        self.geo_compress = compress.get("geo_compress", False)
        if self.geo_compress:
            self.compress_data = variables["compress_data"]
            self.compress_info = variables["compress_info"]
            self.compress_data.requires_grad_(False)
            self.compress_info.requires_grad_(False)
        self.compress = True

    def _restore_uncompressed_embedding(self) -> None:
        """Recover a traced embedding network when its source also stores tables."""
        if self.geo_compress:
            del self.compress_data, self.compress_info
        self.type_embd_data = None
        self.geo_compress = False
        self.compress = False

    def _compress_attention(
        self,
        block: DescrptBlockSeAtten,
        min_nbor_dist: float,
        table_extrapolate: float,
        table_stride_1: float,
        table_stride_2: float,
        check_frequency: int,
    ) -> None:
        """Precompute the type gates and tabulate attention-free radial embeddings."""
        from deepmd.pt_expt.export.tabulate import (
            DPTabulate,
        )

        with torch.no_grad():
            gates = block.strip_type_table(self.type_embedding.call())
        if block.attn_layer == 0:
            table = DPTabulate(
                block,
                block.neuron,
                type_one_side=block.type_one_side,
                activation_fn=block.activation_function,
            )
            self.compress_data, self.compress_info = table.build_parameters(
                min_nbor_dist,
                table_extrapolate,
                table_stride_1,
                table_stride_2,
                check_frequency,
                dtype=block.mean.dtype,
                training=self.training,
            )

        register_buffer_replacing_slot(self, "type_embd_data", gates)
        self.geo_compress = block.attn_layer == 0
        self.compress = True

    def _compressed_moment(
        self,
        block: DescrptBlockSeAtten,
        env: _DenseEnvironment,
        atype_ext: torch.Tensor,
        type_embedding: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Accumulate strip-mode moments with precomputed type gates."""
        center, neighbor = _dense_pair_types(atype_ext, env.indices)
        gate = block.strip_type_gate(
            center, neighbor, type_embedding, env.sw, self.type_embd_data
        )
        ng = block.neuron[-1]
        radial = env.rr[:, :, :1]
        if self.geo_compress:
            return torch.ops.deepmd.tabulate_fusion_se_atten(
                self.compress_data[0].contiguous(),
                host_table_info(self.compress_info)[0],
                radial.reshape(-1, 1).contiguous(),
                env.basis.contiguous(),
                gate.reshape(-1, ng).contiguous(),
                ng,
                block.is_sorted,
            )[0]

        embedding = block.embeddings[0].call(radial)
        direction = _attention_direction(env.rr)
        features = block.dpa1_attention(
            embedding * gate + embedding, attention_mask, input_r=direction, sw=env.sw
        )
        return torch.matmul(env.basis.permute(0, 2, 1), features)


class DPA1Common(AttentionCompression):
    """PyTorch execution and state for DPA1 and the stripped attention descriptor."""

    _update_sel_cls = UpdateSel
    supports_fused_energy_only = True

    def need_sorted_nlist_for_lower(self) -> bool:
        """Keep padding contiguous when the tabulated kernel folds the row tail.

        Descriptor exclusions can create gaps even after distance sorting,
        so the kernel visits every slot when exclusions are active.
        """
        return self.geo_compress and self.se_atten.is_sorted

    def graph_output_dtype(self, xp: Any, edge_dtype: torch.dtype) -> torch.dtype:
        """The graph path returns features in the statistics precision."""
        return self.se_atten.mean.dtype

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._promote_degree_gain()

    def _promote_degree_gain(self) -> None:
        """Promote the dpmodel raw degree gains from a buffer to a Parameter."""
        block = self.se_atten
        raw = block._buffers.get("adam_degree_gain_raw")
        if raw is None:
            return
        del block._buffers["adam_degree_gain_raw"]
        block.adam_degree_gain_raw = torch.nn.Parameter(
            raw,
            requires_grad=bool(block.trainable),
        )

    @staticmethod
    def canonical_engine() -> ModuleType:
        """Return the compact canonical deployment kernels for this descriptor family."""
        from deepmd.pt_expt.kernels.cuda.dpa1 import (
            canonical,
        )

        return canonical

    @classmethod
    def deserialize(cls, data: dict) -> Self:
        obj = super().deserialize(data)
        obj._promote_degree_gain()
        return obj

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        # Some portable-model round trips register the same table on both the
        # descriptor and its attention block. Both names refer to one parameter.
        if self.geo_compress:
            for name in ("compress_data.0", "compress_info.0"):
                alias = prefix + "se_atten." + name
                if alias in state_dict:
                    state_dict.setdefault(prefix + name, state_dict.pop(alias))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def share_params(
        self,
        base_class: Any,
        shared_level: int,
        model_prob: float = 1.0,
        resume: bool = False,
    ) -> None:
        """Share parameters with base_class for multi-task training.

        Level 0: share type_embedding and se_atten (all modules and buffers).
        Level 1: share type_embedding only.
        """
        assert self.__class__ == base_class.__class__, (
            "Only descriptors of the same type can share params!"
        )
        if shared_level == 0:
            self._modules["type_embedding"] = base_class._modules["type_embedding"]
            if not resume:
                merge_env_stat(base_class.se_atten, self.se_atten, model_prob)
            self._modules["se_atten"] = base_class._modules["se_atten"]
        elif shared_level == 1:
            self._modules["type_embedding"] = base_class._modules["type_embedding"]
        else:
            raise NotImplementedError

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Enable compression for the DPA1 descriptor.

        Parameters
        ----------
        min_nbor_dist
            The nearest distance between atoms
        table_extrapolate
            The scale of model extrapolation
        table_stride_1
            The uniform stride of the first table
        table_stride_2
            The uniform stride of the second table
        check_frequency
            The overflow check frequency
        """
        if self.compress:
            raise ValueError("Compression is already enabled.")
        if self.se_atten.tebd_input_mode != "strip":
            raise RuntimeError("Type embedding compression only works in strip mode")
        if self.se_atten.resnet_dt:
            raise RuntimeError(
                "Model compression error: descriptor resnet_dt must be false!"
            )

        self._compress_attention(
            self.se_atten,
            min_nbor_dist,
            table_extrapolate,
            table_stride_1,
            table_stride_2,
            check_frequency,
        )

    @cast_precision
    def call(
        self,
        coord_ext: torch.Tensor,
        atype_ext: torch.Tensor,
        nlist: torch.Tensor,
        mapping: torch.Tensor | None = None,
        fparam: torch.Tensor | None = None,
        comm_dict: dict | None = None,
        charge_spin: torch.Tensor | None = None,
    ) -> Any:
        # Compressed descriptors take the tabulated dense path.
        if self.compress:
            return self._call_compressed(coord_ext, atype_ext, nlist)
        # Fused Triton convolution (strip / concat) for inference when eligible.
        if (
            triton_infer_level() >= 1
            and not self.training
            and self._fused_eligible("triton")
        ):
            return self._call_triton(coord_ext, atype_ext, nlist)
        # Array-API reference (dpmodel).
        return DescrptDPA1DP.call.__wrapped__(
            self, coord_ext, atype_ext, nlist, mapping
        )

    def _graph_compression(self) -> _GraphCompression | None:
        """Substitute the tabulated radial network in the shared graph calculation."""
        if not self.geo_compress:
            return None
        return _GraphCompression(
            self.type_embd_data,
            partial(tabulate_points, self.compress_data, self.compress_info),
        )

    def call_graph(
        self,
        graph: Any,
        atype: torch.Tensor,
        type_embedding: torch.Tensor | None = None,
        static_nnei: int | None = None,
        comm_dict: dict | None = None,
    ) -> GraphFeatures:
        """Evaluate a full neighborhood with the eligible graph kernel.

        Full-neighborhood kernels use a single statistics row per type. CUDA
        kernels accept the incoming edge precision directly, while the Triton
        convolution and reference implementations evaluate the environment in
        the statistics precision. Attention-free models use the tabulated path
        for geometric compression and the embedding network otherwise.
        ``static_nnei`` gives the width for fixed-shape attention pairs.
        """
        # Fused kernels apply to inference with a type embedding; backend
        # capability is decided by :meth:`_fused_eligible`, and this method only
        # routes among the eligible implementations.
        fused = (
            not self.training
            and type_embedding is not None
            and supports_block_kernels(self.training)
        )
        # CUDA consumes the fp64 leaf directly. Eligibility already encodes the
        # compressed / MLP rule split; dispatch selects the matching kernel.
        cuda_graph_eligible = not self.geo_compress or _has_graph_fields(
            graph, _DESTINATION_CSR_FIELDS
        )
        if (
            fused
            and cuda_graph_eligible
            and cuda_infer_level() >= 1
            and self._fused_eligible("cuda")
        ):
            if self.geo_compress:
                return self._call_graph_cuda_compress(graph, atype, type_embedding)
            return self._call_graph_cuda(graph, atype, type_embedding)
        # Every remaining path evaluates the environment matrix in the model
        # (statistics) precision, so align the fp64 leaf once.
        prec = self.graph_output_dtype(torch, graph.edge_vec.dtype)
        if graph.edge_vec.dtype != prec:
            graph = dataclasses.replace(graph, edge_vec=graph.edge_vec.to(prec))
        # Triton edge convolution: serves the uncompressed concat / strip lower;
        # a tabulated (geo_compress) descriptor stays on the table path below.
        # Descriptor-level exclusions stay on the reference path: the fused
        # edge kernel bypasses the reference ``apply_pair_exclusion(graph,
        # atype, emask)`` (descriptor exclude_types is independent of the
        # model-level pair_exclude_types already applied at graph build).
        if (
            fused
            and triton_infer_level() >= 1
            and not self.geo_compress
            and self.se_atten.lmax == 1
            and not self.se_atten.exclude_types
            and self._fused_eligible("triton")
        ):
            return self._call_graph_triton(graph, atype, type_embedding)
        return super().call_graph(
            graph,
            atype,
            type_embedding=type_embedding,
            static_nnei=static_nnei,
            comm_dict=comm_dict,
        )

    def supports_graph_export(self) -> bool:
        """Geometric table export requires the fused CUDA graph operator."""
        return not self.geo_compress or (
            backend_device_type() == "cuda" and self._fused_eligible("cuda")
        )

    def _fused_eligible(self, backend: str) -> bool:
        """Whether a fused descriptor kernel can serve this block.

        Parameters
        ----------
        backend : str
            ``"cuda"`` for the mega kernel (:mod:`.cuda.dpa1.graph_descriptor`)
            or ``"triton"`` for the environment convolution
            (:mod:`.triton.dpa1`). Both require the attention-free path, both
            tebd input modes (``concat`` / ``strip``) and an activation the
            kernel inlines (``tanh`` / ``silu``; see
            :data:`.activation.ACT_CODES`). ``cuda`` additionally requires no
            excluded types, fp32 statistics, the compiled operator library,
            and -- since its MLP runs entirely in registers with
            template-specialized widths -- a three-layer embedding where each
            layer keeps or doubles the previous width, with
            ``neuron[0] in {8, 16, 32, 64}``, ``neuron[1] <= 64`` and
            ``neuron[2] <= 128``, and one inlined activation on every layer
            (the strip gate network is unconstrained: its table is
            precomputed outside the kernel). ``triton`` serves any layer
            stack (the head layers run on cuBLAS), so only the last
            activation must be inlined.

            Production CUDA binaries currently instantiate only ``lmax=1``.
            The lmax 2/3/4 kernel sources are retained behind the
            ``DEEPMD_ENABLE_DPA1_HIGH_LMAX`` CMake option and use the portable
            reference path unless a dedicated experimental build enables them.
        """
        se = self.se_atten
        if se.attn_layer != 0:
            return False
        layers = se.embeddings[0].layers
        if backend == "cuda":
            if self.geo_compress:
                # The tabulated kernel replaces the embedding MLP, so its width
                # stack is unconstrained; only the table width (``neuron[-1]``)
                # matters, served up to 256 by the padded bucket dispatch.
                return (
                    se.tebd_input_mode == "strip"
                    and se.lmax == 1
                    and not se.exclude_types
                    and se.mean.dtype == torch.float32
                    and self.compress_data[0].dtype == torch.float32
                    and self.type_embd_data.dtype == torch.float32
                    and int(se.neuron[-1]) <= 256
                    and 0 < int(se.axis_neuron) <= min(16, int(se.neuron[-1]))
                    and cuda_compress_available()
                )
            if se.lmax != 1:
                return False
            widths = [int(layer.w.shape[1]) for layer in layers]
            first = layers[0]
            first_has_residual = bool(first.resnet) and first.w.shape[1] in (
                first.w.shape[0],
                2 * first.w.shape[0],
            )
            parameters = [
                tensor
                for layer in layers
                for tensor in (layer.w, layer.b, layer.idt)
                if tensor is not None
            ]
            return (
                not self.compress
                and se.tebd_input_mode in ("concat", "strip")
                and not se.exclude_types
                and se.mean.dtype == torch.float32
                and all(tensor.dtype == torch.float32 for tensor in parameters)
                and not first_has_residual
                and len(widths) == 3
                and widths[0] in (8, 16, 32, 64)
                and widths[1] in (widths[0], 2 * widths[0])
                and widths[2] in (widths[1], 2 * widths[1])
                and widths[1] <= 64
                and widths[2] <= 128
                and len({str(layer.activation_function).lower() for layer in layers})
                == 1
                and str(layers[0].activation_function).lower() in ACT_CODES
                and cuda_descriptor_available()
            )
        return (
            TRITON_AVAILABLE
            and se.tebd_input_mode in ("strip", "concat")
            # No exclude_types condition here: exclusion handling differs per
            # dispatch site.  The dense ``_call_triton`` applies the descriptor
            # emask itself (``_env_mat`` masks nlist / sw / rr), so it serves
            # excluded models; the graph ``_call_graph_triton`` bypasses the
            # reference ``apply_pair_exclusion`` and is gated at its dispatch
            # site in :meth:`call_graph` instead.
            and str(layers[-1].activation_function).lower() in ACT_CODES
        )

    def _call_triton(
        self,
        coord_ext: torch.Tensor,
        atype_ext: torch.Tensor,
        nlist: torch.Tensor,
    ) -> Any:
        """Fused Triton environment convolution (attn-free strip / concat path).

        The two embedding GEMMs stay on cuBLAS; the last layer's activation and
        residual, the smooth cutoff and the moment reduction collapse into
        :func:`se_conv`, which never materializes an ``(E, ng)`` tensor. Strip
        additionally folds the type-pair gate (gathered inline); concat instead
        feeds the type feature through the embedding input and applies no gate.
        Composes under ``make_fx`` / ``torch.export`` so the operator is baked
        into the pt_expt ``.pt2``.
        """
        se = self.se_atten
        nf, nloc, nnei = nlist.shape
        nfnl = nf * nloc
        ng = se.neuron[-1]
        env = _env_mat(se, coord_ext, atype_ext, nlist, use_triton=True)
        ss = env.rr[:, :, :1]
        type_embedding = self.type_embedding.call()
        center, neighbor = _dense_pair_types(atype_ext, env.indices)
        strip = se.tebd_input_mode == "strip"
        # Embedding-net input: the radial channel (strip) or the radial-plus-
        # type-embedding concatenation (concat).
        if strip:
            emb_in = ss
        else:
            emb_in = _concat_embedding_input(se, ss, center, neighbor, type_embedding)

        # Evaluate the embedding net through its penultimate layer (cuBLAS) and
        # fold the final layer's pre-activation into se_conv.
        z2, h, idt, resnet_mult, act = _embedding_preactivation(se, emb_in)
        if strip:
            gated = 1
            tt_full = se.strip_type_table(type_embedding)
            tebd_idx = se.strip_type_index(
                center, neighbor, type_embedding.shape[0]
            ).reshape(-1)
            sw_eff = (
                env.sw.view(nfnl, nnei) if se.smooth else env.rr.new_ones((nfnl, nnei))
            )
        else:
            # Concat folds the type feature into ``emb_in``; the gate inputs are
            # unused by the kernel (``gated == 0``).
            gated = 0
            tt_full, tebd_idx, sw_eff = concat_gate_placeholders(z2, ng)
        # Unnormalized moment; _grrg_from_moment applies 1 / nnei.
        xyz_scatter = se_conv(
            z2.contiguous(),
            h.contiguous(),
            idt,
            tt_full,
            tebd_idx,
            sw_eff,
            env.basis,
            resnet_mult,
            act,
            gated,
        )
        return self._dense_output(xyz_scatter, atype_ext, type_embedding, env)

    def _call_compressed(
        self,
        coord_ext: torch.Tensor,
        atype_ext: torch.Tensor,
        nlist: torch.Tensor,
    ) -> Any:
        """Compute the stripped attention descriptor with precomputed tables."""
        env = _env_mat(
            self.se_atten,
            coord_ext,
            atype_ext,
            nlist,
            use_triton=not self.training and triton_infer_level() >= 1,
        )
        type_embedding = self.type_embedding.call()
        # DPA1 type-only compression masks descriptor exclusions in attention.
        # Vacant slots still participate in the softmax and query updates.
        moment = self._compressed_moment(
            self.se_atten, env, atype_ext, type_embedding, env.allowed
        )
        return self._dense_output(moment, atype_ext, type_embedding, env)

    def _dense_output(
        self,
        moment: torch.Tensor,
        atype_ext: torch.Tensor,
        type_embedding: torch.Tensor,
        env: _DenseEnvironment,
    ) -> Any:
        """Contract the moment and optionally concatenate the local type features."""
        nf, nloc, nnei = env.indices.shape
        result, rot_mat = _grrg_from_moment(self.se_atten, moment, (nf, nloc))
        if self.concat_output_tebd:
            centers = remap_atype_to_padding(
                atype_ext[:, :nloc], type_embedding.shape[0]
            )
            result = torch.cat([result, type_embedding[centers]], dim=-1)
        return result, rot_mat, None, None, env.sw.view(nf, nloc, nnei, 1)

    def _call_graph_cuda_compress(
        self,
        graph: Any,
        atype: torch.Tensor,
        type_embedding: torch.Tensor,
    ) -> GraphFeatures:
        """Fused CUDA graph-native geo-compressed strip descriptor (attn-free).

        Numerically equivalent to :meth:`DescrptDPA1._call_compressed` through
        the :func:`~deepmd.pt_expt.kernels.cuda.dpa1.graph_compress.dpa1_graph_compress`
        operator: the environment matrix, quintic table lookup, strip type-pair
        gate, moment reduction and ``G^T G`` contraction collapse into one CUDA
        mega kernel whose registered backward exposes the ``edge_vec`` gradient
        for the analytic force / virial assembly.
        """
        return GraphFeatures(*dpa1_graph_compress(self, graph, atype, type_embedding))

    def _call_graph_cuda(
        self,
        graph: Any,
        atype: torch.Tensor,
        type_embedding: torch.Tensor,
    ) -> GraphFeatures:
        """Fused CUDA graph-native descriptor (concat, attn-free).

        Numerically equivalent to :meth:`DescrptDPA1DP.call_graph` through the
        :func:`~deepmd.pt_expt.kernels.cuda.dpa1.graph_descriptor.dpa1_graph_descriptor`
        operator: the environment matrix, embedding MLP, moment reduction and
        ``G^T G`` contraction collapse into one CUDA mega kernel whose
        registered backward exposes the ``edge_vec`` gradient for the analytic
        force / virial assembly. Composes under ``make_fx`` / ``torch.export``
        so the operator is baked into the pt_expt graph-form ``.pt2``.
        """
        return GraphFeatures(*dpa1_graph_descriptor(self, graph, atype, type_embedding))

    def fused_energy_force_graph(
        self,
        fit: Any,
        graph: Any,
        atype: torch.Tensor,
        ownership: torch.Tensor,
        atom_bias: torch.Tensor,
        do_atomic_virial: bool,
        spin: torch.Tensor | None = None,
        *,
        compute_force: bool = True,
    ) -> tuple[torch.Tensor, ...] | None:
        """End-to-end fused energy / force / virial from the edge stream.

        The tabulated and embedding-network descriptors use the same energy
        fitting and ownership mask. An eager energy-only call evaluates the
        descriptor and fitting forwards without source CSR or a rotation
        output. Derivative requests also run the analytic reverse pass.
        An unsupported graph or network returns ``None`` for the caller to
        select the autograd lower.

        Parameters
        ----------
        fit : EnergyFittingNet
            The energy fitting module fused with this descriptor.
        graph : NeighborGraph
            The lowered neighbor graph (``edge_vec``, ``edge_index``,
            ``edge_mask``, ``n_node``).
        atype : torch.Tensor
            Flat node atom types with shape (N,), int64.
        ownership : torch.Tensor
            Energy-contributing node mask with shape (N,), bool.
        atom_bias : torch.Tensor
            Combined fitting and atomic-model bias with shape (ntypes,).
        do_atomic_virial : bool
            Whether to also assemble the per-atom virial.
        spin : torch.Tensor or None
            Optional per-node magnetic moments. DPA1 does not consume them;
            supplying one makes the caller select a spin-capable fallback.
        compute_force : bool
            Whether to evaluate coordinate derivatives. Energy-only calls
            return empty tensors for every derivative.

        Returns
        -------
        tuple[torch.Tensor, ...] or None
            ``(energy, atom_energy, force, virial, atom_virial, force_mag)``,
            or ``None``.
        """
        from deepmd.pt_expt.kernels.graph_fitting import (
            fitting_eligible,
            graph_fitting,
        )

        if not (self._fused_eligible("cuda") and fitting_eligible(fit, gated=False)):
            return None
        if compute_force and not _has_graph_fields(graph, _DUAL_CSR_FIELDS):
            return None
        type_embedding = self.type_embedding.call()
        if not compute_force:
            from deepmd.pt_expt.kernels.edge_force_virial import (
                frame_scalar_sum,
            )

            if self.geo_compress and not _has_graph_fields(
                graph, _DESTINATION_CSR_FIELDS
            ):
                return None
            forward = (
                dpa1_graph_compress if self.geo_compress else dpa1_graph_descriptor
            )
            descriptor, _ = forward(
                self, graph, atype, type_embedding, write_rotation=False
            )
            raw = graph_fitting(fit, descriptor, atype, atom_bias)[fit.var_name]
            atom_energy = raw * ownership[:, None]
            energy = frame_scalar_sum(atom_energy, graph.n_node)
            empty = descriptor.new_empty(0)
            return energy, atom_energy, empty, empty, empty, empty
        node_capacity = atype.shape[0]
        if self.geo_compress:
            from deepmd.pt_expt.kernels.cuda.dpa1.graph_compress import (
                dpa1_graph_compress_energy_force,
                ef_op_available,
                mega_eligible,
            )

            if not (ef_op_available() and mega_eligible(self)):
                return None
            return _without_magnetic_force(
                dpa1_graph_compress_energy_force(
                    self,
                    fit,
                    graph,
                    atype,
                    type_embedding,
                    ownership,
                    atom_bias,
                    node_capacity=node_capacity,
                    do_atomic_virial=do_atomic_virial,
                )
            )
        from deepmd.pt_expt.kernels.cuda.dpa1.graph_energy_force import (
            dpa1_graph_energy_force,
            op_available,
        )

        if not op_available():
            return None
        return _without_magnetic_force(
            dpa1_graph_energy_force(
                self,
                fit,
                graph,
                atype,
                type_embedding,
                ownership,
                atom_bias,
                node_capacity=node_capacity,
                do_atomic_virial=do_atomic_virial,
            )
        )

    def _call_graph_triton(
        self,
        graph: Any,
        atype: torch.Tensor,
        type_embedding: torch.Tensor,
    ) -> GraphFeatures:
        """Fused graph-native environment convolution (concat / strip, attn-free).

        Bit-exact analogue of :meth:`DescrptDPA1DP.call_graph`: builds the
        per-edge environment matrix and embedding input, runs the two embedding
        GEMMs on cuBLAS, then folds the last layer, the type-pair gate (strip),
        the edge mask, the outer product and the ``segment_sum`` scatter into
        :func:`edge_conv`. The two tebd-input modes differ only in the embedding
        input (concat folds the type feature in; strip runs on the radial channel
        alone) and the gate (strip multiplies by the type-pair table, concat does
        not). Composes under ``make_fx`` / ``torch.export`` so the operator is
        baked into the pt_expt graph-form ``.pt2``.
        """
        se = self.se_atten
        strip = se.tebd_input_mode == "strip"
        n_total = atype.shape[0]
        src = graph.edge_index[0, :]
        dst = graph.edge_index[1, :]
        center_type = atype[dst]
        nei_type = atype[src]
        center_type_for_stats = center_type.clamp_min(0)
        # Per-edge env-mat 4-vector, normalized by the center (dst) atom type;
        # mean/stddev are slot-independent, so slot 0 is the canonical vector.
        # The fused operator is captured opaquely under the pt_expt trace and
        # resolves to the Triton kernel at CUDA runtime (identical to the
        # array-API ``edge_env_mat`` reference it routes to at level 0). Strip
        # also needs the per-edge switch for the type-pair gate (differentiable
        # in ``edge_vec``); the same operator emits it when ``return_sw`` is set.
        rr, sw_e = _edge_env_mat_triton(
            graph.edge_vec,
            center_type_for_stats,
            se.mean[:, 0, :],
            se.stddev[:, 0, :],
            se.rcut,
            se.rcut_smth,
            protection=se.env_protection,
            edge_mask=graph.edge_mask,
            return_sw=True,
        )  # (E, 4), (E, 1)
        ss = rr[:, 0:1]
        ng = se.neuron[-1]
        if strip:
            # Strip: the geometric net runs on the radial channel alone; the
            # type feature enters as the multiplicative gate ``1 + tt[idx] * sw``
            # applied inside edge_conv. ``tt`` is the type-pair table (built like
            # the dense strip reference); ``idx`` folds the (center, neighbor)
            # pair (two-side) or the neighbor type (one-side); ``sw`` is the
            # switch when smooth, else ones (matching the dense path).
            emb_in = ss
            tt = se.strip_type_table(type_embedding)
            gate_idx = se.strip_type_index(
                center_type, nei_type, type_embedding.shape[0]
            )
            sw_gate = (
                sw_e.reshape(-1)
                if se.smooth
                else torch.ones(rr.shape[0], dtype=rr.dtype, device=rr.device)
            )
            gated = 1
        else:
            emb_in = _concat_embedding_input(
                se, ss, center_type, nei_type, type_embedding
            )
            tt, gate_idx, sw_gate = edge_concat_gate_placeholders(rr, ng)
            gated = 0

        # Embedding net through the penultimate layer (cuBLAS); fold the final
        # layer's pre-activation into edge_conv.
        z2, h, idt, resnet_mult, act = _embedding_preactivation(se, emb_in)
        moment = edge_conv(
            z2.contiguous(),
            h.contiguous(),
            idt,
            tt.contiguous(),
            gate_idx.contiguous(),
            sw_gate.contiguous(),
            rr.contiguous(),
            dst,
            graph.edge_mask,
            n_total,
            resnet_mult,
            act,
            gated,
        )
        grrg, rot_mat = _grrg_from_moment(se, moment, (n_total,))
        grrg = grrg.to(graph.edge_vec.dtype)
        if self.concat_output_tebd:
            centers = remap_atype_to_padding(atype, type_embedding.shape[0])
            atype_embd = type_embedding[centers]
            grrg = torch.cat([grrg, atype_embd], dim=-1)
        return GraphFeatures(grrg, rot_mat)


@BaseDescriptor.register("se_atten")
@BaseDescriptor.register("dpa1")
@torch_module
class DescrptDPA1(DPA1Common, DescrptDPA1DP):
    """DPA1 descriptor with PyTorch graph and tabulated embedding kernels."""
