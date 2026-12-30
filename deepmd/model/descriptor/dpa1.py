# SPDX-License-Identifier: LGPL-3.0-or-later
import dataclasses
from collections.abc import (
    Callable,
    Iterator,
)
from types import (
    ModuleType,
)
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.binding import (
    set_buffer,
)
from deepmd.dpmodel.descriptor.dpa1 import DescrptBlockSeAtten as DescrptBlockSeAttenDP
from deepmd.dpmodel.descriptor.dpa1 import DescrptDPA1 as DescrptDPA1DP
from deepmd.dpmodel.descriptor.dpa1 import GatedAttentionLayer as GatedAttentionLayerDP
from deepmd.dpmodel.descriptor.dpa1 import (
    NeighborGatedAttention as NeighborGatedAttentionDP,
)
from deepmd.dpmodel.descriptor.dpa1 import (
    NeighborGatedAttentionLayer as NeighborGatedAttentionLayerDP,
)
from deepmd.dpmodel.descriptor.dpa1 import (
    load_attention_tables,
)
from deepmd.dpmodel.descriptor.features import (
    GraphFeatures,
)
from deepmd.dpmodel.nn.type_embed import (
    remap_atype_to_padding,
)
from deepmd.dpmodel.stats.env_mat import (
    merge_env_stat,
)
from deepmd.execution.neighbor.exclude_mask import (
    PairExcludeMask,
)
from deepmd.execution.neighbor.selection import (
    UpdateSel,
)
from deepmd.execution.runtime.precision import (
    supports_block_kernels,
)
from deepmd.kernels.cuda.dpa1.graph_compress import (
    dpa1_graph_compress,
)
from deepmd.kernels.cuda.dpa1.graph_compress import (
    op_available as cuda_compress_available,
)
from deepmd.kernels.cuda.dpa1.graph_descriptor import (
    dpa1_graph_descriptor,
)
from deepmd.kernels.cuda.dpa1.graph_descriptor import (
    op_available as cuda_descriptor_available,
)
from deepmd.kernels.tabulate_ops import (
    tabulate_points,
)
from deepmd.kernels.triton.dpa1.activation import (
    ACT_CODES,
    TRITON_AVAILABLE,
)
from deepmd.kernels.triton.dpa1.edge_conv import (
    concat_gate_placeholders,
    edge_conv,
)
from deepmd.kernels.triton.dpa1.gemm_fp16x3 import (
    embed_last_gemm,
)
from deepmd.kernels.triton.env_mat import edge_env_mat as _edge_env_mat_triton
from deepmd.kernels.utils import (
    backend_device_type,
    cuda_infer_level,
    triton_infer_level,
)
from deepmd.model.descriptor.base_descriptor import (
    DescriptorModule,
    GraphLowerState,
)
from deepmd.model.module import (
    Module,
)
from deepmd.model.nn.type_embed import (
    TypeEmbedNet,
)


class GatedAttentionLayer(Module, GatedAttentionLayerDP):
    """Projected gated attention with trainable input and output projections."""


class NeighborGatedAttentionLayer(Module, NeighborGatedAttentionLayerDP):
    """Residual attention and layer normalization for one neighbor update."""

    _attention_cls = GatedAttentionLayer


class NeighborGatedAttention(Module, NeighborGatedAttentionDP):
    """Ordered stack of neighbor updates."""

    network_type = NeighborGatedAttentionLayer


class DescrptBlockSeAtten(DescriptorModule, DescrptBlockSeAttenDP):
    """Embedding and attention state shared by DPA1 and DPA2 RepInit."""

    _pair_exclude_mask_cls = PairExcludeMask
    _attention_cls = NeighborGatedAttention

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        """Optimize the scale of each higher angular degree with Adam."""
        if self.adam_degree_gain_raw is not None:
            yield self.adam_degree_gain_raw, "adam"


def _has_graph_fields(graph: Any, fields: tuple[str, ...]) -> bool:
    return all(getattr(graph, field, None) is not None for field in fields)


_DESTINATION_CSR_FIELDS = ("destination_order", "destination_row_ptr")
_DUAL_CSR_FIELDS = (
    *_DESTINATION_CSR_FIELDS,
    "source_order",
    "source_row_ptr",
)


def _embedding_preactivation(
    se: DescrptBlockSeAtten, emb_in: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Prepare the final embedding layer for the Triton edge convolution."""
    *head, last = se.embeddings[0].layers
    h = emb_in
    for layer in head:
        h = layer(h)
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

    _tabulate_points = staticmethod(tabulate_points)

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
        from deepmd.export.tabulate import (
            DPTabulate,
        )

        with torch.no_grad():
            gates = block.strip_type_table(self.type_embedding())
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

        set_buffer(self, "type_embd_data", gates)
        self.geo_compress = block.attn_layer == 0
        self.compress = True


class DPA1Common(AttentionCompression, DescriptorModule):
    """PyTorch execution and state for DPA1 and the stripped attention descriptor."""

    _block_cls = DescrptBlockSeAtten
    _type_embedding_cls = TypeEmbedNet
    _update_sel_cls = UpdateSel
    _load_compress_data = load_attention_tables
    supports_fused_energy_only = True

    def graph_output_dtype(self, xp: Any, edge_dtype: torch.dtype) -> torch.dtype:
        """The full-neighborhood path returns features in the statistics precision."""
        return self.se_atten.mean.dtype

    @staticmethod
    def canonical_engine() -> ModuleType:
        """Return the compact canonical deployment kernels for this descriptor family."""
        from deepmd.kernels.cuda.dpa1 import (
            canonical,
        )

        return canonical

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
        if shared_level not in (0, 1):
            raise NotImplementedError
        self.type_embedding = base_class.type_embedding
        if shared_level == 0:
            if not resume:
                merge_env_stat(base_class.se_atten, self.se_atten, model_prob)
            self.se_atten = base_class.se_atten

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

    def call_graph(
        self,
        graph: Any,
        atype: torch.Tensor,
        type_embedding: torch.Tensor | None = None,
        static_nnei: int | None = None,
        comm_dict: dict | None = None,
    ) -> GraphFeatures:
        """Evaluate bounded and full neighborhoods using their respective moments.

        Ranked graphs retain per-slot statistics and vacant rows in the shared
        descriptor. Geometrically compressed models evaluate the radial table
        on the resulting rows.

        Full-neighborhood kernels use a single statistics row per type. CUDA
        kernels accept the incoming edge precision directly, while the Triton
        convolution and reference implementations evaluate the environment in
        the statistics precision. Attention-free models use the tabulated path
        for geometric compression and the embedding network otherwise.
        ``static_nnei`` gives the width for fixed-shape attention pairs.
        """
        full = graph.selection is None
        fused = (
            full
            and not self.training
            and type_embedding is not None
            and supports_block_kernels(self.training)
        )
        if fused and cuda_infer_level() >= 1 and self._fused_eligible("cuda"):
            kernel = self._cuda_forward(graph, backward=True)
            if kernel is not None:
                return GraphFeatures(*kernel(self, graph, atype, type_embedding))

        # Full graphs return features at model precision. Ranked graphs
        # preserve the fitting input precision in the shared descriptor.
        if full:
            prec = self.graph_output_dtype(torch, graph.edge_vec.dtype)
            if graph.edge_vec.dtype != prec:
                graph = dataclasses.replace(graph, edge_vec=graph.edge_vec.to(prec))
        if (
            fused
            and TRITON_AVAILABLE
            and triton_infer_level() >= 1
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

    def supports_fused_compression(self) -> bool:
        """Whether the deployment target can fuse the tabulated full neighborhood."""
        return (
            self.geo_compress
            and backend_device_type() == "cuda"
            and self._fused_eligible("cuda")
            and cuda_compress_available()
        )

    def _cuda_forward(
        self, graph: Any, *, backward: bool
    ) -> Callable[..., tuple[torch.Tensor, torch.Tensor]] | None:
        """Select the CUDA implementation for this layout and derivative request."""
        if self.geo_compress:
            if _has_graph_fields(
                graph, _DESTINATION_CSR_FIELDS
            ) and cuda_compress_available(backward=backward):
                return dpa1_graph_compress
        elif cuda_descriptor_available(backward=backward):
            return dpa1_graph_descriptor
        return None

    def _fused_eligible(self, backend: str) -> bool:
        """Check specialization constraints of the full-neighborhood kernels.

        The edge kernels do not implement per-descriptor exclusions or
        attention. Their environment basis has four components. CUDA embeds
        the complete MLP in registers, while Triton fuses only its final
        activation and the edge reduction.
        """
        se = self.se_atten
        if se.attn_layer != 0 or se.lmax != 1 or se.exclude_types:
            return False
        layers = se.embeddings[0].layers
        if backend == "cuda":
            if self.geo_compress:
                # The tabulated kernel replaces the embedding MLP, so its width
                # stack is unconstrained; only the table width (``neuron[-1]``)
                # matters, served up to 256 by the padded bucket dispatch.
                return (
                    se.tebd_input_mode == "strip"
                    and se.mean.dtype == torch.float32
                    and self.compress_data[0].dtype == torch.float32
                    and self.type_embd_data.dtype == torch.float32
                    and int(se.neuron[-1]) <= 256
                    and 0 < int(se.axis_neuron) <= min(16, int(se.neuron[-1]))
                )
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
            )
        return (
            not self.geo_compress
            and se.tebd_input_mode in ("strip", "concat")
            and str(layers[-1].activation_function).lower() in ACT_CODES
        )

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
        from deepmd.kernels.graph_fitting import (
            fitting_eligible,
            graph_fitting,
        )

        if not (self._fused_eligible("cuda") and fitting_eligible(fit, gated=False)):
            return None
        if not compute_force:
            from deepmd.kernels.edge_force_virial import (
                frame_scalar_sum,
                frame_scalar_sum_available,
            )
            from deepmd.kernels.graph_fitting import op_available as fitting_available

            if not (fitting_available(backward=False) and frame_scalar_sum_available()):
                return None
            forward = self._cuda_forward(graph, backward=False)
            if forward is None:
                return None
            descriptor, _ = forward(
                self, graph, atype, self.type_embedding(), write_rotation=False
            )
            raw = graph_fitting(fit, descriptor, atype, atom_bias)[fit.var_name]
            atom_energy = raw * ownership[:, None]
            energy = frame_scalar_sum(atom_energy, graph.n_node)
            empty = descriptor.new_empty(0)
            return energy, atom_energy, empty, empty, empty, empty
        if not _has_graph_fields(graph, _DUAL_CSR_FIELDS):
            return None
        if self.geo_compress:
            from deepmd.kernels.cuda.dpa1.graph_compress import (
                dpa1_graph_compress_energy_force,
                ef_op_available,
                mega_eligible,
            )

            if not (ef_op_available() and mega_eligible(self)):
                return None
            kernel = dpa1_graph_compress_energy_force
        else:
            from deepmd.kernels.cuda.dpa1.graph_energy_force import (
                dpa1_graph_energy_force,
                op_available,
            )

            if not op_available():
                return None
            kernel = dpa1_graph_energy_force
        return _without_magnetic_force(
            kernel(
                self,
                fit,
                graph,
                atype,
                self.type_embedding(),
                ownership,
                atom_bias,
                node_capacity=atype.shape[0],
                do_atomic_virial=do_atomic_virial,
            )
        )

    def _call_graph_triton(
        self,
        graph: Any,
        atype: torch.Tensor,
        type_embedding: torch.Tensor,
    ) -> GraphFeatures:
        """Evaluate the attention-free full neighborhood using Triton.

        The embedding GEMMs run on cuBLAS. The edge convolution combines
        the final activation, optional strip gate, mask and moment reduction.
        """
        se = self.se_atten
        strip = se.tebd_input_mode == "strip"
        n_total = atype.shape[0]
        src = graph.edge_index[0, :]
        dst = graph.edge_index[1, :]
        center_type = atype[dst]
        nei_type = atype[src]
        center_type_for_stats = center_type.clamp_min(0)
        # Full neighborhoods normalize every edge using row zero of the
        # center statistics. The strip gate also differentiates the switch.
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
            # The gate is 1 + tt[index] * sw. Two-sided tables flatten
            # (center, neighbor) indices in row-major order.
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
            ntypes = type_embedding.shape[0]
            neighbor = remap_atype_to_padding(nei_type, ntypes)
            features = [ss, type_embedding[neighbor]]
            if not se.type_one_side:
                center = remap_atype_to_padding(center_type, ntypes)
                features.append(type_embedding[center])
            emb_in = torch.cat(features, dim=-1)
            tt, gate_idx, sw_gate = concat_gate_placeholders(rr, ng)
            gated = 0

        # The edge convolution consumes the final pre-activation and residual.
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
        # Contract the four-component moment with its first axis channels.
        moment = moment / se.nnei
        gr = moment.transpose(1, 2)
        rot_mat = gr[:, :, 1:4]
        grrg = torch.matmul(gr, moment[:, :, : se.axis_neuron])
        grrg = grrg.reshape(n_total, ng * se.axis_neuron).to(graph.edge_vec.dtype)
        if self.concat_output_tebd:
            centers = remap_atype_to_padding(atype, type_embedding.shape[0])
            grrg = torch.cat([grrg, type_embedding[centers]], dim=-1)
        return GraphFeatures(grrg, rot_mat)


class DescrptDPA1(DPA1Common, DescrptDPA1DP):
    """DPA1 descriptor with PyTorch graph and tabulated embedding kernels."""
