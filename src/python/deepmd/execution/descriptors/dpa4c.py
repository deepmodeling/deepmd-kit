# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch execution and export for DPA4C.

``deepmd.dpmodel.descriptor.dpa4c`` defines the graph algorithm and tensor
contracts. This module implements its performance-critical primitives with
native PyTorch operations and controls mixed precision and compressed
inference.
"""

import warnings
from collections.abc import (
    Callable,
    Iterator,
    Mapping,
)
from types import (
    ModuleType,
)
from typing import (
    Any,
    ClassVar,
)

import numpy as np
import torch

from deepmd.dpmodel.binding import (
    set_buffer,
)
from deepmd.dpmodel.charge_state import (
    validate_charge_state,
)
from deepmd.dpmodel.descriptor.dpa4c import DescrptDPA4C as DescrptDPA4CDP
from deepmd.dpmodel.descriptor.features import (
    GraphFeatures,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.execution.bindings.state import (
    share_parameters,
)
from deepmd.execution.descriptors.base_descriptor import (
    DescriptorModule,
)
from deepmd.execution.geometry.communication import (
    RowExchange,
    exchange_graph_rows,
)
from deepmd.execution.kernels.dispatch import (
    fused_operators_enabled,
    use_amp_infer,
)
from deepmd.execution.neighbor.contact_clamp import (
    ContactClamp,
)
from deepmd.execution.neighbor.exclude_mask import (
    PairExcludeMask,
)
from deepmd.execution.runtime.precision import (
    resolve_amp_mode,
)

from . import (
    dpa4c_nn,
    type_tables,
)
from .dpa4_nn import (
    radial,
)


class DescrptDPA4C(DescriptorModule, DescrptDPA4CDP):
    """Execute DPA4C with PyTorch layers, mixed precision and compressed kernels."""

    manages_amp: ClassVar[bool] = True
    _components = dpa4c_nn
    _type_tables = type_tables
    _radial = radial
    _mlp_cls = dpa4c_nn.SwiGLUMLP
    _contact_clamp_cls = ContactClamp
    _pair_exclude_mask_cls = PairExcludeMask

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        """Mark the first radial projection as a sparse-input layer."""
        for parameter in self.radial_embedding.layers[0].parameters():
            yield parameter, "sparse"

    #: Artifacts whose element type is not the ``float32`` the kernel consumes.
    _COMPRESSION_BUFFER_DTYPES: ClassVar[dict[str, torch.dtype]] = {
        "info": torch.float64,
        "coupling_meta": torch.int32,
        "coupling_entry": torch.int32,
    }

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Bind the autocast policy and refresh derived tables after state loads."""
        super().__init__(*args, **kwargs)
        # Eval-time AMP is opted into through the environment and captured
        # once, so a traced graph cannot depend on a later mutation.
        self.use_amp_infer = use_amp_infer()
        self._apply_autocast_policy()
        self.register_load_state_dict_post_hook(self._refresh_compression_tables)

    def _refresh_compression_tables(
        self, module: torch.nn.Module, incompatible_keys: Any
    ) -> None:
        """Rebuild derived tables after loading all of the descriptor's children."""
        if self.compress:
            self._cache_compression_tables()

    def _cache_compression_tables(self) -> None:
        """Derive operator scalars and contact edges from the current snapshot."""
        from deepmd.execution.kernels.dpa4c.tables import (
            contact_edges_input,
        )

        self._compression_scalars = (
            *self.compress_info.detach().cpu().tolist(),
            0.0 if self.contact_clamp is None else float(self.contact_clamp.inner),
        )
        with torch.inference_mode(False), torch.no_grad():
            set_buffer(
                self,
                "compress_contact_edges",
                contact_edges_input(self),
                persistent=False,
            )

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        *args: Any,
        **kwargs: Any,
    ) -> None:
        if self.compress:
            from deepmd.execution.kernels.dpa4c.tables import (
                validate_coupling_layout,
            )

            validate_coupling_layout(self, state_dict, prefix + "compress_")
            # Without snapshot metadata the configured condition must match
            # the tables. It cannot be inferred from a learned projection.
            if "default_chg_spin" in local_metadata:
                self.default_chg_spin = validate_charge_state(
                    local_metadata["default_chg_spin"]
                )
        # The angular reduction uses broadcasting and needs no stored gather
        # indices. Accept checkpoints containing these derived tables.
        for name in ("angular_channel_index", "angular_harmonic_index"):
            state_dict.pop(prefix + name, None)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, *args, **kwargs
        )
        # The CPU kernel prepares these immutable tables once per storage.
        # A state load normally copies into their existing storage; assign=True
        # can also restore aliases of it. Rebind after loading so either path
        # starts a new snapshot, without consulting tensor version counters.
        # Do not create inference tensors here: a later ordinary load must
        # still be able to copy into the buffers.
        with torch.inference_mode(False), torch.no_grad():
            for name in ("compress_data", "compress_pair_film", "compress_pair_mixing"):
                value = getattr(self, name, None)
                if prefix + name in state_dict and value is not None:
                    set_buffer(self, name, value.clone())

    def _try_call_compressed_graph(
        self,
        graph: NeighborGraph,
        atype: torch.Tensor,
        spin: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Evaluate a compressed graph with fused operators or folded charge tables."""
        if not (
            self.compress
            and not self.training
            and not self.exclude_types
            and graph.destination_order is not None
            and graph.destination_row_ptr is not None
        ):
            return None
        from deepmd.execution.kernels.dpa4c.graph_compress import (
            dpa4c_graph_compress,
            graph_layout_supported,
            op_available,
        )
        from deepmd.execution.kernels.dpa4c.profile import (
            cuda_shape_available,
        )

        if not graph_layout_supported(self):
            return None
        fused = (
            fused_operators_enabled()
            and op_available(self.spin is not None)
            and cuda_shape_available(self)
        )
        # A charge-conditioned archive must read the folded tables even when
        # the target lacks a compiled kernel for this shape.
        if not fused and self.charge_spin_embedding is None:
            return None
        # The operator conditions raw moments with its frozen type table.
        raw_spin = None if self.spin is None else self.require_spin(spin)
        return dpa4c_graph_compress(self, graph, atype, raw_spin, portable=not fused)

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: torch.Tensor,
        type_embedding: torch.Tensor | None = None,
        comm_dict: dict | None = None,
        spin: torch.Tensor | None = None,
        charge_spin: torch.Tensor | None = None,
        return_l1: bool = False,
    ) -> GraphFeatures:
        """Dispatch scalar compression when it supplies all requested features."""
        if not return_l1:
            compressed = self._try_call_compressed_graph(graph, atype, spin)
            if compressed is not None:
                return GraphFeatures(compressed)
        return super().call_graph(
            graph,
            atype,
            type_embedding=type_embedding,
            comm_dict=comm_dict,
            spin=spin,
            charge_spin=charge_spin,
            return_l1=return_l1,
        )

    @staticmethod
    def canonical_engine() -> ModuleType:
        """Return the compact canonical deployment kernels for this descriptor family."""
        from deepmd.execution.kernels.dpa4c import (
            canonical,
        )

        return canonical

    def build_edge_features(
        self,
        graph: NeighborGraph,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor | None, ...]:
        """Build the edge features under the DPA4C mixed-precision policy.

        On CUDA, ``training.enable_amp`` selects the autocast dtype for
        spin-free edge features. Evaluation and inference use ``DP_AMP_INFER``.
        Spin-conditioned features and Hessian-vector products require full
        precision. Receiver sums and readout retain their working precision.

        Parameters
        ----------
        graph
            Neighbor graph in descriptor compute precision.
        *args
            Node types, ordered-pair features, the per-edge conditioning bias
            and conditioned spins.

        Returns
        -------
        tuple
            Edge features and radial distances as in
            :meth:`deepmd.dpmodel.descriptor.dpa4c.DescrptDPA4C.build_edge_features`.
        """
        mode = resolve_amp_mode(self)
        if mode is None or not graph.edge_vec.is_cuda:
            return super().build_edge_features(graph, *args, **kwargs)
        if self.spin is not None:
            if self.training:
                warnings.warn(
                    "Spin-conditioned DPA4C uses full precision for training.",
                    stacklevel=2,
                )
            return super().build_edge_features(graph, *args, **kwargs)
        with torch.autocast("cuda", dtype=mode):
            features = super().build_edge_features(graph, *args, **kwargs)
        dtype = graph.edge_vec.dtype
        return tuple(
            None if feature is None else feature.to(dtype) for feature in features
        )

    def _apply_autocast_policy(self) -> None:
        """Let the layers inside the autocast region emit reduced precision.

        ``NativeLayer`` restores the dtype of its input after the affine map,
        which would undo autocast at every layer of the radial network. Only
        the radial trunk and the mode head sit inside the region, so only they
        are opted out of that restoration. The per-call precision policy
        selects whether autocast is active.
        """
        enabled = self.spin is None
        for layer in self.radial_embedding.layers:
            layer.autocast_output = enabled
        if self.radial_mode_head is not None:
            self.radial_mode_head.autocast_output = enabled

    # === Backend primitives ===

    def exchange_ghost_rows(
        self,
        values: torch.Tensor,
        comm_dict: dict[str, torch.Tensor] | RowExchange,
    ) -> torch.Tensor:
        """Refresh the halo of a feature matrix with shape (N, W).

        All ranks use the same Cartesian frame. Translating a node to its
        ghost image leaves its equivariant features unchanged.
        """
        return exchange_graph_rows(values, comm_dict)

    def gather_rows(
        self,
        values: torch.Tensor,
        index: torch.Tensor,
        xp: Any | None = None,
    ) -> torch.Tensor:
        """Gather rows along the leading axis.

        Parameters
        ----------
        values
            Source tensor with shape ``(N, ...)``.
        index
            Row indices with shape ``(M,)``. Every DPA4C gather addresses a
            flat node or edge axis, so a one-dimensional index suffices and
            ``index_select`` avoids the advanced-indexing path.
        xp
            Array namespace accepted by the backend-neutral hook; unused.

        Returns
        -------
        torch.Tensor
            Gathered values with shape ``(M, *values.shape[1:])``.
        """
        del xp
        return torch.index_select(values, 0, index)

    # === Statistics and parameter sharing ===

    def compute_input_stats(
        self,
        merged: Any,
        path: Any | None = None,
    ) -> None:
        """Calibrate output features without retaining an autograd graph."""
        with torch.no_grad():
            super().compute_input_stats(merged, path)

    def bind_calibration_parameters(self, source: "DescrptDPA4C") -> None:
        """Share feature weights without transferring calibrated or folded state."""
        if self.compress or source.compress:
            raise RuntimeError(
                "Compressed DPA4C snapshots cannot participate in parameter sharing."
            )
        share_parameters(self, source)

    # === Compressed-inference artifacts ===

    @classmethod
    def deserialize(cls, data: dict) -> "DescrptDPA4C":
        """Restore the descriptor and apply its autocast policy to the radial layers."""
        obj = super().deserialize(data)
        obj._apply_autocast_policy()
        return obj

    def _load_compression(self, compression: dict) -> None:
        """Restore the compressed payload on the descriptor's device."""
        from deepmd.execution.kernels.dpa4c.tables import (
            validate_coupling_layout,
        )

        artifacts = self._compression_variables(compression)
        validate_coupling_layout(self, artifacts)
        self._set_compression(artifacts)

    def _set_compression(
        self,
        artifacts: Mapping[str, torch.Tensor | np.ndarray],
    ) -> None:
        """Store immutable compressed-inference artifacts as module buffers.

        The metadata block keeps ``float64`` so that the radial table stride
        and the cutoff survive without rounding, and the angular coupling
        layout keeps ``int32``; every other artifact is the ``float32`` the
        kernel consumes.

        The operator scalars are that metadata followed by the inner fraction of
        the contact clamp, which is zero for a descriptor without one. The data
        edges of the clamp join the artifacts as one ``float32`` entry per
        ordered type pair, empty without a clamp, so that an operator call hands
        the kernels a frozen table instead of recasting one. They are runtime
        state of the descriptor rather than weights of the snapshot, so the
        buffer they land in stays out of the state dict.
        """
        device = self.stddev.device
        for name in self._COMPRESSION_BUFFER_NAMES:
            dtype = self._COMPRESSION_BUFFER_DTYPES.get(name, torch.float32)
            value = artifacts[name]
            # A restored table owns its storage, including empty optional
            # tables. An empty NumPy view can have a non-null storage address
            # and a null tensor address, which invalidates archive offsets.
            if isinstance(value, torch.Tensor):
                value = value.to(device=device, dtype=dtype)
            else:
                value = torch.tensor(value, device=device, dtype=dtype)
            set_buffer(self, f"compress_{name}", value.contiguous())
        self._cache_compression_tables()
        self.compress = True
        if self.charge_spin_embedding is not None:
            self.register_state_dict_post_hook(self._save_charge_state)

    @staticmethod
    def _save_charge_state(
        module: "DescrptDPA4C",
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
    ) -> None:
        """Keep the condition for untabulated features with the folded tables."""
        local_metadata["default_chg_spin"] = tuple(module.default_chg_spin)

    def charge_state_constants(self) -> tuple[torch.Tensor, ...]:
        """Return the folded constants in the order produced by the charge encoder."""
        if not self.compress or self.charge_spin_embedding is None:
            return ()
        from deepmd.execution.kernels.dpa4c.tables import (
            CHARGE_STATE_ARTIFACTS,
        )

        return tuple(
            getattr(self, f"compress_{name}") for name in CHARGE_STATE_ARTIFACTS
        )

    def rebuild_charge_state(
        self, charge_spin: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """Compute the tables in charge_state_constants order on the target device."""
        from deepmd.execution.kernels.dpa4c.tables import (
            CHARGE_STATE_ARTIFACTS,
            charge_state_artifacts,
        )

        artifacts = charge_state_artifacts(self, charge_spin)
        return tuple(artifacts[name] for name in CHARGE_STATE_ARTIFACTS)

    @torch.no_grad()
    def apply_charge_state(self, charge_spin: Any) -> None:
        """Rebuild the four charge-dependent tables when the frame condition changes.

        Each update evaluates all ``(T + 1) ** 2`` ordered type pairs. The
        radial table, readout projections, angular couplings, per-type spin
        scalars and output calibration remain unchanged.

        The PyTorch state dictionary stores the condition in module metadata.
        Preserve this metadata or use ``serialize`` when transferring a snapshot
        across conditions. Bare tensors require a matching default condition.

        Parameters
        ----------
        charge_spin
            Frame condition ``[charge, multiplicity]``.

        Raises
        ------
        RuntimeError
            If the descriptor is not a compressed snapshot, or carries no
            charge conditioning.
        """
        if not self.compress:
            raise RuntimeError(
                "For an uncompressed DPA4C model with charge conditioning, "
                "pass `charge_spin` to the forward call."
            )
        if self.charge_spin_embedding is None:
            raise RuntimeError(
                "This DPA4C was not built with `add_chg_spin_ebd`, so it has "
                "no charge state to apply."
            )
        from deepmd.execution.kernels.dpa4c.tables import (
            build_charge_state_artifacts,
        )

        state, artifacts = build_charge_state_artifacts(self, charge_spin)
        for name, value in artifacts.items():
            set_buffer(self, f"compress_{name}", value)
        self.default_chg_spin = state

    def set_stat_mean_and_stddev(self, mean: Any, stddev: Any) -> None:
        """Update output calibration and its compressed snapshot."""
        super().set_stat_mean_and_stddev(mean, stddev)
        if self.compress:
            from deepmd.execution.kernels.dpa4c.tables import (
                output_calibration,
            )

            mu, inv_std = output_calibration(self, self.compress_output_mean.device)
            set_buffer(self, "compress_output_mean", mu)
            set_buffer(self, "compress_output_inv_std", inv_std)

    def train(self, mode: bool = True) -> "DescrptDPA4C":
        """Set training mode while preserving compression immutability."""
        if mode and self.compress:
            raise RuntimeError(
                "A compressed DPA4C descriptor is an immutable inference "
                "snapshot and cannot re-enter training mode."
            )
        return super().train(mode)

    def compression_needs_min_nbor_dist(self) -> bool:
        """Return whether compression consumes the minimum neighbor distance.

        Returns
        -------
        bool
            Always ``False``. The radial table spans ``[0, rcut]``, a domain
            fixed by the cutoff rather than by the training data, so the
            caller can skip the neighbor-statistics pass.
        """
        return False

    def auto_compression_ineligibility_reason(self) -> str | None:
        """Return the configuration constraint preventing a compressed snapshot."""
        from deepmd.execution.kernels.dpa4c.canonical import (
            requires_canonical_compression,
        )
        from deepmd.execution.kernels.dpa4c.graph_compress import (
            graph_operator_eligible,
            op_available,
        )
        from deepmd.execution.kernels.dpa4c.tables import (
            compression_ineligibility_reason,
        )

        reason = compression_ineligibility_reason(self)
        # The canonical route checks its operators and shapes on the complete
        # model, after folding case embeddings. It needs no generic graph kernel.
        if reason or requires_canonical_compression(self):
            return reason
        if not graph_operator_eligible(self) or not op_available(self.spin is not None):
            return "the target lacks a compressed operator for this descriptor"
        return None

    def validate_compression(self) -> None:
        """Check the descriptor profile and charge state before building tables."""
        from deepmd.execution.kernels.dpa4c.tables import (
            compression_ineligibility_reason,
        )

        reason = compression_ineligibility_reason(self)
        if reason is not None:
            raise ValueError(reason)

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 1.0,
        table_stride_1: float = 0.002,
        table_stride_2: float = 0.002,
        check_frequency: int = -1,
    ) -> None:
        """Build the compressed DPA4C tables for the current weights.

        A charge-conditioned descriptor folds ``default_chg_spin`` into the
        frozen type and ordered pair tables. The snapshot therefore evaluates
        that one charge state at no runtime cost, and moves to another through
        :meth:`apply_charge_state` rather than through a second compression.

        Parameters
        ----------
        min_nbor_dist
            Minimum neighbor distance accepted by the common compression ABI.
            DPA4C tabulates the finite DPA4 radial basis from zero to ``rcut``
            and therefore does not use this value.
        table_extrapolate
            Common compression parameter; unused because the C³ radial map is
            exactly zero beyond ``rcut``.
        table_stride_1
            Uniform radial spline spacing in Å.
        table_stride_2
            Common two-region table spacing; unused by the uniform DPA4C table.
        check_frequency
            Common overflow-check setting; unused because the radial domain is
            bounded analytically.

        Raises
        ------
        ValueError
            If compression is already enabled, the descriptor excludes type
            pairs, the model lacks a supported float32 layout, or
            ``table_stride_1`` is nonpositive. A charge-conditioned model
            also requires a valid ``default_chg_spin``.
        """
        del min_nbor_dist, table_extrapolate, table_stride_2, check_frequency
        from deepmd.execution.kernels.dpa4c.tables import (
            build_compression_artifacts,
        )

        self._set_compression(build_compression_artifacts(self, table_stride_1))

    def fused_energy_force_graph(
        self,
        fitting: Any,
        graph: NeighborGraph,
        atype: torch.Tensor,
        ownership: torch.Tensor,
        get_atom_bias: Callable[[], torch.Tensor],
        do_atomic_virial: bool,
        spin: torch.Tensor | None = None,
        pair_table: torch.Tensor | None = None,
    ) -> (
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]
        | None
    ):
        """Evaluate the inference-only compressed energy-force composition.

        Return ``None`` if the model, target or graph cannot use the fused
        operator so the caller can use autograd. The trailing output is the
        magnetic force, empty for a spin-free model.
        Only a selected kernel evaluates the isolated-site bias.
        ``pair_table`` carries the truncated analytical pair potential of a
        bridged model, which the backward edge scan evaluates alongside the
        descriptor.
        """
        if (
            self.training
            or not self.compress
            or bool(self.exclude_types)
            or graph.destination_order is None
            or graph.destination_row_ptr is None
            or graph.source_order is None
            or graph.source_row_ptr is None
        ):
            return None
        from deepmd.execution.kernels.dpa4c.graph_compress import (
            dpa4c_graph_compress_energy_force,
            ef_op_available,
            graph_operator_eligible,
        )
        from deepmd.execution.kernels.fitting.graph import (
            FittingLayout,
            fitting_layout,
        )

        if (
            not ef_op_available(self.spin is not None)
            or not graph_operator_eligible(self)
            or not isinstance(
                layout := fitting_layout(fitting, gated=False), FittingLayout
            )
        ):
            return None
        return dpa4c_graph_compress_energy_force(
            self,
            layout.pack(),
            graph,
            atype,
            ownership,
            get_atom_bias(),
            atype.shape[0],
            do_atomic_virial,
            None if self.spin is None else self.require_spin(spin),
            pair_table,
        )
