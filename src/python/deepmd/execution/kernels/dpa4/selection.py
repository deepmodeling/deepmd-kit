# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select complete and partial DPA4 operations for a given execution context."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
)
from functools import (
    partial,
)
from types import (
    MappingProxyType,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import torch

from deepmd.dpmodel.definition.precision import (
    get_xp_precision,
)
from deepmd.dpmodel.descriptor.dpa4.convolution.edge_cache import (
    EdgeCache,
    _edge_cache_from_arrays,
)
from deepmd.dpmodel.descriptor.dpa4.convolution.mixing import (
    DynamicRadialDegreeMixer,
    SO2Linear,
)
from deepmd.dpmodel.descriptor.dpa4.convolution.so2 import (
    SO2Convolution,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.gating import (
    GatedActivation,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.norm import (
    EquivariantRMSNorm,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.wigner import (
    WignerDCalculator,
)
from deepmd.dpmodel.descriptor.dpa4.grid.network import (
    BaseGridNet,
    S2GridNet,
    SO3GridNet,
)
from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
    DescrptDPA4,
)
from deepmd.dpmodel.descriptor.dpa4.network.embedding import (
    GeometricInitialEmbedding,
)
from deepmd.dpmodel.descriptor.dpa4.network.ffn import (
    EquivariantFFN,
)
from deepmd.dpmodel.descriptor.dpa4.network.functions import (
    DPA4Functions,
)
from deepmd.dpmodel.descriptor.embedding import (
    type_tables,
)
from deepmd.execution.kernels.device.nv.launch.policy import (
    cuda_infer_level,
    cuda_train_level,
    triton_infer_level,
    triton_train_level,
    use_cute_infer,
    use_cutile_infer,
)
from deepmd.execution.runtime.precision import (
    _autocast_dtype,
    activation_checkpointing_enabled,
    evaluation_amp_enabled,
    hvp_method,
    supports_block_kernels,
)
from deepmd.execution.runtime.target import (
    is_nvidia,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
)

from .convolution import (
    KernelTarget,
    bind_convolution,
    bind_diagonal_matmul,
    bind_mix_compact,
)
from .topology import (
    cached_edge_csr,
    canonical_slot_csr,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.dpmodel.neighbor.local.graph import (
        NeighborGraph,
    )
    from deepmd.execution.kernels.device.nv.dpa4.cuda.edge_radial import (
        EdgeRadialCuda,
    )
    from deepmd.execution.kernels.device.nv.dpa4.cuda.wigner_dense import (
        WignerDenseCuda,
    )


def bind_gated_activation(
    layer: GatedActivation, target: KernelTarget
) -> Callable | None:
    # Wider layouts exceed the measured register budget for a focus
    # stream. Leave those expressions available to compiler fusion.
    register_footprint_ok = layer.channels <= 32 or (
        layer.channels <= 64 and layer.lmax <= 3
    )
    if (
        1 <= layer.lmax <= 6
        and layer.mmax == 1
        and layer.layout == "fndc"
        and layer.activation_function == "silu"
        and not layer.mlp_bias
        and layer.experts is None
        and register_footprint_ok
        and target.triton_enabled
    ):
        from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.gated_activation import (
            fused_gated_activation,
        )

        return partial(gated_activation, target=target, kernel=fused_gated_activation)
    return None


def gated_activation(
    layer: GatedActivation,
    x: torch.Tensor,
    gate: torch.Tensor | None = None,
    route: Any = None,
    *,
    target: KernelTarget,
    kernel: Callable,
) -> torch.Tensor | None:
    if gate is None and target.triton_active(layer, x):
        n_focus, n_edge = x.shape[0], x.shape[1]
        weight = layer.gate_linear.weight.view(
            layer.channels, layer.n_focus, layer.lmax * layer.channels
        )
        out = kernel(
            x.reshape(n_focus, n_edge, x.shape[2] * x.shape[3]).contiguous(),
            weight.permute(1, 0, 2).contiguous(),
            weight.permute(1, 2, 0).contiguous(),
            layer.lmax,
            layer.channels,
        )
        return out.view_as(x)
    return None


def bind_equivariant_norm(
    layer: EquivariantRMSNorm, target: KernelTarget
) -> Callable | None:
    # One program reduces one packed node. The largest tile spans
    # 64 values per lane across eight warps.
    width = (layer.lmax + 1) ** 2 * layer.channels
    if target.triton_train and layer.n_focus == 1 and width <= 16384:
        from deepmd.execution.kernels.device.nv.launch.triton_operands import (
            TRITON_AVAILABLE,
        )

        if TRITON_AVAILABLE:
            return equivariant_norm
    return None


def equivariant_norm(layer: EquivariantRMSNorm, x: torch.Tensor) -> torch.Tensor | None:
    if (
        not layer.training
        or not supports_block_kernels(layer.training)
        or not isinstance(x, torch.Tensor)
        or not x.is_cuda
        or x.shape[1:] != (layer.balance_weight.numel(), 1, layer.channels)
        or layer.balance_weight.dtype != torch.float32
        or x.dtype not in (torch.float32, torch.bfloat16)
    ):
        return None
    from deepmd.execution.kernels.device.nv.dpa4.triton.node.equivariant_rms import (
        equivariant_rms,
    )

    # A slice of active degrees can have a non-dense node stride.
    state = x.float()
    if state.stride(-1) != 1 or state.stride(1) != layer.channels:
        state = state.contiguous()
    y = equivariant_rms(state, layer.balance_weight.contiguous(), layer.eps)
    scale = layer.adam_scale.index_select(0, layer.expand_index)
    return (y * scale + layer.scalar_mask * layer.bias).to(x.dtype)


def bind_zonal_product(
    layer: GeometricInitialEmbedding, target: KernelTarget
) -> Callable | None:
    # === Fused message-and-scatter operator ===
    # The reference composition materializes the per-edge message, an
    # (E, D-1, C) tensor that dominates the cost of this module. The fused
    # operator keeps it in registers and reduces through the destination CSR.
    if (
        target.cuda_infer >= 1
        and get_xp_precision(torch, layer.precision) is torch.float32
    ):
        from deepmd.execution.kernels.device.nv.dpa4.cuda.zonal_scatter import (
            OPERATORS,
            op_available,
            supported,
        )

        if op_available() and supported(layer.lmax, layer.ebed_dim - 1, layer.channels):
            return ZonalProduct(target, OPERATORS)
    return None


@dataclass(frozen=True)
class ZonalProduct:
    """CUDA zonal embedding and its pullback."""

    target: KernelTarget
    operators: tuple[str, ...]

    def __call__(
        self,
        layer: GeometricInitialEmbedding,
        n_nodes: int | torch.SymInt,
        edge_cache: Any,
        radial_feat: torch.Tensor,
        zonal_coupling: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Fuse the unmasked zonal product and destination reduction when supported."""
        if (
            layer.training
            or layer.lmax == 0
            or edge_cache.edge_mask is not None
            or edge_cache.csr_cache is None
            or not is_nvidia(self.target.device(radial_feat))
            or not supports_block_kernels(layer.training)
        ):
            return None

        from deepmd.execution.kernels.device.nv.dpa4.cuda.zonal_scatter import (
            zonal_scatter,
        )

        if zonal_coupling is None:
            zonal_coupling = layer.zonal_rows(edge_cache.Dt_full, layer.ebed_dim - 1)

        # === Step 1. Destination CSR, shared with every other edge consumer ===
        order, row_ptr = cached_edge_csr(edge_cache, "dst", n_nodes)

        # === Step 2. Fused message build, reduction, padding and normalization ===
        # The operator emits the packed node layout already normalized, so the
        # scalar row and the degree scaling cost no extra pass. The scaling is
        # differentiated: the smooth degree is a sum over the cutoff envelope
        # and carries a gradient back to the geometry.
        return zonal_scatter(
            zonal_coupling,
            radial_feat,
            edge_cache.dst,
            order,
            row_ptr,
            edge_cache.inv_sqrt_deg.reshape(-1),
            n_nodes,
            accumulate_double=edge_cache.accumulation_dtype == torch.float64,
        )  # (N, D, C)


def _accelerated_monomials(
    layer: WignerDCalculator,
    edge_quaternion: torch.Tensor,
    exp_name: str,
    max_power: int,
    *,
    target: KernelTarget,
) -> torch.Tensor | None:
    """Evaluate a supported inference basis on the selected CUDA backend."""
    exponents = layer._monomial_exponents_flat.get(exp_name)
    use_cutile = target.cutile and edge_quaternion.is_cuda
    use_triton = target.triton_infer and is_nvidia(target.device(edge_quaternion))
    if (
        exponents is not None
        and not layer.training
        and (use_triton or use_cutile)
        and supports_block_kernels(layer.training)
    ):
        if use_cutile:
            from deepmd.execution.kernels.device.nv.dpa4.cutile.wigner_monomials import (
                wigner_monomials as monomial_basis,
            )
        else:
            from deepmd.execution.kernels.device.nv.dpa4.triton.rotation.wigner_monomials import (
                wigner_monomials as monomial_basis,
            )

        return monomial_basis(edge_quaternion, exponents, max_power)
    return None


def _antipodal_half(
    points: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Keep one point of every antipodal pair and fold the partner weight into it.

    Returns ``None`` when the set is not closed under exact inversion with
    matching weights, in which case halving the sphere would not integrate an
    even integrand exactly. The nearest antipode must lie within ``1e-6`` of
    the exact inversion: a merely nearby point would shift the quadrature
    without any weight change to reveal it.
    """
    used = np.zeros(len(points), dtype=bool)
    keep: list[int] = []
    for index in range(len(points)):
        if used[index]:
            continue
        partner = int(np.abs(points + points[index]).max(axis=1).argmin())
        if (
            partner == index
            or used[partner]
            or np.linalg.norm(points[partner] + points[index]) > 1e-6
            or abs(weights[partner] - weights[index]) > 1e-12
        ):
            return None
        used[index] = True
        used[partner] = True
        keep.append(index)
    index_array = np.asarray(keep)
    return points[index_array], 2.0 * weights[index_array]


def prepare_sphere_grid(module: Any) -> None:
    """Substitute a smaller quadrature only if its product tensor agrees.

    Two reductions are attempted. A full product quadrature of the model degree
    may replace a larger checkpoint grid when every entry of the bilinear
    coefficient map agrees. A parity grid whose bilinear product splits into
    even and odd degree reads may instead keep one point of every antipodal
    pair with the partner weight folded in: even output rows pair operands of
    equal parity and odd output rows pair operands of opposite parity, so every
    retained integrand stays even and the halved quadrature is exact. The
    entries outside that split vanish for an inversion-closed rule and are
    never evaluated by the parity kernel.
    """
    from deepmd.dpmodel.math.lebedev import (
        product_quadrature,
    )
    from deepmd.execution.kernels.dpa4.grid import (
        GRID_PRODUCT_ATOL,
        GRID_PRODUCT_RTOL,
        product_tensor,
    )

    projector = module.projector
    if projector.n_frames != 1 or module._project_inversion or projector.lmax > 6:
        return
    points, weights = product_quadrature(projector.lmax)
    to_original = to_numpy_array(module._to_grid_mat)
    from_original = to_numpy_array(module._from_grid_mat)
    dtype = to_original.dtype

    # The actual checkpoint can use a deliberately underintegrated grid, or a
    # truncated order layout. Compare every coefficient of its bilinear map.
    # The contraction reads both tables in (grid, coefficient) order.
    original = product_tensor(to_original, from_original.T)
    parity = module._grid_parity()
    retained = (
        parity[:, None, None] ^ parity[None, :, None] ^ parity[None, None, :]
    ) == 0
    scale = float(np.abs(original[retained]).max()) if retained.any() else 0.0
    # A single branch has unit routing probability. The two input maps
    # preserve its bilinear product and coefficient parity.
    pair_branch = getattr(module.grid_op, "n_branches", 1) == 1
    bilinear = module.parity and module.op_type != "mlp" and pair_branch
    candidates = []
    if bilinear:
        half = _antipodal_half(points, weights)
        if half is not None:
            candidates.append((half[0], half[1], True))
    candidates.append((points, weights, False))
    for candidate, candidate_weights, halved in candidates:
        if len(candidate) >= module._grid_size:
            continue
        to_grid, from_grid = projector.sphere_projection_matrices(
            candidate, candidate_weights
        )
        matrices = (
            np.ascontiguousarray(to_grid, dtype=dtype),
            np.ascontiguousarray(from_grid, dtype=dtype),
        )
        tensor = product_tensor(matrices[0], matrices[1].T)
        if halved:
            # The parity kernel evaluates only the retained parity triples; the
            # omitted ones are zero for an inversion-closed rule, a property of
            # the checkpoint grid itself rather than of the halved candidate.
            agrees = np.allclose(
                tensor[retained],
                original[retained],
                rtol=GRID_PRODUCT_RTOL,
                atol=GRID_PRODUCT_ATOL,
            ) and bool(np.abs(original[~retained]).max(initial=0.0) <= 1e-6 * scale)
        else:
            agrees = np.allclose(
                tensor, original, rtol=GRID_PRODUCT_RTOL, atol=GRID_PRODUCT_ATOL
            )
        if not agrees:
            continue
        # The reduced grid keeps one point per antipodal pair. Project
        # by parity so every retained integrand is even.
        module._set_grid_projection(matrices, antipodal_half=halved)
        return


@dataclass(frozen=True)
class GridProduct:
    """Pair product and its matching scalar quadrature on one grid."""

    layer: BaseGridNet
    inference: Callable | None
    training: Callable | None
    analysis: torch.Tensor
    full_readout: bool
    operators: tuple[str, ...]

    def product(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        # Ordinary multi-branch products mix the fields before analysis.
        # Inversion-projected branches mix the resulting coefficients.
        layer = self.layer
        kernel = self.training if layer.training else self.inference
        if layer.training and kernel is not None:
            from deepmd.execution.kernels.device.nv.launch.triton_operands import (
                supports_tensor,
            )

            if not supports_tensor(left) or (left.shape[-1] // layer.n_frames) % 32:
                kernel = None
        if (
            kernel is not None
            and (weights is None or layer._project_inversion)
            and supports_block_kernels(layer.training)
            and left.shape == right.shape
        ):
            coeff = kernel(
                left,
                right,
                layer._to_grid_mat,
                self.analysis,
                layer.n_frames,
                layer._grid_order,
                layer._grid_even_count,
            )
            if coeff is not None:
                return layer._mix_parity_branches(coeff, weights)
        return layer._pair_grid(left, right, weights)


@torch.inference_mode(False)
def bind_grid(layer: BaseGridNet, target: KernelTarget) -> GridProduct | None:
    """Choose products and pack analysis for the selected quadrature."""
    if layer.projector.to_grid_mat.dtype != torch.float32:
        return None
    slots = layer.projector.coeff_dim
    inference, full, operators = None, False, ()
    if target.cuda_infer >= 1:
        inference, full, operators = _cuda_product(layer, slots, target)
    training = None
    # Inversion uses disjoint parity tiles at every width. Ordinary
    # training grids cross the measured fusion threshold at 75 slots.
    if target.triton_train and (layer._project_inversion or slots >= 75):
        from deepmd.execution.kernels.device.nv.launch.triton_operands import (
            TRITON_AVAILABLE,
        )

        if TRITON_AVAILABLE:
            from deepmd.execution.kernels.device.nv.dpa4.triton.node.grid_pair import (
                grid_pair_train,
            )

            training = grid_pair_train
    if inference is None and training is None:
        return None
    return GridProduct(
        layer,
        inference,
        training,
        layer._from_grid_mat.mT.contiguous(),
        full,
        operators,
    )


def _cuda_product(
    layer: BaseGridNet, slots: int, target: KernelTarget
) -> tuple[Callable | None, bool, tuple[str, ...]]:
    """Choose the CUDA product and its scalar quadrature convention."""
    from deepmd.execution.kernels.device.nv.dpa4.cuda.grid_pair import (
        FULL_READOUT_SLOTS,
        OPERATORS,
        SUPPORTED_PARITY_SLOTS,
        SUPPORTED_SLOTS,
        coefficient_grid_pair,
        op_available,
    )

    if not op_available():
        return None, False, ()
    even = layer._grid_even_count
    if even:
        supported = (slots, even) in SUPPORTED_PARITY_SLOTS
    else:
        supported = slots in SUPPORTED_SLOTS
    if not supported:
        return None, False, ()
    product = coefficient_grid_pair
    if target.export_device is not None:
        product = partial(coefficient_grid_pair, target_device=target.export_device)
    full = not even or layer.channels % 32 == 0
    if layer._scalar_product_weight is None:
        full_readout = full
    elif layer.projector.lebedev_precision < 2 * layer.lmax:
        # The CUDA scalar readout uses quadrature on selected layouts
        # even if the channel width prevents fusion. With underintegration
        # this differs from the Haar contraction used in training.
        full_readout = slots in FULL_READOUT_SLOTS
    else:
        full_readout = full and layer.n_frames != 1
    return product, full_readout, OPERATORS


@dataclass(frozen=True)
class Geometry:
    """Edge operators and packed rotation providers shared across blocks."""

    target: KernelTarget
    radial: EdgeRadialCuda | None
    wigner: WignerDenseCuda | None
    inference_runs: Any
    training_runs: Any
    csr: Callable | None

    def operators(self, descriptor: DescrptDPA4) -> tuple[str, ...]:
        """Identify the radial and dense rotation calls used by the edge cache."""
        names = () if self.radial is None else self.radial.operators
        if self.wigner is not None and self.uses_dense_wigner(descriptor):
            return (*names, *self.wigner.operators)
        return names

    def uses_dense_wigner(self, descriptor: DescrptDPA4) -> bool:
        return descriptor._need_full_wigner and self.provider(descriptor) is None

    def provider(self, descriptor: DescrptDPA4) -> Any:
        if not supports_block_kernels(descriptor.training):
            return None
        if descriptor.training:
            return self.training_runs
        return None if evaluation_amp_enabled() else self.inference_runs

    def build(
        self,
        descriptor: DescrptDPA4,
        graph: NeighborGraph,
        *,
        edge_vec: torch.Tensor,
        functions: DPA4Functions,
        exchange_sources: bool = False,
        **kwargs: Any,
    ) -> EdgeCache:
        """Share packed rotations only when all consumers accept them."""
        inference = not descriptor.training and supports_block_kernels(
            descriptor.training
        )
        fused = inference and is_nvidia(self.target.device(edge_vec))
        wigner = None
        if self.uses_dense_wigner(descriptor):
            wigner = (
                self.wigner
                if fused and self.wigner is not None
                else partial(descriptor.wigner_calc, functions=functions)
            )
        elif descriptor._need_full_wigner and exchange_sources:
            # Packed value kernels reduce source adjoints in feature precision.
            # Wide displacements and autocast can require an explicit gather,
            # which contracts the resulting edge values with dense rotations.
            autocast = functions.autocast_dtype
            if (
                edge_vec.dtype == torch.float64
                or torch.is_autocast_enabled("cuda")
                or (autocast is not None and autocast(descriptor.training) is not None)
            ):
                wigner = partial(descriptor.wigner_calc, functions=functions)
        cache = _edge_cache_from_arrays(
            edge_vec=edge_vec,
            wigner_calc=wigner,
            fused_radial=self.radial if fused else None,
            **kwargs,
        )
        if self.csr is not None and inference:
            cache.csr_cache = self.csr(graph)
        return cache

    def shared_wigner_runs(
        self, descriptor: DescrptDPA4, edge_cache: EdgeCache, lmax: int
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
        if edge_cache.wigner_runs is None or lmax > descriptor.lmax:
            return None
        provider = self.provider(descriptor)
        if provider is None:
            return None
        return provider.edge_runs(edge_cache)[:, 1 : (lmax + 1) ** 2]


def rotation_angles(edge_vec: torch.Tensor) -> torch.Tensor | None:
    """Keep the local frame fixed across displaced force evaluations."""
    if hvp_method() is not None:
        return edge_vec.new_zeros(edge_vec.shape[0])
    return None


def _canonical_csr(
    descriptor: DescrptDPA4, device: torch.device, layers: dict
) -> Callable | None:
    """Reuse the compact graph's rows for the bound inference operators."""
    if (
        device.type != "cuda"
        or not descriptor.supports_canonical_graph()
        or descriptor._variable_cutoffs
        or descriptor.exclude_types
    ):
        return None
    source = False
    destination = descriptor.gie in layers
    for block in descriptor.blocks:
        src, dst = layers[block.so2_conv].inference_csr(block.so2_conv)
        source |= src
        destination |= dst
        if source and destination:
            break
    if source or destination:
        return partial(canonical_slot_csr, source=source, destination=destination)
    return None


@torch.autocast("cpu", enabled=False)
def prepare_cuda_freeze(descriptor: DescrptDPA4) -> None:
    """Prepare immutable FFN, grid projection, element prior and SO(2) weights.

    The branch projections compose algebraically. The product is
    evaluated in float64 and stored at parameter precision. Only the
    remaining grid and SO(2) preparations require float32 and ``kmax = 0``.
    """
    for module in descriptor.modules():
        if isinstance(module, EquivariantFFN):
            module.prepare_inference_weights()
        elif isinstance(module, type_tables.SeZMTypeEmbedding):
            module.fold_element_prior()
    if (
        descriptor.kmax != 0
        or get_xp_precision(torch, descriptor.precision) != torch.float32
        or evaluation_amp_enabled()
    ):
        return
    for module in descriptor.modules():
        if isinstance(module, BaseGridNet):
            prepare_sphere_grid(module)


_IMPLEMENTATIONS = {
    GatedActivation: bind_gated_activation,
    EquivariantRMSNorm: bind_equivariant_norm,
    GeometricInitialEmbedding: bind_zonal_product,
    SO2Linear: bind_diagonal_matmul,
    DynamicRadialDegreeMixer: bind_mix_compact,
    S2GridNet: bind_grid,
    SO3GridNet: bind_grid,
    SO2Convolution: bind_convolution,
}


def select_functions(
    module: torch.nn.Module,
    *,
    device: torch.device,
    deployment: bool = False,
    canonical: bool = False,
    domain: bool = False,
    operators: set[str] | None = None,
) -> DPA4Functions:
    """Select operations by exact equation type, keeping the parameter owners live."""
    # Live modules may alternate between training and validation. A frozen
    # evaluation never consumes the training implementations.
    training = not deployment or module.training
    target = KernelTarget(
        triton_infer=triton_infer_level(),
        triton_train=triton_train_level() if training else 0,
        cuda_infer=cuda_infer_level(),
        cuda_train=cuda_train_level() if training else 0,
        cute=not deployment and use_cute_infer(),
        cutile=not deployment and use_cutile_infer(),
        export_device=device if deployment else None,
    )
    if sum((target.triton_infer > 0, target.cute, target.cutile)) > 1:
        raise ValueError(
            "Enable at most one of DP_TRITON_INFER, DP_CUTE_INFER and DP_CUTILE_INFER."
        )
    layers = {}
    for layer in module.modules():
        if type(layer) is WignerDCalculator:
            if target.triton_infer or target.cutile:
                layers[layer] = partial(_accelerated_monomials, target=target)
        elif (select := _IMPLEMENTATIONS.get(type(layer))) is not None:
            operation = select(layer, target)
            if operation is not None:
                layers[layer] = operation

    geometry = None
    if type(module) is DescrptDPA4:
        geometry = _geometry(module, layers, target, device, canonical)
    if deployment:
        if operators is not None and geometry is not None:
            operators.update(geometry.operators(module))
        for layer, operation in layers.items():
            if type(layer) is SO2Convolution:
                dependencies = operation.prepare_deployment(layer)
            else:
                dependencies = getattr(operation, "operators", ())
            if operators is not None:
                operators.update(dependencies)
        if (
            domain
            and operators
            and not training
            and target.cuda_infer >= 1
            and device.type == "cuda"
            and type(module) is DescrptDPA4
            and get_xp_precision(torch, module.precision) is torch.float32
        ):
            from deepmd.execution.kernels.device.nv.dpa4.cuda import (
                channel_projection,
            )
            from deepmd.execution.kernels.matching.registration import (
                operator_available,
            )

            if operator_available(channel_projection.OPERATOR, device=device):
                operators.add(channel_projection.OPERATOR)
    return DPA4Functions(
        layers=MappingProxyType(layers),
        geometry=None if geometry is None else geometry.build,
        wigner_runs=None if geometry is None else geometry.shared_wigner_runs,
        roll_angles=rotation_angles,
        autocast_dtype=_autocast_dtype,
        checkpoint=not deployment and activation_checkpointing_enabled(),
    )


def _geometry(
    descriptor: DescrptDPA4,
    layers: dict,
    target: KernelTarget,
    device: torch.device,
    canonical: bool,
) -> Geometry:
    inference_runs = training_runs = None
    blocks = [layers.get(block.so2_conv) for block in descriptor.blocks]
    if blocks and all(blocks) and is_nvidia(device):
        widest = blocks[descriptor._widest_block_index]
        if all(block.supports_packed_wigner(training=False) for block in blocks):
            inference_runs = widest.inference_runs
        if all(block.supports_packed_wigner(training=True) for block in blocks):
            training_runs = widest.cuda_value_train
    radial = wigner = None
    if target.cuda_infer >= 1:
        from deepmd.execution.kernels.device.nv.dpa4.cuda.edge_radial import (
            make_cuda_edge_radial,
        )
        from deepmd.execution.kernels.device.nv.dpa4.cuda.wigner_dense import (
            make_cuda_wigner_dense,
        )

        # The operator reads the resident basis frequencies on each call.
        radial = make_cuda_edge_radial(
            descriptor.edge_envelope, descriptor.radial_basis
        )
        # The dense Wigner pair otherwise costs five full-size passes
        # over the (E, D, D) tensors; the fused build pays only the
        # output writes.
        wigner = make_cuda_wigner_dense(
            descriptor.mp_init_lmax,
            get_xp_precision(torch, descriptor.compute_precision),
        )
    return Geometry(
        target,
        radial,
        wigner,
        inference_runs,
        training_runs,
        _canonical_csr(descriptor, device, layers) if canonical else None,
    )
