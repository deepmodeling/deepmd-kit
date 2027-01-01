# SPDX-License-Identifier: LGPL-3.0-or-later
import math
from collections.abc import (
    Callable,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import numpy as np

from deepmd.atomistic.cell import (
    check_periodic_cells,
)
from deepmd.atomistic.charge_state import (
    CHARGE_STATE_WIDTH,
    validate_charge_state,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.long_range.charge_net import (
    LatentChargeFitting,
)
from deepmd.dpmodel.long_range.interaction import (
    BaseLongRange,
)
from deepmd.dpmodel.neighbor.local.graph import (
    frame_id_from_n_node,
)
from deepmd.dpmodel.neighbor.topology.all_pairs import (
    ALL_PAIRS,
    DomainPairs,
    PairGraph,
)
from deepmd.dpmodel.neighbor.topology.reciprocal import (
    K_GRID,
    PME_MESH,
    k_grid_bounds_of_cells,
    validate_k_grid_bounds,
)
from deepmd.dpmodel.nn.state.module import (
    cached_inference_weights,
    set_buffer,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.dpmodel.options.model.long_range import (
    CHARGE_NET_NEURON,
    CHARGE_TARGET_SOURCES,
    PME_ORDER,
)
from deepmd.dpmodel.stats.moments import (
    DEFAULT_STAT_PROTECT,
)
from deepmd.dpmodel.stats.samples import (
    StatCache,
    StatSampler,
)
from deepmd.tensors.array_api import (
    Array,
    to_numpy_array,
)
from deepmd.tensors.segments import (
    segment_sum,
)

from .kernel import (
    COULOMB_CONSTANT,
    BaseInteractionKernel,
)
from .reciprocal import (
    charge_energy,
    prepare_reciprocal,
)

if TYPE_CHECKING:
    import torch

PME_SPACING_FRACTION = 0.75
"""Default mesh spacing as a fraction of the Nyquist spacing at the cutoff."""

CHARGE_NET_SEED_INDEX = 10_000
"""Child index of the fitting seed that seeds a charge network configured without a seed.

The networks of the fitting and of the descriptor draw from small child
indices of their seeds, so the charge network draws a stream of its own even
when the fitting and descriptor seeds coincide.
"""


def _integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"`{name}` must be an integer, got {value!r}")
    return int(value)


@BaseLongRange.register("latent_charge")
class LatentChargeLongRange(BaseLongRange):
    r"""Energy of interacting latent charges, periodic or not.

    A charge network predicts :math:`C` latent charge channels
    :math:`q_i^c` per atom, in units of :math:`e`, from the descriptor shared
    with the energy fitting; padding and atoms owned by another rank carry no
    charge. For a non-periodic batch the energy is the direct sum over the
    pairs of atoms of each frame listed by the
    :data:`~deepmd.dpmodel.neighbor.topology.all_pairs.ALL_PAIRS` topology, each
    unordered pair once; for a periodic batch (with ``periodic=True``) it is
    the lattice sum of the kernel over the images of the cell, evaluated in
    reciprocal space (see :mod:`~deepmd.dpmodel.long_range.reciprocal`),

    .. math::
        E_{\rm non-periodic} = k_e \sum_{i<j} \sum_{c=1}^{C} q_i^c q_j^c K(r_{ij}),
        \qquad
        E_{\rm periodic} = k_e \Big[
        \frac{1}{2V} \sum_{\mathbf{k} \neq \mathbf{0}} \sum_{c=1}^{C}
        \hat K(\mathbf{k}) \, |\hat\rho_c(\mathbf{k})|^2
        - \frac{1}{2} K(0) \sum_{i,c} (q_i^c)^2 \Big],

    with the Coulomb constant :math:`k_e`, the kernel :math:`K` in Å⁻¹ and its
    Fourier transform :math:`\hat K`; every channel interacts through the same
    kernel and channels do not mix. The periodic sum drops the
    :math:`\mathbf{k} = \mathbf{0}` mode, the tin-foil convention, which
    places a uniform neutralizing background under a channel with a net
    charge. Either way an atom carries half of the interaction of its charges
    with all others, :math:`E_i = \frac{1}{2} \sum_c q_i^c \phi_i^c`.

    An optional constraint shifts one channel uniformly over the valid atoms.
    In each frame with valid atoms, that channel sums to the specified total
    charge. The other channels are unconstrained.

    Parameters
    ----------
    charge_net
        The network predicting the latent charges; its output dimension is
        the number of channels.
    kernel
        The pair interaction kernel.
    charge_constraint
        ``None`` for unconstrained charges, or a dict with the ``source`` of
        the total charge (``"neutral"`` for zero, ``"charge_spin"`` for the
        first column of the frame charge/spin condition, or ``"fparam"`` for
        the frame-parameter column ``fparam_index``) and the constrained
        ``channel``.
    periodic
        Whether the module serves periodic systems: it then declares a
        reciprocal-space topology beside
        :data:`~deepmd.dpmodel.neighbor.topology.all_pairs.ALL_PAIRS` and evaluates
        a batch by its cells. Non-periodic batches keep working.
    kspace_tolerance
        The relative weight of the slowest-decaying kernel mode at the
        wave-number cutoff :math:`k_{max}` of a periodic batch.
    k_grid_mode
        Periodic models default to smooth particle-mesh Ewald (``"pme"``).
        Periodic records without a mode use ``"ragged"``, which enumerates
        wave numbers within each frame's cutoff. The ``"fixed"`` mode shares
        an integer grid and warns when it truncates a frame's wave numbers
        at the grid bounds. The PME grid follows each physical frame's
        cell. Nonperiodic frames use the direct sum.
    k_grid_bounds
        The per-axis integer bounds :math:`n_d^{max}` of the fixed grid, in
        place of the data statistics; only meaningful with
        ``k_grid_mode="fixed"``.
    decouple_k_grid
        Keep the wave-number cutoff derived from the initial kernel and
        store it as ``frozen_k_max`` in the model record. The kernel values
        still follow the trained parameters. The mesh dimensions and ragged
        grid still depend on the cells. Requires ``periodic=True``.
    pme_spacing
        The largest spacing of the mesh of a periodic frame, in Å; the
        default is three quarters of the Nyquist spacing of the wave-number
        cutoff, :math:`0.75 \pi / k_{max}`. Requires ``periodic=True``.
    pme_order
        The order of the B-splines that spread the charges to the mesh.
        Requires ``periodic=True``.
    """

    periodic_geometry: Callable[[Array, Array], Any] | None = None
    calibration_buffers = ("k_grid_bounds",)

    def __init__(
        self,
        charge_net: LatentChargeFitting,
        kernel: BaseInteractionKernel,
        charge_constraint: dict | None = None,
        periodic: bool = False,
        kspace_tolerance: float = 1e-8,
        k_grid_mode: str | None = None,
        k_grid_bounds: list[int] | None = None,
        decouple_k_grid: bool = False,
        pme_spacing: float | None = None,
        pme_order: int | None = None,
    ) -> None:
        super().__init__()
        if charge_net.vacuum_ref:
            raise ValueError(
                "the charge network reads the descriptor of the real atoms only "
                "and cannot reference isolated atoms (`vacuum_ref`)"
            )
        self.charge_net = charge_net
        self.kernel = kernel
        self.charge_constraint = self._normalize_constraint(
            charge_constraint, charge_net
        )
        self.periodic = bool(periodic)
        self._full_fft = False
        self.kspace_tolerance = float(kspace_tolerance)
        if (
            not np.isfinite(self.kspace_tolerance)
            or not 0.0 < self.kspace_tolerance < 1.0
        ):
            raise ValueError(
                f"`kspace_tolerance` must be in (0, 1), got {self.kspace_tolerance}"
            )
        if k_grid_mode is None:
            k_grid_mode = "pme" if self.periodic else "ragged"
        self.k_grid_mode = str(k_grid_mode)
        if self.k_grid_mode not in ("ragged", "fixed", "pme"):
            raise ValueError(
                f"`k_grid_mode` must be 'ragged', 'fixed' or 'pme', got {self.k_grid_mode!r}"
            )
        if self.k_grid_mode in ("fixed", "pme") and not self.periodic:
            raise ValueError(
                f"`k_grid_mode='{self.k_grid_mode}'` requires `periodic=True`"
            )
        if k_grid_bounds is not None and self.k_grid_mode != "fixed":
            raise ValueError(
                "`k_grid_bounds` is only meaningful with `k_grid_mode='fixed'`"
            )
        self.decouple_k_grid = bool(decouple_k_grid)
        if self.decouple_k_grid and not self.periodic:
            raise ValueError("`decouple_k_grid` requires `periodic=True`")
        # Only the cutoff is fixed. The grid also depends on the cell.
        self.frozen_k_max = (
            float(self.kernel.kspace_cutoff(self.kspace_tolerance))
            if self.decouple_k_grid
            else None
        )
        # The per-axis bounds of the shared integer grid of the fixed mode,
        # zero until the data statistics size it (see
        # :meth:`compute_input_stats`): an array of fixed shape, so that a
        # backend keeping arrays in its state dict sees the same keys and
        # shapes before and after the sizing, and a checkpoint restores the
        # sized grid.
        if k_grid_bounds is not None:
            bounds = validate_k_grid_bounds(k_grid_bounds)
            if not np.any(bounds):
                raise ValueError(
                    "`k_grid_bounds` must be three non-negative integers, not "
                    f"all zero, got {list(k_grid_bounds)}"
                )
        elif self.k_grid_mode == "fixed":
            bounds = np.zeros(3, dtype=np.int64)
        else:
            bounds = None
        set_buffer(self, "k_grid_bounds", bounds)
        set_buffer(self, "charge_state", None)
        # The spacing and interpolation order apply to each periodic frame.
        if not self.periodic and (pme_spacing is not None or pme_order is not None):
            raise ValueError("`pme_spacing` and `pme_order` require `periodic=True`")
        self.pme_order = (
            PME_ORDER if pme_order is None else _integer(pme_order, "pme_order")
        )
        if self.pme_order < 2:
            raise ValueError(f"`pme_order` must be at least 2, got {self.pme_order}")
        if pme_spacing is not None:
            pme_spacing = float(pme_spacing)
            if not np.isfinite(pme_spacing) or pme_spacing <= 0.0:
                raise ValueError(
                    f"`pme_spacing` must be finite and positive, got {pme_spacing}"
                )
        self.pme_spacing = pme_spacing

    @staticmethod
    def _normalize_constraint(
        constraint: dict | None, charge_net: LatentChargeFitting
    ) -> dict | None:
        if constraint is None:
            return None
        source = str(constraint.get("source", "neutral"))
        channel = _integer(constraint.get("channel", 0), "channel")
        fparam_index = _integer(constraint.get("fparam_index", 0), "fparam_index")
        if source not in CHARGE_TARGET_SOURCES:
            raise ValueError(
                f"charge constraint source must be one of {CHARGE_TARGET_SOURCES}, "
                f"got {source!r}"
            )
        if not 0 <= channel < charge_net.dim_out:
            raise ValueError(
                f"constrained channel {channel} is out of range for "
                f"{charge_net.dim_out} latent charge channel(s)"
            )
        if source == "fparam" and not 0 <= fparam_index < charge_net.numb_fparam:
            raise ValueError(
                f"`fparam_index` {fparam_index} is out of range for "
                f"{charge_net.numb_fparam} frame parameter(s)"
            )
        return {"source": source, "channel": channel, "fparam_index": fparam_index}

    @classmethod
    def from_config(
        cls,
        config: dict,
        descriptor: Any,
        fitting: Any,
        fitting_seed: int | list[int] | None = None,
    ) -> "LatentChargeLongRange":
        """Build the module from its configuration.

        The charge network reads the descriptor and takes the conditioning
        inputs of the energy fitting: its frame and atomic parameters, their
        defaults and its case embedding. It follows the activation function,
        skip connection and precision of the fitting unless its configuration
        sets them, and its seed defaults to a child of the fitting seed. The
        kernel parameters are stored in the precision of the charge network.

        Parameters
        ----------
        config
            The module configuration: ``channels``, ``charge_net``, ``kernel``
            (the ``les`` kernel when absent) and ``charge_constraint``.
        descriptor
            The descriptor of the model.
        fitting
            The energy fitting of the model.
        fitting_seed
            The seed of the energy fitting.
        """
        charge_net_config = {
            "neuron": list(CHARGE_NET_NEURON),
            "activation_function": fitting.activation_function,
            "resnet_dt": fitting.resnet_dt,
            "precision": fitting.precision,
            "seed": child_seed(fitting_seed, CHARGE_NET_SEED_INDEX),
            **config.get("charge_net", {}),
        }
        kernel_config = {
            "type": "les",
            "precision": charge_net_config["precision"],
            **config.get("kernel", {}),
        }
        kernel_cls = BaseInteractionKernel.get_class_by_type(kernel_config.pop("type"))
        charge_net = LatentChargeFitting(
            var_name="latent_charge",
            ntypes=descriptor.get_ntypes(),
            dim_descrpt=descriptor.get_dim_out(),
            dim_out=_integer(config.get("channels", 1), "channels"),
            numb_fparam=fitting.get_dim_fparam(),
            numb_aparam=fitting.get_dim_aparam(),
            dim_case_embd=fitting.dim_case_embd,
            default_fparam=fitting.get_default_fparam(),
            use_aparam_as_mask=fitting.use_aparam_as_mask,
            mixed_types=descriptor.mixed_types(),
            type_map=fitting.get_type_map(),
            **charge_net_config,
        )
        return cls(
            charge_net,
            kernel_cls(**kernel_config),
            config.get("charge_constraint"),
            **cls._periodic_options(config),
        )

    @staticmethod
    def _periodic_options(config: dict) -> dict:
        """Select cell and grid parameters shared by configuration and model records."""
        keys = (
            "periodic",
            "kspace_tolerance",
            "k_grid_mode",
            "k_grid_bounds",
            "decouple_k_grid",
            "pme_spacing",
            "pme_order",
        )
        return {key: config[key] for key in keys if key in config}

    @property
    def finetune_constants(self) -> tuple[str, ...]:
        """Only an unsized fixed grid can inherit the source's sampled bounds."""
        return () if self.needs_grid_stats() else ("k_grid_bounds",)

    def copy_case_embd(self, case_embd: "torch.Tensor | None") -> None:
        """Use the local fitting's resolved case code for a new charge network."""
        if case_embd is not None:
            self.charge_net.case_embd.copy_(case_embd)

    def validate_sharing(self, source: "LatentChargeLongRange", level: int) -> None:
        """Check the charge readout and kernel independently of task grids."""
        self.charge_net.validate_sharing(source.charge_net, level)
        self.kernel.validate_sharing(source.kernel, level)

    def share_params(
        self,
        base_class: "LatentChargeLongRange",
        shared_level: int,
        model_prob: float | None = 1.0,
        resume: bool = False,
    ) -> None:
        """Share the charge readout and kernel while keeping task conditions and grids."""
        self.charge_net.share_params(
            base_class.charge_net,
            shared_level,
            model_prob=model_prob,
            resume=resume,
        )
        self.kernel.share_params(base_class.kernel, shared_level)

    def _k_max(self) -> float:
        """Return the initial cutoff for a decoupled grid or the live kernel cutoff."""
        if self.decouple_k_grid:
            return self.frozen_k_max
        return float(self.kernel.kspace_cutoff(self.kspace_tolerance))

    def mesh_spacing(self) -> float:
        r"""The largest spacing of the mesh of a periodic frame, in Å.

        The configured ``pme_spacing``, or :data:`PME_SPACING_FRACTION` of the
        Nyquist spacing :math:`\pi / k_{max}` of the wave-number cutoff.
        """
        if self.pme_spacing is not None:
            return self.pme_spacing
        return PME_SPACING_FRACTION * math.pi / self._k_max()

    def use_mesh_evaluation(self, *, spacing: float | None = None) -> None:
        """Evaluate the reciprocal sum of every periodic batch on the mesh.

        Freezing fixes the spacing returned by :meth:`mesh_spacing`. Loading
        a deployment program uses its validated spacing in Å. The cells
        determine the mesh dimensions at each evaluation.
        """
        if self.periodic:
            self.pme_spacing = self.mesh_spacing() if spacing is None else spacing
            self.k_grid_mode = "pme"
            # The half-spectrum adjoint specializes the interior slice to a
            # nonzero length. A full FFT also represents two-point axes.
            self._full_fft = True

    def topology_params(self) -> dict[str, dict[str, Any]]:
        """Reuse the host grid parameters while the kernel and bounds are unchanged."""
        if not self.periodic:
            return {}
        if self.periodic_geometry is not None:
            return {self._reciprocal_topology(): {"builder": self.periodic_geometry}}
        bounds = self.k_grid_bounds
        if self.training or (bounds is not None and bounds.is_inference()):
            return self._grid_parameters()
        # The grid depends on the interaction kernel and the task's own
        # settings and bounds. The charge network does not enter its sizing.
        return cached_inference_weights(
            self.kernel,
            self._grid_parameters,
            device=next(self.kernel.parameters()).device,
            layout=(
                self.k_grid_mode,
                self.pme_spacing,
                self.kspace_tolerance,
                self.decouple_k_grid,
                self.frozen_k_max,
                None if bounds is None else (id(bounds), bounds._version),
            ),
        )

    def _grid_parameters(self) -> dict[str, dict[str, Any]]:
        """The build parameters of the reciprocal-space topology of a periodic batch.

        The wave-number cutoff selects the modes of each ragged grid or
        masks points on the fixed grid. It also determines the PME spacing
        unless ``pme_spacing`` is set. Cell-dependent dimensions are computed
        when building the topology for each batch.

        Raises
        ------
        ValueError
            If the fixed grid has not been sized.
        """
        if self.k_grid_mode == "pme":
            return {PME_MESH: {"spacing": self.mesh_spacing()}}
        params = {"k_max": self._k_max()}
        if self.k_grid_mode == "fixed":
            if not self._k_grid_sized():
                raise ValueError(
                    "Set `k_grid_bounds` or run `compute_input_stats` on "
                    "periodic frames."
                )
            params["bounds"] = to_numpy_array(self.k_grid_bounds)
        return {K_GRID: params}

    def _reciprocal_topology(self) -> str:
        return PME_MESH if self.k_grid_mode == "pme" else K_GRID

    def required_topologies(self) -> tuple[str, ...]:
        if not self.periodic:
            return (ALL_PAIRS,)
        if self.periodic_geometry is not None:
            return (self._reciprocal_topology(),)
        return (ALL_PAIRS, self._reciprocal_topology())

    def uses_charge_spin(self) -> bool:
        # A folded state stands in for the condition.
        return (
            self.charge_constraint is not None
            and self.charge_constraint["source"] == "charge_spin"
            and self.charge_state is None
        )

    def fold_charge_state(self, charge_spin: list[float]) -> None:
        """Specialize the constraint to one frame charge/spin condition.

        A compressed descriptor folds the condition into its tables and reads
        none at run time, so a constraint that reads its total charge from the
        condition takes it from this state instead. The state is a constant
        of the deployed model that a deployment rewrites, together with the
        tables of the descriptor, when it serves another condition.

        Parameters
        ----------
        charge_spin
            The condition ``[charge, spin multiplicity]``.
        """
        # The total charge enters the frame reduction in double precision.
        # The descriptor keeps its own activation-precision conditioning.
        state = np.asarray(
            validate_charge_state(charge_spin), dtype=np.float64
        ).reshape(1, CHARGE_STATE_WIDTH)
        set_buffer(self, "charge_state", state)

    def charge_state_constants(self) -> list[Array]:
        return [] if self.charge_state is None else [self.charge_state]

    def rebuild_charge_state(self, charge_spin: Array) -> list[Array]:
        if self.charge_state is None:
            return []
        xp = array_api_compat.array_namespace(charge_spin)
        state = xp.astype(charge_spin, self.charge_state.dtype)
        return [xp.reshape(state, (1, CHARGE_STATE_WIDTH))]

    def forward(
        self,
        descriptor: Array,
        atype: Array,
        node_mask: Array,
        n_node: Array,
        topologies: dict[str, Any],
        fparam: Array | None = None,
        aparam: Array | None = None,
        charge_spin: Array | None = None,
        l1: Array | None = None,
    ) -> Array:
        xp = array_api_compat.array_namespace(descriptor)
        n = descriptor.shape[0]
        pairs = topologies.get(ALL_PAIRS)
        if isinstance(pairs, DomainPairs):
            geometry = pairs.positions
        elif pairs is not None:
            geometry = pairs.vec
        else:
            geometry = topologies[self._reciprocal_topology()].coord
        frame_id = frame_id_from_n_node(n_node, n_total=n)
        charge = self._atomic_charges(
            descriptor,
            atype,
            node_mask,
            frame_id,
            n_node.shape[0],
            fparam,
            aparam,
            charge_spin,
            geometry.dtype,
            frame_sum=pairs.exchange.frame_sum
            if isinstance(pairs, DomainPairs)
            else None,
        )
        if isinstance(pairs, DomainPairs):
            return self._domain_energy(charge, atype, pairs)
        energy = None if pairs is None else self._pair_energy(charge, pairs)
        if self.periodic:
            reciprocal = self.reciprocal_energy(
                xp.astype(charge, xp.float64, copy=False),
                topologies,
                frame_id,
                node_mask,
            )
            reciprocal = xp.astype(reciprocal, geometry.dtype, copy=False)
            energy = reciprocal if energy is None else energy + reciprocal
        return xp.reshape(energy, (n, 1))

    def reciprocal_energy(
        self,
        charge: Array,
        topologies: dict[str, Any],
        frame_id: Array,
        node_mask: Array,
    ) -> Array:
        """Sum the interaction of the constrained sources in eV per node."""
        operator = prepare_reciprocal(
            topologies,
            self.k_grid_mode,
            frame_id,
            self.kernel,
            self.pme_order,
            channels=charge.shape[1],
            full_fft=self._full_fft,
            node_mask=node_mask,
        )
        return charge_energy(operator, charge)

    def _atomic_charges(
        self,
        descriptor: Array,
        atype: Array,
        node_mask: Array,
        frame_id: Array,
        nf: int,
        fparam: Array | None,
        aparam: Array | None,
        charge_spin: Array | None,
        dtype: Any,
        *,
        frame_sum: Callable[[Array], Array] | None = None,
    ) -> Array:
        """Read the local charge, mask virtual sites and impose the frame total."""
        xp = array_api_compat.array_namespace(descriptor)
        # The fitting reads node-aligned inputs. The constraint reads the
        # original frame parameters in the interaction precision.
        fparam_node = None if fparam is None else xp.take(fparam, frame_id, axis=0)
        charge = self.charge_net.call_graph(
            descriptor, atype, fparam=fparam_node, aparam=aparam, node_mask=node_mask
        )["latent_charge"]
        # Charge redistribution and pair sums use the interaction precision.
        charge = xp.astype(charge, dtype, copy=False)
        charge = xp.where(node_mask[:, None], charge, xp.zeros_like(charge))
        constraint = self.charge_target(
            nf, charge, fparam=fparam, charge_spin=charge_spin
        )
        if constraint is None:
            return charge
        target, channel = constraint
        return constrain_charge(
            charge, node_mask, frame_id, target, channel, frame_sum=frame_sum
        )

    def _pair_energy(self, charge: Array, pairs: PairGraph) -> Array:
        """Direct pair sum over the non-periodic frames, per atom."""
        xp = array_api_compat.array_namespace(charge)
        n = charge.shape[0]
        src, dst = pairs.index[0, ...], pairs.index[1, ...]
        pair_charge = xp.sum(
            xp.take(charge, src, axis=0) * xp.take(charge, dst, axis=0), axis=-1
        )
        r_sq = xp.sum(pairs.vec * pairs.vec, axis=-1)
        pair_energy = pair_charge * self.kernel(r_sq, pair_nodes=(src, n))
        half_energy = (0.5 * COULOMB_CONSTANT) * xp.where(
            pairs.mask, pair_energy, xp.zeros_like(r_sq)
        )
        return segment_sum(half_energy, src, n) + segment_sum(half_energy, dst, n)

    def _domain_energy(self, charge: Array, atype: Array, pairs: DomainPairs) -> Array:
        """Sum half of every directed pair energy at its owned target.

        The source packet carries positions in Å, all charge channels in e
        and, only for model-level exclusions, the element index. A copy
        used by the descriptor never supplies a second long-range source.
        """
        xp = array_api_compat.array_namespace(charge)
        owned = pairs.exchange.owned
        device = array_api_compat.device(charge)
        rows = xp.arange(owned, dtype=xp.int64, device=device)
        columns = [
            xp.take(pairs.positions, rows, axis=0),
            xp.take(charge, rows, axis=0),
        ]
        exclusions = pairs.pair_excl
        exclude = exclusions is not None and exclusions.excluded_pair_count > 0
        if exclude:
            columns.append(
                xp.astype(xp.take(atype, rows, axis=0)[:, None], charge.dtype)
            )
        end = 3 + charge.shape[1]

        def interaction(target: Array, source: Array, diagonal: bool) -> Array:
            vector = target[:, None, :3] - source[None, :, :3]
            squared = xp.sum(vector * vector, axis=-1)
            value = xp.reshape(self.kernel(xp.reshape(squared, (-1,))), squared.shape)
            if diagonal:
                # Distinct atoms at contact retain the kernel's finite limit.
                device = array_api_compat.device(value)
                dst = xp.arange(target.shape[0] + 1, dtype=xp.int64, device=device)[1:]
                src = xp.arange(source.shape[0] + 1, dtype=xp.int64, device=device)[1:]
                same = dst[:, None] == src
                value = xp.where(same, 0.0, value)
            if exclude:
                keep = exclusions.type_keep_mask(
                    xp.astype(target[:, None, end], xp.int64),
                    xp.astype(source[None, :, end], xp.int64),
                )
                value = xp.where(keep != 0, value, 0.0)
            potential = value @ source[:, 3:end]
            return xp.sum(target[:, 3:end] * potential, axis=-1, keepdims=True)

        total = pairs.exchange.sum_sources(xp.concat(columns, axis=1), interaction)
        half = (0.5 * COULOMB_CONSTANT) * total
        rest = xp.zeros((charge.shape[0] - owned, 1), dtype=half.dtype, device=device)
        return xp.concat((half, rest), axis=0)

    def charge_target(
        self,
        n_frames: int,
        like: Array,
        *,
        fparam: Array | None = None,
        charge_spin: Array | None = None,
    ) -> tuple[Array, int] | None:
        """Resolve the required charge and channel from the frame conditions.

        Parameters
        ----------
        n_frames
            The number of frames.
        like
            An array giving the namespace, dtype and device of the result.
        fparam, charge_spin
            As in :meth:`forward`.

        Returns
        -------
        tuple[Array, int] or None
            Total charges in units of e with shape (n_frames,) and the channel
            to constrain, or None when every channel is unconstrained.
        """
        if self.charge_constraint is None:
            return None
        xp = array_api_compat.array_namespace(like)
        device = array_api_compat.device(like)
        source = self.charge_constraint["source"]
        channel = self.charge_constraint["channel"]
        if source == "charge_spin" and self.charge_state is not None:
            state = xp.asarray(self.charge_state, device=device)
            target = xp.broadcast_to(state[:, 0], (n_frames,))
        elif source == "neutral":
            return xp.zeros((n_frames,), dtype=like.dtype, device=device), channel
        else:
            values = charge_spin if source == "charge_spin" else fparam
            if values is None:
                raise ValueError(
                    f"The charge constraint requires `{source}` for each frame."
                )
            column = (
                0 if source == "charge_spin" else self.charge_constraint["fparam_index"]
            )
            target = values[:, column]
        return xp.astype(target, like.dtype, copy=False), channel

    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        protection: float = DEFAULT_STAT_PROTECT,
        stat_file_path: StatCache | None = None,
    ) -> None:
        defer_grid = isinstance(merged, StatSampler) and merged.defer_grid
        if not defer_grid and self.needs_grid_stats():
            # Materialize the samples once for the grid sizing and the
            # networks; a lazy sampler is shared by the callers.
            sampled = merged() if callable(merged) else merged
            self.size_k_grid(sampled)
            merged = sampled
        self.compute_network_input_stats(merged, protection, stat_file_path)

    def compute_network_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        protection: float = DEFAULT_STAT_PROTECT,
        stat_file_path: StatCache | None = None,
    ) -> None:
        """Collect input moments independently of the task's reciprocal grid."""
        self.charge_net.compute_input_stats(
            merged, protection=protection, stat_file_path=stat_file_path
        )

    def needs_grid_stats(self) -> bool:
        """Whether the task lacks configured or restored fixed-grid bounds."""
        return self.k_grid_mode == "fixed" and not self._k_grid_sized()

    def size_k_grid(self, sampled: Callable[[], list[dict]] | list[dict]) -> None:
        r"""Size the fixed integer k grid by the largest sampled cell.

        Every sampled frame needs :math:`|n_d| \le k_{max} |a_d| / 2\pi` per
        axis at the wave-number cutoff of the kernel; the grid takes the
        elementwise maximum of the bounds over the frames. The kernel
        parameters are read at statistics time, so the grid is sized for the
        kernel of that moment; frames that outgrow it later, by larger cells
        or a kernel whose cutoff grows, are truncated to the grid.
        """
        k_max = self._k_max()
        bounds = None
        if callable(sampled):
            sampled = sampled()
        for frame in sampled:
            box = frame.get("box")
            if box is None:
                continue
            # Nonperiodic frames may carry a zero cell in mixed batches.
            cells = to_numpy_array(box).reshape(-1, 3, 3)
            cells = cells[cells.any(axis=(1, 2))]
            if not len(cells):
                continue
            periodic = check_periodic_cells(cells)
            frame_max = np.max(k_grid_bounds_of_cells(periodic, k_max), axis=0)
            bounds = frame_max if bounds is None else np.maximum(bounds, frame_max)
        if bounds is None:
            raise ValueError(
                "No sampled frame contains a cell. Supply periodic frames "
                "or set `k_grid_bounds`."
            )
        set_buffer(self, "k_grid_bounds", bounds.astype(np.int64))

    def _k_grid_sized(self) -> bool:
        """Whether the fixed integer grid has its bounds."""
        return bool(np.any(to_numpy_array(self.k_grid_bounds)))

    def validate_type_map(self, type_map: list[str]) -> None:
        """Check that the charge head can follow the element selection."""
        self.charge_net.validate_type_map(type_map)

    def change_type_map(self, type_map: list[str]) -> None:
        self.charge_net.change_type_map(type_map=type_map)

    def set_case_embd(self, case_idx: int) -> None:
        self.charge_net.set_case_embd(case_idx)

    def serialize(self) -> dict:
        data = {
            "@class": "LongRange",
            "type": "latent_charge",
            "@version": 1,
            "charge_net": self.charge_net.serialize(),
            "kernel": self.kernel.serialize(),
            "charge_constraint": self.charge_constraint,
        }
        if self.periodic:
            data["periodic"] = True
            data["kspace_tolerance"] = self.kspace_tolerance
            data["k_grid_mode"] = self.k_grid_mode
        if self.k_grid_mode == "fixed" and self._k_grid_sized():
            data["k_grid_bounds"] = to_numpy_array(self.k_grid_bounds).tolist()
        if self.decouple_k_grid:
            data["decouple_k_grid"] = True
            data["frozen_k_max"] = self.frozen_k_max
        if self.periodic:
            data["pme_order"] = self.pme_order
            if self.pme_spacing is not None:
                data["pme_spacing"] = self.pme_spacing
        if self.charge_state is not None:
            data["charge_state"] = to_numpy_array(self.charge_state).tolist()
        return data

    @classmethod
    def deserialize(cls, data: dict) -> "LatentChargeLongRange":
        check_version_compatibility(data["@version"], 1, 1)
        options = cls._periodic_options(data)
        # A periodic record without a mode uses explicit wave numbers.
        options.setdefault("k_grid_mode", "ragged")
        obj = cls(
            charge_net=LatentChargeFitting.deserialize(data["charge_net"]),
            kernel=BaseInteractionKernel.deserialize(data["kernel"]),
            charge_constraint=data["charge_constraint"],
            **options,
        )
        if data.get("frozen_k_max") is not None:
            # The constructor derives the frozen cutoff from the (possibly
            # trained) kernel; the record holds the value the grid was
            # actually built with.
            obj.frozen_k_max = float(data["frozen_k_max"])
        if data.get("charge_state") is not None:
            obj.fold_charge_state(np.asarray(data["charge_state"]).reshape(-1).tolist())
        return obj


def constrain_charge(
    charge: Array,
    node_mask: Array,
    frame_id: Array,
    target: Array,
    channel: int,
    weights: Array | None = None,
    *,
    frame_sum: Callable[[Array], Array] | None = None,
) -> Array:
    """Redistribute the difference from the requested total in one channel.

    Parameters
    ----------
    charge
        Charges with shape (N, C), zero at excluded nodes.
    node_mask
        Valid nodes with shape (N,).
    frame_id
        Frame index of each node with shape (N,).
    target
        Total charge of each frame with shape (nf,).
    channel
        Index of the channel to constrain.
    weights
        Nonnegative relative weights with shape (N,). By default, each valid
        node receives an equal share. Excluded nodes receive no correction.
    frame_sum
        For partitioned frames, sum the owned weights and charges across
        domains. Its transpose sums the responses from all consumers.

    Returns
    -------
    Array
        Charges with shape (N, C). Frames with zero total weight and all
        other channels remain unchanged.
    """
    xp = array_api_compat.array_namespace(charge)
    nf = target.shape[0]
    weight = (
        xp.astype(node_mask, charge.dtype)
        if weights is None
        else xp.where(node_mask, weights, xp.zeros_like(weights))
    )
    if frame_sum is None:
        weight_sum = segment_sum(weight, frame_id, nf)
        total = segment_sum(charge[:, channel], frame_id, nf)
    else:
        # A spatial partition holds one frame. A direct reduction and a
        # broadcast preserve the transpose even on a domain with no owners.
        whole = frame_sum(xp.stack((xp.sum(weight), xp.sum(charge[:, channel]))))
        weight_sum, total = whole[0], whole[1]
    # A positive sum below one still normalizes the relative weights.
    denominator = xp.where(weight_sum > 0, weight_sum, xp.ones_like(weight_sum))
    shift = (total - target) / denominator
    if frame_sum is None:
        shift = xp.take(shift, frame_id, axis=0)
    constrained = charge[:, channel] - shift * weight
    return xp.concat(
        [charge[:, :channel], constrained[:, None], charge[:, channel + 1 :]],
        axis=-1,
    )
