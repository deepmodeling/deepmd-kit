# SPDX-License-Identifier: LGPL-3.0-or-later
"""Screened pair potentials for close atomic contacts."""

import functools
import json
import math
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import array_api_compat
import numpy as np

from deepmd.atomistic.elements import (
    atomic_number,
)
from deepmd.dpmodel.composition.terms.site import (
    BaseAtomicModel,
)
from deepmd.dpmodel.definition.precision import (
    PRECISION_DICT,
    get_promoted_dtype,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.elements.radii import (
    covalent_radii_from_type_map,
)
from deepmd.dpmodel.fitting.projection.site_outputs import (
    FittingOutputDef,
    scalar_energy_output_def,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.nn.state.module import (
    Module,
    set_buffer,
)
from deepmd.dpmodel.options.model.long_range import (
    SUPPORTED_INNER_MODES,
)
from deepmd.dpmodel.options.model.short_range import (
    DEFAULT_INNER_MODE,
    DEFAULT_TRUNCATION,
    truncation_fraction,
)
from deepmd.tensors.array_api import (
    Array,
    xp_asarray_nodetach,
)
from deepmd.tensors.segments import (
    segment_sum,
)

# ZBL screening function coefficients
_ZBL_A_COEFF = (0.18175, 0.50986, 0.28022, 0.028171)
_ZBL_B_COEFF = (3.1998, 0.94229, 0.4029, 0.20162)

# Physical constants
_KE_EV_A = 14.3996  # Coulomb constant in eV·Å
_A_BOHR = 0.5291772109  # Bohr radius in Å

# Coefficients of the NLH screening function, one row per unordered element
# pair, in the file beside this module.
#
# Provenance and attribution. The reference data is the open-data package
# K. Nordlund, G. Hobler and S. Lehtola, "Data sets for the publication
# 'Repulsive interatomic potentials calculated at three levels of theory'",
# Zenodo version 1.0, 16 November 2024, doi 10.5281/zenodo.14172633,
# distributed under the Creative Commons Attribution 4.0 International licence
# (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). The functional
# form is that of K. Nordlund, S. Lehtola and G. Hobler, Phys. Rev. A 111,
# 032818 (2025), doi 10.1103/PhysRevA.111.032818, with its erratum
# Phys. Rev. A 112, 059901 (2025), doi 10.1103/cdrk-x7my, published under the
# same licence.
#
# The shipped numbers are MODIFIED material: they are this project's own refit
# of that open data and are not the coefficients published by Nordlund,
# Lehtola and Hobler. The fit imposes three physical conditions suited to
# cubic-Taylor truncated zone bridging: non-negative amplitudes (making the
# series completely monotone so the truncated remainder is positive,
# decreasing, convex and C^3 at the truncation radius), amplitudes summing to
# one (exact nuclear Coulomb limit at r -> 0), and live decay rates bounded
# between the universal ZBL outer screening rate and the united-atom 1s
# electron-density decay rate (preventing flat long-range tails and unphysical
# spikes). Three groups of rows use a source other than raw DMol energies:
# B-Ne (Z1 = 5, Z2 = 10) is fitted to the package's Hartree-Fock MP2 screening
# function; Sc-Dy (21, 66), Xe-Pr (54, 59) and Xe-Pb (54, 82), whose raw DMol
# files in the archive are truncated or mislabeled, use the normalized rows of
# ``nlh/nlh_coeffs.dat`` from the same archive; and every pair containing an
# element with Z > 92 uses the normalized Ziegler-Biersack-Littmark universal
# series. Neither the authors of the reference data nor the American Physical
# Society endorse this project.
#
# The same record, machine-readable, is in the file's ``meta`` entry and is
# returned by :func:`nlh_provenance`.
NLH_COEFFICIENTS_FILE = Path(__file__).with_name("nlh_coefficients.npz")
_SERIES_TERMS = 4
_PAIR_ROW = 16
_PAIR_EPS = 1e-10  # Å


def _truncated_pair_energy(radius: Array, row: Array) -> Array:
    r"""Evaluate the cubic Taylor remainder of a screened pair potential.

    With h = R - r, B = A exp(-cR) and K = -V'''(R)/6, multiplication
    by r gives r phi = K h^4 + sum B (exp(ch) - T3(ch)), where T3 is
    the cubic Taylor polynomial of exp at zero. Both contributions are
    positive for h > 0. For ch <= 1 the exponential remainder starts
    explicitly at fourth order; for ch > 1 its first term is evaluated
    as A exp(-cr), so no exponential with a positive argument is needed.

    Parameters
    ----------
    radius : Array
        Regularized separations with shape (E,) in Å.
    row : Array
        Pair constants with shape (E, 16), in the evaluation precision.

    Returns
    -------
    Array
        Pair energies with shape (E,) in eV.
    """
    xp = array_api_compat.array_namespace(radius)
    h = xp.maximum(row[:, 8] - radius, xp.zeros_like(radius))
    y = row[:, 4:8] * h[:, None]
    # At y <= 1 the first omitted term relative to y^4/4! is at
    # most 24/13! (single precision) or 24/19! (double precision).
    z = xp.where(y <= 1.0, y, xp.ones_like(y))
    order = 12 if radius.dtype == xp.float32 else 18
    tail = 1.0 / math.factorial(order)
    for k in range(order - 1, 3, -1):
        tail = 1.0 / math.factorial(k) + z * tail
    cubic = 1.0 + y * (1.0 + y * (0.5 + y / 6.0))
    endpoint = row[:, 12:16]
    remainder = xp.where(
        y <= 1.0,
        endpoint * (z * z) ** 2 * tail,
        row[:, :4] * xp.exp(-row[:, 4:8] * radius[:, None]) - endpoint * cubic,
    )
    return (row[:, 9] * (h * h) ** 2 + xp.sum(remainder, axis=-1)) / radius


def atomic_pair_energies(
    edge_vec: Array,
    edge_index: Array,
    atype: Array,
    edge_mask: Array,
    pair_table: Array,
    n_node: int,
) -> Array:
    """Evaluate directed pairs in table precision and sum their half-energies in FP64.

    Each valid edge contributes to its destination. The result has shape
    (n_node, 1) in eV. The fourth component of the regularized edge vector is
    the pair regularizer in Å, independent of descriptor geometry.
    """
    xp = array_api_compat.array_namespace(edge_vec)
    table = xp_asarray_nodetach(
        xp, pair_table, device=array_api_compat.device(edge_vec)
    )
    vec = xp.astype(edge_vec, table.dtype, copy=False)
    radius = xp.linalg.vector_norm(
        xp.concat((vec, xp.full_like(vec[:, :1], _PAIR_EPS)), axis=-1), axis=-1
    )
    src = xp.astype(edge_index[0], xp.int64, copy=False)
    dst = xp.astype(edge_index[1], xp.int64, copy=False)
    types = xp.astype(atype, xp.int64, copy=False)
    types = xp.maximum(types, xp.zeros_like(types))
    stride = math.isqrt(table.shape[0])
    pair = xp.take(types, dst, axis=0) * stride + xp.take(types, src, axis=0)
    energy = _truncated_pair_energy(radius, xp.take(table, pair, axis=0))
    half = xp.where(
        xp.astype(edge_mask, xp.bool, copy=False), 0.5 * energy, xp.zeros_like(energy)
    )
    return xp.reshape(
        segment_sum(xp.astype(half, xp.float64, copy=False), dst, n_node), (n_node, 1)
    )


@functools.lru_cache(maxsize=1)
def _nlh_lookup() -> tuple[Array, Array]:
    r"""Load the NLH screening coefficients into charge-indexed lookups.

    Returns
    -------
    amplitude : Array
        Amplitudes :math:`a_k` with shape ``(Z_max + 1, Z_max + 1, 4)``,
        unitless and summing to one along the last axis; symmetric in the two
        charge axes, with row and column zero unused.
    rate : Array
        Decay rates :math:`b_k` with the same shape, in Å⁻¹.
    """
    with np.load(NLH_COEFFICIENTS_FILE, allow_pickle=False) as data:
        pairs, a, b = data["pairs"], data["a"], data["b"]
    # The file stores every unordered pair once, so the largest charge it
    # names is the highest index either axis has to address.
    z_max = int(pairs.max())
    amplitude = np.zeros((z_max + 1, z_max + 1, _SERIES_TERMS), dtype=np.float64)
    rate = np.zeros_like(amplitude)
    z1, z2 = pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64)
    amplitude[z1, z2] = amplitude[z2, z1] = a
    rate[z1, z2] = rate[z2, z1] = b
    return amplitude, rate


def nlh_provenance() -> dict[str, Any]:
    """Read the provenance recorded inside the shipped coefficient file.

    Returns
    -------
    dict
        The reference data and article the coefficients derive from, the
        conditions and objective of the fit, and which reference covers which
        rows.
    """
    with np.load(NLH_COEFFICIENTS_FILE, allow_pickle=False) as data:
        return json.loads(str(data["meta"]))


class InnerPotential(Module):
    r"""Analytical close-contact pair potential.

    Every supported potential is a screened Coulomb series in the pair
    separation,

    .. math::

       V_{ab}(r)=\frac1r\sum_{k=1}^{4}A_{abk}\,e^{-c_{abk}r}.

    Each ordered pair has four amplitudes and four decay rates. The
    16-column evaluation table also stores the cutoff and precomputed
    Taylor terms. The series ends at :math:`R_{ab}=f\,s_{ab}`, the fraction :math:`f`
    (``truncation``) of the pair's covalent bond length :math:`s_{ab}`, where
    its cubic Taylor polynomial is subtracted:

    .. math::

       \phi_{ab}(r)=V_{ab}(r)-\sum_{k=0}^{3}\frac{V_{ab}^{(k)}(R_{ab})}{k!}
       (r-R_{ab})^k\quad(r<R_{ab}),\qquad\phi_{ab}(r)=0\quad(r\ge R_{ab}).

    Every term of the series is completely monotone, so :math:`V^{(4)}>0`, and
    by Taylor's theorem :math:`\phi(r)=\int_r^R V^{(4)}(t)\,(t-r)^3/6\,dt` is
    non-negative, decreasing and convex, with value and first three
    derivatives zero at :math:`R` (C³). The subtracted polynomial is bounded at
    the origin, so the analytical series retains the nuclear asymptote of
    :math:`V`. The implementation uses :math:`\sqrt{r^2 + \epsilon^2}` with
    :math:`\epsilon = 10^{-10}` Å as its argument. The energy remains finite
    at coincidence, and repulsive pairs contribute positive pressure only
    inside the interaction range at nonzero separation.

    Constants are built in double precision and stored in the descriptor's
    compute precision, with half precision promoted to float32. The symmetric
    neighbor list contributes ``phi(r_ij) / 2`` to each endpoint, counting
    every pair once. Forces and virials follow from derivatives with respect
    to the same edge displacements as the learned energy.

    Parameters
    ----------
    type_map : list[str]
        Element symbols (e.g. ``["O", "H"]``). Index in this list
        corresponds to the ``atype`` integer values.
    mode : str
        Potential formula: ``"zbl"`` for the Ziegler-Biersack-Littmark
        universal potential, ``"nlh"`` for the bundled Nordlund-Lehtola-Hobler
        coefficients. Case-insensitive.
    truncation : float
        Radius at which the potential ends, as a fraction of each pair's
        covalent bond length.
    precision : str
        Descriptor precision. Half-precision descriptors evaluate geometry in FP32.

    Raises
    ------
    ValueError
        If ``mode`` is not recognized, if any element in ``type_map`` is
        not found in the periodic table, or if ``truncation`` is not finite
        and positive.
    """

    pair_table: Array

    def __init__(
        self,
        type_map: list[str],
        mode: str = DEFAULT_INNER_MODE,
        truncation: float = DEFAULT_TRUNCATION,
        precision: str = "float64",
    ) -> None:
        super().__init__()
        mode = str(mode).upper()
        if mode not in SUPPORTED_INNER_MODES:
            raise ValueError(
                f"Unknown InnerPotential mode {mode!r}. Expected zbl or nlh."
            )
        self.mode = mode
        self.truncation = truncation_fraction(truncation)
        self.precision = np.dtype(get_promoted_dtype(PRECISION_DICT[precision])).name
        self.change_type_map(type_map)

    def _build_table(self, type_map: list[str]) -> np.ndarray:
        """Build the aligned rows [A, c, R, -V'''(R)/6, padding, A exp(-cR)]."""
        series = self._series_constants(type_map)
        table = np.zeros((series.shape[0], _PAIR_ROW), dtype=np.float64)
        table[:, :8] = series
        radii = covalent_radii_from_type_map(type_map)
        ends = table[:, 8].reshape(len(type_map) + 1, len(type_map) + 1)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            ends[:-1, :-1] = self.truncation * (radii[:, None] + radii[None, :])
            end = table[:, 8:9]
            inverse = 1.0 / np.where(end > 0, end, 1.0)
            z = series[:, 4:] * end
            endpoint = series[:, :4] * np.exp(-z)
            table[:, 12:16] = endpoint
            cubic = 1 + z * (1 + z * (0.5 + z / 6))
            table[:, 9] = (endpoint * cubic).sum(axis=1) * inverse[:, 0] ** 4
            table = table.astype(self.precision)
        if not np.isfinite(table).all():
            raise ValueError(
                f"Bridging truncation {self.truncation} produces non-finite pair "
                f"coefficients in {self.precision} for type map {type_map}."
            )
        return table

    def _series_constants(self, type_map: list[str]) -> np.ndarray:
        """Build the four amplitudes and inverse screening lengths per pair in FP64.

        ZBL scales the universal screening rates by the inverse screening
        length of each pair. NLH supplies the pair-specific rates directly.
        Both series have amplitudes in eV Å and rates in inverse Å.
        """
        charge = np.asarray(
            [atomic_number(name) for name in type_map], dtype=np.float64
        )
        ntypes = charge.shape[0]
        if self.mode == "NLH":
            lut_a, lut_b = _nlh_lookup()
            index = charge.astype(np.int64)
            amplitude = lut_a[index[:, None], index[None, :]]
            rate = lut_b[index[:, None], index[None, :]]
        else:
            screening = (
                0.88534 * _A_BOHR / (charge[:, None] ** 0.23 + charge[None, :] ** 0.23)
            )
            amplitude = np.broadcast_to(
                np.asarray(_ZBL_A_COEFF), (ntypes, ntypes, _SERIES_TERMS)
            )
            rate = np.asarray(_ZBL_B_COEFF) / screening[:, :, None]
        table = np.zeros((ntypes + 1, ntypes + 1, 2 * _SERIES_TERMS), dtype=np.float64)
        table[:ntypes, :ntypes, :_SERIES_TERMS] = (
            _KE_EV_A * (charge[:, None] * charge[None, :])[:, :, None] * amplitude
        )
        table[:ntypes, :ntypes, _SERIES_TERMS:] = rate
        return table.reshape(-1, 2 * _SERIES_TERMS)

    def change_type_map(self, type_map: list[str]) -> None:
        """Rebuild ordered pair coefficients from the requested element symbols."""
        table = self._build_table(type_map)
        self.type_map = list(type_map)
        self.ntypes = len(type_map)
        # The element order and truncation fully determine the coefficients.
        set_buffer(self, "pair_table", table, persistent=False)


def check_end_inside_cutoff(
    type_map: list[str], truncation: float, rcut: float
) -> None:
    """Require every analytical interaction to end strictly inside the neighbor cutoff."""
    end = truncation * 2.0 * float(np.max(covalent_radii_from_type_map(type_map)))
    if end >= rcut:
        raise ValueError(
            f"The largest pair ends at {end:.3f} Å and must end strictly inside "
            f"the cutoff {rcut} Å. Increase `rcut` or reduce `bridging_truncation` "
            "(`truncation` for an explicit `inner_potential`)."
        )


@BaseAtomicModel.register("inner_potential")
class InnerPotentialAtomicModel(BaseAtomicModel):
    """Screened pair energy on the full neighbor graph.

    ``LinearEnergyAtomicModel`` adds this term to the learned energy with
    ``weights="sum"``. Both terms use the same edge displacements for forces
    and virials.

    Parameters
    ----------
    type_map : list[str]
        Element symbols; index corresponds to ``atype`` values.
    rcut : float
        Neighbor cutoff radius in Å.
    mode : str
        Potential formula, ``"zbl"`` or ``"nlh"``. Case-insensitive.
    sel : list[int] | int
        Neighbor capacity declared for the composition.
    truncation : float
        Radius at which the potential ends, as a fraction of each pair's
        covalent bond length; see :class:`InnerPotential`.
    precision : str
        Precision of the learned descriptor sharing the neighbor graph.

    Raises
    ------
    ValueError
        If the potential ends at or beyond ``rcut`` for some pair.
    """

    def __init__(
        self,
        type_map: list[str],
        rcut: float,
        mode: str = DEFAULT_INNER_MODE,
        sel: list[int] | int = 0,
        truncation: float = DEFAULT_TRUNCATION,
        precision: str = "float64",
        **kwargs: Any,
    ) -> None:
        super().__init__(type_map, **kwargs)
        self.potential = InnerPotential(
            type_map=list(type_map),
            mode=mode,
            truncation=truncation,
            precision=precision,
        )
        self.rcut = float(rcut)
        self.sel = (
            [int(s) for s in sel] if isinstance(sel, (list, tuple)) else [int(sel)]
        )
        self.validate_type_map(self.type_map)
        super().init_out_stat()

    def validate_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Require the neighbor cutoff to contain every requested interaction."""
        super().validate_type_map(type_map)
        check_end_inside_cutoff(type_map, self.potential.truncation, self.rcut)

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Remap the output statistics, exclusions and ordered-pair coefficient table.

        Parameters
        ----------
        type_map : list[str]
            The new element symbols.
        model_with_new_type_stat : optional
            Optional source of output statistics for unseen elements. Pair
            coefficients depend only on elements and potential settings.
        """
        self.validate_type_map(type_map)
        self.potential.change_type_map(type_map)
        super().change_type_map(
            type_map, model_with_new_type_stat=model_with_new_type_stat
        )

    def fitting_output_def(self) -> FittingOutputDef:
        return scalar_energy_output_def()

    def get_rcut(self) -> float:
        """Get the cut-off radius."""
        return self.rcut

    def get_sel(self) -> list[int]:
        """Get the neighbor selection."""
        return self.sel

    def mixed_types(self) -> bool:
        """The analytical term is type-agnostic in layout (mixed types)."""
        return True

    def has_message_passing(self) -> bool:
        """No message passing in an analytical pair term."""
        return False

    def need_sorted_nlist_for_lower(self) -> bool:
        """No nlist ordering requirement (graph-route only)."""
        return False

    def get_dim_fparam(self) -> int:
        """No frame parameters."""
        return 0

    def get_dim_aparam(self) -> int:
        """No atomic parameters."""
        return 0

    def supports_full_neighbors(self) -> bool:
        """The graph-only pair potential retains every neighbor in range."""
        return True

    def _uses_float32_table(self) -> bool:
        """Whether both the declared precision and live pair table use float32."""
        table = self.potential.pair_table
        xp = array_api_compat.array_namespace(table)
        return self.potential.precision == "float32" and table.dtype == xp.float32

    def graph_edge_dtype(self) -> str:
        """Preserve the precision of the pair table when forming displacements."""
        return "float32" if self._uses_float32_table() else "float64"

    def fused_decomposition(self) -> tuple[None, InnerPotential]:
        """The term is a pair potential with no learned part."""
        return None, self.potential

    def supports_canonical_graph(self) -> bool:
        """The compact graph carries float32 edges and every pair inside the cutoff."""
        return self.pair_excl is None and self._uses_float32_table()

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Analytical term: nothing to tabulate."""

    def compression_needs_min_nbor_dist(self) -> bool:
        """Analytical term: compression reads no neighbor statistics."""
        return False

    def forward_atomic_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        fparam: Array | None = None,
        aparam: Array | None = None,
        charge_spin: Array | None = None,
        spin: Array | None = None,
        comm_dict: dict | None = None,
        topologies: dict[str, Any] | None = None,
        node_mask: Array | None = None,
    ) -> dict[str, Array]:
        """Return per-atom energies for the flat nodes across all frames."""
        self.check_graph_selection(graph)
        energy = atomic_pair_energies(
            graph.edge_vec,
            graph.edge_index,
            atype,
            graph.edge_mask,
            self.potential.pair_table,
            atype.shape[0],
        )
        return {"energy": energy}

    def serialize(self) -> dict:
        data = super().serialize()
        data.update(
            {
                "@class": "Model",
                "type": "inner_potential",
                "@version": 2,
                "mode": self.potential.mode,
                "rcut": self.rcut,
                "sel": self.sel,
                "truncation": self.potential.truncation,
                "precision": self.potential.precision,
            }
        )
        return data

    @classmethod
    def deserialize(cls, data: dict) -> "InnerPotentialAtomicModel":
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), 2, 2)
        data.pop("@class", None)
        data.pop("type", None)
        return super().deserialize(data)

    def set_case_embd(self, case_idx: int) -> None:
        """No case embedding in an analytical term."""

    def compute_or_load_stat(
        self,
        sampled_func: Any,
        stat_file_path: Any = None,
        compute_or_load_out_stat: bool = True,
        preset_observed_type: "list[str] | None" = None,
    ) -> None:
        """Analytical term: no statistics to compute."""
