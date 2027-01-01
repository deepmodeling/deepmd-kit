# SPDX-License-Identifier: LGPL-3.0-or-later
r"""Reciprocal-space interactions of charges and dipoles in periodic cells.

For the charges :math:`q_i^c` of a periodic cell of volume :math:`V` and a
pair kernel :math:`K` with Fourier transform :math:`\hat K`, the energy of the
lattice of images,

.. math::
    E = k_e \Big[ \frac{1}{2V} \sum_{\mathbf{k} \neq \mathbf{0}} \sum_c
    \hat K(\mathbf{k}) \, |\hat\rho_c(\mathbf{k})|^2
    - \frac{1}{2} K(0) \sum_{i,c} (q_i^c)^2 \Big],
    \qquad
    \hat\rho_c(\mathbf{k}) = \sum_i q_i^c e^{i \mathbf{k} \cdot \mathbf{r}_i},

is the sum over the wave numbers of the cell minus the interaction of every
charge with itself. The :math:`\mathbf{k} = \mathbf{0}` mode is dropped, the
tin-foil convention, which for a channel with a net charge amounts to a
uniform neutralizing background. The energy is attributed to the atoms as
:math:`E_i = \frac{1}{2} \sum_c q_i^c \phi_i^c`, with the potential
:math:`\phi_i^c = \partial E / \partial q_i^c` that the other charges and the
images create at atom :math:`i`, as the pair sum of a non-periodic system
splits every pair term evenly between its atoms.

:func:`prepare_reciprocal` builds an explicit Fourier or smooth particle-mesh
Ewald operator for the batch. :func:`charge_energy` converts its per-node
contractions to energies. :func:`kspace_energy` and :func:`mesh_energy` also
accept the corresponding grids directly.
"""

import math
from typing import (
    Any,
    NamedTuple,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.array_api import (
    Array,
    xp_add_at,
    xp_complex_from_parts,
)
from deepmd.dpmodel.neighbor.graph import (
    K_GRID,
    PME_MESH,
    KGrid,
    MeshGrid,
)
from deepmd.dpmodel.neighbor.graph.reciprocal_graph import (
    GroupedMesh,
    UniformMesh,
)

from .kernel import (
    COULOMB_CONSTANT,
    BaseInteractionKernel,
)


def _contact(kernel: BaseInteractionKernel, like: Array, dipoles: bool) -> Array:
    """The diagonal of the free-space interaction removed from the lattice sum."""
    charge = kernel.contact_value(like)
    if not dipoles:
        return charge
    xp = array_api_compat.array_namespace(like)
    dipole = kernel.dipole_contact_value(like)
    return xp.stack([charge, dipole, dipole, dipole])


def _multipole_spectrum(real: Array, imag: Array, wave: Array) -> tuple[Array, Array]:
    r"""Contract the four source components and apply the adjoint projection.

    For phases exp(i k.r), the structure factor of a physical dipole is
    (q + i k.p) exp(i k.r). Its adjoint maps a potential V to (V, -i k V)
    before reconstructing the real node response (potential, -field).
    The FFT uses the opposite phase and therefore passes -k.
    """
    xp = array_api_compat.array_namespace(real)
    re = real[..., :1] - xp.sum(wave * imag[..., 1:], axis=-1, keepdims=True)
    im = imag[..., :1] + xp.sum(wave * real[..., 1:], axis=-1, keepdims=True)
    return xp.concat([re, wave * im], axis=-1), xp.concat([im, -wave * re], axis=-1)


def _strained_rows(xp: Any, rows: Array, strain: Array) -> Array:
    r"""Wave numbers of the strained cells, to first order in the strain.

    The strain :math:`\varepsilon` of a frame maps its cell :math:`B` to
    :math:`B S^\mathsf{T}`, :math:`S = I + \varepsilon`, and a wave number,
    a row :math:`\mathbf{k}`, to :math:`\mathbf{k} S^{-1}`. The strain of a
    topology is zero, and the energy is differentiated once with respect to
    it, for the virial; the value and the first derivative at zero strain
    are those of :math:`S^{-1} = I - \varepsilon`, which maps the rows here
    and keeps linear algebra out of the energy and its derivatives.

    Parameters
    ----------
    rows
        Wave numbers or reciprocal lattice vectors with shape ``(nf, ..., 3)``.
    strain
        The strain of every frame with shape ``(nf, 3, 3)``.

    Returns
    -------
    Array
        The strained wave numbers, of the shape of ``rows``.
    """
    eps = xp.reshape(strain, (strain.shape[0],) + (1,) * (rows.ndim - 2) + (3, 3))
    return rows - xp.sum(rows[..., :, None] * eps, axis=-2)


def _strained_volume(volume: Array, strain: Array) -> Array:
    r"""Volumes of the strained cells, :math:`V \det S = V (1 + \mathrm{tr}\,\varepsilon)` to first order."""
    return volume * (1.0 + strain[:, 0, 0] + strain[:, 1, 1] + strain[:, 2, 2])


class KSpaceOperator(NamedTuple):
    r"""Blocked Fourier sum with fixed phases and differentiable wave numbers.

    The same phases determine the structure factors and the node potentials
    in kernel units,
    :math:`\phi_i / k_e = \frac{1}{V} \sum_{\mathbf{k}\ne 0} \hat K(\mathbf{k})
    [\cos(\mathbf{k} \cdot \mathbf{r}_i) \mathrm{Re}\,\hat\rho +
    \sin(\mathbf{k} \cdot \mathbf{r}_i) \mathrm{Im}\,\hat\rho] - K(0) q_i`.
    Every frame pairs the wave numbers of its row of :attr:`KGrid.vec` with
    the nodes of its row of :attr:`KGrid.slot`, in products batched over the
    frames and the blocks of their wave numbers. The geometry is strained by
    :attr:`KGrid.strain` (see :class:`KGrid`).
    """

    index: Array
    valid: Array
    cosine: Array
    sine: Array
    weight: Array
    contact: Array
    wave: Array | None

    def _slot_response(self, source: Array) -> tuple[Array, Array]:
        xp = array_api_compat.array_namespace(source)
        slots = xp.reshape(
            xp.take(source, self.index, axis=0),
            (*self.valid.shape[:2], source.shape[1]),
        )
        slots = slots * self.valid
        real = xp.matmul(self.cosine, slots[:, None, :, :])
        imag = xp.matmul(self.sine, slots[:, None, :, :])
        if self.wave is not None:
            real, imag = _multipole_spectrum(real, imag, self.wave)
        response = xp.matmul(xp.matrix_transpose(self.cosine), self.weight * real)
        response = response + xp.matmul(
            xp.matrix_transpose(self.sine), self.weight * imag
        )
        # The self term remains even if no mode lies within the cutoff.
        return slots, xp.sum(response, axis=1) - self.contact * slots

    def apply(self, source: Array) -> Array:
        """Return the self-corrected response in kernel units on the node axis."""
        xp = array_api_compat.array_namespace(source)
        _, response = self._slot_response(source)
        # Padded slots gather node zero and can have a nonzero potential.
        values = xp.reshape(response * self.valid, (-1, source.shape[1]))
        return xp_add_at(xp.zeros_like(source), self.index, values)

    def interaction(self, source: Array) -> Array:
        """Contract on the slot axis before scattering one scalar per atom."""
        xp = array_api_compat.array_namespace(source)
        slots, response = self._slot_response(source)
        values = xp.reshape(xp.sum(slots * response, axis=-1), (-1,))
        return xp_add_at(xp.zeros_like(source[:, 0]), self.index, values)


def _node_coordinates(
    xp: Any, coord: Array, dtype: Any, node_mask: Array | None
) -> Array:
    """Mask virtual sites before nonfinite positions enter phases or stencils."""
    if node_mask is not None:
        coord = xp.where(node_mask[:, None], coord, 0.0)
    return xp.astype(coord, dtype, copy=False)


def prepare_kspace(
    like: Array,
    k_grid: KGrid,
    kernel: BaseInteractionKernel,
    dipoles: bool = False,
    node_mask: Array | None = None,
) -> KSpaceOperator:
    """Build phases, spectral weights and contact terms once per forward pass."""
    xp = array_api_compat.array_namespace(like)
    dtype = like.dtype
    nf, n_slot = k_grid.slot.shape
    real = k_grid.slot >= 0
    index = xp.reshape(xp.where(real, k_grid.slot, xp.zeros_like(k_grid.slot)), (-1,))
    coord = _node_coordinates(xp, k_grid.coord, dtype, node_mask)
    coord = xp.reshape(xp.take(coord, index, axis=0), (nf, n_slot, 3))
    strain = xp.astype(k_grid.strain, dtype, copy=False)
    k_vec = xp.astype(k_grid.vec, dtype, copy=False)
    strained_k = _strained_rows(xp, k_vec, strain)
    volume = _strained_volume(xp.astype(k_grid.volume, dtype, copy=False), strain)
    # The phase is invariant under simultaneous direct and reciprocal strain.
    # The projection onto a physical Cartesian dipole uses the strained k.
    phase = xp.matmul(k_vec, xp.matrix_transpose(coord)[:, None, :, :])
    weight = kernel.kspace(xp.sum(strained_k * strained_k, axis=-1))
    weight = weight / volume[:, None, None]
    return KSpaceOperator(
        index,
        xp.astype(real, dtype)[:, :, None],
        xp.cos(phase),
        xp.sin(phase),
        xp.where(k_grid.mask, weight, xp.zeros_like(weight))[..., None],
        _contact(kernel, like, dipoles),
        strained_k if dipoles else None,
    )


def kspace_energy(
    charge: Array,
    k_grid: KGrid,
    kernel: BaseInteractionKernel,
) -> Array:
    """Energy of the periodic frames over explicit wave numbers, per atom.

    Parameters
    ----------
    charge
        Node charges with shape ``(N, C)``, zero on the nodes that carry none.
    k_grid
        The wave numbers and the nodes of the periodic frames.
    kernel
        The pair kernel.

    Returns
    -------
    Array
        The energy of every node with shape ``(N,)``, in eV. A periodic frame
        whose wave numbers all lie beyond the cutoff keeps its self term; a
        non-periodic batch, whose k grid holds no nodes, has zero energy.
    """
    operator = prepare_kspace(charge, k_grid, kernel)
    return charge_energy(operator, charge)


def bspline_integer_weights(order: int) -> np.ndarray:
    r"""The cardinal B-spline of order ``order`` at :math:`1, 2, \dots, p - 1`.

    These are the weights of the assignment factor
    :math:`D(\theta) = \sum_{l=0}^{p-2} M_p(l + 1) e^{i \theta l}` of the
    smooth particle-mesh Ewald method.
    """
    return np.asarray(
        [
            sum(
                (-1) ** j * math.comb(order, j) * (l + 1 - j) ** (order - 1)
                for j in range(l + 1)
            )
            / math.factorial(order - 1)
            for l in range(order - 1)
        ]
    )


def _bspline_weights(xp: Any, t: Array, order: int) -> Array:
    """Evaluate one cardinal B-spline stencil per fractional grid position.

    The last axis lists grid points from left to right. The recurrence
    forms nonnegative sums, preserving small weights and their derivatives
    even at the outermost knots. At an integer the interval starts there.
    """
    weights = xp.stack([1.0 - t, t], axis=-1)
    if order == 2:
        return weights
    t = t[..., None]
    zero = xp.zeros_like(t)
    columns = xp.arange(order, dtype=t.dtype, device=array_api_compat.device(t))
    for n in range(3, order + 1):
        # For x = t + n - 1 - j, the lower-order splines at x and x - 1
        # occupy columns j - 1 and j of the preceding stencil.
        j = columns[:n]
        left = xp.concat([zero, weights], axis=-1)
        right = xp.concat([weights, zero], axis=-1)
        weights = ((t + (n - 1 - j)) * left + (1.0 - t + j) * right) / (n - 1)
    return weights


def _inverse3(xp: Any, m: Array) -> Array:
    """Inverse of a batch of 3x3 matrices, its columns the cross products of the rows over the determinant."""
    a, b, c = m[..., 0, :], m[..., 1, :], m[..., 2, :]
    bc = xp.linalg.cross(b, c)
    ca = xp.linalg.cross(c, a)
    ab = xp.linalg.cross(a, b)
    det = xp.sum(a * bc, axis=-1)
    return xp.stack([bc, ca, ab], axis=-1) / det[..., None, None]


def _stencil(
    xp: Any, frac: Array, dims: tuple[Any, Any, Any], order: int
) -> tuple[Array, Array]:
    r"""The mesh points every node spreads to and their weights.

    Along axis :math:`d` the scaled coordinate :math:`u = n_d s_d` of the
    fractional coordinate :math:`s_d \in [0, 1)` reaches the ``order`` points
    :math:`\lfloor u \rfloor - p + 1, \dots, \lfloor u \rfloor` with the
    weights :math:`M_p(u - m)`; the stencil of a node is the outer product of
    its three axes.

    Returns
    -------
    tuple[Array, Array]
        The flat mesh indices and the weights, both with shape
        ``(N, order**3)``.
    """
    device = array_api_compat.device(frac)
    n_node = frac.shape[0]
    u = xp.stack([frac[:, d] * n for d, n in enumerate(dims)], axis=-1)
    base = xp.floor(u)
    weights = _bspline_weights(xp, u - base, order)
    first = xp.astype(base, xp.int64) - (order - 1)
    offset = xp.arange(order, dtype=xp.int64, device=device)
    index = None
    weight = None
    for d, n_d in enumerate(dims):
        w = weights[:, d, :]
        m = (first[:, d, None] + offset) % n_d
        if index is None:
            index, weight = m, w
        else:
            shape = (n_node, index.shape[1] * order)
            index = xp.reshape(index[:, :, None] * n_d + m[:, None, :], shape)
            weight = xp.reshape(weight[:, :, None] * w[:, None, :], shape)
    return index, weight


def _assignment_factor(
    m_axes: list[Array], dims: tuple[Any, Any, Any], order: int
) -> list[Array]:
    r"""The inverse squared assignment factor :math:`|D_d(m)|^{-2}` of every axis.

    The B-spline spreading multiplies every mode of the charge mesh by
    :math:`\prod_d D_d(m_d)`, :math:`D_d(m) = \sum_l M_p(l + 1)
    e^{2\pi i m l / n_d}`, which the influence function divides out.
    """
    xp = array_api_compat.array_namespace(m_axes[0])
    weights = bspline_integer_weights(order)
    factors = []
    for m, n_d in zip(m_axes, dims, strict=True):
        theta = (2.0 * math.pi) * m / n_d
        real = xp.zeros_like(theta)
        imag = xp.zeros_like(theta)
        for l, w in enumerate(weights):
            real = real + float(w) * xp.cos(theta * l)
            imag = imag + float(w) * xp.sin(theta * l)
        factors.append(1.0 / (real * real + imag * imag))
    return factors


class ContactOperator(NamedTuple):
    """The remaining lattice correction when the spectrum is identically zero."""

    contact: Array

    def apply(self, source: Array) -> Array:
        return -self.contact * source

    def interaction(self, source: Array) -> Array:
        xp = array_api_compat.array_namespace(source)
        return xp.sum(source * self.apply(source), axis=-1)


class MeshOperator(NamedTuple):
    r"""Smooth particle-mesh assignment and its adjoint on a shared FFT grid.

    The charges spread to the mesh of every frame with B-splines of order
    ``order`` along the fractional coordinates. An FFT gives the
    spectrum :math:`Q(\mathbf{m})` of the charge mesh. The influence function

    .. math::
        G(\mathbf{m}) = \frac{1}{V} \hat K(\mathbf{k}_{\mathbf{m}})
        \prod_d |D_d(m_d)|^{-2},
        \qquad \mathbf{k}_{\mathbf{m}} = 2\pi B^{-1} \mathbf{m},

    corrects for the spreading. In kernel units the mesh potential is the
    inverse transform of :math:`G Q` and the potential at a node its
    interpolation by the same B-splines. :math:`|\mathbf{k}|^2` is the
    quadratic form :math:`(2\pi)^2 \mathbf{m}^\mathsf{T} W \mathbf{m}` of the
    reciprocal metric :math:`W = A^\mathsf{T} A`, :math:`A = S^{-\mathsf{T}}
    B^{-1}` of the strained cell, and the strain scales the volume by
    :math:`\det S`; the fractional coordinates do not depend on it. The zero
    mode carries no weight, nor do the modes at the Nyquist frequency of an
    axis, which have no unique wave number.
    """

    dims: tuple[int, int, int]
    full_fft: bool
    target: Array
    weight: Array
    influence: Array
    contact: Array
    wave: Array | None

    def apply(self, source: Array) -> Array:
        """Spread sources, propagate in Fourier space and interpolate at the nodes."""
        xp = array_api_compat.array_namespace(source)
        nf = self.influence.shape[0]
        channels = source.shape[1]
        n1, n2, n3 = self.dims
        size = nf * channels * n1 * n2 * n3
        grid = xp.zeros(
            (size,), dtype=source.dtype, device=array_api_compat.device(source)
        )
        spread = source[:, :, None] * self.weight[:, None, :]
        grid = xp_add_at(grid, self.target, xp.reshape(spread, (-1,)))
        grid = xp.reshape(grid, (nf * channels, n1, n2, n3))
        transform = xp.fft.fftn if self.full_fft else xp.fft.rfftn
        spectrum = transform(grid, axes=(-3, -2, -1))
        spectrum = xp.reshape(spectrum, (nf, channels, *self.influence.shape[1:]))
        if self.wave is not None:
            density = xp.permute_dims(spectrum, (0, 2, 3, 4, 1))
            real, imag = _multipole_spectrum(
                xp.real(density), xp.imag(density), self.wave
            )
            spectrum = xp.permute_dims(
                xp_complex_from_parts(real, imag), (0, 4, 1, 2, 3)
            )
        inverse = xp.fft.ifftn if self.full_fft else xp.fft.irfftn
        potential = inverse(
            spectrum * self.influence[:, None, ...],
            s=self.dims,
            axes=(-3, -2, -1),
            norm="forward",
        )
        if self.full_fft:
            potential = xp.real(potential)
        stencil = xp.take(xp.reshape(potential, (-1,)), self.target, axis=0)
        stencil = xp.reshape(stencil, (*source.shape, self.weight.shape[1]))
        response = xp.sum(stencil * self.weight[:, None, :], axis=-1)
        return response - self.contact * source

    def interaction(self, source: Array) -> Array:
        """Return the per-node contraction before the half-pair factor."""
        xp = array_api_compat.array_namespace(source)
        return xp.sum(source * self.apply(source), axis=-1)


class GroupedMeshOperator(NamedTuple):
    """Independent FFTs with responses scattered back to the source rows."""

    operators: tuple[tuple[Array, MeshOperator | ContactOperator], ...]

    def apply(self, source: Array) -> Array:
        xp = array_api_compat.array_namespace(source)
        rows = xp.concat([nodes for nodes, _ in self.operators], axis=0)
        values = xp.concat(
            [
                operator.apply(xp.take(source, nodes, axis=0))
                for nodes, operator in self.operators
            ],
            axis=0,
        )
        return xp_add_at(xp.zeros_like(source), rows, values)

    def interaction(self, source: Array) -> Array:
        xp = array_api_compat.array_namespace(source)
        return xp.sum(source * self.apply(source), axis=-1)


def prepare_mesh(
    like: Array,
    mesh: MeshGrid,
    frame_id: Array,
    kernel: BaseInteractionKernel,
    order: int,
    dipoles: bool = False,
    channels: int = 1,
    full_fft: bool = False,
    node_mask: Array | None = None,
) -> MeshOperator | ContactOperator | GroupedMeshOperator:
    """Prepare the stencil, reciprocal metric and spectral weights for one batch.

    The ``like`` array sets the precision and device. Pass sources with shape
    (N, channels), or (N, 4) when ``dipoles=True``. The ``node_mask`` applies
    only to coordinates. Zero the excluded source rows before applying the
    operator.

    A mesh without spectral modes needs only the contact correction. Other
    meshes use the half spectrum unless ``full_fft`` is set or the last axis
    has two points, in which case the FFT uses the full spectrum.
    """
    xp = array_api_compat.array_namespace(like)
    if isinstance(mesh, GroupedMesh):
        operators = []
        for group in mesh.groups:
            mask = (
                None if node_mask is None else xp.take(node_mask, group.nodes, axis=0)
            )
            operator = _prepare_uniform_mesh(
                like,
                group.select(mesh),
                group.frame_id,
                kernel,
                order,
                dipoles,
                channels,
                full_fft,
                mask,
            )
            operators.append((group.nodes, operator))
        return GroupedMeshOperator(tuple(operators))
    return _prepare_uniform_mesh(
        like, mesh, frame_id, kernel, order, dipoles, channels, full_fft, node_mask
    )


def _prepare_uniform_mesh(
    like: Array,
    mesh: UniformMesh,
    frame_id: Array,
    kernel: BaseInteractionKernel,
    order: int,
    dipoles: bool,
    channels: int,
    full_fft: bool,
    node_mask: Array | None,
) -> MeshOperator | ContactOperator:
    xp = array_api_compat.array_namespace(like)
    device = array_api_compat.device(like)
    dtype = like.dtype
    periodic_node = xp.take(mesh.mask, frame_id, axis=0)
    contact = xp.astype(periodic_node, dtype)[:, None] * _contact(kernel, like, dipoles)
    regime = mesh.regime(full_fft=full_fft)
    if regime == "contact":
        return ContactOperator(contact)
    nf = mesh.box.shape[0]
    n_channel = 4 if dipoles else channels
    m_full = [
        xp.astype(m, dtype, copy=False) for m in (mesh.mode_1, mesh.mode_2, mesh.mode_3)
    ]
    n1, n2, n3 = (m.shape[0] for m in m_full)
    n_mesh = n1 * n2 * n3
    box = xp.astype(mesh.box, dtype, copy=False)
    volume = xp.astype(mesh.volume, dtype, copy=False)
    # === Step 1. Stencils of the nodes on the mesh ===
    box_inv = _inverse3(xp, box)
    # frac_d = sum_j r_j (B^-1)_jd, elementwise rather than a batched product
    # of 3x3 matrices.
    coord = _node_coordinates(xp, mesh.coord, dtype, node_mask)
    frac = xp.sum(coord[:, :, None] * xp.take(box_inv, frame_id, axis=0), axis=1)
    frac = frac - xp.floor(frac)
    index, weight = _stencil(xp, frac, (n1, n2, n3), order)
    # Flat targets on the frame- and channel-major meshes, (N, C, order**3).
    channel = xp.arange(n_channel, dtype=xp.int64, device=device)
    first = (frame_id[:, None] * n_channel + channel[None, :]) * n_mesh
    target = first[:, :, None] + index[:, None, :]
    # === Step 2. Influence function on the Fourier modes ===
    use_full_fft = regime == "full_fft"
    modes = m_full
    if not use_full_fft:
        modes = [m_full[0], m_full[1], m_full[2][: n3 // 2 + 1]]
    strain = xp.astype(mesh.strain, dtype)
    # The rows of A^T = B^-T S^-1 are the reciprocal vectors of the strained
    # cell, strained like wave numbers; W = A^T A.
    a_t = _strained_rows(xp, xp.matrix_transpose(box_inv), strain)
    metric = xp.sum(a_t[:, :, None, :] * a_t[:, None, :, :], axis=-1)
    volume = _strained_volume(volume, strain)
    g1 = modes[0][:, None, None]
    g2 = modes[1][None, :, None]
    g3 = modes[2][None, None, :]
    # Six monomials of the mode indices times six entries of the metric of
    # every frame, elementwise.
    monomials = (g1 * g1, g2 * g2, g3 * g3, g1 * g2, g1 * g3, g2 * g3)
    entries = (
        metric[:, 0, 0],
        metric[:, 1, 1],
        metric[:, 2, 2],
        2.0 * metric[:, 0, 1],
        2.0 * metric[:, 0, 2],
        2.0 * metric[:, 1, 2],
    )
    k_sq = None
    for entry, monomial in zip(entries, monomials, strict=True):
        term = entry[:, None, None, None] * monomial[None, ...]
        k_sq = term if k_sq is None else k_sq + term
    k_sq = (2.0 * math.pi) ** 2 * k_sq
    # The zero mode and the Nyquist planes carry no weight.
    keep = (
        (2.0 * xp.abs(g1) != n1) & (2.0 * xp.abs(g2) != n2) & (2.0 * xp.abs(g3) != n3)
    )
    keep = keep & ((g1 != 0.0) | (g2 != 0.0) | (g3 != 0.0))
    keep = keep[None, ...] & mesh.mask[:, None, None, None]
    safe_k_sq = xp.where(keep, k_sq, xp.ones_like(k_sq))
    shape = safe_k_sq.shape
    # One row per frame and first mode index, along which the gradients of
    # the kernel parameters sum first.
    rows = xp.reshape(safe_k_sq, (nf * n1, n2 * modes[2].shape[0]))
    transform = xp.reshape(kernel.kspace(rows), shape)
    f1, f2, f3 = _assignment_factor(modes, (n1, n2, n3), order)
    factor = f1[:, None, None] * f2[None, :, None] * f3[None, None, :]
    influence = (transform * factor[None, ...]) / volume[:, None, None, None]
    influence = xp.where(keep, influence, xp.zeros_like(influence))
    wave = None
    if dipoles:
        # The forward FFT uses exp(-i k.r). The strained reciprocal basis contributes
        # to both the kernel and the Cartesian projection of the dipoles.
        wave = (
            -2.0
            * math.pi
            * (
                g1[..., None] * a_t[:, None, None, None, 0, :]
                + g2[..., None] * a_t[:, None, None, None, 1, :]
                + g3[..., None] * a_t[:, None, None, None, 2, :]
            )
        )
    return MeshOperator(
        (n1, n2, n3),
        use_full_fft,
        xp.reshape(target, (-1,)),
        weight,
        influence,
        contact,
        wave,
    )


ReciprocalOperator = (
    KSpaceOperator | MeshOperator | ContactOperator | GroupedMeshOperator
)


def charge_energy(
    operator: ReciprocalOperator,
    charge: Array,
    prefactor: float = COULOMB_CONSTANT,
) -> Array:
    """Return per-node energies with shape (N,) for charges with shape (N, C).

    The contraction counts both ends of each pair. The prefactor converts
    kernel units to energy, in eV for the default Coulomb constant.
    """
    return (0.5 * prefactor) * operator.interaction(charge)


def prepare_reciprocal(
    topologies: dict[str, Any],
    k_grid_mode: str,
    frame_id: Array,
    kernel: BaseInteractionKernel,
    order: int,
    channels: int = 1,
    dipoles: bool = False,
    full_fft: bool = False,
    node_mask: Array | None = None,
) -> ReciprocalOperator:
    """Build the declared periodic interaction, shared by charges and multipoles.

    Cancellation between the lattice and self terms requires float64 even
    when the local networks or the real-space geometry use lower precision.
    The optional node mask excludes invalid positions from the geometry.
    Sources must be zero at those nodes.
    """
    xp = array_api_compat.array_namespace(frame_id)
    if k_grid_mode == "pme":
        mesh = topologies[PME_MESH]
        like = xp.astype(mesh.volume, xp.float64, copy=False)
        return prepare_mesh(
            like,
            mesh,
            frame_id,
            kernel,
            order,
            dipoles=dipoles,
            channels=channels,
            full_fft=full_fft,
            node_mask=node_mask,
        )
    grid = topologies[K_GRID]
    like = xp.astype(grid.volume, xp.float64, copy=False)
    return prepare_kspace(like, grid, kernel, dipoles, node_mask=node_mask)


def mesh_energy(
    charge: Array,
    mesh: MeshGrid,
    frame_id: Array,
    kernel: BaseInteractionKernel,
    order: int,
    *,
    prefactor: float = COULOMB_CONSTANT,
) -> Array:
    """Per-atom energy of periodic frames from smooth particle-mesh Ewald.

    Parameters
    ----------
    charge
        Node charges with shape ``(N, C)``, zero on the nodes that carry none.
    mesh
        The cells and the mesh of the periodic frames.
    frame_id
        The frame of every node with shape ``(N,)``.
    kernel
        The pair kernel.
    order
        The order of the B-splines.
    prefactor
        Energy conversion factor in eV Å.

    Returns
    -------
    Array
        The energy of every node with shape ``(N,)``, in eV; zero in a frame
        masked out by :attr:`MeshGrid.mask`.
    """
    operator = prepare_mesh(
        charge, mesh, frame_id, kernel, order, channels=charge.shape[1]
    )
    return charge_energy(operator, charge, prefactor)
