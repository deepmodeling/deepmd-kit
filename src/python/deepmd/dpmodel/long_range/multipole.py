# SPDX-License-Identifier: LGPL-3.0-or-later
"""Interactions between charges and physical Cartesian dipoles."""

from typing import (
    Any,
    NamedTuple,
)

import array_api_compat

from deepmd.dpmodel.neighbor.topology.all_pairs import (
    PairGraph,
)
from deepmd.tensors.array_api import (
    Array,
)
from deepmd.tensors.segments import (
    segment_sum,
)

from .kernel import (
    BaseInteractionKernel,
)
from .reciprocal import (
    ReciprocalOperator,
)


class MultipoleOperator(NamedTuple):
    """Symmetric charge-dipole interaction for a fixed batch of geometries."""

    index: Array
    vec: Array
    value: Array
    slope: Array
    curvature: Array
    reciprocal: ReciprocalOperator | None
    node_mask: Array | None

    @classmethod
    def prepare(
        cls,
        pairs: PairGraph,
        frame_id: Array,
        kernel: BaseInteractionKernel,
        dtype: Any,
        reciprocal: ReciprocalOperator | None = None,
        node_mask: Array | None = None,
    ) -> "MultipoleOperator":
        """Prepare the geometry shared by all sources on the same nodes.

        Parameters
        ----------
        pairs
            Unordered pairs of the non-periodic frames.
        frame_id
            Frame indices of the nodes with shape (N,).
        kernel
            Radial interaction kernel.
        dtype
            Source precision. The direct sum uses at least float32 and
            preserves the precision of the displacements. The Coulomb
            curvature decays as 1/r⁵ before contraction with two displacements.
        reciprocal
            Interaction of the periodic frames prepared with
            ``prepare_reciprocal(..., dipoles=True)``.
        node_mask
            Optional validity mask with shape (N,). Invalid nodes neither
            generate nor receive fields.
        """
        xp = array_api_compat.array_namespace(pairs.vec)
        dtype = xp.result_type(pairs.vec.dtype, dtype, xp.float32)
        vec = xp.astype(pairs.vec, dtype, copy=False)
        r_sq = xp.sum(vec * vec, axis=-1)
        coefficients = kernel.pair_coefficients(
            r_sq, pairs.index[0, ...], frame_id.shape[0]
        )
        k, a, c = kernel.evaluate_multipole(r_sq, coefficients)
        zero = xp.zeros_like(k)
        return cls(
            pairs.index,
            vec,
            xp.where(pairs.mask, k, zero)[:, None],
            xp.where(pairs.mask, a, zero)[:, None],
            xp.where(pairs.mask, c, zero)[:, None],
            reciprocal,
            node_mask,
        )

    @property
    def dtype(self) -> Any:
        """Precision of the direct sum and node responses."""
        return self.vec.dtype

    def _moments(self, source: Array) -> Array:
        xp = array_api_compat.array_namespace(source)
        source = xp.astype(source, self.dtype, copy=False)
        if self.node_mask is not None:
            source = xp.where(self.node_mask[:, None], source, xp.zeros_like(source))
        return source

    def _contribution(self, source: Array, r: Array) -> Array:
        # r points from source to receiver. The source potential is
        # q K - p·grad K and its spatial gradient is the negative field.
        xp = array_api_compat.array_namespace(source)
        q, p = source[:, :1], source[:, 1:]
        pr = xp.sum(p * r, axis=-1, keepdims=True)
        potential = self.value * q - self.slope * pr
        gradient = (self.slope * q - self.curvature * pr) * r - self.slope * p
        return xp.concat([potential, gradient], axis=-1)

    def apply(self, source: Array) -> Array:
        """Map (q, p) to (potential, -field), both with shape (N, 4).

        Charges are in e and dipoles in e Å. The response excludes the
        Coulomb constant, so its units are e/Å and e/Å² respectively.
        """
        return self._evaluate(source, contract=False)

    def interaction(self, source: Array, left: Array | None = None) -> Array:
        """Return the per-node contraction with shape (N,) in kernel units.

        For the interaction matrix A, the quadratic energy at atom i is
        ``0.5 * interaction(source)[i]``. For two independent sets of moments
        with shape (N, 4), ``interaction(source, left)[i]`` gives the full
        bilinear term ``left[i] · (A source)[i]``. Multiplication by the
        Coulomb constant converts either energy to eV.
        """
        if left is not None:
            xp = array_api_compat.array_namespace(left)
            return xp.sum(self._moments(left) * self.apply(source), axis=-1)
        return self._evaluate(source, contract=True)

    def _evaluate(self, source: Array, contract: bool) -> Array:
        xp = array_api_compat.array_namespace(source)
        source = self._moments(source)
        i, j = self.index[0, ...], self.index[1, ...]
        n = source.shape[0]
        left = xp.take(source, i, axis=0)
        right = xp.take(source, j, axis=0)
        at_i = self._contribution(right, self.vec)
        if contract:
            # Symmetry gives the same quadratic contraction at both ends.
            # Scatter a scalar per pair without materializing a node field.
            at_i = at_j = xp.sum(left * at_i, axis=-1)
        else:
            at_j = self._contribution(left, -self.vec)
        result = segment_sum(at_i, i, n) + segment_sum(at_j, j, n)
        if self.reciprocal is not None:
            lattice = self.reciprocal.interaction if contract else self.reciprocal.apply
            periodic = lattice(xp.astype(source, xp.float64, copy=False))
            result = result + xp.astype(periodic, self.dtype, copy=False)
        if self.node_mask is not None and not contract:
            result = xp.where(self.node_mask[:, None], result, xp.zeros_like(result))
        return result
