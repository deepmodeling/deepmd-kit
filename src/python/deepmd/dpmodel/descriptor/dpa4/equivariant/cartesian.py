# SPDX-License-Identifier: LGPL-3.0-or-later
"""
Cartesian rank-2 tensor-product mixers for DPA4/SeZM.

A channel holds the coefficients of a ``3x3`` matrix in an orthonormal
Cartesian basis. For ``lmax = 1``, the basis spans the scalar and
antisymmetric subspaces. For ``lmax = 2``, it also spans the symmetric
traceless subspace. Matrix multiplication couples the angular degrees and
commutes with rotations since ``(R X R^T)(R Y R^T) = R (X Y) R^T``.

The two mixers share per-degree channel maps and a gated residual stack.
They differ in the right operand of the matrix product.

* :class:`EdgeCartesianTensorProduct` applies an edge tensor before aggregation.
  The directional operators ``K_A`` and ``K_S`` are shared across channels.
  Each channel has its own radial coefficients. With ``n_layers = 0`` only
  the edge modulation is applied.
* :class:`NodeCartesianTensorProduct` multiplies the aggregated message by
  the destination node feature. Both operands are specific to each channel.
  The one-sided product ``linear(message) @ node`` is SO(3)-equivariant.
  Adding ``node @ linear(message)`` also preserves the inversion parity
  of each irreducible component.

Channel-shared edge evaluation
------------------------------
Let ``A`` and ``S`` denote the antisymmetric and symmetric traceless edge
tensors normalized to unit Frobenius norm. Right multiplication by
``T_e = f_iso I / sqrt(3) + f_aniso A + f_sym S`` acts on packed
coefficients ``y`` as

    m = (f_iso / sqrt(3)) y + f_aniso (K_A y) + f_sym (K_S y).

The symmetric term is present only for ``lmax = 2``. Orthonormality of
the basis ``B`` reduces the identity term to a scalar rescaling.
For a directional component ``G`` its operator has entries

    K_G[p, d] = sum_{k,j} W[p, d, k, j] G[k, j],
    W[p, d, k, j] = sum_i B[p, i, j] B[d, i, k].

Projecting the directions once per edge avoids materializing a separate
``3x3`` matrix for every edge and channel in each layer.
"""

from __future__ import (
    annotations,
)

import math
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Self,
)

import array_api_compat
import numpy as np
from torch.nn import (
    ModuleList,
)

from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
    get_promoted_dtype,
    is_half_precision,
    precision_name,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.gating import (
    GatedActivation,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.layout import (
    get_so3_dim_of_lmax,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.so3 import (
    SO3Linear,
)
from deepmd.dpmodel.nn.layers.network import (
    Identity,
)
from deepmd.dpmodel.nn.state.module import (
    Module,
    set_buffer,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.dpmodel.nn.state.variables import (
    collect_module_variables,
    restore_module_variables,
)
from deepmd.tensors.array_api import (
    xp_asarray_nodetach,
    xp_matmul,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )


def build_cartesian_basis(
    lmax: int,
    *,
    dtype: Any,
) -> np.ndarray:
    """
    Build the orthonormal ``3x3`` basis aligned with the SeZM packed (l, m) layout.

    Entry ``basis[d]`` is the Cartesian image of the d-th packed
    spherical-harmonic coefficient, ordered ``l = 0``, ``l = 1`` (``m = -1, 0,
    +1``), ``l = 2`` (``m = -2 .. +2``). The basis is orthonormal under the
    Frobenius inner product; the inverse map reuses the same basis and the
    coefficient round trip is exact.

    The convention-critical part is the within-degree sign and ordering: it
    matches the SeZM ``WignerDCalculator`` (``l = 1`` follows its
    ``l1_perm``/``l1_sign``), which makes the basis intertwine the packed
    Wigner-D rotation with the Cartesian rotation ``X -> R X R^T``. The
    per-degree overall scale is free and absorbed by the learnable layers.

    Parameters
    ----------
    lmax : int
        Message-passing degree, must be 1 or 2.
    dtype : np.dtype
        Output dtype.

    Returns
    -------
    np.ndarray
        Basis with shape ``(D, 3, 3)`` where ``D = (lmax + 1) ** 2``.

    Raises
    ------
    ValueError
        If ``lmax`` is not 1 or 2.
    """
    if lmax not in (1, 2):
        raise ValueError("Cartesian tensor product requires lmax in {1, 2}")
    a = 1.0 / math.sqrt(2.0)
    b = 1.0 / math.sqrt(3.0)
    c = 1.0 / math.sqrt(6.0)
    matrices: list[list[list[float]]] = [
        # l = 0 : isotropic (trace)
        [[b, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, b]],
        # l = 1 : antisymmetric, m = -1, 0, +1
        [[0.0, 0.0, -a], [0.0, 0.0, 0.0], [a, 0.0, 0.0]],
        [[0.0, a, 0.0], [-a, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, -a], [0.0, a, 0.0]],
    ]
    if lmax == 2:
        matrices += [
            # l = 2 : symmetric traceless, m = -2 .. +2
            [[0.0, -a, 0.0], [-a, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, a], [0.0, a, 0.0]],
            [[-c, 0.0, 0.0], [0.0, -c, 0.0], [0.0, 0.0, 2.0 * c]],
            [[0.0, 0.0, -a], [0.0, 0.0, 0.0], [-a, 0.0, 0.0]],
            [[a, 0.0, 0.0], [0.0, -a, 0.0], [0.0, 0.0, 0.0]],
        ]
    return np.array(matrices, dtype=dtype)


def build_edge_cartesian_tensors(
    r_hat: Any,
) -> tuple[Any, Any]:
    """
    Build the antisymmetric and symmetric-traceless edge tensors from unit vectors.

    Parameters
    ----------
    r_hat : Array
        Unit edge vectors with shape ``(E, 3)``.

    Returns
    -------
    tuple[Array, Array]
        Tuple containing (A0, S0), each with shape (E, 3, 3).
        - A0: The antisymmetric (l=1, vector) part, computed as skew(r_hat).
        - S0: The symmetric traceless (l=2, tensor) part, given by r_hat r_hat^T minus the identity matrix divided by 3.
        Both are 3x3 matrices which transform via matrix conjugation (M -> R M R^T) under rotation of r_hat, but occupy different irreducible SO(3) subspaces (l=1 for A0, l=2 for S0).
    """
    xp = array_api_compat.array_namespace(r_hat)
    rx, ry, rz = r_hat[:, 0], r_hat[:, 1], r_hat[:, 2]
    zero = xp.zeros_like(rx)
    a0 = xp.stack(
        [
            xp.stack([zero, -rz, ry], axis=-1),
            xp.stack([rz, zero, -rx], axis=-1),
            xp.stack([-ry, rx, zero], axis=-1),
        ],
        axis=-2,
    )  # (E, 3, 3)
    eye = xp.eye(3, dtype=r_hat.dtype, device=array_api_compat.device(r_hat))
    s0 = r_hat[..., None] * r_hat[..., None, :] - eye / 3.0  # (E, 3, 3)
    return a0, s0


class _CartesianTensorProduct(Module):
    """
    Shared scaffold for the Cartesian rank-2 tensor-product mixers.

    Holds the per-degree channel linears, the gated nonlinearities, and the
    residual layer loop. Subclasses register the geometry buffer they need and
    define ``call``; the only per-layer difference is the equivariant ``3x3``
    product supplied to :meth:`_run_layers`.

    Parameters
    ----------
    lmax : int
        Message-passing degree, must be 1 or 2.
    focus_dim : int
        Channel width per focus stream.
    n_focus : int
        Number of focus streams; the flattened channel width is
        ``n_focus * focus_dim``.
    n_layers : int
        Number of stacked tensor-product layers.
    activation_function : str
        Activation function for the intermediate gated nonlinearities.
    mlp_bias : bool
        Whether the per-degree channel linear carries an ``l = 0`` bias.
    precision : str
        Parameter precision.
    seed : int | list[int] | None
        Base seed for deterministic initialization.
    trainable : bool
        Whether parameters are trainable.

    Raises
    ------
    ValueError
        If ``lmax`` is not 1 or 2, or ``n_layers`` is negative.
    """

    _record_name: ClassVar[str]
    _product_options: ClassVar[tuple[str, ...]]

    def __init__(
        self,
        *,
        lmax: int,
        focus_dim: int,
        n_focus: int,
        n_layers: int,
        activation_function: str,
        mlp_bias: bool,
        precision: str = DEFAULT_PRECISION,
        seed: int | list[int] | None,
        trainable: bool,
    ) -> None:
        super().__init__()
        if lmax not in (1, 2):
            raise ValueError("`lmax` must be 1 or 2 for the Cartesian tensor product")
        self.lmax = int(lmax)
        self.focus_dim = int(focus_dim)
        self.n_focus = int(n_focus)
        self.n_layers = int(n_layers)
        if self.n_layers < 0:
            raise ValueError("`n_layers` must be >= 0")
        self.n_coeff = get_so3_dim_of_lmax(self.lmax)
        self.c_wide = self.n_focus * self.focus_dim
        self.precision = precision
        self.compute_precision = str(
            np.dtype(get_promoted_dtype(PRECISION_DICT[self.precision])).name
        )
        self.activation_function = str(activation_function)
        self.mlp_bias = bool(mlp_bias)
        self.trainable = bool(trainable)

        # Separate seed namespaces so the linear and activation seeds never
        # collide regardless of ``n_layers``.
        seed_linears = child_seed(seed, 0)
        seed_activations = child_seed(seed, 1)

        # === Step 1. Per-degree channel linears (cross-degree mixing comes from
        # the matrix product, not the linear) ===
        linears = [
            SO3Linear(
                lmax=self.lmax,
                in_channels=self.focus_dim,
                out_channels=self.focus_dim,
                n_focus=self.n_focus,
                precision=self.precision,
                mlp_bias=mlp_bias,
                trainable=trainable,
                seed=child_seed(seed_linears, i),
            )
            for i in range(self.n_layers)
        ]
        self.linears = ModuleList(linears)

        # === Step 2. Gated nonlinearities; the last layer stays linear to mirror
        # the trailing identity of the SO(2) mixing stack ===
        activations: list[Module] = []
        for i in range(self.n_layers):
            if i < self.n_layers - 1:
                activations.append(
                    GatedActivation(
                        lmax=self.lmax,
                        channels=self.focus_dim,
                        n_focus=self.n_focus,
                        precision=self.compute_precision,
                        activation_function=activation_function,
                        mlp_bias=mlp_bias,
                        layout="ndfc",
                        trainable=trainable,
                        seed=child_seed(seed_activations, i),
                    )
                )
            else:
                activations.append(Identity())
        self.activations = ModuleList(activations)

    def _run_layers(
        self,
        h: Any,
        apply_product: Callable[[Any], Any],
    ) -> Any:
        """
        Run the residual tensor-product stack in packed ``(B, D, C_wide)`` layout.

        Each layer mixes channels per degree (``linear``), forms the equivariant
        ``3x3`` product (``apply_product``), and adds a gated-nonlinear residual.

        Parameters
        ----------
        h : Array
            Input features with shape ``(B, D, C_wide)``.
        apply_product : Callable[[Array], Array]
            Maps the per-degree channel-mixed feature ``y`` to the equivariant
            product term, both in ``(B, D, C_wide)`` layout.

        Returns
        -------
        Array
            Mixed features with shape ``(B, D, C_wide)``.
        """
        xp = array_api_compat.array_namespace(h)
        n = h.shape[0]
        d, f, cf, cw = self.n_coeff, self.n_focus, self.focus_dim, self.c_wide
        for linear, activation in zip(self.linears, self.activations, strict=True):
            y = xp.reshape(linear(xp.reshape(h, (n, d, f, cf))), (n, d, cw))
            m = apply_product(y)
            h = h + xp.reshape(activation(xp.reshape(m, (n, d, f, cf))), (n, d, cw))
        return h

    _VARIABLE_LISTS = ("linears", "activations")

    def _variables(self) -> dict[str, Any]:
        """Variables keyed by PyTorch state-dict names."""
        return collect_module_variables(self, (), self._VARIABLE_LISTS)

    def _load_variables(self, variables: dict[str, Any]) -> None:
        """Load variables keyed by PyTorch state-dict names."""
        restore_module_variables(self, variables, (), self._VARIABLE_LISTS)

    def serialize(self) -> dict[str, Any]:
        """Store the mixer configuration and the parameters of its residual stack."""
        return {
            "@class": self._record_name,
            "@version": 1,
            "config": {
                "lmax": self.lmax,
                "focus_dim": self.focus_dim,
                "n_focus": self.n_focus,
                "n_layers": self.n_layers,
                "activation_function": self.activation_function,
                "mlp_bias": self.mlp_bias,
                **{name: getattr(self, name) for name in self._product_options},
                "precision": precision_name(self.precision),
                "trainable": self.trainable,
                "seed": None,
            },
            "@variables": self._variables(),
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> Self:
        """Rebuild the geometric basis and restore the trainable layers."""
        name = data["@class"]
        if name != cls._record_name:
            raise ValueError(f"Invalid class for {cls._record_name}: {name}")
        check_version_compatibility(int(data["@version"]), 1, 1)
        config = dict(data["config"])
        config["precision"] = str(config["precision"])
        obj = cls(**config)
        obj._load_variables(data["@variables"])
        return obj


class EdgeCartesianTensorProduct(_CartesianTensorProduct):
    """
    Edge-wise Cartesian rank-2 tensor-product mixer (SO(3)-equivariant).

    Per edge, the source spherical-harmonic feature is mixed with the edge tensor
    ``T_e = f_iso I / sqrt(3) + f_aniso A + f_sym S``, whose per-degree radial
    weights ``f_*`` carry the edge condition. The product is evaluated through
    channel-shared packed operators (see the module docstring) so no ``3x3``
    matrix is materialized per channel. Stacking ``n_layers`` products mixes
    degrees in the global frame without Wigner-D rotations.

    ``parity=True`` uses the projected anticommutator operator, so the
    output obeys the natural inversion parity of each angular degree.

    Parameters
    ----------
    lmax : int
        Message-passing degree, must be 1 or 2.
    parity : bool
        Use the half-sum ``(Y T + T Y) / 2`` to preserve inversion parity.
    focus_dim : int
        Channel width per focus stream.
    n_focus : int
        Number of focus streams; the flattened channel width is
        ``n_focus * focus_dim``.
    n_layers : int
        Number of stacked tensor-product layers.
    activation_function : str
        Activation function for the intermediate gated nonlinearities.
    mlp_bias : bool
        Whether the per-degree channel linear carries an ``l = 0`` bias.
    eps : float
        Epsilon for the edge-vector normalization.
    precision : str
        Parameter precision.
    seed : int | list[int] | None
        Base seed for deterministic initialization.
    trainable : bool
        Whether parameters are trainable.
    """

    _record_name = "EdgeCartesianTensorProduct"
    _product_options = ("parity", "eps")

    def __init__(
        self,
        *,
        lmax: int,
        parity: bool = False,
        focus_dim: int,
        n_focus: int,
        n_layers: int,
        activation_function: str,
        mlp_bias: bool,
        eps: float,
        precision: str = DEFAULT_PRECISION,
        seed: int | list[int] | None,
        trainable: bool,
    ) -> None:
        super().__init__(
            lmax=lmax,
            focus_dim=focus_dim,
            n_focus=n_focus,
            n_layers=n_layers,
            activation_function=activation_function,
            mlp_bias=mlp_bias,
            precision=precision,
            seed=seed,
            trainable=trainable,
        )
        self.parity = bool(parity)
        self.eps = float(eps)

        # Contract the orthonormal basis ``B`` into the right-multiply projection
        # ``W[p, d, k, j] = sum_i B[p, i, j] B[d, i, k]`` that maps an edge
        # component to its channel-shared packed operator (see ``call``).
        basis = build_cartesian_basis(
            self.lmax, dtype=PRECISION_DICT[self.compute_precision]
        )
        projection = np.einsum("pij,dik->pdkj", basis, basis)
        if self.parity:
            # Inversion transposes the Cartesian tensor. The projected
            # anticommutator preserves this law without doubling runtime work.
            projection = 0.5 * (projection + np.einsum("pki,dji->pdkj", basis, basis))
        set_buffer(
            self,
            "right_mult_proj",
            projection.astype(PRECISION_DICT[self.precision], copy=False),
        )

    def call(
        self,
        x: Any,
        edge_vec: Any,
        rad_feat: Any,
        edge_len: Any = None,
    ) -> Any:
        """
        Parameters
        ----------
        x : Array
            Source node features in packed SO(3) layout with shape
            ``(E, D, C_wide)``, where ``D = (lmax + 1) ** 2`` and
            ``C_wide = n_focus * focus_dim``.
        edge_vec : Array
            Edge vectors with shape ``(E, 3)``, in Å.
        rad_feat : Array
            Per-degree radial weights with shape ``(E, lmax + 1, C_wide)``,
            already projected to the hidden width.
        edge_len : Array, optional
            Regularized edge lengths with shape ``(E, 1)``, in Å. When
            omitted, computed from ``edge_vec`` and ``self.eps`` in at least
            float32 precision.

        Returns
        -------
        Array
            Edge messages in packed SO(3) layout with shape ``(E, D, C_wide)``.
        """
        xp = array_api_compat.array_namespace(x)
        device = array_api_compat.device(x)
        d = self.n_coeff
        proj = xp.astype(
            xp_asarray_nodetach(xp, self.right_mult_proj[...], device=device),
            x.dtype,
        )

        # === Step 1. Channel-shared packed operators for the edge tensor ===
        # A(r_hat) and S(r_hat) are rescaled to unit Frobenius norm (raw norms are
        # sqrt(2) and sqrt(2/3)) so the per-degree radial weights modulate
        # components of equal magnitude. Each is projected into a packed
        # right-multiply operator of shape (E, D, D), shared by all channels; the
        # identity component reduces to the scalar ``c_iso`` rescaling in Step 3.
        if edge_len is None:
            vec = (
                xp.astype(edge_vec, xp.float32)
                if is_half_precision(edge_vec.dtype)
                else edge_vec
            )
            eps_sq = self.eps * self.eps
            norm = xp.sqrt(xp.sum(vec * vec, axis=-1, keepdims=True) + eps_sq)
            r_hat = vec / norm  # (E, 3)
        else:
            r_hat = edge_vec / edge_len  # (E, 3)
        a0, s0 = build_edge_cartesian_tensors(xp.astype(r_hat, x.dtype, copy=False))
        projection = xp.permute_dims(xp.reshape(proj, (d * d, 9)), (1, 0))

        def project(component: Any) -> Any:
            # Contract the Cartesian entries in "pdkj,ekj->epd".
            n_edge = component.shape[0]
            flat = xp_matmul(xp.reshape(component, (n_edge, 9)), projection)
            return xp.reshape(flat, (n_edge, d, d))

        k_op = project(a0 / math.sqrt(2.0))
        if self.lmax == 2:
            k_sym = project(s0 / math.sqrt(2.0 / 3.0))
            # Stack so one batched matmul per layer covers both components.
            k_op = xp.concat((k_op, k_sym), axis=1)  # (E, 2D, D)

        # === Step 2. Per-degree radial weights, broadcast over the degree axis ===
        c_iso = (rad_feat[:, 0, :] / math.sqrt(3.0))[:, None, :]  # (E, 1, C_wide)
        c_aniso = rad_feat[:, 1, :][:, None, :]  # (E, 1, C_wide)
        c_sym = (
            rad_feat[:, 2, :][:, None, :] if self.lmax == 2 else None
        )  # (E, 1, C_wide)

        # === Step 3. Edge-tensor modulation, optionally refined by a mixing stack ===
        def apply_product(y: Any) -> Any:
            ky = xp_matmul(k_op, y)  # (E, lmax * D, C_wide)
            m = c_iso * y + c_aniso * ky[:, :d, :]
            if c_sym is not None:
                m = m + c_sym * ky[:, d:, :]
            return m

        # ``n_layers == 0`` keeps only the edge-condition modulation ``x @ T_e``
        # (radial scale + directional cross-degree coupling), with no learnable
        # channel-mixing layers; ``n_layers > 0`` refines it with the residual
        # stack of per-degree channel linears.
        if self.n_layers == 0:
            return apply_product(x)

        return self._run_layers(x, apply_product)


class NodeCartesianTensorProduct(_CartesianTensorProduct):
    """
    Node-wise Cartesian rank-2 tensor-product mixer (SO(3)-equivariant).

    Applied per node after aggregation, this couples the aggregated message with
    the destination node feature, serving as the Cartesian counterpart of the
    ``message_node`` grid product. The node feature is the fixed operator and the
    message is the residual stream, so each layer forms the product of
    ``linear(message)`` with ``node`` lifted by the orthonormal basis, then adds
    a gated-nonlinear residual. There is no per-edge geometry, so the cost scales
    with the number of nodes instead of the number of edges.

    The ``symmetric`` flag selects the product form. The one-sided product
    ``linear(message) @ node`` is SO(3)-equivariant and cheapest. The symmetrized
    product ``linear(message) @ node + node @ linear(message)`` additionally
    gives each irreducible component a definite parity under spatial inversion
    (even scalar and symmetric-traceless parts, odd skew-symmetric part), which
    the one-sided product mixes, at the cost of a second matrix product.

    Parameters
    ----------
    lmax : int
        Node degree, must be 1 or 2.
    focus_dim : int
        Channel width per focus stream.
    n_focus : int
        Number of focus streams; the flattened channel width is
        ``n_focus * focus_dim``.
    n_layers : int
        Number of stacked tensor-product layers.
    symmetric : bool
        If True, use the parity-preserving symmetrized product ``Y N + N Y``;
        if False, use the one-sided product ``Y N``.
    activation_function : str
        Activation function for the intermediate gated nonlinearities.
    mlp_bias : bool
        Whether the per-degree channel linear carries an ``l = 0`` bias.
    precision : str
        Parameter precision.
    seed : int | list[int] | None
        Base seed for deterministic initialization.
    trainable : bool
        Whether parameters are trainable.
    """

    _record_name = "NodeCartesianTensorProduct"
    _product_options = ("symmetric",)

    def __init__(
        self,
        *,
        lmax: int,
        focus_dim: int,
        n_focus: int,
        n_layers: int,
        symmetric: bool,
        activation_function: str,
        mlp_bias: bool,
        precision: str = DEFAULT_PRECISION,
        seed: int | list[int] | None,
        trainable: bool,
    ) -> None:
        super().__init__(
            lmax=lmax,
            focus_dim=focus_dim,
            n_focus=n_focus,
            n_layers=n_layers,
            activation_function=activation_function,
            mlp_bias=mlp_bias,
            precision=precision,
            seed=seed,
            trainable=trainable,
        )
        self.symmetric = bool(symmetric)
        basis = build_cartesian_basis(
            self.lmax, dtype=PRECISION_DICT[self.precision.lower()]
        )
        set_buffer(self, "basis", basis)

    def call(self, message: Any, node: Any) -> Any:
        """
        Parameters
        ----------
        message : Array
            Aggregated message in packed SO(3) layout with shape
            ``(N, D, C_wide)``, where ``D = (lmax + 1) ** 2`` and
            ``C_wide = n_focus * focus_dim``. This is the residual stream.
        node : Array
            Destination node feature in the same packed layout and shape. It is
            the fixed right operand of the product across all layers.

        Returns
        -------
        Array
            Mixed message in packed SO(3) layout with shape ``(N, D, C_wide)``.
        """
        xp = array_api_compat.array_namespace(message)
        device = array_api_compat.device(message)
        basis = xp.astype(
            xp_asarray_nodetach(xp, self.basis[...], device=device),
            message.dtype,
        )

        basis_flat = xp.reshape(basis, (self.n_coeff, 9))
        inverse = xp.permute_dims(basis_flat, (1, 0))

        def to_cartesian(packed: Any) -> Any:
            # Lift the packed coefficients from (N, D, C) to (N, C, 3, 3).
            flat = xp_matmul(xp.permute_dims(packed, (0, 2, 1)), basis_flat)
            return xp.reshape(flat, (packed.shape[0], packed.shape[2], 3, 3))

        # The right operand is fixed across residual layers.
        node_cart = to_cartesian(node)

        def apply_product(y: Any) -> Any:
            y_cart = to_cartesian(y)
            m_cart = xp_matmul(y_cart, node_cart)
            if self.symmetric:
                m_cart = m_cart + xp_matmul(node_cart, y_cart)
            flat = xp.reshape(m_cart, (m_cart.shape[0], m_cart.shape[1], 9))
            return xp.permute_dims(xp_matmul(flat, inverse), (0, 2, 1))

        return self._run_layers(message, apply_product)
