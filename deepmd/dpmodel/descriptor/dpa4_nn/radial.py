# SPDX-License-Identifier: LGPL-3.0-or-later
"""
Radial building blocks for the DPA4/SeZM descriptor.

This module defines the cutoff envelope, radial basis and radial multilayer
perceptron used by SeZM.
"""

from __future__ import (
    annotations,
)

import math
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
    NativeOP,
)
from deepmd.dpmodel.array_api import (
    xp_asarray_nodetach,
)
from deepmd.dpmodel.binding import (
    layers,
    module_list,
    set_parameter,
)
from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.nn.network import (
    NativeLayer,
    get_activation_fn,
)
from deepmd.dpmodel.nn.seed import (
    child_seed,
)
from deepmd.utils.version import (
    check_version_compatibility,
)

from .norm import (
    RMSNorm,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )


class RadialMLP(NativeOP):
    """
    Radial MLP with optional channel RMSNorm and configurable activation.

    Parameters
    ----------
    mlp_layers : list[int]
        Layer sizes including input and output dimensions.
        E.g., [in_dim, hidden1, hidden2, out_dim].
    activation_function : str
        Activation function name (e.g., "silu", "tanh", "gelu").
    precision : str
        Floating point precision for the linear layers.
    trainable : bool
        Whether the parameters are trainable.
    radial_norm : bool
        Whether to insert a channel RMSNorm in each hidden layer.

    Architecture
    ------------
    ``radial_norm=True``  : Linear → RMSNorm → Activation for each hidden layer.
    ``radial_norm=False`` : Linear → Activation for each hidden layer.
    The final layer is always a plain Linear (no norm, no activation).

    Notes
    -----
    All bias terms are disabled (Linear bias=False, RMSNorm bias-free) to
    guarantee ``RadialMLP(0) = 0``. This is required because the compile path
    pads masked edges with zero ``edge_rbf``; any non-zero bias would leak
    spurious features into GIE scatter, causing energy divergence between
    compile and non-compile paths.

    The hidden RMSNorm normalizes each edge's radial features by their own RMS.
    When the input ``edge_rbf`` includes the C^3 cutoff envelope, it vanishes
    at ``rcut``. The RMSNorm divides that envelope out, and its ``eps``
    floor is crossed as the edge approaches ``rcut``. On a sparse neighborhood
    (e.g. a dimer) this floor-crossing produces a sharp kink in the potential
    energy surface just inside the cutoff. Setting ``radial_norm=False`` drops
    the RMSNorm so the radial features vanish smoothly with the envelope, which
    restores C^3 smoothness at the cutoff.
    """

    _norm_cls = RMSNorm
    _activation = staticmethod(get_activation_fn)

    def __init__(
        self,
        mlp_layers: list[int],
        *,
        activation_function: str = "silu",
        precision: str = DEFAULT_PRECISION,
        trainable: bool = True,
        radial_norm: bool = True,
        seed: int | list[int] | None = None,
    ) -> None:
        if len(mlp_layers) < 2:
            raise ValueError("`mlp_layers` must have at least 2 elements")
        self.mlp_layers = list(mlp_layers)
        self.activation_function = str(activation_function)
        self.precision = precision
        self.trainable = bool(trainable)
        self.radial_norm = bool(radial_norm)

        modules: list[Any] = []
        linear_cls = layers(self).NativeLayer
        n_layers = len(mlp_layers)
        for i in range(n_layers - 1):
            linear = linear_cls(
                mlp_layers[i],
                mlp_layers[i + 1],
                bias=False,
                activation_function=None,
                precision=self.precision,
                seed=child_seed(seed, i),
                trainable=trainable,
            )
            modules.append(linear)
            if i == n_layers - 2:
                break
            if self.radial_norm:
                modules.append(
                    self._norm_cls(
                        channels=mlp_layers[i + 1],
                        precision=self.precision,
                        trainable=trainable,
                    )
                )
            modules.append(self._activation(self.activation_function))

        self.net = module_list(self, modules)

    def call(self, x: Any) -> Any:
        """
        Forward pass.

        Parameters
        ----------
        x : Array
            Input array with shape (..., mlp_layers[0]).

        Returns
        -------
        Array
            Output array with shape (..., mlp_layers[-1]).
        """
        for layer in self.net:
            x = layer(x)
        return x

    def _parameter_slots(self) -> Iterator[tuple[str, NativeLayer | RMSNorm, str]]:
        """Yield checkpoint names and their owning layer attributes."""
        for index, layer in enumerate(self.net):
            if isinstance(layer, NativeLayer):
                yield f"{index}.matrix", layer, "w"
            elif isinstance(layer, RMSNorm):
                yield f"{index}.adam_scale", layer, "adam_scale"

    def serialize(self) -> dict[str, Any]:
        """Serialize the RadialMLP to a dict."""
        return {
            "@class": "RadialMLP",
            "@version": 1,
            "mlp_layers": self.mlp_layers.copy(),
            "activation_function": self.activation_function,
            "dtype": np.dtype(PRECISION_DICT[self.precision]).name,
            "trainable": self.trainable,
            "radial_norm": self.radial_norm,
            "@variables": {
                key: to_numpy_array(getattr(layer, attr))
                for key, layer, attr in self._parameter_slots()
            },
        }

    def _load_variables(self, variables: dict[str, Any]) -> None:
        prec = PRECISION_DICT[self.precision.lower()]
        for key, layer, attr in self._parameter_slots():
            if variables.get(key) is None:
                raise ValueError(f"Missing RadialMLP parameter `{key}`.")
            layer._load_variables({attr: np.asarray(variables[key], dtype=prec)})

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> RadialMLP:
        """Deserialize a RadialMLP from a dict."""
        data = data.copy()
        data_cls = data.pop("@class")
        if data_cls != "RadialMLP":
            raise ValueError(f"Invalid class for RadialMLP: {data_cls}")
        version = int(data.pop("@version"))
        check_version_compatibility(version, 1, 1)
        variables = data.pop("@variables")
        data["precision"] = data.pop("dtype")
        obj = cls(**data)
        obj._load_variables(variables)
        return obj


class C3CutoffEnvelope(NativeOP):
    """
    C^3-continuous polynomial cutoff envelope function.

    This envelope provides a smooth transition to zero at the cutoff radius,
    ensuring continuity of the function value and the first three derivatives.

    Notes
    -----
    For scaled distance ``x = r / rcut`` and ``u = 1 - x``, the envelope is
    evaluated in the cancellation-free form::

        E_p(x) = u^4 * sum(comb(k + 3, 3) * x^k, k=0..p-1),  for x < 1
        E_p(x) = 0,                                             for x >= 1

    This positive-coefficient factorization satisfies::

        E(0) = 1,    E(1) = 0
        E'(1) = 0,   E''(1) = 0,   E'''(1) = 0

    For the default exponent ``p=5``::

        E_5(x) = u^4 * (1 + 4*x + 10*x^2 + 20*x^3 + 35*x^4)

    Parameters
    ----------
    rcut : float
        Cutoff radius in Å.
    exponent : int, optional
        Polynomial exponent (p), must be positive. Default is 5.

    Attributes
    ----------
    rcut : float
        Cutoff radius in Å.
    p : float
        Polynomial exponent.
    """

    def __init__(
        self,
        rcut: float,
        exponent: int = 5,
        *,
        precision: str = DEFAULT_PRECISION,
    ) -> None:
        if rcut <= 0.0:
            raise ValueError("`rcut` must be positive")
        if exponent <= 0:
            raise ValueError("`exponent` must be positive")
        self.rcut = float(rcut)
        self.p = int(exponent)
        self.precision = precision
        self._series_coefficients = tuple(
            float(math.comb(k + 3, 3)) for k in range(self.p)
        )

    def call(self, dst: Any, rcut: float | None = None) -> Any:
        """Compute the envelope value for given distances."""
        xp = array_api_compat.array_namespace(dst)
        device = array_api_compat.device(dst)
        radius = self.rcut if rcut is None else rcut
        u = xp.clip((radius - dst) / radius, min=0.0, max=1.0)
        x = 1.0 - u
        series = xp.full(
            x.shape,
            self._series_coefficients[-1],
            dtype=x.dtype,
            device=device,
        )
        for coefficient in reversed(self._series_coefficients[:-1]):
            series = coefficient + x * series
        return u**4 * series


def parse_basis_type(basis_type: str) -> tuple[str, bool]:
    """
    Split a radial basis type into its family and its ``/fix`` flag.

    Parameters
    ----------
    basis_type : str
        One of ``"bessel"``, ``"gaussian"``, ``"bessel/fix"`` or
        ``"gaussian/fix"`` (case-insensitive).

    Returns
    -------
    tuple[str, bool]
        The basis family (``"bessel"`` or ``"gaussian"``) and whether the
        basis parameters are held fixed during training.

    Raises
    ------
    ValueError
        If the basis type is not one of the four supported values.
    """
    family, _, suffix = str(basis_type).lower().partition("/")
    if family not in ("bessel", "gaussian") or suffix not in ("", "fix"):
        raise ValueError(
            "`basis_type` must be 'bessel', 'gaussian', 'bessel/fix' or "
            f"'gaussian/fix', got '{basis_type}'"
        )
    return family, suffix == "fix"


class RadialBasis(NativeOP):
    """
    Radial basis with an optional C^3 cutoff envelope.

    HybridMuon updates the radial parameters without weight decay.

    Notes
    -----
    The Bessel basis uses the normalized sinc function for numerical stability::

        phi_n(r) = w_n * sinc(w_n * r / π)

    where ``sinc(z) = sin(π*z) / (π*z)``. This is mathematically
    equivalent to the standard form ``sin(w_n * r) / r``. At zero the
    guarded denominator gives the finite limit and zero radial derivative.

    The ``r -> 0`` limit is finite::

        lim_{r->0} w_n * sinc(w_n * r / π) = w_n

    The initial Bessel frequencies follow a common spacing::

        w_n = n * π / rcut, for n = 1..n_radial (in 1/Å)

    A positive ``exponent`` multiplies the C^3 cutoff envelope directly into
    the output. Zero selects the raw basis without constructing an envelope.

    Parameters
    ----------
    rcut : float
        Cutoff radius in Å.
    n_radial : int
        Number of basis functions.
    basis_type : str, optional
        Radial basis type. Supported values are ``"bessel"``, ``"gaussian"``,
        ``"bessel/fix"`` and ``"gaussian/fix"``; the ``/fix`` forms are
        evaluated like their family and keep their frequencies or centres
        fixed during training.
    precision : str
        Floating-point precision for the radial basis frequencies and outputs.
    exponent : int, optional
        Exponent for the C^3 cutoff envelope polynomial. Zero disables the
        envelope. Default is 7.
    trainable : bool, optional
        Whether to train the frequencies of a non-fixed basis.
    """

    _envelope_cls = C3CutoffEnvelope

    def __init__(
        self,
        rcut: float,
        basis_type: str = "bessel",
        n_radial: int = 10,
        precision: str = DEFAULT_PRECISION,
        exponent: int = 7,
        *,
        trainable: bool = True,
    ) -> None:
        self.rcut = float(rcut)
        if self.rcut <= 0.0:
            raise ValueError("`rcut` must be positive")
        self.n_radial = int(n_radial)
        if self.n_radial <= 0:
            raise ValueError("`n_radial` must be positive")
        self.basis_type = str(basis_type).lower()
        self.basis_family, fixed = parse_basis_type(self.basis_type)
        self.trainable = trainable and not fixed
        self.precision = precision
        self.exponent = int(exponent)
        prec = PRECISION_DICT[self.precision.lower()]
        self.pi_tensor = math.pi

        # Frequencies: n*π/rcut, n=1..n_radial
        # Shape: (1, n_radial), shared across edges.
        if self.basis_family == "bessel":
            freqs = np.arange(1, self.n_radial + 1, dtype=prec) * (math.pi / self.rcut)
        else:
            freqs = np.linspace(0.0, self.rcut, self.n_radial, dtype=prec)
        freqs = np.asarray(freqs, dtype=prec).reshape(1, self.n_radial)
        set_parameter(self, "adam_freqs", freqs, trainable=self.trainable)
        gaussian_width = self.rcut / max(self.n_radial - 1, 1)
        self.gaussian_coeff = -0.5 / (gaussian_width * gaussian_width)

        self.envelope = (
            self._envelope_cls(
                rcut=self.rcut,
                exponent=self.exponent,
                precision=self.precision,
            )
            if self.exponent != 0
            else None
        )

    def call(self, r: Any, rcut: float | None = None) -> Any:
        """
        Compute radial basis functions.

        Parameters
        ----------
        r : Array
            Pair distances with shape (N, 1) in Å, where N is the number of pairs.
        rcut : float or None
            Envelope cutoff in Å. None uses the configured cutoff. Basis
            frequencies and Gaussian widths remain shared across cutoffs.

        Returns
        -------
        Array
            Radial basis with shape ``(N, n_radial)``. When
            ``exponent > 0``, the output includes the C³ envelope and
            vanishes smoothly at ``rcut``; otherwise it is the raw basis.
        """
        xp = array_api_compat.array_namespace(r)
        freqs = xp_asarray_nodetach(
            xp, self.adam_freqs[...], device=array_api_compat.device(r)
        )
        # === Step 1. Radial basis ===
        # Shape: (N, 1) * (1, n_radial) -> (N, n_radial)
        if self.basis_family == "bessel":
            # phi_n(r) = w_n * sinc(w_n * r / π)
            x = r * freqs  # (N, n_rbf)
            # sinc(z) = sin(π z) / (π z) with sinc(0) = 1. The array API
            # has no sinc, so evaluate it directly with a guarded denominator so
            # the r -> 0 limit and its gradient stay finite.
            z = x / self.pi_tensor
            pz = self.pi_tensor * z
            zero = z == 0.0
            safe_pz = xp.where(zero, xp.ones_like(pz), pz)
            sinc = xp.where(zero, xp.ones_like(pz), xp.sin(safe_pz) / safe_pz)
            raw = freqs * sinc  # (N, n_rbf)
        else:
            dr = r - freqs  # (N, n_rbf)
            raw = xp.exp(dr * dr * self.gaussian_coeff)  # (N, n_rbf)

        # === Step 2. Apply the optional C³ envelope ===
        if self.envelope is not None:
            return raw * self.envelope(r, rcut=rcut)
        return raw

    def serialize(self) -> dict[str, Any]:
        """Serialize RadialBasis including trainable frequencies."""
        return {
            "@class": "RadialBasis",
            "@version": 2,
            "config": {
                "rcut": self.rcut,
                "basis_type": self.basis_type,
                "n_radial": self.n_radial,
                "exponent": self.exponent,
                "precision": np.dtype(PRECISION_DICT[self.precision]).name,
            },
            "@variables": {"adam_freqs": to_numpy_array(self.adam_freqs)},
        }

    def _load_variables(self, variables: dict[str, Any]) -> None:
        freqs = np.asarray(
            variables["adam_freqs"], dtype=PRECISION_DICT[self.precision.lower()]
        )
        set_parameter(self, "adam_freqs", freqs, trainable=self.trainable)

    @classmethod
    def deserialize(
        cls, data: dict[str, Any], *, trainable: bool = True
    ) -> RadialBasis:
        """Restore the radial basis under the owning descriptor's training policy."""
        data = data.copy()
        data_cls = data.pop("@class")
        if data_cls != "RadialBasis":
            raise ValueError(f"Invalid class for RadialBasis: {data_cls}")
        version = int(data.pop("@version"))
        check_version_compatibility(version, 2, 1)
        config = data.pop("config", data)
        variables = data.pop("@variables", None)
        precision = str(config["precision"])
        obj = cls(
            rcut=float(config["rcut"]),
            n_radial=int(config["n_radial"]),
            basis_type=str(config.get("basis_type", "bessel")),
            exponent=(
                0
                if version == 1 and config.get("apply_envelope") is False
                else int(config.get("exponent", 7))
            ),
            precision=precision,
            trainable=trainable,
        )
        if variables is not None:
            obj._load_variables(variables)
        return obj
