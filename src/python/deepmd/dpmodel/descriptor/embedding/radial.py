# SPDX-License-Identifier: LGPL-3.0-or-later
"""Radial basis and channel projections for DPA4-family descriptors."""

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
import torch
from torch.nn import (
    ModuleList,
)

from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
    precision_name,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.norm import (
    RMSNorm,
)
from deepmd.dpmodel.neighbor.environment.cutoff import (
    C3CutoffEnvelope,
)
from deepmd.dpmodel.nn.layers.activation import (
    get_activation_fn,
)
from deepmd.dpmodel.nn.layers.network import (
    NativeLayer,
)
from deepmd.dpmodel.nn.state.module import (
    Module,
    set_parameter,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.dpmodel.nn.state.variables import (
    read_weight,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
    xp_asarray_nodetach,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )


class _ScalarActivation(torch.nn.Module):
    """Traceable scalar activation at a fixed position in the radial network."""

    def __init__(self, activation_function: str) -> None:
        super().__init__()
        self.activation_function = activation_function

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return get_activation_fn(self.activation_function)(x)


class RadialMLP(Module):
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
    With zero-preserving activations, bias-free layers keep padded edges at
    zero. When the input includes a cutoff envelope, RMS normalization can
    offset its decay until the mean square of the features approaches ``eps``.
    Set ``radial_norm=False`` to omit this normalization.
    """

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
        super().__init__()
        if len(mlp_layers) < 2:
            raise ValueError("`mlp_layers` must have at least 2 elements")
        self.mlp_layers = list(mlp_layers)
        self.activation_function = str(activation_function)
        self.precision = precision
        self.trainable = bool(trainable)
        self.radial_norm = bool(radial_norm)

        modules: list[Any] = []
        n_layers = len(mlp_layers)
        for i in range(n_layers - 1):
            linear = NativeLayer(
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
                    RMSNorm(
                        channels=mlp_layers[i + 1],
                        precision=self.precision,
                        trainable=trainable,
                    )
                )
            modules.append(_ScalarActivation(self.activation_function))

        self.net = ModuleList(modules)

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

    def _variables(self) -> dict[str, np.ndarray]:
        return {
            key: to_numpy_array(getattr(layer, attr))
            for key, layer, attr in self._parameter_slots()
        }

    def serialize(self) -> dict[str, Any]:
        """Serialize the RadialMLP to a dict."""
        return {
            "@class": "RadialMLP",
            "@version": 1,
            "mlp_layers": self.mlp_layers.copy(),
            "activation_function": self.activation_function,
            "dtype": precision_name(self.precision),
            "trainable": self.trainable,
            "radial_norm": self.radial_norm,
            "@variables": self._variables(),
        }

    def _load_variables(self, variables: dict[str, Any]) -> None:
        for key, layer, attr in self._parameter_slots():
            if variables.get(key) is None:
                raise ValueError(f"Missing RadialMLP parameter `{key}`.")
            layer._load_variables(
                {attr: read_weight(variables, key, getattr(layer, attr))}
            )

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
    family, separator, suffix = str(basis_type).lower().partition("/")
    if family not in ("bessel", "gaussian") or (separator and suffix != "fix"):
        raise ValueError(
            "`basis_type` must be 'bessel', 'gaussian', 'bessel/fix' or "
            f"'gaussian/fix', got '{basis_type}'"
        )
    return family, suffix == "fix"


class RadialBasis(Module):
    """
    Radial basis with an optional C^3 cutoff envelope.

    Notes
    -----
    The Bessel basis uses the normalized sinc function for numerical stability::

        phi_n(r) = w_n * sinc(w_n * r / π)

    where ``sinc(z) = sin(π*z) / (π*z)``. This is mathematically
    equivalent to the standard form ``sin(w_n * r) / r``. At zero the
    even series gives the finite limit and the analytic radial derivatives.

    The ``r -> 0`` limit is finite::

        lim_{r->0} w_n * sinc(w_n * r / π) = w_n

    The initial Bessel frequencies follow a common spacing::

        w_n = n * π / rcut, for n = 1..n_radial (in 1/Å)

    For Gaussian bases, ``adam_freqs`` stores centers in Å with a fixed
    Gaussian width of ``rcut / max(n_radial - 1, 1)``. The ``/fix`` suffix
    freezes the frequencies or centers.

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
        Precision of the Bessel frequencies or Gaussian centers.
    exponent : int, optional
        Exponent for the C^3 cutoff envelope polynomial. Zero disables the
        envelope. Default is 7.
    trainable : bool, optional
        Whether to train the frequencies or centers of a non-fixed basis.
    """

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
        super().__init__()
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

        # Bessel frequencies or Gaussian centers are shared across all edges.
        if self.basis_family == "bessel":
            freqs = np.arange(1, self.n_radial + 1, dtype=prec) * (math.pi / self.rcut)
        else:
            freqs = np.linspace(0.0, self.rcut, self.n_radial, dtype=prec)
        freqs = np.asarray(freqs, dtype=prec).reshape(1, self.n_radial)
        set_parameter(self, "adam_freqs", freqs, trainable=self.trainable)
        gaussian_width = self.rcut / max(self.n_radial - 1, 1)
        self.gaussian_coeff = -0.5 / (gaussian_width * gaussian_width)

        self.envelope = (
            C3CutoffEnvelope(rcut=self.rcut, exponent=self.exponent)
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
            # Near the origin the direct quotient loses both its slope
            # and its curvature to cancellation. The even series also
            # gives sinc''(0) = -1/3 in the frequency-scaled coordinate.
            t = r * freqs
            small = xp.abs(t) < (0.03125 if t.dtype == xp.float64 else 0.25)
            x = xp.where(small, t, xp.zeros_like(t))
            x2 = x * x
            series = 1.0 - x2 * (1 / 6 - x2 * (1 / 120 - x2 * (1 / 5040 - x2 / 362880)))
            denominator = xp.where(small, xp.ones_like(t), t)
            raw = freqs * xp.where(small, series, xp.sin(t) / denominator)
        else:
            dr = r - freqs  # (N, n_rbf)
            raw = xp.exp(dr * dr * self.gaussian_coeff)  # (N, n_rbf)

        # === Step 2. Apply the optional C³ envelope ===
        if self.envelope is not None:
            return raw * self.envelope(r, rcut=rcut)
        return raw

    def serialize(self) -> dict[str, Any]:
        """Store the basis configuration and its frequencies or centers."""
        return {
            "@class": "RadialBasis",
            "@version": 2,
            "config": {
                "rcut": self.rcut,
                "basis_type": self.basis_type,
                "n_radial": self.n_radial,
                "exponent": self.exponent,
                "precision": precision_name(self.precision),
            },
            "@variables": {"adam_freqs": to_numpy_array(self.adam_freqs)},
        }

    def _load_variables(self, variables: dict[str, Any]) -> None:
        if "adam_freqs" not in variables:
            raise ValueError("The radial basis record is missing adam_freqs.")
        freqs = np.asarray(
            variables["adam_freqs"], dtype=PRECISION_DICT[self.precision.lower()]
        )
        if freqs.shape != (1, self.n_radial):
            raise ValueError(
                f"Expected adam_freqs with shape (1, {self.n_radial}), got {freqs.shape}."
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
        if version >= 2 or variables is not None:
            obj._load_variables(variables if variables is not None else {})
        return obj

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        yield self.adam_freqs, "adam"
