# SPDX-License-Identifier: LGPL-3.0-or-later
r"""Pair interaction kernels of the latent-charge long-range modules.

A kernel is a function :math:`K(r)` of the distance between two charges, in
Å⁻¹, so that charges in units of :math:`e` interact with the energy
:math:`k_e q_i q_j K(r_{ij})` in eV, where :math:`k_e` is the Coulomb
constant. A kernel owns its parameters; widths are stored through their
logarithm, which keeps them positive however training moves them.
"""

import math
from typing import (
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.definition.precision import (
    PRECISION_DICT,
)
from deepmd.dpmodel.definition.registry import (
    PluginRegistry,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.nn.state.module import (
    Module,
    matching_weights,
    set_parameter,
    share_parameters,
)
from deepmd.dpmodel.nn.state.parameters import (
    restore_parameters,
    serialize_parameters,
)
from deepmd.tensors.array_api import (
    Array,
    to_numpy_array,
    xp_asarray_nodetach,
    xp_erf,
)

COULOMB_CONSTANT = 14.3996454784255
r"""Coulomb constant :math:`e^2 / (4 \pi \varepsilon_0)` in eV Å."""


class BaseInteractionKernel(Module, PluginRegistry, registry="interaction_kernel"):
    """Pair interaction kernel :math:`K(r)` in Å⁻¹ with its own parameters.

    Parameters
    ----------
    trainable
        Whether the parameters of the kernel are trained.
    precision
        The precision in which the parameters are stored; the kernel is
        evaluated in the precision of its input.
    """

    TYPE: str | None = None
    parameter_names: tuple[str, ...] = ()
    """Attributes holding the trainable parameters of the kernel."""

    def __init__(self, trainable: bool = True, precision: str = "default") -> None:
        super().__init__()
        self.trainable = bool(trainable)
        self.precision = precision
        self.prec = PRECISION_DICT[precision.lower()]

    def _check_kernel(self, source: "BaseInteractionKernel", level: int) -> None:
        if level != 0 or type(self) is not type(source):
            raise ValueError(
                "Shared long-range kernels require matching types at level 0."
            )

    def validate_sharing(self, source: "BaseInteractionKernel", level: int) -> None:
        """Check the radial law and the precision and trainability of its weights."""
        self._check_kernel(source, level)
        matching_weights(self, source)

    def share_params(
        self,
        base_class: "BaseInteractionKernel",
        shared_level: int,
        model_prob: float | None = 1.0,
        resume: bool = False,
    ) -> None:
        """Bind only radial parameters. Summation grids belong to each task."""
        self._check_kernel(base_class, shared_level)
        share_parameters(self, base_class)

    def forward(
        self, r_sq: Array, *, pair_nodes: tuple[Array, int] | None = None
    ) -> Array:
        """Evaluate the kernel on squared pair distances.

        Parameters
        ----------
        r_sq
            Squared distances with shape ``(P,)``, in Å².
        pair_nodes
            Source node indices with shape ``(P,)`` and total node count
            when evaluating the pairs of a graph.

        Returns
        -------
        Array
            The kernel values with shape ``(P,)``, in Å⁻¹.
        """
        coefficients = (
            self.coefficients(r_sq)
            if pair_nodes is None
            else self.pair_coefficients(r_sq, *pair_nodes)
        )
        return self.evaluate(r_sq, coefficients)

    def coefficients(self, like: Array) -> dict[str, Array]:
        """The coefficients of the kernel formula, derived from its parameters.

        Parameters
        ----------
        like
            An array giving the namespace, dtype and device of the coefficients.

        Returns
        -------
        dict[str, Array]
            Every coefficient with its own shape, differentiable with respect
            to the parameters.
        """
        raise NotImplementedError

    def pair_coefficients(self, r_sq: Array, src: Array, n: int) -> dict[str, Array]:
        """Distribute the reduction over source nodes for symbolic pair counts."""
        import torch

        coefficients = self.coefficients(r_sq)
        # A graph traced for a symbolic pair count plans the reduction of the
        # coefficient gradients over the pairs before it sees a batch. In
        # training the coefficients therefore reach the pairs through the node
        # axis, which turns that reduction into a scatter over the pairs and a
        # sum over the nodes, parallel in the pair count of every batch. A
        # concrete pair count is reduced directly.
        if not (self.training and isinstance(r_sq.shape[0], torch.SymInt)):
            return coefficients
        return {
            name: value.expand(n, *value.shape)[src]
            for name, value in coefficients.items()
        }

    def evaluate_multipole(
        self, r_sq: Array, coefficients: dict[str, Array]
    ) -> tuple[Array, Array, Array]:
        """Return K, 2 dK/d(r²) and 4 d²K/d(r²)², including the contact limit.

        For displacement r the gradient is a r and the Hessian is
        a I + c r rᵀ, where a and c are the second and third outputs.
        """
        raise NotImplementedError

    def evaluate(self, r_sq: Array, coefficients: dict[str, Array]) -> Array:
        """Evaluate the kernel formula with given coefficients.

        Parameters
        ----------
        r_sq
            Squared distances with shape ``(P,)``, in Å².
        coefficients
            The coefficients of :meth:`coefficients`, each with its own shape
            or with a leading pair axis of length ``P``.

        Returns
        -------
        Array
            The kernel values with shape ``(P,)``, in Å⁻¹.
        """
        raise NotImplementedError

    def kspace(self, k_sq: Array) -> Array:
        r"""Fourier transform of the kernel on squared wave numbers.

        :math:`\hat K(k) = \int K(r) e^{-i \mathbf{k} \cdot \mathbf{r}} d^3r`,
        so that the energy of charges in a periodic cell of volume ``V`` reads
        :math:`(k_e / 2V) \sum_{\mathbf{k} \neq 0} \hat K(k) |\hat\rho(\mathbf{k})|^2`.

        Parameters
        ----------
        k_sq
            Squared wave numbers with shape ``(nk,)`` or ``(rows, nk)``, in
            Å⁻²; every entry must be positive.

        Returns
        -------
        Array
            The transformed kernel with the shape of ``k_sq``, in Å².
        """
        raise NotImplementedError

    def contact_value(self, like: Array) -> Array:
        r"""The kernel at contact, :math:`K(0)`, in Å⁻¹.

        The k-space lattice sum of a periodic system contains the self terms,
        which the evaluation subtracts as :math:`\frac{1}{2} K(0) \sum_i q_i^2`.

        Parameters
        ----------
        like
            An array giving the namespace, dtype and device of the result.
        """
        raise NotImplementedError

    def dipole_contact_value(self, like: Array) -> Array:
        """Return the isotropic dipole self-interaction -K''(0) in Å⁻³."""
        raise NotImplementedError

    def kspace_cutoff(self, tolerance: float = 1e-8) -> float:
        """Wave number at which the kernel weight falls below ``tolerance``.

        The Gaussian tail of the Fourier-transformed kernel makes the k-space
        truncation exponentially convergent; the k grid of a periodic
        evaluation ends at this wave number.

        Parameters
        ----------
        tolerance
            The relative weight of the slowest-decaying mode at the cutoff.
        """
        raise NotImplementedError

    def _parameter(self, name: str, like: Array) -> Array:
        """A parameter in the namespace, dtype and device of ``like``, autograd kept."""
        xp = array_api_compat.array_namespace(like)
        return xp_asarray_nodetach(
            xp,
            getattr(self, name),
            dtype=like.dtype,
            device=array_api_compat.device(like),
        )

    @staticmethod
    def _row_values(value: Array, k_sq: Array) -> Array:
        """A scalar broadcast to shape ``(..., 1)`` over the leading axes of ``k_sq``.

        The gradient of a parameter of the transform sums over every wave
        number. Broadcast over the rows, it sums along every row first, a
        reduction a compiled graph spreads over the rows, and then over the
        rows, rather than over every wave number in one block.
        """
        xp = array_api_compat.array_namespace(k_sq)
        return xp.broadcast_to(value, (*k_sq.shape[:-1], 1))

    def serialize(self) -> dict:
        return {
            "@class": "InteractionKernel",
            "type": self.TYPE,
            "@version": 1,
            "trainable": self.trainable,
            "precision": self.precision,
            "@variables": serialize_parameters(self),
        }

    @classmethod
    def deserialize(cls, data: dict) -> "BaseInteractionKernel":
        if cls.TYPE is None:
            return cls.get_class_by_type(data["type"]).deserialize(data)
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class")
        data.pop("type")
        variables = data.pop("@variables")
        obj = cls(**data, **cls._shape_kwargs(variables))
        # A scalar inverse width occupies one parameter slot.
        if "log_alpha" in variables and np.ndim(variables["log_alpha"]) == 0:
            variables = {
                **variables,
                "log_alpha": np.reshape(variables["log_alpha"], (1,)),
            }
        restore_parameters(obj, variables)
        return obj

    @classmethod
    def _shape_kwargs(cls, variables: dict[str, np.ndarray]) -> dict[str, Any]:
        """Constructor arguments that size the parameters stored in ``variables``."""
        return {}


# Taylor coefficients of erf(x) / x in powers of t = x².
_ERF_OVER_X_SERIES = tuple(
    2 / math.sqrt(math.pi) * (-1) ** n / (math.factorial(n) * (2 * n + 1))
    for n in range(21)
)


@BaseInteractionKernel.register("les")
class LESKernel(BaseInteractionKernel):
    r"""Latent Ewald summation kernel :math:`K(r) = \mathrm{erf}(\alpha r) / r`.

    Each Gaussian charge cloud has Cartesian standard deviation
    :math:`1/(2\alpha)`. Their convolution has standard deviation
    :math:`1/(\sqrt{2}\alpha)`. The interaction approaches :math:`1/r`
    at large distances and tends to :math:`2\alpha/\sqrt{\pi}` at contact.

    Parameters
    ----------
    alpha
        The inverse width :math:`\alpha > 0`, in Å⁻¹.
    trainable
        Whether :math:`\alpha` is trained.
    precision
        The precision in which :math:`\log \alpha` is stored.
    """

    TYPE = "les"
    parameter_names = ("log_alpha",)

    def __init__(
        self, alpha: float = 1.0, trainable: bool = True, precision: str = "default"
    ) -> None:
        super().__init__(trainable, precision)
        if not np.isfinite(alpha) or alpha <= 0.0:
            raise ValueError(f"`alpha` must be finite and positive, got {alpha}")
        log_alpha = np.full((1,), np.log(alpha), dtype=self.prec)
        set_parameter(self, "log_alpha", log_alpha, trainable=self.trainable)

    def coefficients(self, like: Array) -> dict[str, Array]:
        xp = array_api_compat.array_namespace(like)
        value = xp.reshape(self._parameter("log_alpha", like), ())
        return {"alpha": xp.exp(value)}

    def evaluate(self, r_sq: Array, coefficients: dict[str, Array]) -> Array:
        return self._radial(r_sq, coefficients["alpha"], derivatives=0)[0]

    def evaluate_multipole(
        self, r_sq: Array, coefficients: dict[str, Array]
    ) -> tuple[Array, Array, Array]:
        k, a, c = self._radial(r_sq, coefficients["alpha"], derivatives=2)
        return k, a, c

    @staticmethod
    def _radial(r_sq: Array, alpha: Array, *, derivatives: int) -> tuple[Array, ...]:
        """Compute K and up to two derivatives with respect to half the squared radius."""
        xp = array_api_compat.array_namespace(r_sq)
        x_sq = alpha**2 * r_sq
        # K = alpha erf(x) / x with x = alpha r. The derivative of the closed
        # form subtracts two terms that agree to second order in x, so near
        # contact erf(x) / x comes from its Taylor series in x^2. Both are
        # evaluated on every pair, which keeps the shapes static; each reads a
        # value of its own domain where the other is selected, which keeps the
        # derivatives of both finite.
        if derivatives == 2:
            # The curvature subtracts nearly equal terms twice. Up to t = 1
            # the first omitted term bounds the error even after four
            # derivatives in t (two in the kernel and two in force training).
            terms = 21 if x_sq.dtype == xp.float64 else 14
            near = x_sq < 1.0
        else:
            # The radial slope consumes one additional order of the series.
            terms = 9 + derivatives
            near = x_sq < 0.0625
        t = xp.where(near, xp.ones_like(x_sq), x_sq)
        x_far = xp.sqrt(t)
        x_sq_near = xp.where(near, x_sq, xp.zeros_like(x_sq))
        series = xp.full_like(x_sq, _ERF_OVER_X_SERIES[terms - 1])
        if derivatives:
            first = second = xp.zeros_like(series)
        # Differentiate the same Horner recurrence to avoid cancellation
        # between the Gaussian and the error function near the origin.
        for coefficient in reversed(_ERF_OVER_X_SERIES[: terms - 1]):
            if derivatives == 2:
                second = second * x_sq_near + 2 * first
            if derivatives:
                first = first * x_sq_near + series
            series = series * x_sq_near + coefficient
        far = xp_erf(x_far) / x_far
        value = alpha * xp.where(near, series, far)
        if not derivatives:
            return (value,)
        gaussian = _ERF_OVER_X_SERIES[0] * xp.exp(-t)
        a = (gaussian - far) / t
        slope = alpha**3 * xp.where(near, 2 * first, a)
        if derivatives == 1:
            return value, slope
        c = (-2 * gaussian - 3 * a) / t
        return value, slope, alpha**5 * xp.where(near, 4 * second, c)

    def kspace(self, k_sq: Array) -> Array:
        xp = array_api_compat.array_namespace(k_sq)
        alpha = self._row_values(self.coefficients(k_sq)["alpha"], k_sq)
        return 4.0 * np.pi * xp.exp(-k_sq / (4.0 * alpha * alpha)) / k_sq

    def contact_value(self, like: Array) -> Array:
        alpha = self.coefficients(like)["alpha"]
        return 2.0 * alpha / np.sqrt(np.pi)

    def dipole_contact_value(self, like: Array) -> Array:
        """Return the isotropic dipole self-interaction -K''(0) in Å⁻³."""
        alpha = self.coefficients(like)["alpha"]
        return (4.0 / (3.0 * math.sqrt(math.pi))) * alpha**3

    def kspace_cutoff(self, tolerance: float = 1e-8) -> float:
        # exp(-k^2 / 4 alpha^2) < tolerance
        alpha = float(
            np.exp(to_numpy_array(self.log_alpha).astype(np.float64).reshape(()))
        )
        return 2.0 * alpha * np.sqrt(np.log(1.0 / tolerance))


@BaseInteractionKernel.register("sog")
class SOGKernel(BaseInteractionKernel):
    r"""Sum-of-Gaussians kernel :math:`K(r) = \sum_k a_k \exp(-r^2 / 2\sigma_k^2)`.

    Parameters
    ----------
    amplitude
        The amplitudes :math:`a_k`, in Å⁻¹, of either sign: a scalar shared by
        every Gaussian or one value per Gaussian. Required with ``width``;
        with the default widths it defaults to
        :math:`a_k = \sqrt{2/\pi} \ln b / \sigma_k`, the trapezoidal
        discretization in :math:`\ln s` of
        :math:`1/r = \sqrt{2/\pi} \int_0^\infty e^{-r^2/2s^2} s^{-2} \, ds`.
        The default kernel then follows :math:`1/r`, less a nearly constant
        offset, from a few :math:`\sigma` to a fraction of
        :math:`\sigma b^{M-1}`, and stays finite at contact. The offset
        exerts no force between fixed charges; through charges that respond
        to the positions it does.
    width
        The widths :math:`\sigma_k > 0`, in Å. Defaults to the geometric
        sequence :math:`\sigma_k = \sigma b^k`, :math:`k = 0, \dots, M - 1`.
    n_gaussian
        The number :math:`M` of Gaussians of the default widths.
    base_width
        The width :math:`\sigma` of the first default Gaussian, in Å.
    width_ratio
        The ratio :math:`b > 1` of consecutive default widths.
    trainable
        Whether the amplitudes and widths are trained.
    precision
        The precision in which the amplitudes and log-widths are stored.
    """

    TYPE = "sog"
    parameter_names = ("amplitude", "log_width")

    def __init__(
        self,
        amplitude: float | list[float] | None = None,
        width: list[float] | None = None,
        n_gaussian: int = 12,
        base_width: float = 2.180230445405648,
        width_ratio: float = 1.62976708826776469,
        trainable: bool = True,
        precision: str = "default",
    ) -> None:
        super().__init__(trainable, precision)
        if width is None:
            if n_gaussian < 1:
                raise ValueError(f"`n_gaussian` must be positive, got {n_gaussian}")
            if not np.isfinite(base_width) or base_width <= 0.0:
                raise ValueError(f"`base_width` must be positive, got {base_width}")
            if not np.isfinite(width_ratio) or width_ratio <= 1.0:
                raise ValueError(
                    f"`width_ratio` must be greater than one, got {width_ratio}"
                )
            width = base_width * np.power(
                width_ratio, np.arange(n_gaussian, dtype=np.float64)
            )
            if amplitude is None:
                amplitude = np.sqrt(2.0 / np.pi) * np.log(width_ratio) / width
        elif amplitude is None:
            raise ValueError("`amplitude` is required with explicit `width`")
        width = np.asarray(width, dtype=np.float64).reshape(-1)
        if width.size < 1 or not np.all(np.isfinite(width)) or np.any(width <= 0.0):
            raise ValueError("`width` must hold finite positive values")
        amplitude = np.asarray(amplitude, dtype=np.float64).reshape(-1)
        if amplitude.size == 1:
            amplitude = np.full_like(width, amplitude[0])
        if amplitude.shape != width.shape or not np.all(np.isfinite(amplitude)):
            raise ValueError(
                "`amplitude` must be a finite scalar or hold one value per Gaussian"
            )
        set_parameter(
            self, "amplitude", amplitude.astype(self.prec), trainable=self.trainable
        )
        set_parameter(
            self, "log_width", np.log(width).astype(self.prec), trainable=self.trainable
        )

    def coefficients(self, like: Array) -> dict[str, Array]:
        xp = array_api_compat.array_namespace(like)
        return {
            "amplitude": self._parameter("amplitude", like),
            "inv_two_width_sq": 0.5 * xp.exp(-2.0 * self._parameter("log_width", like)),
        }

    def evaluate(self, r_sq: Array, coefficients: dict[str, Array]) -> Array:
        xp = array_api_compat.array_namespace(r_sq)
        return xp.sum(self._terms(r_sq, coefficients), axis=-1)

    @staticmethod
    def _terms(r_sq: Array, coefficients: dict[str, Array]) -> Array:
        xp = array_api_compat.array_namespace(r_sq)
        gaussian = xp.exp(-r_sq[:, None] * coefficients["inv_two_width_sq"])
        return coefficients["amplitude"] * gaussian

    def evaluate_multipole(
        self, r_sq: Array, coefficients: dict[str, Array]
    ) -> tuple[Array, Array, Array]:
        xp = array_api_compat.array_namespace(r_sq)
        terms = self._terms(r_sq, coefficients)
        factor = -2 * coefficients["inv_two_width_sq"]
        slope = factor * terms
        return (
            xp.sum(terms, axis=-1),
            xp.sum(slope, axis=-1),
            xp.sum(factor * slope, axis=-1),
        )

    def kspace(self, k_sq: Array) -> Array:
        xp = array_api_compat.array_namespace(k_sq)
        amplitude = self._parameter("amplitude", k_sq)
        width = xp.exp(self._parameter("log_width", k_sq))
        # FT of a_k exp(-r^2 / 2 sigma_k^2) is a_k (2 pi)^{3/2} sigma_k^3
        # exp(-sigma_k^2 k^2 / 2); for the default amplitudes
        # a_k = sqrt(2/pi) ln b / sigma_k the coefficient is 4 pi ln b sigma_k^2,
        # whose ln-sigma trapezoid sum approaches 4 pi / k^2. The mode loop is
        # unrolled: a (nk, M) intermediate breaks inductor's double backward of
        # the k-space virial (NaN), while per-mode (nk,) terms compile fine.
        total = None
        for m in range(width.shape[0]):
            weight = self._row_values(amplitude[m] * width[m] ** 3, k_sq)
            rate = self._row_values(0.5 * width[m] ** 2, k_sq)
            term = (2.0 * np.pi) ** 1.5 * weight * xp.exp(-rate * k_sq)
            total = term if total is None else total + term
        return total

    def contact_value(self, like: Array) -> Array:
        xp = array_api_compat.array_namespace(like)
        amplitude = self._parameter("amplitude", like)
        return xp.sum(amplitude)

    def dipole_contact_value(self, like: Array) -> Array:
        """Return the isotropic dipole self-interaction -K''(0) in Å⁻³."""
        xp = array_api_compat.array_namespace(like)
        coefficients = self.coefficients(like)
        return 2.0 * xp.sum(
            coefficients["amplitude"] * coefficients["inv_two_width_sq"]
        )

    def kspace_cutoff(self, tolerance: float = 1e-8) -> float:
        # the slowest-decaying mode is the NARROWEST Gaussian:
        # exp(-sigma_min^2 k^2 / 2) < tolerance
        sigma_min = float(
            np.exp(np.min(to_numpy_array(self.log_width).astype(np.float64)))
        )
        return np.sqrt(2.0 * np.log(1.0 / tolerance)) / sigma_min

    @classmethod
    def _shape_kwargs(cls, variables: dict[str, np.ndarray]) -> dict[str, Any]:
        return {"n_gaussian": int(np.asarray(variables["log_width"]).size)}
