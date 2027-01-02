# SPDX-License-Identifier: LGPL-3.0-or-later
"""Loss functions and their target weights."""

from dataclasses import (
    dataclass,
)
from typing import (
    Any,
)

from dargs import (
    Argument,
    Variant,
)

from deepmd.tensors.dtypes import (
    is_finite_number,
)

DEFAULT_HUBER_DELTA = 0.01
ENERGY_LOSS_FUNCTIONS = {
    "ener": ("mse", "mae", "huber"),
    "ener_spin": ("mse", "mae"),
}


def check_loss_weight(value: float) -> bool:
    """Check a loss coefficient, including zero for an inactive term."""
    if not is_finite_number(value) or value < 0:
        raise ValueError(f"Loss weight must be finite and nonnegative, got {value}.")
    return True


def check_relative_f(value: float | None) -> bool:
    """Keep the relative force divisor positive for zero force labels."""
    if value is not None and (not is_finite_number(value) or value <= 0):
        raise ValueError(f"relative_f must be finite and positive, got {value}.")
    return True


def check_huber_delta(value: float | list[float]) -> bool:
    """Validate a common threshold or one per energy, force and virial term."""
    if isinstance(value, list) and len(value) != 3:
        raise ValueError(
            "huber_delta must be a scalar or three values for energy, force and virial."
        )
    values = value if isinstance(value, list) else [value]
    if any(not is_finite_number(d) or d <= 0 for d in values):
        raise ValueError(f"huber_delta must be finite and positive, got {value}.")
    return True


def check_smooth_l1_beta(beta: float) -> bool:
    """Validate the smooth L1 transition point for configuration and direct use."""
    if not is_finite_number(beta) or beta < 0:
        raise ValueError(f"Smooth L1 beta must be finite and nonnegative, got {beta}.")
    return True


@dataclass(frozen=True)
class HVPConfig:
    """Hessian-vector product supervision with Cartesian probes."""

    method: str = "exact"
    num_probes: int = 1
    displacement: float | None = None

    def __post_init__(self) -> None:
        if type(self.num_probes) is not int or self.num_probes < 1:
            raise ValueError("loss.hvp.num_probes must be a positive integer")
        if self.method == "exact":
            if self.displacement is not None:
                raise ValueError(
                    "loss.hvp.displacement only applies to finite_difference"
                )
        elif self.method == "finite_difference":
            h = self.displacement
            if not is_finite_number(h) or h <= 0:
                raise ValueError(
                    "finite_difference requires a positive finite loss.hvp.displacement in Å"
                )
        else:
            raise ValueError("loss.hvp.method must be 'exact' or 'finite_difference'")


def _weights(
    key: str, quantity: str, start: float = 0.0, limit: float = 0.0
) -> list[Argument]:
    """Declare a loss term with its two learning-rate endpoints."""
    return [
        Argument(
            f"{stage}_pref_{key}",
            float if key == "gf" else [float, int],
            optional=True,
            default=value,
            extra_check=check_loss_weight,
            doc=f"Nonnegative weight of the {quantity} error {point}.",
        )
        for stage, value, point in (
            ("start", start, "at ``learning_rate.start_lr``"),
            ("limit", limit, "at zero learning rate"),
        )
    ]


def _check_hvp(options: dict[str, Any]) -> bool:
    # dargs checks nested keys after this callback. Leave unknown fields
    # to its strict check so the error includes the task and argument path.
    HVPConfig(
        method=options.get("method", HVPConfig.method),
        num_probes=options.get("num_probes", HVPConfig.num_probes),
        displacement=options.get("displacement"),
    )
    return True


def _mechanical_weights(*, spin: bool) -> list[Argument]:
    force = _weights("fr" if spin else "f", "Cartesian force (`force`)", 1000, 1.0)
    if spin:
        force.extend(_weights("fm", "magnetic force (`force_mag`)", 10000, 10.0))
    return [
        Argument(
            "symm_virial",
            bool,
            optional=True,
            default=False,
            doc=(
                "Compare the symmetric parts of predicted and labeled virials in "
                "training and validation. Model outputs remain unchanged. Use "
                "``dp test --symm-virial`` for the same comparison."
            ),
        ),
        *_weights("e", "energy", 0.02, 1.0),
        *force,
        *_weights("v", "virial"),
    ]


def _atomic_weights() -> list[Argument]:
    return [
        *_weights("ae", "atomic energy (`atom_ener`)"),
        *_weights("pf", "force weighted by `atom_pref`"),
    ]


def _residual_options() -> list[Argument]:
    return [
        Argument(
            "relative_f",
            [float, None],
            optional=True,
            extra_check=check_relative_f,
            doc=(
                "Divide each atom's Cartesian force residual by the norm of "
                "its force label plus this positive shift, in eV/Å."
            ),
        ),
        Argument(
            "enable_atom_ener_coeff",
            bool,
            optional=True,
            default=False,
            doc=(
                "Sum the atomic energies with coefficients supplied in "
                "`atom_ener_coeff`. Missing coefficients default to one."
            ),
        ),
    ]


def _loss_function(kind: str) -> Argument:
    choices = ENERGY_LOSS_FUNCTIONS[kind]
    doc = "Use mean squared error (``mse``) or mean absolute error (``mae``)."
    if "huber" in choices:
        doc += (
            " Choose ``huber`` for a quadratic penalty up to ``huber_delta`` and a "
            "linear penalty beyond it. Huber excludes atom-weighted, generalized "
            "and relative forces and full Hessian supervision."
        )
    return Argument(
        "loss_func",
        str,
        optional=True,
        default="mse",
        extra_check=lambda value: value in choices,
        extra_check_errmsg=f"must be one of {choices}",
        doc=doc,
    )


def _intensive_energy_virial() -> Argument:
    return Argument(
        "intensive_ener_virial",
        bool,
        optional=True,
        default=False,
        doc=(
            "Divide the squared energy and virial errors of an N-atom frame by "
            "N² instead of N. Absolute and Huber errors already use per-atom "
            "residuals and are unaffected."
        ),
    )


def loss_ener() -> list[Argument]:
    return [
        *_mechanical_weights(spin=False),
        *_weights("h", "Cartesian Hessian or its projections"),
        Argument(
            "hvp",
            dict,
            optional=True,
            doc=(
                "Project full Hessian labels from LMDB onto random probe vectors. "
                "This option only applies when `start_pref_h` or `limit_pref_h` "
                "is positive. Projections always use mean squared error, "
                "including with `loss_func=mae` or `loss_func=huber`. "
                "Omit `hvp` to compare full Hessian matrices."
            ),
            extra_check=_check_hvp,
            sub_fields=[
                Argument(
                    "method",
                    str,
                    optional=True,
                    default=HVPConfig.method,
                    doc=(
                        "Use exact energy derivatives (`exact`) or centered force "
                        "differences (`finite_difference`). Finite differences "
                        "require dropout to be disabled. With nonzero "
                        "``moe.mat_prob``, the center and both sides of every "
                        "probe share the same MAT draws."
                    ),
                ),
                Argument(
                    "num_probes",
                    int,
                    optional=True,
                    default=HVPConfig.num_probes,
                    doc="Positive number of independent random sign vectors per frame.",
                ),
                Argument(
                    "displacement",
                    [float, int],
                    optional=True,
                    doc="Positive displacement per Cartesian component in Å. "
                    "Required only for `finite_difference`. "
                    "Both shifts must remain finite and distinguishable from "
                    "the original coordinates at input precision. A step is "
                    "rejected if a common active neighbor image loses its "
                    "relative motion at the model's geometry precision. "
                    "Uniform translations are valid even if forces agree.",
                ),
            ],
        ),
        *_atomic_weights(),
        Argument(
            "use_default_pf",
            bool,
            optional=True,
            default=False,
            doc="Use a weight of one for atoms without an `atom_pref` label.",
        ),
        *_residual_options(),
        *_weights("gf", "generalized force projected with `drdq`"),
        Argument(
            "numb_generalized_coord",
            int,
            optional=True,
            default=0,
            doc="Number of generalized coordinates. Must be positive for generalized "
            "forces, which use mean squared error even with `loss_func=mae`.",
        ),
        _loss_function("ener"),
        Argument(
            "f_use_norm",
            bool,
            optional=True,
            default=False,
            doc=(
                "Apply the MAE or Huber penalty to the norm of each atom's force "
                "residual. Otherwise penalize Cartesian components independently."
            ),
        ),
        Argument(
            "huber_delta",
            [float, list[float]],
            optional=True,
            default=DEFAULT_HUBER_DELTA,
            extra_check=check_huber_delta,
            doc="Positive Huber threshold, shared or listed in energy, force and virial order.",
        ),
        _intensive_energy_virial(),
    ]


def loss_grid_density() -> list[Argument]:
    return _weights("d", "electron density at query points", 1.0, 1.0)


def loss_ener_spin() -> list[Argument]:
    return [
        *_mechanical_weights(spin=True),
        *_atomic_weights(),
        *_residual_options(),
        _loss_function("ener_spin"),
        _intensive_energy_virial(),
    ]


def loss_dos() -> list[Argument]:
    return [
        *_weights("dos", "density of states (`dos`)"),
        *_weights("cdf", "cumulative density of states (`dos`)"),
        *_weights("ados", "site-projected density of states (`atom_dos`)", 1.0, 1.0),
        *_weights("acdf", "cumulative site-projected density of states (`atom_dos`)"),
    ]


def loss_population() -> list[Argument]:
    """Return the argument list for the population loss function."""
    targets = {
        "spin": "atomic spin",
        "spin_total": "total spin",
        "pop": "atomic populations",
        "pop_alpha_total": "total alpha population",
        "pop_beta_total": "total beta population",
    }
    weights = [
        field
        for key, quantity in targets.items()
        for field in _weights(key, quantity, 1.0, 1.0)
    ]
    return [
        *weights,
        Argument(
            "loss_func",
            str,
            optional=True,
            default="smooth_mae",
            doc="Population and spin objective. Choose smooth_mae, mae or rmse.",
        ),
        Argument(
            "metric",
            list,
            optional=True,
            default=["mae"],
            doc=(
                "Population errors to report. Select mae, rmse or both. An empty "
                "list omits these columns. Validation still checks observed values."
            ),
        ),
        _smooth_l1_beta("population and spin errors"),
    ]


def _smooth_l1_beta(terms: str) -> Argument:
    return Argument(
        "beta",
        [float, int],
        optional=True,
        default=1.0,
        extra_check=check_smooth_l1_beta,
        doc=(
            f"Finite, nonnegative smooth L1 transition point for {terms}. "
            "Set to zero to use absolute error."
        ),
    )


def loss_property() -> list[Argument]:
    choices = "``smooth_mae``, ``mae``, ``mse``, ``rmse`` and ``mape``"
    doc_loss_func = (
        f"Choose one objective from {choices}. Except for ``mape``, the objective "
        "uses residuals in label units after any per-atom reduction."
    )
    doc_metric = (
        f"Choose metrics from {choices}. Reported metrics use residuals "
        "without standard deviation scaling. An empty list omits these "
        "columns. Validation still checks observed values."
    )
    return [
        Argument(
            "loss_func",
            str,
            optional=True,
            default="smooth_mae",
            doc=doc_loss_func,
        ),
        Argument(
            "metric",
            list,
            optional=True,
            default=["mae"],
            doc=doc_metric,
        ),
        _smooth_l1_beta("the 'smooth_mae' loss and metric"),
    ]


def loss_tensor() -> list[Argument]:
    doc_global_weight = (
        "Nonnegative weight for the global `dipole.npy` or `polarizability.npy` labels."
    )
    doc_local_weight = (
        "Nonnegative weight for per-atom dipoles or polarizabilities. "
        "Each set uses ``atom_dipole.npy`` or ``atom_polarizability.npy`` first, "
        "then the corresponding ``atomic_`` file if absent."
    )
    doc_enable_atomic_weight = (
        "Weight per-atom errors with ``atom_weight.npy`` or, if absent, "
        "``atomic_weight.npy``. Missing weights default to one."
    )
    return [
        Argument(
            "pref", [float, int], extra_check=check_loss_weight, doc=doc_global_weight
        ),
        Argument(
            "pref_atomic",
            [float, int],
            extra_check=check_loss_weight,
            doc=doc_local_weight,
        ),
        Argument(
            "enable_atomic_weight",
            bool,
            optional=True,
            default=False,
            doc=doc_enable_atomic_weight,
        ),
    ]


def loss_unimol() -> list[Argument]:
    doc_masked_token_loss = "Weight of the element-prediction term."
    doc_masked_coord_loss = "Weight of the coordinate-denoising term."
    doc_masked_dist_loss = "Weight of the distance-prediction term."
    doc_x_norm_loss = "Weight of the node-norm regularizer."
    doc_delta_pair_repr_norm_loss = "Weight of the pair-delta-norm regularizer."
    doc_mask_prob = (
        "Select this fraction of atoms on average as prediction targets. Use "
        "a value strictly between 0 and 1. Among selected atoms, "
        "``leave_unmasked_prob`` and ``random_token_prob`` must sum to at most 1. "
        "The remaining fraction receives ``[MASK]``."
    )
    doc_leave_unmasked_prob = (
        "Fraction of the selected atoms left with their true element, still predicted."
    )
    doc_random_token_prob = "Fraction of the selected atoms given a random element."
    doc_noise_type = (
        "Coordinate noise distribution: 'uniform', 'normal', 'trunc_normal' or 'none'."
    )
    doc_noise = (
        "Use the same units as the coordinates. For each Cartesian component, "
        "this sets the half-width of the uniform distribution or the standard "
        "deviation of the normal distribution. With ``trunc_normal``, displacements "
        "are clipped to ±2 standard deviations. Only masked or randomly "
        "replaced atoms receive noise."
    )
    doc_data_seed = (
        "Seed for masking and coordinate noise. The same seed and sampling order "
        "reproduce each frame visit independently of the number of decoder workers."
    )
    return [
        Argument(
            "masked_token_loss",
            [float, int],
            extra_check=check_loss_weight,
            optional=True,
            default=1.0,
            doc=doc_masked_token_loss,
        ),
        Argument(
            "masked_coord_loss",
            [float, int],
            extra_check=check_loss_weight,
            optional=True,
            default=5.0,
            doc=doc_masked_coord_loss,
        ),
        Argument(
            "masked_dist_loss",
            [float, int],
            extra_check=check_loss_weight,
            optional=True,
            default=10.0,
            doc=doc_masked_dist_loss,
        ),
        Argument(
            "x_norm_loss",
            [float, int],
            extra_check=check_loss_weight,
            optional=True,
            default=0.01,
            doc=doc_x_norm_loss,
        ),
        Argument(
            "delta_pair_repr_norm_loss",
            [float, int],
            extra_check=check_loss_weight,
            optional=True,
            default=0.01,
            doc=doc_delta_pair_repr_norm_loss,
        ),
        _smooth_l1_beta("the coordinate and distance terms"),
        Argument(
            "mask_prob", [float, int], optional=True, default=0.15, doc=doc_mask_prob
        ),
        Argument(
            "leave_unmasked_prob",
            [float, int],
            optional=True,
            default=0.05,
            doc=doc_leave_unmasked_prob,
        ),
        Argument(
            "random_token_prob",
            [float, int],
            optional=True,
            default=0.05,
            doc=doc_random_token_prob,
        ),
        Argument(
            "noise_type",
            str,
            optional=True,
            default="uniform",
            doc=doc_noise_type,
        ),
        Argument("noise", [float, int], optional=True, default=1.0, doc=doc_noise),
        Argument("data_seed", int, optional=True, default=1, doc=doc_data_seed),
    ]


def loss_variant_type_args() -> Variant:
    doc_loss = (
        "Select the objective for the fitted quantity. Terms with ``start_pref_*`` "
        "and ``limit_pref_*`` weights vary linearly with the learning rate. During "
        "warmup from zero to ``learning_rate.start_lr``, each weight moves from "
        "its limit value to its start value. Set both endpoints to zero to omit "
        "such a term."
    )

    return Variant(
        "type",
        [
            Argument(
                "ener",
                dict,
                loss_ener(),
                alias=["ener_hess"],
                doc="Fit energies, Cartesian forces and optional virials or derivatives. "
                "Set ``start_pref_h`` or ``limit_pref_h`` to enable Hessian supervision.",
            ),
            Argument(
                "grid_density",
                dict,
                loss_grid_density(),
                doc="Fit electron densities at grid points.",
            ),
            Argument(
                "ener_spin",
                dict,
                loss_ener_spin(),
                doc="Fit spin-dependent energies and forces. The training input enables "
                "energy, Cartesian force and magnetic force errors by default.",
            ),
            Argument(
                "dos",
                dict,
                loss_dos(),
                doc="Fit the density of states. Total spectra and their cumulative values "
                "use ``dos`` labels. Site-projected spectra and their cumulative values use "
                "``atom_dos``. The training input enables only the site-projected spectrum "
                "by default.",
            ),
            Argument(
                "population",
                dict,
                loss_population(),
                doc="Fit atomic electron populations, spins and their totals.",
            ),
            Argument(
                "property",
                dict,
                loss_property(),
                doc="Fit invariant properties. For extensive properties, first divide "
                "predictions and labels by the number of contributing atoms in each frame. "
                "The ``smooth_mae``, ``mae`` and ``mse`` objectives sum errors over valid frames "
                "and components. Their reported metrics use means. For both the objective "
                "and the metric, ``rmse`` takes the square root of the mean squared error "
                "and ``mape`` uses the mean absolute value of "
                "``(prediction - label) / (label + 0.001)``. MAPE is undefined for a label "
                "of -0.001 after any per-atom reduction.",
            ),
            Argument(
                "tensor",
                dict,
                loss_tensor(),
                doc="Fit dipoles or polarizabilities. Set both ``pref`` and ``pref_atomic``. "
                "At least one weight must be positive.",
            ),
            Argument(
                "unimol",
                dict,
                loss_unimol(),
                doc="Predict element identities, coordinates and pair distances from "
                "partially masked structures.",
            ),
        ],
        optional=True,
        default_tag="ener",
        doc=doc_loss,
    )


def loss_args(*, multi_task: bool = False) -> Argument:
    """Declare and check each task's objective, including conditional options."""
    doc_loss = (
        "Loss definitions keyed by task name. Omit to use the default ``ener`` "
        "loss for every task. When specified, every task must appear."
        if multi_task
        else "Training objective and target weights. Omit to use the default ``ener`` loss."
    )
    return Argument(
        "loss_dict" if multi_task else "loss",
        dict,
        [],
        [loss_variant_type_args()],
        repeat=multi_task,
        fold_subdoc=multi_task,
        optional=True,
        doc=doc_loss,
    )
