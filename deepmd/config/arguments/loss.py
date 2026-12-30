# SPDX-License-Identifier: LGPL-3.0-or-later
"""Loss functions and their target weights."""

from typing import (
    Any,
)

from dargs import (
    Argument,
    Variant,
)

from deepmd.config.loss import (
    HVPConfig,
    check_smooth_l1_beta,
)

from .common import (
    supported_backends,
)
from .plugin import (
    ArgsPlugin,
)


def start_pref(item: str, label: str | None = None, abbr: str | None = None) -> str:
    if label is None:
        label = item
    if abbr is None:
        abbr = item
    return f"The prefactor of {item} loss at the start of the training. Should be larger than or equal to 0. If set to none-zero value, the {label} label should be provided by file {label}.npy in each data system. If both start_pref_{abbr} and limit_pref_{abbr} are set to 0, then the {item} will be ignored."


def limit_pref(item: str) -> str:
    return f"The prefactor of {item} loss at the limit of the training, Should be larger than or equal to 0. i.e. the training step goes to infinity."


loss_args_plugin = ArgsPlugin()


def _check_hvp(options: dict[str, Any]) -> bool:
    HVPConfig(**options)
    return True


@loss_args_plugin.register(
    "ener",
    alias=["ener_hess"],
    doc=supported_backends("tf", "pt", "jax", "pd", "pt_expt", "tf2"),
)
def loss_ener() -> list[Argument]:
    doc_start_pref_e = start_pref("energy", abbr="e")
    doc_limit_pref_e = limit_pref("energy")
    doc_start_pref_f = start_pref("force", abbr="f")
    doc_limit_pref_f = limit_pref("force")
    doc_start_pref_v = start_pref("virial", abbr="v")
    doc_limit_pref_v = limit_pref("virial")
    doc_start_pref_h = "Initial Hessian loss weight. Supply a full Cartesian Hessian per frame when either Hessian weight is nonzero. Omit hvp for full-matrix supervision. PyTorch Exportable also accepts hvp for projected supervision."
    doc_limit_pref_h = limit_pref("hessian")
    doc_start_pref_ae = start_pref("atomic energy", label="atom_ener", abbr="ae")
    doc_limit_pref_ae = limit_pref("atomic energy")
    doc_start_pref_pf = start_pref(
        "atomic prefactor force", label="atom_pref", abbr="pf"
    )
    doc_limit_pref_pf = limit_pref("atomic prefactor force")
    doc_use_default_pf = (
        "If true, use default atom_pref of 1.0 for all atoms when atom_pref data is not provided. "
        "This allows using the prefactor force loss (pf) without requiring atom_pref.npy files in training data. "
        "When atom_pref.npy is provided, it will be used as-is regardless of this setting."
    )
    doc_start_pref_gf = start_pref("generalized force", label="drdq", abbr="gf")
    doc_limit_pref_gf = limit_pref("generalized force")
    doc_numb_generalized_coord = "The dimension of generalized coordinates. Required when generalized force loss is used."
    doc_relative_f = "If provided, relative force error will be used in the loss. The difference of force will be normalized by the magnitude of the force in the label with a shift given by `relative_f`, i.e. DF_i / ( || F || + relative_f ) with DF denoting the difference between prediction and label and || F || denoting the L2 norm of the label."
    doc_enable_atom_ener_coeff = "If true, the energy will be computed as \\sum_i c_i E_i. c_i should be provided by file atom_ener_coeff.npy in each data system, otherwise it's 1."
    doc_use_huber = (
        "Enables Huber loss calculation for energy/force/virial terms with user-defined threshold delta (D). "
        "The loss function smoothly transitions between L2 and L1 loss: \n\n"
        "- For absolute prediction errors within D: quadratic loss 0.5 * (error**2) \n\n"
        "- For absolute errors exceeding D: linear loss D * (\\|error\\| - 0.5 * D) \n\n"
        "Formula: loss = 0.5 * (error**2) if \\|error\\| <= D else D * (\\|error\\| - 0.5 * D). "
    )
    doc_huber_delta = (
        "The threshold delta (D) used for Huber loss, controlling transition between L2 and L1 loss. "
        "It can be either one float shared by all terms or a list of "
        "three values ordered as [energy, force, virial]. "
    )
    doc_loss_func = (
        "Loss function type for energy, force, and virial terms. "
        "Options: 'mse' (Mean Squared Error, L2 loss, default) or 'mae' (Mean Absolute Error, L1 loss). "
        "MAE loss is less sensitive to outliers compared to MSE loss. "
        "Future extensions may support additional loss types."
    )
    doc_f_use_norm = (
        "If true, use L2 norm of force vectors for loss calculation when loss_func='mae' or use_huber is True. "
        "Instead of computing loss on individual force components, computes loss on ||F_pred - F_label||_2 for each atom. "
        "This treats the force vector as a whole rather than three independent components. "
        "Only effective when loss_func='mae' or use_huber=True."
    )
    doc_intensive_ener_virial = (
        "Controls intensive normalization for energy and virial loss terms in the current implementation. "
        "For non-Huber MSE energy/virial terms, setting this to true uses 1/N^2 normalization instead of the legacy 1/N scaling. "
        "This matches per-atom-style reporting more closely for those terms. "
        "For MAE, the normalization remains 1/N. When `use_huber=True`, the residual is already scaled by 1/N before applying the Huber loss, "
        "so this flag may have limited or no effect for those terms. "
        "The default is false for backward compatibility with models trained using deepmd-kit <= 3.1.3."
    )
    return [
        symm_virial_argument("pt_expt", "jax", "tf2"),
        Argument(
            "start_pref_e",
            [float, int],
            optional=True,
            default=0.02,
            doc=doc_start_pref_e,
        ),
        Argument(
            "limit_pref_e",
            [float, int],
            optional=True,
            default=1.00,
            doc=doc_limit_pref_e,
        ),
        Argument(
            "start_pref_f",
            [float, int],
            optional=True,
            default=1000,
            doc=doc_start_pref_f,
        ),
        Argument(
            "limit_pref_f",
            [float, int],
            optional=True,
            default=1.00,
            doc=doc_limit_pref_f,
        ),
        Argument(
            "start_pref_v",
            [float, int],
            optional=True,
            default=0.00,
            doc=doc_start_pref_v,
        ),
        Argument(
            "limit_pref_v",
            [float, int],
            optional=True,
            default=0.00,
            doc=doc_limit_pref_v,
        ),
        Argument(
            "start_pref_h",
            [float, int],
            optional=True,
            default=0.00,
            doc=supported_backends("pt", "jax", "pd", "pt_expt") + doc_start_pref_h,
        ),
        Argument(
            "limit_pref_h",
            [float, int],
            optional=True,
            default=0.00,
            doc=supported_backends("pt", "jax", "pd", "pt_expt") + doc_limit_pref_h,
        ),
        Argument(
            "hvp",
            dict,
            optional=True,
            doc=supported_backends("pt_expt")
            + "Train on Hessian-vector products with full Hessian labels in LMDB. Set start_pref_h or limit_pref_h to a nonzero value.",
            extra_check=_check_hvp,
            sub_fields=[
                Argument(
                    "method",
                    str,
                    optional=True,
                    default="exact",
                    doc="Use exact energy derivatives (exact) or centered force differences (finite_difference).",
                ),
                Argument(
                    "num_probes",
                    int,
                    optional=True,
                    default=1,
                    doc="Number of independent random sign vectors per frame. Must be positive.",
                ),
                Argument(
                    "displacement",
                    [float, int],
                    optional=True,
                    doc="Positive displacement per Cartesian component in Å. Required only for finite_difference.",
                ),
            ],
        ),
        Argument(
            "start_pref_ae",
            [float, int],
            optional=True,
            default=0.00,
            doc=doc_start_pref_ae,
        ),
        Argument(
            "limit_pref_ae",
            [float, int],
            optional=True,
            default=0.00,
            doc=doc_limit_pref_ae,
        ),
        Argument(
            "start_pref_pf",
            [float, int],
            optional=True,
            default=0.00,
            doc=doc_start_pref_pf,
        ),
        Argument(
            "limit_pref_pf",
            [float, int],
            optional=True,
            default=0.00,
            doc=doc_limit_pref_pf,
        ),
        Argument(
            "use_default_pf",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt", "tf2") + doc_use_default_pf,
        ),
        Argument("relative_f", [float, None], optional=True, doc=doc_relative_f),
        Argument(
            "enable_atom_ener_coeff",
            [bool],
            optional=True,
            default=False,
            doc=doc_enable_atom_ener_coeff,
        ),
        Argument(
            "start_pref_gf",
            float,
            optional=True,
            default=0.0,
            doc=doc_start_pref_gf,
        ),
        Argument(
            "limit_pref_gf",
            float,
            optional=True,
            default=0.0,
            doc=doc_limit_pref_gf,
        ),
        Argument(
            "numb_generalized_coord",
            int,
            optional=True,
            default=0,
            doc=doc_numb_generalized_coord,
        ),
        Argument(
            "use_huber",
            bool,
            optional=True,
            default=False,
            doc=doc_use_huber,
        ),
        Argument(
            "loss_func",
            str,
            optional=True,
            default="mse",
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2") + doc_loss_func,
        ),
        Argument(
            "f_use_norm",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt", "tf2") + doc_f_use_norm,
        ),
        Argument(
            "huber_delta",
            [float, list[float]],
            optional=True,
            default=0.01,
            doc=doc_huber_delta,
        ),
        Argument(
            "intensive_ener_virial",
            bool,
            optional=True,
            default=False,
            doc=doc_intensive_ener_virial,
        ),
    ]


@loss_args_plugin.register("grid_density", doc=supported_backends("pt"))
def loss_grid_density() -> list[Argument]:
    doc_start_pref_d = start_pref("density", abbr="d")
    doc_limit_pref_d = limit_pref("density")
    return [
        Argument(
            "start_pref_d",
            [float, int],
            optional=True,
            default=1.00,
            doc=doc_start_pref_d,
        ),
        Argument(
            "limit_pref_d",
            [float, int],
            optional=True,
            default=1.00,
            doc=doc_limit_pref_d,
        ),
    ]


@loss_args_plugin.register("dens", doc=supported_backends("pt"))
def loss_dens() -> list[Argument]:
    doc_start_pref_e = start_pref("energy", abbr="e")
    doc_limit_pref_e = limit_pref("energy")
    doc_start_pref_f = start_pref("force", abbr="f")
    doc_limit_pref_f = limit_pref("force")
    doc_loss_func = (
        "Loss function type for energy and mixed direct-force / denoising supervision. "
        "Options: 'mse' (Mean Squared Error, component-wise force loss) or "
        "'mae' (Mean Absolute Error, default). In `dens` mode, `f_use_norm` is "
        "not exposed: `mae` always uses per-atom force-vector L2 norms, while "
        "`mse` always uses component-wise squared errors."
    )
    doc_dens_prob = (
        "Probability of switching one batch to the denoising-enhanced training path. "
        "When not selected, the `dens` head is still trained on clean direct forces."
    )
    doc_dens_fixed_noise_std = (
        "Whether to use a fixed Gaussian noise standard deviation. "
        "Only the fixed-noise path is supported in the initial SeZM `dens` integration."
    )
    doc_dens_std = "Standard deviation of the Gaussian coordinate corruption used in the denoising path."
    doc_dens_corrupt_ratio = (
        "Fraction of atoms corrupted within a denoising batch. "
        "If omitted, all atoms in the batch are corrupted."
    )
    doc_dens_denoising_pos_coefficient = "Loss multiplier applied to corrupted atoms whose target is the injected noise vector."
    return [
        Argument(
            "start_pref_e",
            [float, int],
            optional=True,
            default=0.02,
            doc=doc_start_pref_e,
        ),
        Argument(
            "limit_pref_e",
            [float, int],
            optional=True,
            default=1.00,
            doc=doc_limit_pref_e,
        ),
        Argument(
            "start_pref_f",
            [float, int],
            optional=True,
            default=1000,
            doc=doc_start_pref_f,
        ),
        Argument(
            "limit_pref_f",
            [float, int],
            optional=True,
            default=1.00,
            doc=doc_limit_pref_f,
        ),
        Argument(
            "loss_func",
            str,
            optional=True,
            default="mae",
            doc=doc_loss_func,
        ),
        Argument(
            "dens_prob",
            [float, int],
            optional=True,
            default=0.5,
            doc=doc_dens_prob,
        ),
        Argument(
            "dens_fixed_noise_std",
            bool,
            optional=True,
            default=True,
            doc=doc_dens_fixed_noise_std,
        ),
        Argument(
            "dens_std",
            [float, int],
            optional=True,
            default=0.025,
            doc=doc_dens_std,
        ),
        Argument(
            "dens_corrupt_ratio",
            [float, int, None],
            optional=True,
            default=0.5,
            doc=doc_dens_corrupt_ratio,
        ),
        Argument(
            "dens_denoising_pos_coefficient",
            [float, int],
            optional=True,
            default=10.0,
            doc=doc_dens_denoising_pos_coefficient,
        ),
    ]


def symm_virial_argument(*backends: str) -> Argument:
    """Declare the shared energy and spin-energy virial comparison option."""
    return Argument(
        "symm_virial",
        bool,
        optional=True,
        default=False,
        doc=supported_backends(*backends)
        + "Compare only the symmetric part of predicted and labeled virials. "
        "Training validation uses the same convention. Model outputs remain "
        "unchanged. Use --symm-virial for the same comparison in dp test. "
        "Not supported by the PyTorch, TensorFlow 1 or Paddle training backends.",
    )


@loss_args_plugin.register("ener_spin", doc=supported_backends("tf", "pt", "pt_expt"))
def loss_ener_spin() -> list[Argument]:
    doc_start_pref_e = start_pref("energy")
    doc_limit_pref_e = limit_pref("energy")
    doc_start_pref_fr = start_pref("force_real_atom")
    doc_limit_pref_fr = limit_pref("force_real_atom")
    doc_start_pref_fm = start_pref("force_magnetic")
    doc_limit_pref_fm = limit_pref("force_magnetic")
    doc_start_pref_v = start_pref("virial")
    doc_limit_pref_v = limit_pref("virial")
    doc_start_pref_ae = start_pref("atom_ener")
    doc_limit_pref_ae = limit_pref("atom_ener")
    doc_start_pref_pf = start_pref("atom_pref")
    doc_limit_pref_pf = limit_pref("atom_pref")
    doc_relative_f = "If provided, relative force error will be used in the loss. The difference of force will be normalized by the magnitude of the force in the label with a shift given by `relative_f`, i.e. DF_i / ( || F || + relative_f ) with DF denoting the difference between prediction and label and || F || denoting the L2 norm of the label."
    doc_enable_atom_ener_coeff = r"If true, the energy will be computed as \sum_i c_i E_i. c_i should be provided by file atom_ener_coeff.npy in each data system, otherwise it's 1."
    doc_loss_func = (
        "Loss function type for energy, force, and virial terms. "
        "Options: 'mse' (Mean Squared Error, L2 loss, default) or 'mae' (Mean Absolute Error, L1 loss). "
        "MAE loss is less sensitive to outliers compared to MSE loss. "
        "Future extensions may support additional loss types."
    )
    doc_intensive_ener_virial = (
        "Controls normalization of the energy and virial loss terms. "
        "For `loss_func='mse'`, if true, energy and virial losses are computed as intensive quantities, "
        "normalized by the square of the number of atoms (1/N^2); if false (default), the legacy normalization "
        "(1/N) is used. "
        "For `loss_func='mae'`, this option does not change the existing MAE formulations;"
        "The default is false for backward compatibility with models trained using deepmd-kit <= 3.1.3."
    )
    return [
        symm_virial_argument("pt_expt", "jax"),
        Argument(
            "start_pref_e",
            [float, int],
            optional=True,
            default=0.02,
            doc=doc_start_pref_e,
        ),
        Argument(
            "limit_pref_e",
            [float, int],
            optional=True,
            default=1.00,
            doc=doc_limit_pref_e,
        ),
        Argument(
            "start_pref_fr",
            [float, int],
            optional=True,
            default=1000,
            doc=doc_start_pref_fr,
        ),
        Argument(
            "limit_pref_fr",
            [float, int],
            optional=True,
            default=1.00,
            doc=doc_limit_pref_fr,
        ),
        Argument(
            "start_pref_fm",
            [float, int],
            optional=True,
            default=10000,
            doc=doc_start_pref_fm,
        ),
        Argument(
            "limit_pref_fm",
            [float, int],
            optional=True,
            default=10.0,
            doc=doc_limit_pref_fm,
        ),
        Argument(
            "start_pref_v",
            [float, int],
            optional=True,
            default=0.00,
            doc=doc_start_pref_v,
        ),
        Argument(
            "limit_pref_v",
            [float, int],
            optional=True,
            default=0.00,
            doc=doc_limit_pref_v,
        ),
        Argument(
            "start_pref_ae",
            [float, int],
            optional=True,
            default=0.00,
            doc=doc_start_pref_ae,
        ),
        Argument(
            "limit_pref_ae",
            [float, int],
            optional=True,
            default=0.00,
            doc=doc_limit_pref_ae,
        ),
        Argument(
            "start_pref_pf",
            [float, int],
            optional=True,
            default=0.00,
            doc=doc_start_pref_pf,
        ),
        Argument(
            "limit_pref_pf",
            [float, int],
            optional=True,
            default=0.00,
            doc=doc_limit_pref_pf,
        ),
        Argument("relative_f", [float, None], optional=True, doc=doc_relative_f),
        Argument(
            "enable_atom_ener_coeff",
            [bool],
            optional=True,
            default=False,
            doc=doc_enable_atom_ener_coeff,
        ),
        Argument(
            "loss_func",
            str,
            optional=True,
            default="mse",
            doc=doc_loss_func,
        ),
        Argument(
            "intensive_ener_virial",
            bool,
            optional=True,
            default=False,
            doc=doc_intensive_ener_virial,
        ),
    ]


@loss_args_plugin.register("dos", doc=supported_backends("tf", "pt", "pt_expt", "tf2"))
def loss_dos() -> list[Argument]:
    doc_start_pref_dos = start_pref("Density of State (DOS)")
    doc_limit_pref_dos = limit_pref("Density of State (DOS)")
    doc_start_pref_cdf = start_pref(
        "Cumulative Distribution Function (cumulative integral of DOS)"
    )
    doc_limit_pref_cdf = limit_pref(
        "Cumulative Distribution Function (cumulative integral of DOS)"
    )
    doc_start_pref_ados = start_pref("atomic DOS (site-projected DOS)")
    doc_limit_pref_ados = limit_pref("atomic DOS (site-projected DOS)")
    doc_start_pref_acdf = start_pref("Cumulative integral of atomic DOS")
    doc_limit_pref_acdf = limit_pref("Cumulative integral of atomic DOS")
    return [
        Argument(
            "start_pref_dos",
            [float, int],
            optional=True,
            default=0.00,
            doc=doc_start_pref_dos,
        ),
        Argument(
            "limit_pref_dos",
            [float, int],
            optional=True,
            default=0.00,
            doc=doc_limit_pref_dos,
        ),
        Argument(
            "start_pref_cdf",
            [float, int],
            optional=True,
            default=0.00,
            doc=doc_start_pref_cdf,
        ),
        Argument(
            "limit_pref_cdf",
            [float, int],
            optional=True,
            default=0.00,
            doc=doc_limit_pref_cdf,
        ),
        Argument(
            "start_pref_ados",
            [float, int],
            optional=True,
            default=1.00,
            doc=doc_start_pref_ados,
        ),
        Argument(
            "limit_pref_ados",
            [float, int],
            optional=True,
            default=1.00,
            doc=doc_limit_pref_ados,
        ),
        Argument(
            "start_pref_acdf",
            [float, int],
            optional=True,
            default=0.00,
            doc=doc_start_pref_acdf,
        ),
        Argument(
            "limit_pref_acdf",
            [float, int],
            optional=True,
            default=0.00,
            doc=doc_limit_pref_acdf,
        ),
    ]


@loss_args_plugin.register("population", doc=supported_backends("pt"))
def loss_population() -> list[Argument]:
    """Return the argument list for the population loss function."""
    doc_loss_func = "The loss function to minimize, such as 'mae','smooth_mae'."
    doc_metric = "The metric for display. This list can include 'smooth_mae', 'mae', 'mse' and 'rmse'."
    doc_beta = "The 'beta' parameter in 'smooth_mae' loss."
    return [
        Argument(
            "start_pref_spin",
            [float, int],
            optional=True,
            default=1.00,
            doc="The prefactor of the loss at the start of the training.",
        ),
        Argument(
            "limit_pref_spin",
            [float, int],
            optional=True,
            default=1.00,
            doc="The prefactor of the loss at the limit of the training.",
        ),
        Argument(
            "start_pref_spin_total",
            [float, int],
            optional=True,
            default=1.00,
            doc="The prefactor of the loss at the start of the training.",
        ),
        Argument(
            "limit_pref_spin_total",
            [float, int],
            optional=True,
            default=1.00,
            doc="The prefactor of the loss at the limit of the training.",
        ),
        Argument(
            "start_pref_pop",
            [float, int],
            optional=True,
            default=1.00,
            doc="The prefactor of the loss at the start of the training.",
        ),
        Argument(
            "limit_pref_pop",
            [float, int],
            optional=True,
            default=1.00,
            doc="The prefactor of the loss at the limit of the training.",
        ),
        Argument(
            "start_pref_pop_alpha_total",
            [float, int],
            optional=True,
            default=1.00,
            doc="The prefactor of the loss at the start of the training.",
        ),
        Argument(
            "limit_pref_pop_alpha_total",
            [float, int],
            optional=True,
            default=1.00,
            doc="The prefactor of the loss at the limit of the training.",
        ),
        Argument(
            "start_pref_pop_beta_total",
            [float, int],
            optional=True,
            default=1.00,
            doc="The prefactor of the loss at the start of the training.",
        ),
        Argument(
            "limit_pref_pop_beta_total",
            [float, int],
            optional=True,
            default=1.00,
            doc="The prefactor of the loss at the limit of the training.",
        ),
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
        Argument(
            "beta",
            [float, int],
            optional=True,
            default=1.00,
            doc=doc_beta,
        ),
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


@loss_args_plugin.register("property", doc=supported_backends("pt", "pt_expt", "tf2"))
def loss_property() -> list[Argument]:
    doc_loss_func = "The loss function to minimize, such as 'mae','smooth_mae'."
    doc_metric = "The metric for display. This list can include 'smooth_mae', 'mae', 'mse' and 'rmse'."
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


@loss_args_plugin.register(
    "tensor", doc=supported_backends("tf", "pt", "pt_expt", "tf2")
)
def loss_tensor() -> list[Argument]:
    # doc_global_weight = "The prefactor of the weight of global loss. It should be larger than or equal to 0. If only `pref` is provided or both are not provided, training will be global mode, i.e. the shape of 'polarizability.npy` or `dipole.npy` should be #frams x [9 or 3]."
    # doc_local_weight =  "The prefactor of the weight of atomic loss. It should be larger than or equal to 0. If only `pref_atomic` is provided, training will be atomic mode, i.e. the shape of `polarizability.npy` or `dipole.npy` should be #frames x ([9 or 3] x #selected atoms). If both `pref` and `pref_atomic` are provided, training will be combined mode, and atomic label should be provided as well."
    doc_global_weight = "The prefactor of the weight of global loss. It should be larger than or equal to 0. It controls the weight of loss corresponding to global label, i.e. 'polarizability.npy` or `dipole.npy`, whose shape should be #frames x [9 or 3]. If it's larger than 0.0, this npy should be included."
    doc_local_weight = "The prefactor of the weight of atomic loss. It should be larger than or equal to 0. It controls the weight of loss corresponding to atomic label, i.e. `atomic_polarizability.npy` or `atomic_dipole.npy`, whose shape should be #frames x ([9 or 3] x #atoms). If it's larger than 0.0, this npy should be included. Both `pref` and `pref_atomic` should be provided, and either can be set to 0.0."
    doc_enable_atomic_weight = "If true, the atomic loss will be reweighted."
    return [
        Argument(
            "pref", [float, int], optional=False, default=None, doc=doc_global_weight
        ),
        Argument(
            "pref_atomic",
            [float, int],
            optional=False,
            default=None,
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


@loss_args_plugin.register("unimol", doc=supported_backends("pt_expt"))
def loss_unimol() -> list[Argument]:
    doc_masked_token_loss = "Weight of the element-prediction term."
    doc_masked_coord_loss = "Weight of the coordinate-denoising term."
    doc_masked_dist_loss = "Weight of the distance-prediction term."
    doc_x_norm_loss = "Weight of the node-norm regularizer."
    doc_delta_pair_repr_norm_loss = "Weight of the pair-delta-norm regularizer."
    doc_mask_prob = "Expected fraction of atoms selected for corruption."
    doc_leave_unmasked_prob = (
        "Fraction of the selected atoms left with their true element, still predicted."
    )
    doc_random_token_prob = "Fraction of the selected atoms given a random element."
    doc_noise_type = (
        "Coordinate noise distribution: 'uniform', 'normal', 'trunc_normal' or 'none'."
    )
    doc_noise = "Scale of the coordinate noise, in the units of the coordinates."
    doc_data_seed = (
        "Seed for masking and coordinate noise. The same seed and sampling order "
        "reproduce each frame visit independently of the number of decoder workers."
    )
    return [
        Argument(
            "masked_token_loss",
            [float, int],
            optional=True,
            default=1.0,
            doc=doc_masked_token_loss,
        ),
        Argument(
            "masked_coord_loss",
            [float, int],
            optional=True,
            default=5.0,
            doc=doc_masked_coord_loss,
        ),
        Argument(
            "masked_dist_loss",
            [float, int],
            optional=True,
            default=10.0,
            doc=doc_masked_dist_loss,
        ),
        Argument(
            "x_norm_loss",
            [float, int],
            optional=True,
            default=0.01,
            doc=doc_x_norm_loss,
        ),
        Argument(
            "delta_pair_repr_norm_loss",
            [float, int],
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
    doc_loss = "The type of the loss. When the fitting type is `ener`, the loss type should be set to `ener`, its legacy alias `ener_hess`, `dens` (Only DPA4/SeZM supported), or left unset. Hessian supervision is configured through `start_pref_h` and `limit_pref_h` on the `ener` loss. When the fitting type is `property`, the loss type should be set to `property`. When the fitting type is `dipole` or `polar`, the loss type should be set to `tensor`."

    return Variant(
        "type",
        loss_args_plugin.get_all_argument(),
        optional=True,
        default_tag="ener",
        doc=doc_loss,
    )


def loss_args() -> Argument:
    doc_loss = "The definition of loss function. The loss type should be set to `tensor`, `property`, `ener`, `dens` or left unset. The legacy `ener_hess` type is normalized to `ener`."
    return Argument(
        "loss", dict, [], [loss_variant_type_args()], optional=True, doc=doc_loss
    )
