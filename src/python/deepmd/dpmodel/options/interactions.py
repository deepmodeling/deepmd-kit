# SPDX-License-Identifier: LGPL-3.0-or-later
"""Long-range modules and interaction kernels."""

from dargs import (
    Argument,
)

from deepmd.dpmodel.options.fitting import (
    valid_output_width,
)

from .choices import (
    ComponentFields,
    ComponentVariant,
)
from .common import (
    ACTIVATION_CHOICES,
    PRECISION_CHOICES,
)
from .fitting import (
    fitting_widths,
)

SUPPORTED_INNER_MODES = ("ZBL", "NLH")

CHARGE_TARGET_SOURCES = ("neutral", "charge_spin", "fparam")
"""Sources of the total charge a constrained channel sums to."""

CHARGE_NET_NEURON = (64, 64)
"""Default hidden widths of the charge network."""

PME_ORDER = 8
"""Default order of the B-splines that spread the charges to the mesh."""


long_range_fields = ComponentFields("long_range")
kernel_fields = ComponentFields("interaction_kernel")


@kernel_fields.register(
    "les",
    doc=(
        "The latent Ewald summation kernel erf(alpha r)/r describes the interaction "
        "between two Gaussian charge clouds. It approaches 2 alpha / sqrt(pi) at contact "
        "and 1/r at large distances."
    ),
)
def interaction_kernel_les() -> list[Argument]:
    doc_alpha = "Positive inverse width alpha in Å⁻¹."
    doc_trainable = "Whether alpha is trained."
    return [
        Argument("alpha", float, optional=True, default=1.0, doc=doc_alpha),
        Argument("trainable", bool, optional=True, default=True, doc=doc_trainable),
    ]


@kernel_fields.register(
    "sog",
    doc=(
        "The sum-of-Gaussians kernel is a sum of terms a_k exp(-r²/(2 sigma_k²)). "
        "The default kernel approximates 1/r minus a nearly constant offset "
        "at distances from several base widths to a fraction of the widest "
        "Gaussian. A constant offset exerts no force between fixed charges, "
        "but can affect forces when charges depend on positions."
    ),
)
def interaction_kernel_sog() -> list[Argument]:
    doc_amplitude = (
        "Supply one amplitude in Å⁻¹ for all Gaussians or one per width. "
        "Negative amplitudes are allowed. Explicit widths require amplitudes.\n\n"
        "For the default geometric widths sigma_k, the default amplitude is "
        "``sqrt(2/pi) * ln(width_ratio) / sigma_k``."
    )
    doc_width = (
        "Positive Gaussian widths in Å. The default sequence is "
        "``base_width * width_ratio^k`` for ``k = 0, ..., n_gaussian - 1``."
    )
    doc_n_gaussian = "Number of Gaussians in the default sequence."
    doc_base_width = "Width of the first default Gaussian in Å."
    doc_width_ratio = "Ratio of successive default widths. Must exceed one."
    doc_trainable = "Train the amplitudes and widths."
    return [
        Argument(
            "amplitude",
            [float, list[float], type(None)],
            optional=True,
            default=None,
            doc=doc_amplitude,
        ),
        Argument(
            "width",
            [list[float], type(None)],
            optional=True,
            default=None,
            doc=doc_width,
        ),
        Argument("n_gaussian", int, optional=True, default=12, doc=doc_n_gaussian),
        Argument(
            "base_width",
            float,
            optional=True,
            default=2.180230445405648,
            doc=doc_base_width,
        ),
        Argument(
            "width_ratio",
            float,
            optional=True,
            default=1.6297670882677646,
            doc=doc_width_ratio,
        ),
        Argument("trainable", bool, optional=True, default=True, doc=doc_trainable),
    ]


def interaction_kernel_arg() -> Argument:
    return Argument(
        "kernel",
        dict,
        [],
        [
            ComponentVariant(
                kernel_fields,
                default_tag="les",
                doc="Choose the radial interaction between charges.",
            )
        ],
        optional=True,
        default={"type": "les"},
        doc="Pair interaction kernel in Å⁻¹.",
    )


def latent_charge_net_args() -> list[Argument]:
    doc_activation_function = (
        f"Hidden activation. Supported values are {ACTIVATION_CHOICES}"
    )
    doc_resnet_dt = "Use a trainable step size for skip connections."
    doc_precision = (
        "Precision of the charge network and kernel parameters. "
        f"Supported values are {PRECISION_CHOICES}"
    )
    doc_trainable = (
        "Train the charge network. A list sets each hidden layer and the output "
        "layer separately, in order."
    )
    doc_seed = "Parameter initialization seed for the charge network."
    return [
        fitting_widths("latent_charge", default=CHARGE_NET_NEURON),
        Argument(
            "activation_function", str, optional=True, doc=doc_activation_function
        ),
        Argument("resnet_dt", bool, optional=True, doc=doc_resnet_dt),
        Argument("precision", str, optional=True, doc=doc_precision),
        Argument(
            "trainable",
            [list[bool], bool],
            optional=True,
            default=True,
            doc=doc_trainable,
        ),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
    ]


def charge_target_args() -> list[Argument]:
    doc_source = (
        "Use ``neutral`` for zero total charge or ``fparam`` to read the column "
        "at ``fparam_index``. To read the charge from ``charge_spin``, enable "
        "``add_chg_spin_ebd`` on the descriptor and set ``source`` to ``charge_spin``."
    )
    doc_fparam_index = (
        "Zero-based column of ``fparam`` containing the total charge when "
        "``source`` is ``fparam``."
    )
    return [
        Argument(
            "source",
            str,
            optional=True,
            default="neutral",
            doc=doc_source,
            extra_check=lambda x: x in CHARGE_TARGET_SOURCES,
            extra_check_errmsg=f"must be one of {CHARGE_TARGET_SOURCES}",
        ),
        Argument("fparam_index", int, optional=True, default=0, doc=doc_fparam_index),
    ]


def periodic_interaction_args() -> list[Argument]:
    """Reciprocal-space settings shared by periodic long-range modules."""
    doc_periodic = (
        "Include periodic images for frames with a cell. The reciprocal sum "
        "omits the zero mode and the free-space self interaction of each "
        "source. A uniform background neutralizes any net charge. Frames "
        "without a cell use the direct sum."
    )
    doc_kspace_tolerance = (
        "Relative weight of the slowest-decaying kernel mode at the wave-number "
        "cutoff k_max. Use a value strictly between 0 and 1."
    )
    doc_k_grid_mode = (
        "Choose how to evaluate the reciprocal sum during training.\n\n"
        "- ``pme`` (default for periodic models) sizes the mesh from the batch "
        "cells and ``pme_spacing``.\n"
        "- ``ragged`` enumerates wave vectors up to each frame's cutoff, so the "
        "number of points varies by batch.\n"
        "- ``fixed`` shares one grid sized from periodic samples or "
        "``k_grid_bounds``. If a frame needs points outside the grid, they "
        "are omitted and a warning is issued.\n\n"
        "Both ``pme`` and ``fixed`` require ``periodic: true``. Frozen models use "
        "a mesh for each periodic frame regardless of the training mode."
    )
    doc_k_grid_bounds = (
        "Per-axis bounds for ``k_grid_mode: fixed``. Provide three nonnegative "
        "integers with at least one positive entry."
    )
    doc_decouple_k_grid = (
        "Compute the wave-number cutoff once from the initial kernel and save "
        "it with the model. Kernel values can still change during training. "
        "Mesh dimensions can change with the cell. Requires ``periodic: true``."
    )
    doc_pme_spacing = (
        "Maximum mesh spacing in Å. Must be finite and positive. Defaults to "
        "0.75 pi / k_max. Requires ``periodic: true``."
    )
    doc_pme_order = (
        "B-spline order for spreading sources onto the mesh, at least 2. "
        f"Defaults to {PME_ORDER}. Requires ``periodic: true``."
    )
    return [
        Argument("periodic", bool, optional=True, default=False, doc=doc_periodic),
        Argument(
            "kspace_tolerance",
            float,
            optional=True,
            default=1e-08,
            doc=doc_kspace_tolerance,
        ),
        Argument(
            "k_grid_mode",
            [str, None],
            optional=True,
            default=None,
            doc=doc_k_grid_mode,
            extra_check=lambda x: x in (None, "ragged", "fixed", "pme"),
            extra_check_errmsg="must be 'ragged', 'fixed' or 'pme'",
        ),
        Argument(
            "k_grid_bounds",
            list[int],
            optional=True,
            default=None,
            doc=doc_k_grid_bounds,
        ),
        Argument(
            "decouple_k_grid",
            bool,
            optional=True,
            default=False,
            doc=doc_decouple_k_grid,
        ),
        Argument(
            "pme_spacing",
            [float, None],
            optional=True,
            default=None,
            doc=doc_pme_spacing,
        ),
        Argument(
            "pme_order", [int, None], optional=True, default=None, doc=doc_pme_order
        ),
    ]


@long_range_fields.register(
    "latent_charge",
    doc=(
        "Predict latent charges from the descriptor. Each channel interacts "
        "independently through the same kernel. Each atom carries half of "
        "the interaction energy of its charges with all others."
    ),
)
def long_range_latent_charge() -> list[Argument]:
    doc_channels = "Number of latent charge channels predicted per atom."
    doc_charge_net = (
        "Predict charges in units of the elementary charge from the descriptor. "
        "Use the same frame parameters, atomic parameters and task embedding as "
        "the energy fitting network. By default the charge network inherits "
        "``activation_function``, ``resnet_dt`` and ``precision``, and its seed is "
        "derived from the fitting seed."
    )
    doc_charge_constraint = (
        "Shift one latent charge channel uniformly over the atoms of every frame "
        "so that it sums to the total charge of the frame. Unconstrained if not "
        "set."
    )
    return [
        Argument(
            "channels",
            int,
            optional=True,
            default=1,
            extra_check=valid_output_width,
            extra_check_errmsg="must be a positive integer",
            doc=doc_channels,
        ),
        Argument(
            "charge_net",
            dict,
            latent_charge_net_args(),
            optional=True,
            doc=doc_charge_net,
        ),
        interaction_kernel_arg(),
        Argument(
            "charge_constraint",
            dict,
            [
                *charge_target_args(),
                Argument(
                    "channel",
                    int,
                    optional=True,
                    default=0,
                    doc="Zero-based index of the latent channel constrained to the total charge.",
                ),
            ],
            optional=True,
            default=None,
            doc=doc_charge_constraint,
        ),
        *periodic_interaction_args(),
    ]


def long_range_args() -> Argument:
    doc_long_range = (
        "Add a long-range contribution to atomic energies. "
        "Use a DPA4 or DPA4C descriptor and an extensive, differentiable "
        "energy head. Supply complete systems."
    )
    return Argument(
        "long_range",
        dict,
        [],
        [ComponentVariant(long_range_fields)],
        optional=True,
        doc=doc_long_range,
    )
