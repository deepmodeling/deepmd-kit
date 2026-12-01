# SPDX-License-Identifier: LGPL-3.0-or-later
import json
import logging
import warnings
from collections.abc import (
    Callable,
)
from dataclasses import (
    dataclass,
)
from typing import (
    Any,
)

from dargs import (
    Argument,
    ArgumentEncoder,
    Variant,
    dargs,
)
from dargs.json_schema import (
    generate_json_schema,
)

from deepmd import (
    __version__,
)
from deepmd.common import (
    VALID_ACTIVATION,
    VALID_PRECISION,
)
from deepmd.utils.argcheck_nvnmd import (
    nvnmd_args,
)
from deepmd.utils.bridging import (
    DEFAULT_CLAMP,
    DEFAULT_SUPPORT,
    DEFAULT_TRUNCATION,
)
from deepmd.utils.data_config import (
    data_group_configs,
)
from deepmd.utils.eval_metrics import (
    ENERGY_FULL_VALIDATION_PROFILE,
    FULL_VALIDATION_PROFILES,
    SPIN_FULL_VALIDATION_PROFILE,
    FullValidationMetricProfile,
)
from deepmd.utils.plugin import (
    Plugin,
)

log = logging.getLogger(__name__)


ACTIVATION_FN_DICT = dict.fromkeys(VALID_ACTIVATION)
PRECISION_DICT = dict.fromkeys(VALID_PRECISION)


@dataclass(frozen=True)
class BackendDocumentation:
    """Display settings for one backend in generated argument documentation."""

    display_name: str
    visible: bool = True


# Keys deliberately match the backend package directories. To document a new
# backend, add it here and use the same key in ``supported_backends`` calls.
# ``visible`` is source configuration evaluated while this module is imported;
# changing the registry at runtime cannot update labels already attached to
# arguments. To retire a backend, set ``visible`` to ``False`` in this mapping
# and regenerate the documentation from a fresh process.
#
# Support means that a user can configure the documented feature on the named
# backend. Descriptor variants generally follow backend registration, while
# fitting, loss, and training options can be narrower when a backend registers
# a component for inference but cannot train or otherwise consume that option.
BACKEND_DOCUMENTATION: dict[str, BackendDocumentation] = {
    "tf": BackendDocumentation("TensorFlow"),
    "pt": BackendDocumentation("PyTorch"),
    "jax": BackendDocumentation("JAX"),
    "pd": BackendDocumentation("PaddlePaddle"),
    "pt_expt": BackendDocumentation("PyTorch Exportable"),
    "tf2": BackendDocumentation("TensorFlow 2"),
}


def supported_backends(*backends: str) -> str:
    """Build the standard support label for visible backend directory keys.

    The registry order defines the stable display order, independently of the
    order or duplication of keys supplied by callers.
    """
    unknown_backends = set(backends).difference(BACKEND_DOCUMENTATION)
    if unknown_backends:
        unknown = ", ".join(sorted(unknown_backends))
        raise ValueError(f"Unknown backend documentation key(s): {unknown}")
    selected_backends = set(backends)
    display_names = [
        backend.display_name
        for key, backend in BACKEND_DOCUMENTATION.items()
        if key in selected_backends and backend.visible
    ]
    if not display_names:
        return ""
    return f"(Supported Backend: {', '.join(display_names)}) "


# descriptors
doc_loc_frame = "Defines a local frame at each atom, and computes the descriptor as local coordinates under this frame."
doc_se_e2_a = "Used by the smooth edition of Deep Potential. The full relative coordinates are used to construct the descriptor."
doc_se_e2_r = "Used by the smooth edition of Deep Potential. Only the distance between atoms is used to construct the descriptor."
doc_se_e3 = "Used by the smooth edition of Deep Potential. The full relative coordinates are used to construct the descriptor. Three-body embedding will be used by this descriptor."
doc_se_a_tpe = "Used by the smooth edition of Deep Potential. The full relative coordinates are used to construct the descriptor. Type embedding will be used by this descriptor."
doc_vacuum_ref = (
    "Reference the fitting network output of every atom to the output the same network gives "
    "an isolated atom of the same type under the same frame parameters, atomic parameters and "
    "case embedding, so that the energy of an atom without neighbors is exactly its output bias. "
    "The reference applies to an output whose bias `preset_out_bias` fixes, which makes the preset value "
    "the isolated-atom energy of every element; an output whose bias is fitted from the data keeps the "
    "plain network output. It cannot be combined with `atom_ener`."
)
doc_se_atten = "Used by the smooth edition of Deep Potential. The full relative coordinates are used to construct the descriptor. Attention mechanism will be used by this descriptor."
doc_se_atten_v2 = "Used by the smooth edition of Deep Potential. The full relative coordinates are used to construct the descriptor. Attention mechanism with new modifications will be used by this descriptor."
doc_se_a_mask = "Used by the smooth edition of Deep Potential. It can accept a variable number of atoms in a frame (Non-PBC system). *aparam* are required as an indicator matrix for the real/virtual sign of input atoms."
doc_hybrid = "Concatenate of a list of descriptors as a new descriptor."
doc_se_zm = (
    "DPA4/SeZM descriptor implemented as the SeZM (Smooth Equivariant "
    "Zone-bridging Model) architecture."
)
# fitting
doc_ener = "Fit an energy model (potential energy surface)."
doc_dos = "Fit a density of states model. The total density of states / site-projected density of states labels should be provided by `dos.npy` or `atom_dos.npy` in each data system. The file has a number of frames (rows) and a number of energy-grid columns (multiplied by the number of atoms in `atom_dos.npy`). See `loss` parameter."
doc_dipole = "Fit an atomic dipole model. Global dipole labels or atomic dipole labels for all selected atoms (see `sel_type`) should be provided by `dipole.npy` in each data system. The file should have shape `(n_frames, 3*n_selected)` for atomic dipole labels, or shape `(n_frames, 3)` for global dipole labels. See `loss` parameter."
doc_polar = "Fit an atomic polarizability model. Global polarizability labels or atomic polarizability labels for all selected atoms (see `sel_type`) should be provided by `polarizability.npy` in each data system. The file should have shape `(n_frames, 9*n_selected)` for atomic polarizability labels, or shape `(n_frames, 9)` for global polarizability labels. See `loss` parameter."
# modifier
doc_dipole_charge = "Use WFCC to model the electronic structure of the system. Correct the long-range interaction."


def list_to_doc(xx: list[Any]) -> str:
    items = []
    for ii in xx:
        if len(items) == 0:
            items.append(f'"{ii}"')
        else:
            items.append(f', "{ii}"')
    items.append(".")
    return "".join(items)


def make_link(content: str, ref_key: str) -> str:
    return (
        f"`{content} <{ref_key}_>`_"
        if not dargs.RAW_ANCHOR
        else f"`{content} <#{ref_key}>`_"
    )


def deprecate_argument_extra_check(key: str) -> Callable[[dict], bool]:
    """Generate an extra check to deprecate an argument in sub fields.

    Parameters
    ----------
    key : str
        The name of the deprecated argument.
    """

    def deprecate_something(data: dict | None) -> bool:
        if data is not None and key in data:
            warnings.warn(f"{key} has been removed and takes no effect.", FutureWarning)
            data.pop(key)
        return True

    return deprecate_something


def type_embedding_args() -> list[Argument]:
    doc_neuron = "Number of neurons in each hidden layer of the embedding net. When two layers are of the same size or one layer is twice as large as the previous layer, a skip connection is built."
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection'
    doc_seed = "Random seed for parameter initialization"
    doc_activation_function = f'The activation function in the embedding net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Note that "gelu" denotes the custom operator version, and "gelu_tf" denotes the TF standard version. If you set "None" or "none" here, no activation function will be used.'
    doc_precision = f"The precision of the embedding net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_trainable = "Whether the parameters in the embedding net are trainable"
    doc_use_econf_tebd = (
        "Whether to use an electronic-configuration-based type embedding."
    )
    doc_use_tebd_bias = "Whether to use a bias term in the type-embedding layer."

    return [
        Argument("neuron", list[int], optional=True, default=[8], doc=doc_neuron),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument("resnet_dt", bool, optional=True, default=False, doc=doc_resnet_dt),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("trainable", bool, optional=True, default=True, doc=doc_trainable),
        Argument("seed", [int, None], optional=True, default=None, doc=doc_seed),
        Argument(
            "use_econf_tebd", bool, optional=True, default=False, doc=doc_use_econf_tebd
        ),
        Argument(
            "use_tebd_bias",
            bool,
            optional=True,
            default=False,
            doc=doc_use_tebd_bias,
        ),
    ]


def spin_args() -> list[Argument]:
    doc_use_spin = (
        "Whether to use atomic spin model for each atom type. "
        "List of boolean values with the shape of [ntypes] to specify which types use spin, "
        f"or {supported_backends('pt', 'pt_expt')}a list of the magnetic types given either as type "
        'indices or as element symbols (e.g. `["Fe"]`), which is expanded against '
        "`type_map` so that a large type map only needs its magnetic species named."
    )
    doc_spin_norm = "The magnitude of atomic spin for each atom type with spin"
    doc_virtual_len = "The distance between virtual atom representing spin and its corresponding real atom for each atom type with spin"
    doc_virtual_scale = (
        "The scaling factor to determine the virtual distance between a virtual atom "
        "representing spin and its corresponding real atom for each atom type with spin. "
        "This factor is defined as the virtual distance divided by the magnitude of atomic spin "
        "for each atom type with spin. The virtual coordinate is defined as the real coordinate "
        "plus spin * virtual_scale. List of float values with shape of [ntypes] or [ntypes_spin] "
        "or one single float value for all types, only used when use_spin is True for each atom type. "
        "Required for the `deepspin` scheme; ignored by the `native` scheme."
    )
    doc_scheme = (
        "The spin implementation scheme, only effective for descriptors that declare "
        "native spin support (currently DPA4/SeZM and DPA4C). "
        "`native:orbit` conditions the descriptor on time-even spin invariants "
        "including spin-lattice coupling; `native:exchange` enforces independent "
        "spin rotations. `native` is shorthand for `native:orbit`. Each native scheme "
        "derives the magnetic force as the negative spin gradient of the energy, "
        "without virtual atoms. Set this to `native` for DPA4/SeZM and DPA4C. "
        "Other models use the default `deepspin` virtual-atom representation."
    )
    doc_allow_missing_label = (
        "Whether to admit training systems that lack a `spin` data file, filling their "
        "per-atom spin with zeros instead of raising. Supported only by the native "
        "spin models (SeZM/DPA4 and DPA4C); defaults to false."
    )

    return [
        Argument("use_spin", [list[bool], list[int], list[str]], doc=doc_use_spin),
        Argument(
            "spin_norm",
            list[float],
            optional=True,
            doc=supported_backends("tf") + doc_spin_norm,
        ),
        Argument(
            "virtual_len",
            list[float],
            optional=True,
            doc=supported_backends("tf") + doc_virtual_len,
        ),
        Argument(
            "virtual_scale",
            [list[float], float],
            optional=True,
            doc=supported_backends("pt", "pt_expt") + doc_virtual_scale,
        ),
        Argument(
            "scheme",
            str,
            optional=True,
            default="deepspin",
            doc=supported_backends("pt", "pt_expt") + doc_scheme,
        ),
        Argument(
            "allow_missing_label",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "pt_expt") + doc_allow_missing_label,
        ),
    ]


#  --- Descriptor configurations: --- #


class ArgsPlugin:
    def __init__(self) -> None:
        self.__plugin = Plugin()

    def register(
        self, name: str, alias: list[str] | None = None, doc: str = ""
    ) -> Callable[
        [Callable[[], Argument] | Callable[[], list[Argument]]],
        Callable[[], Argument] | Callable[[], list[Argument]],
    ]:
        """Register a descriptor argument plugin.

        Parameters
        ----------
        name : str
            the name of a descriptor
        alias : list[str], optional
            the list of aliases of this descriptor
        doc : str, optional
            the descriptor documentation prefix

        Returns
        -------
        Callable[[Union[Callable[[], Argument], Callable[[], list[Argument]]]], Union[Callable[[], Argument], Callable[[], list[Argument]]]]
            decorator to return the registered descriptor argument method

        Examples
        --------
        >>> some_plugin = ArgsPlugin()
        >>> @some_plugin.register("some_descrpt")
            def descrpt_some_descrpt_args():
                return []
        """
        # convert alias to hashed item
        if isinstance(alias, list):
            alias = tuple(alias)
        return self.__plugin.register((name, alias, doc))

    def get_all_argument(self, exclude_hybrid: bool = False) -> list[Argument]:
        """Get all arguments.

        Parameters
        ----------
        exclude_hybrid : bool
            exclude hybrid descriptor to prevent circular calls

        Returns
        -------
        list[Argument]
            all arguments
        """
        arguments = []
        for (name, alias, doc), metd in self.__plugin.plugins.items():
            if exclude_hybrid and name == "hybrid":
                continue
            args = metd()
            if isinstance(args, Argument):
                arguments.append(args)
            elif isinstance(args, list):
                arguments.append(
                    Argument(
                        name=name, dtype=dict, sub_fields=metd(), alias=alias, doc=doc
                    )
                )
            else:
                raise ValueError(f"Invalid return type {type(args)}")
        return arguments

    def get_argument(self, name: str) -> Argument:
        """Get one registered argument by its canonical tag."""
        for (arg_name, alias, doc), metd in self.__plugin.plugins.items():
            if arg_name != name:
                continue
            args = metd()
            if isinstance(args, Argument):
                return args
            if isinstance(args, list):
                return Argument(
                    name=arg_name, dtype=dict, sub_fields=args, alias=alias, doc=doc
                )
            raise ValueError(f"Invalid return type {type(args)}")
        raise KeyError(f"Unknown argument plugin: {name}")


descrpt_args_plugin = ArgsPlugin()


@descrpt_args_plugin.register("loc_frame", doc=supported_backends("tf") + doc_loc_frame)
def descrpt_local_frame_args() -> list[Argument]:
    doc_sel_a = "A list of integers. The length of the list should be the same as the number of atom types in the system. `sel_a[i]` gives the selected number of type-i neighbors. The full relative coordinates of the neighbors are used by the descriptor."
    doc_sel_r = "A list of integers. The length of the list should be the same as the number of atom types in the system. `sel_r[i]` gives the selected number of type-i neighbors. Only the relative distances of the neighbors are used by the descriptor. sel_a[i] + sel_r[i] is recommended to be larger than the maximally possible number of type-i neighbors in the cut-off radius."
    doc_rcut = "The cut-off radius. The default value is 6.0"
    doc_axis_rule = "A list of integers. The length should be 6 times the number of types. \n\n\
- axis_rule[i*6+0]: class of the atom defining the first axis of type-i atom. 0 for neighbors with full coordinates and 1 for neighbors only with relative distance.\n\n\
- axis_rule[i*6+1]: type of the atom defining the first axis of type-i atom.\n\n\
- axis_rule[i*6+2]: index of the axis atom defining the first axis. Note that the neighbors with the same class and type are sorted according to their relative distance.\n\n\
- axis_rule[i*6+3]: class of the atom defining the second axis of type-i atom. 0 for neighbors with full coordinates and 1 for neighbors only with relative distance.\n\n\
- axis_rule[i*6+4]: type of the atom defining the second axis of type-i atom.\n\n\
- axis_rule[i*6+5]: index of the axis atom defining the second axis. Note that the neighbors with the same class and type are sorted according to their relative distance."

    return [
        Argument("sel_a", list[int], optional=False, doc=doc_sel_a),
        Argument("sel_r", list[int], optional=False, doc=doc_sel_r),
        Argument("rcut", float, optional=True, default=6.0, doc=doc_rcut),
        Argument("axis_rule", list[int], optional=False, doc=doc_axis_rule),
    ]


@descrpt_args_plugin.register(
    "se_e2_a",
    alias=["se_a"],
    doc=supported_backends("tf", "pt", "jax", "pd", "pt_expt", "tf2") + doc_se_e2_a,
)
def descrpt_se_a_args() -> list[Argument]:
    doc_sel = 'This parameter sets the number of selected neighbors for each type of atom. It can be:\n\n\
    - `list[int]`. The length of the list should be the same as the number of atom types in the system. `sel[i]` gives the selected number of type-i neighbors. `sel[i]` is recommended to be larger than the maximally possible number of type-i neighbors in the cut-off radius. It is noted that the total sel value must be less than 4096 in a GPU environment.\n\n\
    - `str`. Can be "auto:factor" or "auto". "factor" is a float number larger than 1. This option will automatically determine the `sel`. In detail it counts the maximal number of neighbors within the cutoff radius for each type of neighbor, then multiply the maximum by the "factor". Finally, the number is rounded up to a multiple of 4. The option "auto" is equivalent to "auto:1.1".'
    doc_rcut = "The cut-off radius."
    doc_rcut_smth = "Where to start smoothing. For example the 1/r term is smoothed from `rcut` to `rcut_smth`"
    doc_neuron = "Number of neurons in each hidden layer of the embedding net. When two layers are of the same size or one layer is twice as large as the previous layer, a skip connection is built."
    doc_axis_neuron = "Size of the submatrix of `G` (the embedding matrix) used to build the descriptor."
    doc_activation_function = f'The activation function in the embedding net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Note that "gelu" denotes the custom operator version, and "gelu_tf" denotes the TF standard version. If you set "None" or "none" here, no activation function will be used.'
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection'
    doc_type_one_side = r"If true, the embedding network parameters vary by types of neighbor atoms only, so there will be $N_\text{types}$ sets of embedding network parameters. Otherwise, the embedding network parameters vary by types of centric atoms and types of neighbor atoms, so there will be $N_\text{types}^2$ sets of embedding network parameters."
    doc_precision = f"The precision of the embedding net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_trainable = "Whether the parameters in the embedding net are trainable"
    doc_seed = "Random seed for parameter initialization"
    doc_exclude_types = "The excluded pairs of types which have no interaction with each other. For example, `[[0, 1]]` means no interaction between type 0 and type 1."
    doc_env_protection = "Protection parameter to prevent division by zero errors during environment matrix calculations. For example, when using paddings, there may be zero distances of neighbors, which may make division by zero error during environment matrix calculations without protection."
    doc_set_davg_zero = "Set the normalization average to zero. This option should be set when `atom_ener` in the energy fitting is used"

    return [
        Argument("sel", [list[int], str], optional=True, default="auto", doc=doc_sel),
        Argument("rcut", float, optional=True, default=6.0, doc=doc_rcut),
        Argument("rcut_smth", float, optional=True, default=0.5, doc=doc_rcut_smth),
        Argument(
            "neuron", list[int], optional=True, default=[10, 20, 40], doc=doc_neuron
        ),
        Argument(
            "axis_neuron",
            int,
            optional=True,
            default=4,
            alias=["n_axis_neuron"],
            doc=doc_axis_neuron,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument("resnet_dt", bool, optional=True, default=False, doc=doc_resnet_dt),
        Argument(
            "type_one_side", bool, optional=True, default=False, doc=doc_type_one_side
        ),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("trainable", bool, optional=True, default=True, doc=doc_trainable),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
        Argument(
            "exclude_types",
            list[list[int]],
            optional=True,
            default=[],
            doc=doc_exclude_types,
        ),
        Argument(
            "env_protection",
            float,
            optional=True,
            default=0.0,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_env_protection,
        ),
        Argument(
            "set_davg_zero", bool, optional=True, default=False, doc=doc_set_davg_zero
        ),
    ]


@descrpt_args_plugin.register(
    "dpa4c",
    alias=["DPA4C"],
    doc=supported_backends("pt_expt")
    + "DPA4C is the compact and compressible degree-wise descriptor of the DPA4 family.",
)
def descrpt_dpa4c_args() -> list[Argument]:
    """Return the DPA4C descriptor arguments."""
    return [
        Argument(
            "rcut",
            [float, list[float]],
            optional=True,
            default=6.0,
            doc=(
                "The cutoff radius shared by every message-passing block, or "
                "a list of one non-increasing cutoff per block whose length "
                "equals `n_blocks`. The first cutoff is the cutoff of the "
                "neighbor graph and of the radial representation; the cutoff "
                "of every further block bounds the edges its messages act on."
            ),
        ),
        Argument(
            "channels",
            int,
            optional=True,
            default=32,
            doc=(
                "Scalar degree-zero and edge channel width. Supported values "
                "are 8, 16, 32, 64, and 128. This is the primary scaling "
                "knob: it widens the edge features, the per-atom angular "
                "state, and the descriptor output together. The fitting "
                "network is sized against it; the released grades are "
                "available as named model presets (see the DPA4C model "
                "documentation)."
            ),
        ),
        Argument(
            "lmax",
            int,
            optional=True,
            default=2,
            doc="Maximum angular degree. Supported values are 2, 3, and 4.",
        ),
        Argument(
            "basis_type",
            str,
            optional=True,
            default="bessel",
            doc=(
                "Radial basis type. Supported values are `bessel`, `gaussian`, "
                "`bessel/fix` and `gaussian/fix`. The `/fix` forms keep the "
                "Bessel frequencies or Gaussian centres at their initial "
                "values instead of training them."
            ),
        ),
        Argument(
            "n_radial",
            int,
            optional=True,
            default=16,
            doc=(
                "Number of DPA4 radial basis functions forming the fixed "
                "analytic radial input."
            ),
        ),
        Argument(
            "radial_modes",
            int,
            optional=True,
            default=0,
            doc=(
                "Number of shared radial mode profiles that every ordered "
                "atom-type pair mixes with its own coefficients. Zero leaves "
                "each pair with a rescaled copy of one shared radial "
                "function; larger values let each pair select its own radial "
                "shape."
            ),
        ),
        Argument(
            "n_blocks",
            int,
            optional=True,
            default=1,
            doc=(
                "Number of message-passing blocks. One block is the one-hop "
                "descriptor. Every further block reads the features of the "
                "edge sources in the previous block, widens the receptive "
                "field by one cutoff and exchanges one node feature across "
                "ranks. A model with several blocks extrapolates poorly in "
                "pair contacts closer than about 0.45 of the covalent bond "
                "length and should enable `bridging_method` wherever such "
                "contacts can occur."
            ),
        ),
        Argument(
            "use_amp",
            bool,
            optional=True,
            default=False,
            doc=(
                "If True, run the per-edge stage under bfloat16 automatic "
                "mixed precision on CUDA during training. This lowers the "
                "dominant activation footprint, which scales with the edge "
                "count. The destination reduction and the invariant readout "
                "stay in the descriptor precision. Evaluation and inference "
                "are governed independently by the `DP_AMP_INFER` environment "
                "variable, so a model trained in full precision can still "
                "infer under mixed precision, and the reverse."
            ),
        ),
        Argument(
            "exclude_types",
            list[list[int]],
            optional=True,
            default=[],
            doc="Ordered atom-type pairs excluded from the descriptor.",
        ),
        Argument(
            "precision",
            str,
            optional=True,
            default="float32",
            doc="Floating-point precision of descriptor parameters.",
        ),
        Argument(
            "trainable",
            bool,
            optional=True,
            default=True,
            doc="Whether descriptor parameters are trainable.",
        ),
        Argument(
            "add_chg_spin_ebd",
            bool,
            optional=True,
            default=False,
            doc=(
                "Whether to condition the descriptor on the frame-level "
                "`charge_spin` input `[charge, multiplicity]` of shape "
                "`[nframes, 2]`. The embedded condition is added to the "
                "center type embedding and to the hidden state of the "
                "ordered type-pair encoder, so it changes how a given "
                "geometry maps to the degree-wise moments. This is unrelated "
                "to `model.spin`, which carries a per-atom magnetic moment."
            ),
        ),
        Argument(
            "default_chg_spin",
            list[float],
            optional=True,
            default=None,
            doc=(
                "Fallback `[charge, multiplicity]` used when `charge_spin` is "
                "absent from the input data. Only read when "
                "`add_chg_spin_ebd` is enabled. Data without `charge_spin` "
                "take this condition in every frame, and with `vacuum_ref` it "
                "is the reference condition of every element whose "
                "`preset_out_bias` entry names none, so an atom without "
                "neighbors in this condition has exactly its preset energy; "
                "keep it at `[0, 1]` for such data. Compression folds this "
                "value into the frozen tables, so a compressed model evaluates "
                "exactly this charge state and requires the option to be set."
            ),
        ),
        Argument(
            "density_floor",
            float,
            optional=True,
            default=0.0,
            doc=(
                "Floor of the neighborhood normalization in units of the mean "
                "envelope mass of the training data, which training measures "
                "and stores with the model. `0` keeps the fixed default floor."
            ),
        ),
        Argument(
            "seed",
            [int, None],
            optional=True,
            default=None,
            doc="Random seed for parameter initialization.",
        ),
    ]


def moe_argument(doc: str) -> Argument:
    """
    The ``moe`` section of a descriptor or of a fitting network.

    Parameters
    ----------
    doc : str
        Description of the section in the component that takes it.

    Returns
    -------
    Argument
        The section with its options, which both components share.
    """
    doc_n_experts = (
        "Number of experts that a router mixes for every atom. The router reads "
        "the task of the model and, when `element` gives elements weights of "
        "their own, the element of the atom. `0` uses no router."
    )
    doc_element = (
        "Elements with weights of their own. `true` gives them to every element "
        "of the type map and `false` to none; a list of element symbols gives "
        "them to the listed elements, and the other elements use the weights "
        "shared by all elements."
    )
    doc_mat_prob = (
        "Probability of merge-aware training (MAT): the fraction of the "
        "training frames that are computed as the model merged without "
        "`--elements` computes them, with the weights shared by all elements. "
        "MAT makes that merged model accurate for every element. With `0`, "
        "`dp --pt-expt moe-merge` cannot merge the model without the weights of "
        "its elements."
    )
    doc_router = "Shape of the router."
    doc_router_dim = "Width of the router."
    doc_router_layers = "Depth of the router: the number of its activation layers."
    return Argument(
        "moe",
        dict,
        [
            Argument("n_experts", int, optional=True, default=8, doc=doc_n_experts),
            Argument(
                "element",
                [bool, list[str]],
                optional=True,
                default=True,
                doc=doc_element,
            ),
            Argument(
                "mat_prob",
                float,
                optional=True,
                default=0.37,
                doc=doc_mat_prob,
            ),
            Argument(
                "router",
                dict,
                [
                    Argument("dim", int, optional=True, default=64, doc=doc_router_dim),
                    Argument(
                        "layers",
                        int,
                        optional=True,
                        default=1,
                        doc=doc_router_layers,
                    ),
                ],
                optional=True,
                default=None,
                doc=doc_router,
            ),
        ],
        optional=True,
        default=None,
        doc=supported_backends("pt_expt") + doc,
    )


doc_fitting_moe = (
    "Mixture of experts (MoE) of the fitting network: every atom is fitted "
    "with weights that depend on the task of the model and on its element. "
    "Every branch of a multi-task model is a task, and a single-task model is "
    "one task. A router mixes experts by the task and the element of the atom, "
    "so a positive `n_experts` requires `element`. Requires a mixed-type "
    "descriptor, with which all elements share one fitting network, and "
    "excludes `dim_case_embd`. Before freezing, `dp --pt-expt moe-merge` merges "
    "the experts into a fitting network without MoE, or into one that keeps "
    "the weights of chosen elements."
)


@descrpt_args_plugin.register(
    "dpa4",
    alias=["DPA4", "SeZM", "sezm"],
    doc=supported_backends("pt", "jax", "pt_expt") + doc_se_zm,
)
def descrpt_se_zm_args() -> list[Argument]:
    # Follows exact order of docstring in sezm.py DescrptSeZM class
    doc_sel = 'The neighbor-search capacity, with a default of 256. The conservative energy path keeps every neighbor within `rcut` regardless of this value, so `sel` only sets the initial search capacity of the O(N) `nvalchemiops` builder (which grows on demand) and never truncates the energy-path neighbor list. The denoising (`dens`) path still caps the neighbor list at `sum(sel)`, so for that mode `sel` must cover the true maximum neighbor count. It can be:\n\n\
    - `int`: the total capacity across all atom types.\n\n\
    - `list[int]`: `sel[i]` is the type-i capacity; only `sum(sel)` is used.\n\n\
    - `str`: "auto" or "auto:factor" sizes `sel` from the training data via neighbor statistics (`factor` larger than 1, rounded up to a multiple of 4; "auto" equals "auto:1.1"). This requires the neighbor-statistics pass and is therefore unavailable under `--skip-neighbor-stat`.'
    doc_rcut = (
        "A cutoff radius in angstrom, or a list with one radius per interaction "
        "block (JAX and PyTorch Exportable backends)."
    )
    doc_parity = (
        "Make the model O(3)-equivariant. The default is false. Native-spin "
        "models are always O(3)-equivariant."
    )
    doc_env_exp = (
        "C^3 cutoff envelope exponents. A list `[rbf_env_exp, edge_env_exp]` "
        "specifies the radial-basis and message-passing envelopes separately. "
        "A zero radial-basis exponent disables that envelope. "
        "An integer specifies only the message-passing envelope exponent and "
        "disables the radial-basis envelope. "
        "Larger values give weaker suppression."
    )
    doc_channels = "Total channels per (l,m) coefficient."
    doc_basis_type = (
        "Radial basis type. Supported values are `bessel`, `gaussian`, `bessel/fix` and `gaussian/fix`. "
        "The `/fix` forms keep the Bessel frequencies or Gaussian centres at their initial values instead of training them, "
        "so that separations no training frame constrains cannot move them."
    )
    doc_n_radial = "Number of radial basis functions."
    doc_radial_mlp = "Hidden layer sizes for radial networks. An output layer of size (max(l_schedule)+extra_node_l+1)*channels will be automatically appended. Use 0 as a placeholder to be replaced by channels."
    doc_edge_norm = "Channel RMSNorm on the cutoff-vanishing feature branches. A bool switches every site together: `false` removes the RMSNorm from the radial-network hidden layers, the environment-seed FiLM scale/shift logits and the cross-focus competition scalars, and uses unit-floor residual scaling for post-SO(2) messages. A list of three bools `[radial, film, focus]` switches the sites individually; the post-SO(2) treatment follows the first (radial) entry. Recommended: `[false, true, false]` — the radial-site norms amplify noise where the radial features vanish at the cutoff and produce a spurious long-range force step, while the FiLM and focus norms are safe to keep."
    doc_density_floor = (
        "Floor of the neighborhood normalization in units of the mean "
        "neighborhood density of the training data, which training measures "
        "and stores with the model. `null` keeps the fixed default floor."
    )
    doc_use_env_seed = (
        "If True, seed the initial node state with local-environment information: "
        "apply environment matrix FiLM conditioning on l=0 features using 4D "
        "[s, s*r_hat] representation, and enable the non-scalar geometric initial "
        "embedding when max(l_schedule) + extra_node_l > 0. If False, the initial state contains "
        "only atom-local scalar features before message passing. Native spin requires "
        "use_env_seed=True to retain neighbor spin correlations. Internal dimensions "
        "are derived from channels: embed_dim=min(channels, 128), "
        "axis_dim=min(4 if embed_dim < 64 else 8, embed_dim-1), "
        "type_dim=clamp(channels//4, 8, 32), "
        "rbf_out_dim=max(32, embed_dim-2*type_dim), "
        "hidden_dim=min(256, max(2*embed_dim, rbf_out_dim+2*type_dim))."
    )
    doc_random_gamma = (
        "If True, apply a random roll about the edge-aligned local +Z axis before "
        "building Wigner-D blocks. The roll is sampled independently per edge and "
        "per forward call."
    )
    doc_edge_cartesian = (
        "If True, every interaction block whose message-passing degree is 1 or 2 "
        "replaces its per-edge SO(2) rotation-frame tensor product with an "
        "equivalent global-frame Cartesian rank-2 tensor product, removing the "
        "two per-edge Wigner-D rotations. Blocks with degree 0 or at least 3 keep "
        "the SO(2) path. When every block takes the Cartesian path, the full "
        "Wigner-D construction is skipped automatically."
    )
    doc_node_cartesian = (
        "Per-node global-frame Cartesian rank-2 tensor product applied to the "
        "aggregated message in every interaction block whose message-passing "
        "degree is 1 or 2, coupling it with the destination node feature. "
        "Configured by a string `<mode>:<layers>` where `mode` is `default` (the "
        "one-sided product) or `parity` (the symmetrized product), and `layers` "
        "is the stack depth; a bare integer `N` is shorthand for `default:N`, and "
        "`none` (or `0`) disables it. Orthogonal to `edge_cartesian`: "
        "either, both, or neither may be enabled. Its cost scales with the number "
        "of nodes rather than edges, leaving the per-edge message path unchanged."
    )
    doc_lmax = "Maximum degree, only used when `l_schedule` is None."
    doc_l_schedule = (
        "Degree of each block, e.g. [3, 3, 2] or [1, 2]. If set, lmax and n_blocks "
        "will be ignored. A schedule whose degree rises after a block requires "
        "the JAX or PyTorch Exportable backend, with full_attn_res and "
        "block_attn_res set to 'none'."
    )
    doc_mmax = "Maximum SO(2) order (|m|), only used when `m_schedule` is None. If None, defaults to the per-block lmax."
    doc_m_schedule = (
        "Schedule of mmax per block. Must have the same length as "
        "`l_schedule` and satisfy `m_schedule[i] <= l_schedule[i]`. "
        "If set, `mmax` will be ignored."
    )
    doc_extra_node_l = (
        "Extra node representation degree above each message-passing degree. "
        "`0` keeps the node representation identical to `l_schedule`. In general, "
        "block `i` uses node degree `l_schedule[i] + extra_node_l`, while SO(2) "
        "message passing still uses `l_schedule[i]`."
    )
    doc_n_blocks = (
        "Number of interaction blocks (only used when `l_schedule` is None). "
        "`0` disables the interaction blocks and builds the zero-block "
        "descriptor: type embedding, optional env FiLM and geometric initial "
        "embedding, then the final SO(3) read-out. The backbone degree is taken "
        "from `lmax` (plus `extra_node_l`); geometry then enters only through "
        "the geometric initial embedding, so `use_env_seed=True` with "
        "`lmax + extra_node_l > 0` is required for a non-trivial descriptor."
    )
    doc_block_attn_res = (
        "Descriptor-level block attention residual mode over block history "
        "`[x0, b1, b2, ...]`, where each block summary is the sum of the SO(2) "
        "unit output and all FFN unit outputs inside one interaction block. "
        "`independent` uses learned query vectors, while `dependent` derives "
        "queries from the current SeZM state before the SO(2) unit, before "
        "each FFN unit, and before the final block aggregation. Must be one of "
        "`none`, `independent`, or `dependent`. Cannot be enabled together "
        "with `full_attn_res`."
    )
    doc_so2_norm = (
        "If True, apply intermediate ReducedEquivariantRMSNorm between SO(2) mixing layers. "
        "When False (default), no normalization is applied between layers."
    )
    doc_mixing_layers = (
        "Number of learnable mixing layers in the per-edge message core of each "
        "block (legacy alias: so2_layers). An integer applies to every block; a "
        "list (JAX and PyTorch Exportable backends) gives one value per block, "
        "e.g. `[1, 3]`. `0` applies only the edge-condition "
        "modulation: the rotation-free per-degree radial scaling on the SO(2) "
        "path, or a single `x @ T_e` when edge_cartesian applies. The per-node "
        "node_cartesian stack carries its own independent depth."
    )
    doc_so2_attn_res = (
        "Depth-wise attention residual mode across the internal SO(2) layer "
        "history inside each interaction block. Must be one of `none`, "
        "`independent`, or `dependent`."
    )
    attn_res_modes = {"none", "independent", "dependent"}
    radial_so2_modes = {"none", "degree", "degree_channel"}
    doc_radial_so2_mode = (
        "Dynamic radial degree mixer mode inside SO(2) convolution. "
        "`none` applies elementwise radial modulation. "
        "`degree` uses an edge-conditioned cross-degree kernel "
        "`W[l_in,l_out,|m|](r)` shared by all channels. "
        "`degree_channel` uses `W[l_in,l_out,|m|,c](r)`, optionally low-rank "
        "when `radial_so2_rank > 0`. "
        "This setting has no effect on blocks that take the Cartesian path "
        "(edge_cartesian with degree 1 or 2), where the dynamic radial degree "
        "mixer is bypassed."
    )
    doc_radial_so2_rank = (
        "Low-rank channel factorization rank for `radial_so2_mode=degree_channel`. "
        "`0` uses the full per-channel dynamic degree kernel."
    )
    doc_n_focus = (
        "Number of parallel focus streams used only inside the SO(2) convolution."
    )
    doc_focus_dim = "Hidden width per focus stream inside the SO(2) convolution. `0` means using `channels`."
    doc_n_atten_head = (
        "Number of attention heads when aggregating messages in SO(2) "
        "convolution. 0 applies a plain envelope-weighted scatter-sum. When >0, "
        "the attention width must be divisible by `n_atten_head`, and envelope-gated "
        "grouped softmax attention with output-side head gate is applied. Attention uses "
        "`w**2 * exp(logit)` in the numerator and "
        "`zeta + sum(w**2 * exp(logit))` in the denominator."
    )
    doc_atten_f_mix = (
        "If True, merge all SO(2) focus streams into one attention stream after "
        "rotate-back. Attention heads split `n_focus * focus_dim` (or "
        "`n_focus * channels` when `focus_dim=0`) instead of each focus stream "
        "independently. The default False preserves per-focus attention."
    )
    doc_atten_v_proj = (
        "If True, apply an explicit degree-aware value projection inside SO(2) "
        "attention. The default False keeps the raw rotated message as the "
        "attention value."
    )
    doc_atten_o_proj = (
        "If True, apply an explicit degree-aware output projection after the "
        "SO(2) attention output gate. The default False keeps the legacy output "
        "path without this projection."
    )
    doc_ffn_neurons = (
        "Hidden width for block FFNs and the final scalar output FFN. "
        "`>0` uses the same explicit width for both. "
        "`0` lets each path resolve its own width from `channels`: "
        "`4 * channels` without GLU, `(8 / 3) * channels` with GLU, "
        "then round up to a multiple of 32."
    )
    doc_ffn_blocks = "Number of FFN sublayers per interaction block."
    doc_sandwich_norm = (
        "Pre/post-norm switches for residual branches. Use [so2_pre, so2_post, ffn_pre, ffn_post] to "
        "enable pre-norm before and post-norm after SO(2) and FFN operations."
    )
    doc_mlp_bias = (
        "Whether to use bias in equivariant layers. When False, removes bias from:\n"
        "- SO3Linear: l=0 bias\n"
        "- SO2Linear: l=0 bias\n"
        "- GatedActivation: gate linear bias\n"
        "- DepthAttnRes: input-dependent query projection\n"
        "- EnvironmentInitialEmbedding MLPs: rbf_proj_layer1/2 and g_layer1/2\n"
        "Attention logit and output-gate parameters in SO(2) convolution "
        "are always bias-free."
    )
    doc_layer_scale = (
        "If True, apply learnable LayerScale (init 1e-3) on residual branches: "
        "SO(2) branch uses per-focus-channel scales "
        "(shape `(n_focus, focus_dim)`) on each SO(2) mixing layer, "
        "and FFN branch uses per-channel scales (shape `(channels,)`) on each "
        "FFN residual branch."
    )
    doc_full_attn_res = (
        "Descriptor-level full attention residual mode over the unit history "
        "`[x0, so2_0, ffn_0_0, ffn_0_1, ..., so2_1, ffn_1_0, ffn_1_1, ...]`. "
        "`independent` uses learned query vectors, while `dependent` derives "
        "the query from the current SeZM state before the SO(2) unit, before "
        "each FFN unit, and before the final aggregation. Must be one of "
        "`none`, `independent`, or `dependent`. Cannot be enabled together "
        "with `block_attn_res`."
    )
    doc_s2_activation = (
        "Two booleans `[so2_enabled, ffn_enabled]`. "
        "`so2_enabled=true` makes the SO(2) gated activation path use "
        '`activation_function="silu"`. '
        "`ffn_enabled=true` makes the block-internal FFN path use "
        '`activation_function="silu"` and `glu_activation=true`. '
        "S2-grid resolutions are resolved automatically per block. The tensor-product "
        "SO(2) grid uses the message-passing lmax as `[2 * mmax + 4, ceil_even(3 * lmax + 2)]`, "
        "and the tensor-product FFN grid is lifted from the node lmax to `[max(R_phi, R_theta), max(R_phi, R_theta)]`. "
        "Lebedev branches use the smallest packaged rule with precision at "
        "least `3 * lmax`. "
        "The final scalar output FFN is unchanged."
    )
    doc_ffn_so3_grid = (
        "If True, use the Wigner-D SO(3) grid in the block-internal FFN. "
        "This option takes precedence over the FFN grid path and ignores "
        "`s2_activation[1]`; the SO(2) branch still follows `s2_activation[0]`."
    )
    doc_node_wise_s2 = (
        "If True, enable an edge-local S2 pointwise product branch between "
        "source and destination node features inside the SO(2) convolution."
    )
    doc_node_wise_so3 = (
        "If True, enable the corresponding edge-local SO(3) Wigner-D grid-net "
        "branch. It uses the source side as query and the destination side as "
        "context. When enabled together with `node_wise_s2`, the SO(3) branch "
        "is used for this path."
    )
    doc_message_node_s2 = (
        "If True, enable a post-aggregation S2 pointwise product branch between "
        "hidden messages and destination node features inside the SO(2) convolution."
    )
    doc_message_node_so3 = (
        "If True, enable the corresponding post-aggregation SO(3) Wigner-D "
        "grid-net branch. The message is used as query and the node state as "
        "context. When enabled together with `message_node_s2`, the SO(3) "
        "branch is used for this path."
    )
    doc_so3_readout = (
        "Read-out FFN mode for the final l=0 descriptor. `none` applies a "
        "degree-0 scalar FFN to the l=0 slice only; l>0 coefficients are "
        "discarded before the read-out. `glu` and `mlp` apply a full equivariant "
        "FFN on the SO(3) Wigner-D grid so l>0 geometry is folded into l=0 "
        "before the scalar is extracted; the value selects the quadratic grid "
        "product (`glu`) or the polynomial point-wise grid MLP (`mlp`). The "
        "read-out degree equals the node degree of the last interaction block; "
        "the Wigner-D frame order is `readout_kmax`."
    )
    doc_readout_kmax = (
        "Wigner-D frame order of the SO(3) read-out grid, or `null` to use `kmax`."
    )
    doc_readout_layers = (
        "Number of stacked equivariant residual read-out FFNs (default 1). Each "
        "layer is an `x + FFN(x)` residual block sharing the read-out degree; "
        "intermediate layers keep the full SO(3) tensor so high-degree geometry "
        "keeps folding into l=0, and only the final layer slices the l=0 channel."
    )
    doc_readout_norm = (
        "Whether to apply an equivariant RMS normalization to the node features "
        "before the read-out."
    )
    doc_lebedev_quadrature = (
        "Either one boolean applied to both S2 branches, or two booleans "
        "`[so2_enabled, ffn_enabled]` aligned with `s2_activation`. If a branch "
        "is enabled here, its S2 projector uses packaged Lebedev quadrature "
        "rules instead of the tensor-product sphere grid. The default enables "
        "Lebedev quadrature for both S2 branches."
    )
    doc_grid_mlp = (
        "Either one boolean applied to every grid path, or three booleans "
        "`[node_wise, message_node, ffn]` selecting the polynomial point-wise "
        "grid MLP operation per grid path. The grid MLP projects the two grid "
        "fields, multiplies them point-wise, and projects the result back to "
        "grid channels. On any path whose `grid_branch` entry is positive it is "
        "overridden by branch mixing, and it has no effect on the final `l=0` "
        "output head."
    )
    doc_grid_branch = (
        "Either one non-negative integer applied to every grid path, or three "
        "integers `[node_wise, message_node, ffn]` setting the number of "
        "scalar-routed polynomial product branches per grid path. `0` disables "
        "branch mixing on that path; positive values select branch mixing and "
        "take precedence over `grid_mlp`. Branch weights are computed from "
        "`l=0` scalar features only, while each branch is a quadratic product "
        "of two channel-mixed grid fields. The `node_wise` and `message_node` "
        "entries control the SO(2) convolution cross-grid paths, and the `ffn` "
        "entry controls the block-internal FFN grid path."
    )
    doc_kmax = (
        "Maximum Wigner-D frame order used by SO(3) grid nets. The frame set is "
        "`[0, -1, 1, ..., -kmax, kmax]`. `kmax=1` is the default low-cost "
        "setting that opens odd/antisymmetric coupling paths. The gamma grid is "
        "resolved internally from `kmax`."
    )
    doc_activation_function = (
        f"Base activation function for helper MLPs, the SO(2) gated activation "
        f"path, and the final scalar output FFN. Supported activation functions "
        f"are {list_to_doc(ACTIVATION_FN_DICT.keys())}. "
        f'It is overridden to `"silu"` only on paths whose `s2_activation` '
        f"switch is enabled."
    )
    doc_glu_activation = (
        "Base GLU switch for FFN (e.g., silu -> swiglu, gelu -> geglu). "
        "The block-internal FFN overrides this to `true` when `s2_activation[1]=true`, "
        "while the final scalar output FFN keeps the user-provided value."
    )
    doc_use_amp = (
        "If True, use automatic mixed precision (AMP) with bfloat16 on CUDA "
        "during training. This can improve speed and reduce memory usage. "
        "Enabling this option is recommended on GPUs with native bfloat16 support. "
        "Disable it on GPUs without native bfloat16 support to avoid runtime "
        "errors or additional conversion overhead."
    )
    doc_add_chg_spin_ebd = (
        "Whether to add frame-level charge and spin conditions to the descriptor "
        "type embedding."
    )
    doc_default_chg_spin = (
        "Default frame-level charge and spin conditions `[charge, spin]`. "
        "This option is used only when `add_chg_spin_ebd` is enabled. "
        "If set, the value is used when explicit `charge_spin` data are "
        "not provided, including during `.pt2` inference. Fine-tuning takes "
        "the value of the pretrained model unless it is set here."
    )
    doc_moe = (
        "Mixture of experts (MoE) of the feed-forward networks of the "
        "interaction blocks and of the read-out: every atom is computed with "
        "weights that depend on the task of the model, on its element and, "
        "through a router, on the charge and spin multiplicity of its frame "
        "(with `add_chg_spin_ebd`). Every branch of a multi-task model is a "
        "task, and a single-task model is one task. An empty section `{}` uses "
        "all of them with the defaults. Before freezing, `dp --pt-expt "
        "moe-merge` merges the experts into a model without MoE, or into one "
        "that keeps the weights of chosen elements."
    )

    doc_exclude_types = (
        "The excluded pairs of types which have no interaction with each other. "
        "For example, `[[0, 1]]` means no interaction between type 0 and type 1. "
        "When the SeZM descriptor is used inside a full SeZM model config, prefer "
        "the model-level `pair_exclude_types`; if both fields are provided, they "
        "must match."
    )
    doc_precision = f"The precision of the descriptor parameters, supported options are {list_to_doc(PRECISION_DICT.keys())}."
    doc_eps = "Small epsilon for numerical stability in division and normalization."
    doc_trainable = "If the parameters in the descriptor are trainable."
    doc_seed = "Random seed for parameter initialization."
    return [
        Argument("sel", [int, list[int], str], optional=True, default=256, doc=doc_sel),
        Argument(
            "rcut", [float, list[float]], optional=True, default=6.0, doc=doc_rcut
        ),
        Argument(
            "parity",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("jax", "pt_expt") + doc_parity,
        ),
        Argument(
            "env_exp",
            [int, list[int]],
            optional=True,
            default=[7, 5],
            doc=doc_env_exp,
        ),
        Argument("channels", int, optional=True, default=64, doc=doc_channels),
        Argument(
            "basis_type", str, optional=True, default="bessel", doc=doc_basis_type
        ),
        Argument("n_radial", int, optional=True, default=16, doc=doc_n_radial),
        Argument(
            "radial_mlp",
            list[int],
            optional=True,
            default=[0],
            doc=doc_radial_mlp,
        ),
        Argument(
            "edge_norm",
            [bool, list],
            optional=True,
            default=True,
            doc=doc_edge_norm,
        ),
        Argument(
            "density_floor",
            [float, None],
            optional=True,
            default=None,
            doc=supported_backends("jax", "pt_expt") + doc_density_floor,
        ),
        Argument(
            "use_env_seed",
            bool,
            optional=True,
            default=True,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_use_env_seed,
        ),
        Argument(
            "random_gamma",
            bool,
            optional=True,
            default=True,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_random_gamma,
        ),
        Argument(
            "edge_cartesian",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_edge_cartesian,
        ),
        Argument(
            "node_cartesian",
            [str, int],
            optional=True,
            default="none",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_node_cartesian,
        ),
        Argument("lmax", int, optional=True, default=3, doc=doc_lmax),
        Argument(
            "l_schedule", list[int], optional=True, default=None, doc=doc_l_schedule
        ),
        Argument(
            "mmax",
            [int, None],
            optional=True,
            default=1,
            doc=doc_mmax,
        ),
        Argument(
            "kmax",
            int,
            optional=True,
            default=1,
            extra_check=lambda x: x >= 0,
            extra_check_errmsg="must be >= 0",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_kmax,
        ),
        Argument(
            "m_schedule", list[int], optional=True, default=None, doc=doc_m_schedule
        ),
        Argument(
            "extra_node_l",
            int,
            optional=True,
            default=0,
            extra_check=lambda x: x >= 0,
            extra_check_errmsg="must be >= 0",
            doc=doc_extra_node_l,
        ),
        Argument("n_blocks", int, optional=True, default=3, doc=doc_n_blocks),
        Argument("so2_norm", bool, optional=True, default=False, doc=doc_so2_norm),
        Argument(
            "mixing_layers",
            [int, list[int]],
            optional=True,
            default=4,
            alias=["so2_layers"],
            doc=doc_mixing_layers,
        ),
        Argument(
            "so2_attn_res",
            str,
            optional=True,
            default="none",
            extra_check=lambda x: x in attn_res_modes,
            extra_check_errmsg="must be one of 'none', 'independent', or 'dependent'",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_so2_attn_res,
        ),
        Argument(
            "radial_so2_mode",
            str,
            optional=True,
            default="degree_channel",
            extra_check=lambda x: x in radial_so2_modes,
            extra_check_errmsg="must be one of 'none', 'degree', or 'degree_channel'",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_radial_so2_mode,
        ),
        Argument(
            "radial_so2_rank",
            int,
            optional=True,
            default=1,
            extra_check=lambda x: x >= 0,
            extra_check_errmsg="must be non-negative",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_radial_so2_rank,
        ),
        Argument("n_focus", int, optional=True, default=1, doc=doc_n_focus),
        Argument(
            "focus_dim",
            int,
            optional=True,
            default=0,
            extra_check=lambda x: x >= 0,
            extra_check_errmsg="must be >= 0",
            doc=doc_focus_dim,
        ),
        Argument("n_atten_head", int, optional=True, default=1, doc=doc_n_atten_head),
        Argument(
            "atten_f_mix",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_atten_f_mix,
        ),
        Argument(
            "atten_v_proj",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_atten_v_proj,
        ),
        Argument(
            "atten_o_proj",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_atten_o_proj,
        ),
        Argument(
            "ffn_neurons",
            int,
            optional=True,
            default=0,
            extra_check=lambda x: x >= 0,
            extra_check_errmsg="must be >= 0",
            doc=doc_ffn_neurons,
        ),
        Argument(
            "grid_mlp",
            [bool, list[bool]],
            optional=True,
            default=False,
            extra_check=lambda x: isinstance(x, bool) or len(x) == 3,
            extra_check_errmsg="must be a boolean or a list of three booleans: [node_wise, message_node, ffn]",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_grid_mlp,
        ),
        Argument(
            "grid_branch",
            [int, list[int]],
            optional=True,
            default=0,
            extra_check=lambda x: (
                (isinstance(x, int) and x >= 0)
                or (
                    isinstance(x, list)
                    and len(x) == 3
                    and all(isinstance(i, int) and i >= 0 for i in x)
                )
            ),
            extra_check_errmsg="must be a non-negative int or a list of three non-negative ints: [node_wise, message_node, ffn]",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_grid_branch,
        ),
        Argument(
            "ffn_blocks",
            int,
            optional=True,
            default=1,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_ffn_blocks,
        ),
        Argument(
            "sandwich_norm",
            list[bool],
            optional=True,
            default=[False, True, True, False],
            doc=supported_backends("pt", "jax", "pt_expt") + doc_sandwich_norm,
        ),
        Argument(
            "mlp_bias",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_mlp_bias,
        ),
        Argument(
            "layer_scale",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_layer_scale,
        ),
        Argument(
            "full_attn_res",
            str,
            optional=True,
            default="none",
            extra_check=lambda x: x in attn_res_modes,
            extra_check_errmsg="must be one of 'none', 'independent', or 'dependent'",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_full_attn_res,
        ),
        Argument(
            "block_attn_res",
            str,
            optional=True,
            default="none",
            extra_check=lambda x: x in attn_res_modes,
            extra_check_errmsg="must be one of 'none', 'independent', or 'dependent'",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_block_attn_res,
        ),
        Argument(
            "s2_activation",
            list[bool],
            optional=True,
            default=[False, True],
            extra_check=lambda x: len(x) == 2,
            extra_check_errmsg="must be a list of two booleans: [so2_activation, ffn_activation]",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_s2_activation,
        ),
        Argument(
            "ffn_so3_grid",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_ffn_so3_grid,
        ),
        Argument(
            "node_wise_s2",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_node_wise_s2,
        ),
        Argument(
            "node_wise_so3",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_node_wise_so3,
        ),
        Argument(
            "message_node_s2",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_message_node_s2,
        ),
        Argument(
            "message_node_so3",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_message_node_so3,
        ),
        Argument(
            "so3_readout",
            str,
            optional=True,
            default="none",
            extra_check=lambda x: x in ("none", "glu", "mlp"),
            extra_check_errmsg="must be one of 'none', 'glu', or 'mlp'",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_so3_readout,
        ),
        Argument(
            "readout_kmax",
            [int, None],
            optional=True,
            default=None,
            doc=supported_backends("jax", "pt_expt") + doc_readout_kmax,
        ),
        Argument(
            "readout_layers",
            int,
            optional=True,
            default=1,
            extra_check=lambda x: x >= 1,
            extra_check_errmsg="must be >= 1",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_readout_layers,
        ),
        Argument(
            "readout_norm",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("jax", "pt_expt") + doc_readout_norm,
        ),
        Argument(
            "lebedev_quadrature",
            [bool, list[bool]],
            optional=True,
            default=True,
            extra_check=lambda x: isinstance(x, bool) or len(x) == 2,
            extra_check_errmsg="must be a boolean or a list of two booleans: [so2_quadrature, ffn_quadrature]",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_lebedev_quadrature,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="silu",
            doc=doc_activation_function,
        ),
        Argument(
            "glu_activation",
            bool,
            optional=True,
            default=True,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_glu_activation,
        ),
        Argument(
            "use_amp",
            bool,
            optional=True,
            default=True,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_use_amp,
        ),
        Argument(
            "add_chg_spin_ebd",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_add_chg_spin_ebd,
        ),
        Argument(
            "default_chg_spin",
            list[float],
            optional=True,
            default=None,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_default_chg_spin,
        ),
        Argument(
            "exclude_types",
            list[list[int]],
            optional=True,
            default=[],
            doc=doc_exclude_types,
        ),
        Argument("precision", str, optional=True, default="float32", doc=doc_precision),
        Argument(
            "eps",
            float,
            optional=True,
            default=1e-7,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_eps,
        ),
        Argument("trainable", bool, optional=True, default=True, doc=doc_trainable),
        Argument("seed", [int, None], optional=True, default=None, doc=doc_seed),
        moe_argument(doc_moe),
    ]


@descrpt_args_plugin.register(
    "se_e3",
    alias=["se_at", "se_a_3be", "se_t"],
    doc=supported_backends("tf", "pt", "jax", "pt_expt", "tf2") + doc_se_e3,
)
def descrpt_se_t_args() -> list[Argument]:
    doc_sel = 'This parameter sets the number of selected neighbors for each type of atom. It can be:\n\n\
    - `list[int]`. The length of the list should be the same as the number of atom types in the system. `sel[i]` gives the selected number of type-i neighbors. `sel[i]` is recommended to be larger than the maximally possible number of type-i neighbors in the cut-off radius. It is noted that the total sel value must be less than 4096 in a GPU environment.\n\n\
    - `str`. Can be "auto:factor" or "auto". "factor" is a float number larger than 1. This option will automatically determine the `sel`. In detail it counts the maximal number of neighbors within the cutoff radius for each type of neighbor, then multiply the maximum by the "factor". Finally, the number is rounded up to a multiple of 4. The option "auto" is equivalent to "auto:1.1".'
    doc_rcut = "The cut-off radius."
    doc_rcut_smth = "Where to start smoothing. For example the 1/r term is smoothed from `rcut` to `rcut_smth`"
    doc_neuron = "Number of neurons in each hidden layer of the embedding net. When two layers are of the same size or one layer is twice as large as the previous layer, a skip connection is built."
    doc_activation_function = f'The activation function in the embedding net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Note that "gelu" denotes the custom operator version, and "gelu_tf" denotes the TF standard version. If you set "None" or "none" here, no activation function will be used.'
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection'
    doc_precision = f"The precision of the embedding net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_trainable = "Whether the parameters in the embedding net are trainable"
    doc_seed = "Random seed for parameter initialization"
    doc_set_davg_zero = "Set the normalization average to zero. This option should be set when `atom_ener` in the energy fitting is used"
    doc_exclude_types = "The excluded pairs of types which have no interaction with each other. For example, `[[0, 1]]` means no interaction between type 0 and type 1."
    doc_env_protection = "Protection parameter to prevent division by zero errors during environment matrix calculations. For example, when using paddings, there may be zero distances of neighbors, which may make division by zero error during environment matrix calculations without protection."

    return [
        Argument("sel", [list[int], str], optional=True, default="auto", doc=doc_sel),
        Argument("rcut", float, optional=True, default=6.0, doc=doc_rcut),
        Argument("rcut_smth", float, optional=True, default=0.5, doc=doc_rcut_smth),
        Argument(
            "neuron", list[int], optional=True, default=[10, 20, 40], doc=doc_neuron
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument("resnet_dt", bool, optional=True, default=False, doc=doc_resnet_dt),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("trainable", bool, optional=True, default=True, doc=doc_trainable),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
        Argument(
            "set_davg_zero", bool, optional=True, default=False, doc=doc_set_davg_zero
        ),
        Argument(
            "exclude_types",
            list[list[int]],
            optional=True,
            default=[],
            doc=doc_exclude_types,
        ),
        Argument(
            "env_protection",
            float,
            optional=True,
            default=0.0,
            doc=supported_backends("pt", "jax", "pt_expt", "tf2") + doc_env_protection,
        ),
    ]


@descrpt_args_plugin.register(
    "se_a_tpe", alias=["se_a_ebd"], doc=supported_backends("tf") + doc_se_a_tpe
)
def descrpt_se_a_tpe_args() -> list[Argument]:
    doc_type_nchanl = "number of channels for type embedding"
    doc_type_nlayer = "number of hidden layers of type embedding net"
    doc_numb_aparam = "dimension of atomic parameter. if set to a value > 0, the atomic parameters are embedded."

    return [
        *descrpt_se_a_args(),
        Argument("type_nchanl", int, optional=True, default=4, doc=doc_type_nchanl),
        Argument("type_nlayer", int, optional=True, default=2, doc=doc_type_nlayer),
        Argument("numb_aparam", int, optional=True, default=0, doc=doc_numb_aparam),
    ]


@descrpt_args_plugin.register(
    "se_e2_r",
    alias=["se_r"],
    doc=supported_backends("tf", "pt", "jax", "pt_expt", "tf2") + doc_se_e2_r,
)
def descrpt_se_r_args() -> list[Argument]:
    doc_sel = 'This parameter sets the number of selected neighbors for each type of atom. It can be:\n\n\
    - `list[int]`. The length of the list should be the same as the number of atom types in the system. `sel[i]` gives the selected number of type-i neighbors. `sel[i]` is recommended to be larger than the maximally possible number of type-i neighbors in the cut-off radius. It is noted that the total sel value must be less than 4096 in a GPU environment.\n\n\
    - `str`. Can be "auto:factor" or "auto". "factor" is a float number larger than 1. This option will automatically determine the `sel`. In detail it counts the maximal number of neighbors within the cutoff radius for each type of neighbor, then multiply the maximum by the "factor". Finally, the number is rounded up to a multiple of 4. The option "auto" is equivalent to "auto:1.1".'
    doc_rcut = "The cut-off radius."
    doc_rcut_smth = "Where to start smoothing. For example the 1/r term is smoothed from `rcut` to `rcut_smth`"
    doc_neuron = "Number of neurons in each hidden layer of the embedding net. When two layers are of the same size or one layer is twice as large as the previous layer, a skip connection is built."
    doc_activation_function = f'The activation function in the embedding net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Note that "gelu" denotes the custom operator version, and "gelu_tf" denotes the TF standard version. If you set "None" or "none" here, no activation function will be used.'
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection'
    doc_type_one_side = r"If true, the embedding network parameters vary by types of neighbor atoms only, so there will be $N_\text{types}$ sets of embedding network parameters. Otherwise, the embedding network parameters vary by types of centric atoms and types of neighbor atoms, so there will be $N_\text{types}^2$ sets of embedding network parameters."
    doc_precision = f"The precision of the embedding net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_trainable = "Whether the parameters in the embedding net are trainable"
    doc_seed = "Random seed for parameter initialization"
    doc_exclude_types = "The excluded pairs of types which have no interaction with each other. For example, `[[0, 1]]` means no interaction between type 0 and type 1."
    doc_set_davg_zero = "Set the normalization average to zero. This option should be set when `atom_ener` in the energy fitting is used"
    doc_env_protection = "Protection parameter to prevent division by zero errors during environment matrix calculations. For example, when using paddings, there may be zero distances of neighbors, which may make division by zero error during environment matrix calculations without protection."

    return [
        Argument("sel", [list[int], str], optional=True, default="auto", doc=doc_sel),
        Argument("rcut", float, optional=True, default=6.0, doc=doc_rcut),
        Argument("rcut_smth", float, optional=True, default=0.5, doc=doc_rcut_smth),
        Argument(
            "neuron", list[int], optional=True, default=[10, 20, 40], doc=doc_neuron
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument("resnet_dt", bool, optional=True, default=False, doc=doc_resnet_dt),
        Argument(
            "type_one_side", bool, optional=True, default=False, doc=doc_type_one_side
        ),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("trainable", bool, optional=True, default=True, doc=doc_trainable),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
        Argument(
            "exclude_types",
            list[list[int]],
            optional=True,
            default=[],
            doc=doc_exclude_types,
        ),
        Argument(
            "set_davg_zero", bool, optional=True, default=False, doc=doc_set_davg_zero
        ),
        Argument(
            "env_protection",
            float,
            optional=True,
            default=0.0,
            doc=supported_backends("pt", "jax", "pt_expt", "tf2") + doc_env_protection,
        ),
    ]


@descrpt_args_plugin.register(
    "hybrid",
    doc=supported_backends("tf", "pt", "jax", "pt_expt", "tf2") + doc_hybrid,
)
def descrpt_hybrid_args() -> list[Argument]:
    doc_list = "A list of descriptor definitions"

    return [
        Argument(
            "list",
            list,
            optional=False,
            doc=doc_list,
            repeat=True,
            sub_fields=[],
            sub_variants=[descrpt_variant_type_args(exclude_hybrid=True)],
            fold_subdoc=True,
        )
    ]


def descrpt_se_atten_common_args() -> list[Argument]:
    doc_sel = 'This parameter sets the number of selected neighbors. Note that this parameter is a little different from that in other descriptors. Instead of separating each type of atoms, only the summation matters. And this number is highly related with the efficiency, thus one should not make it too large. Usually 200 or less is enough, far away from the GPU limitation 4096. It can be:\n\n\
    - `int`. The maximum number of neighbor atoms to be considered. We recommend it to be less than 200. \n\n\
    - `list[int]`. The length of the list should be the same as the number of atom types in the system. `sel[i]` gives the selected number of type-i neighbors. Only the summation of `sel[i]` matters, and it is recommended to be less than 200.\
    - `str`. Can be "auto:factor" or "auto". "factor" is a float number larger than 1. This option will automatically determine the `sel`. In detail it counts the maximal number of neighbors within the cutoff radius for each type of neighbor, then multiply the maximum by the "factor". Finally, the number is rounded up to a multiple of 4. The option "auto" is equivalent to "auto:1.1".'
    doc_rcut = "The cut-off radius."
    doc_rcut_smth = "Where to start smoothing. For example the 1/r term is smoothed from `rcut` to `rcut_smth`"
    doc_neuron = "Number of neurons in each hidden layer of the embedding net. When two layers are of the same size or one layer is twice as large as the previous layer, a skip connection is built."
    doc_axis_neuron = "Size of the submatrix of `G` (the embedding matrix) used to build the descriptor."
    doc_lmax = "Maximum angular degree of the aggregated moment basis. The PyTorch backend supports integer values from 1 through 4."
    doc_activation_function = f'The activation function in the embedding net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Note that "gelu" denotes the custom operator version, and "gelu_tf" denotes the TF standard version. If you set "None" or "none" here, no activation function will be used.'
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection'
    doc_type_one_side = r"If 'False', type embeddings of both neighbor and central atoms are considered. If 'True', only type embeddings of neighbor atoms are considered. Default is 'False'."
    doc_precision = f"The precision of the embedding net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_trainable = "Whether the parameters in the embedding net are trainable"
    doc_seed = "Random seed for parameter initialization"
    doc_exclude_types = "The excluded pairs of types which have no interaction with each other. For example, `[[0, 1]]` means no interaction between type 0 and type 1."
    doc_env_protection = "Protection parameter to prevent division by zero errors during environment matrix calculations. For example, when using paddings, there may be zero distances of neighbors, which may make division by zero error during environment matrix calculations without protection."
    doc_attn = "The length of hidden vectors in attention layers"
    doc_attn_layer = "The number of attention layers. Note that model compression of `se_atten` works for any attn_layer value (for pytorch backend only, for other backends, attn_layer=0 is still needed to compress) when tebd_input_mode=='strip'. When attn_layer!=0, only type embedding is compressed, geometric parts are not compressed."
    doc_attn_dotr = "Whether to do dot product with the normalized relative coordinates"
    doc_attn_mask = "Whether to mask the diagonal in the attention matrix"

    return [
        Argument(
            "sel", [int, list[int], str], optional=True, default="auto", doc=doc_sel
        ),
        Argument("rcut", float, optional=True, default=6.0, doc=doc_rcut),
        Argument("rcut_smth", float, optional=True, default=0.5, doc=doc_rcut_smth),
        Argument(
            "neuron", list[int], optional=True, default=[10, 20, 40], doc=doc_neuron
        ),
        Argument(
            "axis_neuron",
            int,
            optional=True,
            default=4,
            alias=["n_axis_neuron"],
            doc=doc_axis_neuron,
        ),
        Argument(
            "lmax",
            int,
            optional=True,
            doc=supported_backends("pt") + doc_lmax,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument("resnet_dt", bool, optional=True, default=False, doc=doc_resnet_dt),
        Argument(
            "type_one_side", bool, optional=True, default=False, doc=doc_type_one_side
        ),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("trainable", bool, optional=True, default=True, doc=doc_trainable),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
        Argument(
            "exclude_types",
            list[list[int]],
            optional=True,
            default=[],
            doc=doc_exclude_types,
        ),
        Argument(
            "env_protection",
            float,
            optional=True,
            default=0.0,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_env_protection,
        ),
        Argument("attn", int, optional=True, default=128, doc=doc_attn),
        Argument("attn_layer", int, optional=True, default=2, doc=doc_attn_layer),
        Argument("attn_dotr", bool, optional=True, default=True, doc=doc_attn_dotr),
        Argument("attn_mask", bool, optional=True, default=False, doc=doc_attn_mask),
    ]


@descrpt_args_plugin.register(
    "se_atten",
    alias=["dpa1"],
    doc=supported_backends("tf", "pt", "jax", "pd", "pt_expt", "tf2") + doc_se_atten,
)
def descrpt_se_atten_args() -> list[Argument]:
    doc_smooth_type_embedding = f"Whether to use smooth process in attention weights calculation. {supported_backends('tf')}When using stripped type embedding, whether to dot smooth factor on the network output of type embedding to keep the network smooth, instead of setting `set_davg_zero` to be True."
    doc_set_davg_zero = "Set the normalization average to zero. This option should be set when `se_atten` descriptor or `atom_ener` in the energy fitting is used"
    doc_trainable_ln = (
        "Whether to use trainable shift and scale weights in layer normalization."
    )
    doc_ln_eps = "The epsilon value for layer normalization. The default value for TensorFlow is set to 1e-3 to keep consistent with keras while set to 1e-5 in PyTorch and DP implementation."
    doc_tebd_dim = "Dimension of the atom-type embedding (`tebd`)."
    doc_use_econf_tebd = r"Whether to use electronic configuration type embedding. For TensorFlow backend, please set `use_econf_tebd` in `type_embedding` block instead."
    doc_use_tebd_bias = "Whether to use a bias term in the type-embedding layer."
    doc_temperature = "The scaling factor of normalization in calculations of attention weights, which is used to scale the matmul(Q, K)."
    doc_scaling_factor = (
        "The scaling factor of normalization in calculations of attention weights, which is used to scale the matmul(Q, K). "
        "If `temperature` is None, the scaling of attention weights is (N_hidden_dim * scaling_factor)**0.5. "
        "Else, the scaling of attention weights is set to `temperature`."
    )
    doc_normalize = (
        "Whether to normalize the hidden vectors during attention calculation."
    )
    doc_concat_output_tebd = (
        "Whether to concatenate the type embedding to the descriptor output."
    )
    doc_tebd_input_mode = (
        "How the atom-type embedding (`tebd`) is fed into the descriptor. Supported modes are ['concat', 'strip'].\n\n"
        "- 'concat': Concatenate the type embedding with the smoothed radial information as the combined input to the embedding network. "
        "When `type_one_side` is False, the input is `input_ij = concat([r_ij, tebd_j, tebd_i])`. When `type_one_side` is True, the input is `input_ij = concat([r_ij, tebd_j])`. "
        "The output is `out_ij = embedding(input_ij)` for the pair-wise representation of atom i with neighbor j.\n"
        "- 'strip': Use a separate embedding network for the type embedding and combine its output with the radial embedding-network output. "
        f"When `type_one_side` is False, the input is `input_t = concat([tebd_j, tebd_i])`. {supported_backends('pt', 'jax', 'pd', 'pt_expt', 'tf2')}When `type_one_side` is True, the input is `input_t = tebd_j`. "
        "The output is `out_ij = embedding_t(input_t) * embedding_s(r_ij) + embedding_s(r_ij)` for the pair-wise representation of atom i with neighbor j."
    )
    doc_stripped_type_embedding = (
        "(Deprecated, kept only for compatibility.) Whether to strip the type embedding into a separate embedding network. "
        "Setting this parameter to `True` is equivalent to setting `tebd_input_mode` to 'strip'. "
        "Setting it to `False` is equivalent to setting `tebd_input_mode` to 'concat'."
        "The default value is `None`, which means the `tebd_input_mode` setting will be used instead."
    )

    return [
        *descrpt_se_atten_common_args(),
        Argument(
            "stripped_type_embedding",
            bool,
            optional=True,
            default=None,
            doc=doc_stripped_type_embedding,
        ),
        Argument(
            "smooth_type_embedding",
            bool,
            optional=True,
            default=False,
            alias=["smooth_type_embdding"],
            doc=doc_smooth_type_embedding,
        ),
        Argument(
            "set_davg_zero", bool, optional=True, default=True, doc=doc_set_davg_zero
        ),
        Argument(
            "trainable_ln", bool, optional=True, default=True, doc=doc_trainable_ln
        ),
        Argument("ln_eps", float, optional=True, default=None, doc=doc_ln_eps),
        # pt only
        Argument(
            "tebd_dim",
            int,
            optional=True,
            default=8,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2") + doc_tebd_dim,
        ),
        Argument(
            "use_econf_tebd",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_use_econf_tebd,
        ),
        Argument(
            "use_tebd_bias",
            bool,
            optional=True,
            default=False,
            doc=doc_use_tebd_bias,
        ),
        Argument(
            "tebd_input_mode",
            str,
            optional=True,
            default="concat",
            doc=doc_tebd_input_mode,
        ),
        Argument(
            "scaling_factor",
            float,
            optional=True,
            default=1.0,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_scaling_factor,
        ),
        Argument(
            "normalize",
            bool,
            optional=True,
            default=True,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2") + doc_normalize,
        ),
        Argument(
            "temperature",
            float,
            optional=True,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_temperature,
        ),
        Argument(
            "concat_output_tebd",
            bool,
            optional=True,
            default=True,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_concat_output_tebd,
        ),
    ]


@descrpt_args_plugin.register(
    "se_e3_tebd", doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
)
def descrpt_se_e3_tebd_args() -> list[Argument]:
    doc_sel = 'This parameter sets the number of selected neighbors. Note that this parameter is a little different from that in other descriptors. Instead of separating each type of atoms, only the summation matters. And this number is highly related with the efficiency, thus one should not make it too large. Usually 200 or less is enough, far away from the GPU limitation 4096. It can be:\n\n\
    - `int`. The maximum number of neighbor atoms to be considered. We recommend it to be less than 200. \n\n\
    - `list[int]`. The length of the list should be the same as the number of atom types in the system. `sel[i]` gives the selected number of type-i neighbors. Only the summation of `sel[i]` matters, and it is recommended to be less than 200.\
    - `str`. Can be "auto:factor" or "auto". "factor" is a float number larger than 1. This option will automatically determine the `sel`. In detail it counts the maximal number of neighbors within the cutoff radius for each type of neighbor, then multiply the maximum by the "factor". Finally, the number is rounded up to a multiple of 4. The option "auto" is equivalent to "auto:1.1".'
    doc_rcut = "The cut-off radius."
    doc_rcut_smth = "Where to start smoothing. For example the 1/r term is smoothed from `rcut` to `rcut_smth`"
    doc_neuron = "Number of neurons in each hidden layer of the embedding net. When two layers are of the same size or one layer is twice as large as the previous layer, a skip connection is built."
    doc_activation_function = f'The activation function in the embedding net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Note that "gelu" denotes the custom operator version, and "gelu_tf" denotes the TF standard version. If you set "None" or "none" here, no activation function will be used.'
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection'
    doc_precision = f"The precision of the embedding net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_trainable = "Whether the parameters in the embedding net are trainable"
    doc_seed = "Random seed for parameter initialization"
    doc_exclude_types = "The excluded pairs of types which have no interaction with each other. For example, `[[0, 1]]` means no interaction between type 0 and type 1."
    doc_env_protection = "Protection parameter to prevent division by zero errors during environment matrix calculations. For example, when using paddings, there may be zero distances of neighbors, which may make division by zero error during environment matrix calculations without protection."
    doc_smooth = "Whether to use smooth process in calculation when using stripped type embedding. Whether to dot smooth factor (both neighbors j and k) on the network output (out_jk) of type embedding to keep the network smooth, instead of setting `set_davg_zero` to be True."
    doc_set_davg_zero = "Set the normalization average to zero. This option should be set when `atom_ener` in the energy fitting is used"
    doc_tebd_dim = "Dimension of the atom-type embedding (`tebd`)."
    doc_use_econf_tebd = r"Whether to use electronic configuration type embedding."
    doc_concat_output_tebd = (
        "Whether to concatenate the type embedding to the descriptor output."
    )
    doc_tebd_input_mode = (
        "How the atom-type embedding (`tebd`) is fed into the descriptor. Supported modes are ['concat', 'strip'].\n\n"
        "- 'concat': Concatenate the type embedding with the smoothed angular information as the combined input to the embedding network. "
        "The input is `input_jk = concat([angle_jk, tebd_j, tebd_k])`. "
        "The output is `out_jk = embedding(input_jk)` for the three-body representation of atom i with neighbors j and k.\n"
        "- 'strip': Use a separate embedding network for the type embedding and combine its output with the angular embedding-network output. "
        "The input is `input_t = concat([tebd_j, tebd_k])`. "
        "The output is `out_jk = embedding_t(input_t) * embedding_s(angle_jk) + embedding_s(angle_jk)` for the three-body representation of atom i with neighbors j and k."
    )

    return [
        Argument(
            "sel", [int, list[int], str], optional=True, default="auto", doc=doc_sel
        ),
        Argument("rcut", float, optional=True, default=6.0, doc=doc_rcut),
        Argument("rcut_smth", float, optional=True, default=0.5, doc=doc_rcut_smth),
        Argument(
            "neuron", list[int], optional=True, default=[10, 20, 40], doc=doc_neuron
        ),
        Argument(
            "tebd_dim",
            int,
            optional=True,
            default=8,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2") + doc_tebd_dim,
        ),
        Argument(
            "tebd_input_mode",
            str,
            optional=True,
            default="concat",
            doc=doc_tebd_input_mode,
        ),
        Argument("resnet_dt", bool, optional=True, default=False, doc=doc_resnet_dt),
        Argument(
            "set_davg_zero", bool, optional=True, default=True, doc=doc_set_davg_zero
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument(
            "env_protection",
            float,
            optional=True,
            default=0.0,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_env_protection,
        ),
        Argument(
            "smooth",
            bool,
            optional=True,
            default=True,
            doc=doc_smooth,
        ),
        Argument(
            "exclude_types",
            list[list[int]],
            optional=True,
            default=[],
            doc=doc_exclude_types,
        ),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("trainable", bool, optional=True, default=True, doc=doc_trainable),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
        Argument(
            "concat_output_tebd",
            bool,
            optional=True,
            default=True,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_concat_output_tebd,
        ),
        Argument(
            "use_econf_tebd",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_use_econf_tebd,
        ),
        Argument(
            "use_tebd_bias",
            bool,
            optional=True,
            default=True,
        ),
    ]


@descrpt_args_plugin.register(
    "se_atten_v2",
    doc=supported_backends("tf", "pt", "jax", "pd", "pt_expt", "tf2") + doc_se_atten_v2,
)
def descrpt_se_atten_v2_args() -> list[Argument]:
    doc_set_davg_zero = "Set the normalization average to zero. This option should be set when `se_atten` descriptor or `atom_ener` in the energy fitting is used"
    doc_trainable_ln = (
        "Whether to use trainable shift and scale weights in layer normalization."
    )
    doc_ln_eps = "The epsilon value for layer normalization. The default value for TensorFlow is set to 1e-3 to keep consistent with keras while set to 1e-5 in PyTorch and DP implementation."
    doc_tebd_dim = "Dimension of the atom-type embedding (`tebd`)."
    doc_use_econf_tebd = r"Whether to use electronic configuration type embedding. For TensorFlow backend, please set `use_econf_tebd` in `type_embedding` block instead."
    doc_use_tebd_bias = "Whether to use a bias term in the type-embedding layer."
    doc_temperature = "The scaling factor of normalization in calculations of attention weights, which is used to scale the matmul(Q, K)."
    doc_scaling_factor = (
        "The scaling factor of normalization in calculations of attention weights, which is used to scale the matmul(Q, K). "
        "If `temperature` is None, the scaling of attention weights is (N_hidden_dim * scaling_factor)**0.5. "
        "Else, the scaling of attention weights is set to `temperature`."
    )
    doc_normalize = (
        "Whether to normalize the hidden vectors during attention calculation."
    )
    doc_concat_output_tebd = (
        "Whether to concatenate the type embedding to the descriptor output."
    )

    return [
        *descrpt_se_atten_common_args(),
        Argument(
            "set_davg_zero", bool, optional=True, default=False, doc=doc_set_davg_zero
        ),
        Argument(
            "trainable_ln", bool, optional=True, default=True, doc=doc_trainable_ln
        ),
        Argument("ln_eps", float, optional=True, default=None, doc=doc_ln_eps),
        # pt only
        Argument(
            "tebd_dim",
            int,
            optional=True,
            default=8,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2") + doc_tebd_dim,
        ),
        Argument(
            "use_econf_tebd",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_use_econf_tebd,
        ),
        Argument(
            "use_tebd_bias",
            bool,
            optional=True,
            default=False,
            doc=doc_use_tebd_bias,
        ),
        Argument(
            "scaling_factor",
            float,
            optional=True,
            default=1.0,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_scaling_factor,
        ),
        Argument(
            "normalize",
            bool,
            optional=True,
            default=True,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2") + doc_normalize,
        ),
        Argument(
            "temperature",
            float,
            optional=True,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_temperature,
        ),
        Argument(
            "concat_output_tebd",
            bool,
            optional=True,
            default=True,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_concat_output_tebd,
        ),
    ]


@descrpt_args_plugin.register(
    "dpa2", doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
)
def descrpt_dpa2_args() -> list[Argument]:
    # repinit args
    doc_repinit = "Arguments for the `repinit` block, which builds the initial atom-wise representations before `repformer`."
    # repformer args
    doc_repformer = "Arguments for the `repformer` block, which refines the representations produced by `repinit`."
    # descriptor args
    doc_concat_output_tebd = (
        "Whether to concatenate the type embedding to the descriptor output."
    )
    doc_precision = f"The precision of the embedding net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_smooth = (
        "Whether to use smoothness in processes such as attention weights calculation."
    )
    doc_exclude_types = "The excluded pairs of types which have no interaction with each other. For example, `[[0, 1]]` means no interaction between type 0 and type 1."
    doc_env_protection = "Protection parameter to prevent division by zero errors during environment matrix calculations. For example, when using paddings, there may be zero distances of neighbors, which may make division by zero error during environment matrix calculations without protection."
    doc_trainable = "Whether the parameters in the embedding net are trainable."
    doc_seed = "Random seed for parameter initialization."
    doc_add_tebd_to_repinit_out = "Whether to add the type embedding to the output of `repinit` before passing it to `repformer`."
    doc_use_econf_tebd = (
        "Whether to use an electronic-configuration-based type embedding."
    )
    doc_use_tebd_bias = "Whether to use a bias term in the type-embedding layer."
    return [
        # repinit args
        Argument("repinit", dict, dpa2_repinit_args(), doc=doc_repinit),
        # repformer args
        Argument("repformer", dict, dpa2_repformer_args(), doc=doc_repformer),
        # descriptor args
        Argument(
            "concat_output_tebd",
            bool,
            optional=True,
            default=True,
            doc=doc_concat_output_tebd,
        ),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("smooth", bool, optional=True, default=True, doc=doc_smooth),
        Argument(
            "exclude_types",
            list[list[int]],
            optional=True,
            default=[],
            doc=doc_exclude_types,
        ),
        Argument(
            "env_protection",
            float,
            optional=True,
            default=0.0,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_env_protection,
        ),
        Argument("trainable", bool, optional=True, default=True, doc=doc_trainable),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
        Argument(
            "add_tebd_to_repinit_out",
            bool,
            optional=True,
            default=False,
            alias=["repformer_add_type_ebd_to_seq"],
            doc=doc_add_tebd_to_repinit_out,
        ),
        Argument(
            "use_econf_tebd",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_use_econf_tebd,
        ),
        Argument(
            "use_tebd_bias",
            bool,
            optional=True,
            default=False,
            doc=doc_use_tebd_bias,
        ),
    ]


# repinit for dpa2
def dpa2_repinit_args() -> list[Argument]:
    # repinit args
    doc_rcut = "The cut-off radius."
    doc_rcut_smth = "Where to start smoothing. For example the 1/r term is smoothed from `rcut` to `rcut_smth`."
    doc_nsel = 'Maximally possible number of selected neighbors. It can be:\n\n\
    - `int`. The maximum number of neighbor atoms to be considered. We recommend it to be less than 200. \n\n\
    - `str`. Can be "auto:factor" or "auto". "factor" is a float number larger than 1. This option will automatically determine the `sel`. In detail it counts the maximal number of neighbors within the cutoff radius for each type of neighbor, then multiply the maximum by the "factor". Finally, the number is rounded up to a multiple of 4. The option "auto" is equivalent to "auto:1.1".'
    doc_neuron = (
        "Number of neurons in each hidden layer of the embedding net."
        "When two layers are of the same size or one layer is twice as large as the previous layer, "
        "a skip connection is built."
    )
    doc_axis_neuron = "Size of the submatrix of `G` (the embedding matrix) used to build the descriptor."
    doc_tebd_dim = "Dimension of the atom-type embedding (`tebd`)."
    doc_tebd_input_mode = (
        "How the atom-type embedding (`tebd`) is fed into the descriptor. Supported modes are ['concat', 'strip'].\n\n"
        "- 'concat': Concatenate the type embedding with the smoothed radial information as the combined input to the embedding network. "
        "When `type_one_side` is False, the input is `input_ij = concat([r_ij, tebd_j, tebd_i])`. When `type_one_side` is True, the input is `input_ij = concat([r_ij, tebd_j])`. "
        "The output is `out_ij = embedding(input_ij)` for the pair-wise representation of atom i with neighbor j.\n"
        "- 'strip': Use a separate embedding network for the type embedding and combine its output with the radial embedding-network output. "
        f"When `type_one_side` is False, the input is `input_t = concat([tebd_j, tebd_i])`. {supported_backends('pt', 'jax', 'pd', 'pt_expt', 'tf2')}When `type_one_side` is True, the input is `input_t = tebd_j`. "
        "The output is `out_ij = embedding_t(input_t) * embedding_s(r_ij) + embedding_s(r_ij)` for the pair-wise representation of atom i with neighbor j."
    )
    doc_set_davg_zero = "Set the normalization average to zero. This option should be set when `atom_ener` in the energy fitting is used."
    doc_activation_function = f"The activation function in the embedding net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())}."
    doc_type_one_side = r"If true, the embedding network parameters vary by types of neighbor atoms only, so there will be $N_\text{types}$ sets of embedding network parameters. Otherwise, the embedding network parameters vary by types of centric atoms and types of neighbor atoms, so there will be $N_\text{types}^2$ sets of embedding network parameters."
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection.'
    doc_use_three_body = "Whether to concatenate an additional three-body representation to the `repinit` output descriptor."
    doc_three_body_neuron = (
        "Number of neurons in each hidden layer of the three-body embedding net."
        "When two layers are of the same size or one layer is twice as large as the previous layer, "
        "a skip connection is built."
    )
    doc_three_body_sel = 'Maximally possible number of selected neighbors in the three-body representation. It can be:\n\n\
    - `int`. The maximum number of neighbor atoms to be considered. We recommend it to be less than 200. \n\n\
    - `str`. Can be "auto:factor" or "auto". "factor" is a float number larger than 1. This option will automatically determine the `sel`. In detail it counts the maximal number of neighbors within the cutoff radius for each type of neighbor, then multiply the maximum by the "factor". Finally, the number is rounded up to a multiple of 4. The option "auto" is equivalent to "auto:1.1".'
    doc_three_body_rcut = "The cut-off radius in the three-body representation."
    doc_three_body_rcut_smth = "Where to start smoothing in the three-body representation. For example the 1/r term is smoothed from `three_body_rcut` to `three_body_rcut_smth`."

    return [
        # repinit args
        Argument("rcut", float, doc=doc_rcut),
        Argument("rcut_smth", float, doc=doc_rcut_smth),
        Argument("nsel", [int, str], doc=doc_nsel),
        Argument(
            "neuron",
            list,
            optional=True,
            default=[25, 50, 100],
            doc=doc_neuron,
        ),
        Argument(
            "axis_neuron",
            int,
            optional=True,
            default=16,
            doc=doc_axis_neuron,
        ),
        Argument(
            "tebd_dim",
            int,
            optional=True,
            default=8,
            doc=doc_tebd_dim,
        ),
        Argument(
            "tebd_input_mode",
            str,
            optional=True,
            default="concat",
            doc=doc_tebd_input_mode,
        ),
        Argument(
            "set_davg_zero",
            bool,
            optional=True,
            default=True,
            doc=doc_set_davg_zero,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument(
            "type_one_side",
            bool,
            optional=True,
            default=False,
            doc=doc_type_one_side,
        ),
        Argument(
            "resnet_dt",
            bool,
            optional=True,
            default=False,
            doc=doc_resnet_dt,
        ),
        Argument(
            "use_three_body",
            bool,
            optional=True,
            default=False,
            doc=doc_use_three_body,
        ),
        Argument(
            "three_body_neuron",
            list,
            optional=True,
            default=[2, 4, 8],
            doc=doc_three_body_neuron,
        ),
        Argument(
            "three_body_rcut",
            float,
            optional=True,
            default=4.0,
            doc=doc_three_body_rcut,
        ),
        Argument(
            "three_body_rcut_smth",
            float,
            optional=True,
            default=0.5,
            doc=doc_three_body_rcut_smth,
        ),
        Argument(
            "three_body_sel",
            [int, str],
            optional=True,
            default=40,
            doc=doc_three_body_sel,
        ),
    ]


# repformer for dpa2
def dpa2_repformer_args() -> list[Argument]:
    # repformer args
    doc_rcut = "The cut-off radius."
    doc_rcut_smth = "Where to start smoothing. For example the 1/r term is smoothed from `rcut` to `rcut_smth`."
    doc_nsel = 'Maximally possible number of selected neighbors. It can be:\n\n\
    - `int`. The maximum number of neighbor atoms to be considered. We recommend it to be less than 200. \n\n\
    - `str`. Can be "auto:factor" or "auto". "factor" is a float number larger than 1. This option will automatically determine the `sel`. In detail it counts the maximal number of neighbors within the cutoff radius for each type of neighbor, then multiply the maximum by the "factor". Finally, the number is rounded up to a multiple of 4. The option "auto" is equivalent to "auto:1.1".'
    doc_nlayers = "Number of `repformer` layers."
    doc_g1_dim = "Dimension of the `g1` representation, i.e., the rotationally invariant single-atom representation."
    doc_g2_dim = "Dimension of the `g2` representation, i.e., the rotationally invariant pair-atom representation."
    doc_axis_neuron = "Size of the submatrix used in the symmetrization operations."
    doc_direct_dist = "Whether to use the direct distance as input to the embedding net when building `g2`, instead of the smoothed `1/r`."
    doc_update_g1_has_conv = (
        "Whether to include the convolution term when updating `g1`."
    )
    doc_update_g1_has_drrd = "Whether to include the `drrd` term when updating `g1`."
    doc_update_g1_has_grrg = "Whether to include the `grrg` term when updating `g1`."
    doc_update_g1_has_attn = (
        "Whether to include localized self-attention when updating `g1`."
    )
    doc_update_g2_has_g1g1 = "Whether to include the `g1 x g1` term when updating `g2`."
    doc_update_g2_has_attn = (
        "Whether to include gated self-attention when updating `g2`."
    )
    doc_use_sqrt_nnei = "Whether to normalize `symmetrization_op` by the square root of the number of neighbors instead of by the number of neighbors itself."
    doc_g1_out_conv = "Whether to keep the convolutional update of `g1` as a separate branch outside the concatenated MLP update."
    doc_g1_out_mlp = "Whether to keep the self-MLP update of `g1` as a separate branch outside the concatenated MLP update."
    doc_update_h2 = "Whether to update the `h2` representation, i.e., the rotationally equivariant pair representation."
    doc_attn1_hidden = (
        "Hidden dimension of the localized self-attention used to update `g1`."
    )
    doc_attn1_nhead = (
        "Number of heads in the localized self-attention used to update `g1`."
    )
    doc_attn2_hidden = (
        "Hidden dimension of the gated self-attention used to update `g2`."
    )
    doc_attn2_nhead = "Number of heads in the gated self-attention used to update `g2`."
    doc_attn2_has_gate = (
        "Whether to use gating in the gated self-attention used to update `g2`."
    )
    doc_activation_function = f"The activation function in the embedding net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())}."
    doc_update_style = (
        "Style to update a representation. "
        "Supported options are: "
        "-'res_avg': Updates a rep `u` with: u = 1/\\sqrt{n+1} (u + u_1 + u_2 + ... + u_n) "
        "-'res_incr': Updates a rep `u` with: u = u + 1/\\sqrt{n} (u_1 + u_2 + ... + u_n)"
        "-'res_residual': Updates a rep `u` with: u = u + (r1*u_1 + r2*u_2 + ... + r3*u_n) "
        "where `r1`, `r2` ... `r3` are residual weights defined by `update_residual` "
        "and `update_residual_init`."
    )
    doc_update_residual = (
        "When update using residual mode, the initial std of residual vector weights."
    )
    doc_update_residual_init = "When update using residual mode, the initialization mode of residual vector weights.Supported modes are: ['norm', 'const']."
    doc_set_davg_zero = "Set the normalization average to zero. This option should be set when `atom_ener` in the energy fitting is used."
    doc_trainable_ln = (
        "Whether to use trainable shift and scale weights in layer normalization."
    )
    doc_ln_eps = "The epsilon value for layer normalization. The default value for TensorFlow is set to 1e-3 to keep consistent with keras while set to 1e-5 in PyTorch and DP implementation."

    return [
        # repformer args
        Argument("rcut", float, doc=doc_rcut),
        Argument("rcut_smth", float, doc=doc_rcut_smth),
        Argument("nsel", [int, str], doc=doc_nsel),
        Argument(
            "nlayers",
            int,
            optional=True,
            default=3,
            doc=doc_nlayers,
        ),
        Argument(
            "g1_dim",
            int,
            optional=True,
            default=128,
            doc=doc_g1_dim,
        ),
        Argument("g2_dim", int, optional=True, default=16, doc=doc_g2_dim),
        Argument(
            "axis_neuron",
            int,
            optional=True,
            default=4,
            doc=doc_axis_neuron,
        ),
        Argument(
            "direct_dist",
            bool,
            optional=True,
            default=False,
            doc=doc_direct_dist,
        ),
        Argument(
            "update_g1_has_conv",
            bool,
            optional=True,
            default=True,
            doc=doc_update_g1_has_conv,
        ),
        Argument(
            "update_g1_has_drrd",
            bool,
            optional=True,
            default=True,
            doc=doc_update_g1_has_drrd,
        ),
        Argument(
            "update_g1_has_grrg",
            bool,
            optional=True,
            default=True,
            doc=doc_update_g1_has_grrg,
        ),
        Argument(
            "update_g1_has_attn",
            bool,
            optional=True,
            default=True,
            doc=doc_update_g1_has_attn,
        ),
        Argument(
            "update_g2_has_g1g1",
            bool,
            optional=True,
            default=True,
            doc=doc_update_g2_has_g1g1,
        ),
        Argument(
            "update_g2_has_attn",
            bool,
            optional=True,
            default=True,
            doc=doc_update_g2_has_attn,
        ),
        Argument(
            "use_sqrt_nnei",
            bool,
            optional=True,
            default=True,
            doc=doc_use_sqrt_nnei,
        ),
        Argument(
            "g1_out_conv",
            bool,
            optional=True,
            default=True,
            doc=doc_g1_out_conv,
        ),
        Argument(
            "g1_out_mlp",
            bool,
            optional=True,
            default=True,
            doc=doc_g1_out_mlp,
        ),
        Argument(
            "update_h2",
            bool,
            optional=True,
            default=False,
            doc=doc_update_h2,
        ),
        Argument(
            "attn1_hidden",
            int,
            optional=True,
            default=64,
            doc=doc_attn1_hidden,
        ),
        Argument(
            "attn1_nhead",
            int,
            optional=True,
            default=4,
            doc=doc_attn1_nhead,
        ),
        Argument(
            "attn2_hidden",
            int,
            optional=True,
            default=16,
            doc=doc_attn2_hidden,
        ),
        Argument(
            "attn2_nhead",
            int,
            optional=True,
            default=4,
            doc=doc_attn2_nhead,
        ),
        Argument(
            "attn2_has_gate",
            bool,
            optional=True,
            default=False,
            doc=doc_attn2_has_gate,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument(
            "update_style",
            str,
            optional=True,
            default="res_avg",
            doc=doc_update_style,
        ),
        Argument(
            "update_residual",
            float,
            optional=True,
            default=0.001,
            doc=doc_update_residual,
        ),
        Argument(
            "update_residual_init",
            str,
            optional=True,
            default="norm",
            doc=doc_update_residual_init,
        ),
        Argument(
            "set_davg_zero",
            bool,
            optional=True,
            default=True,
            doc=doc_set_davg_zero,
        ),
        Argument(
            "trainable_ln",
            bool,
            optional=True,
            default=True,
            doc=doc_trainable_ln,
        ),
        Argument(
            "ln_eps",
            float,
            optional=True,
            default=None,
            doc=doc_ln_eps,
        ),
    ]


@descrpt_args_plugin.register(
    "dpa3", doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
)
def descrpt_dpa3_args() -> list[Argument]:
    # repflow args
    doc_repflow = "Arguments for the `repflow` block, which updates node, edge, and angle representations in DPA3."
    # descriptor args
    doc_concat_output_tebd = (
        "Whether to concatenate the type embedding to the descriptor output."
    )
    doc_add_chg_spin_ebd = (
        "Whether to add charge and spin embedding to the descriptor. "
        "When enabled, the dedicated `charge_spin` input (shape [nframes, 2], "
        "[charge, spin]) is embedded and added to the type embedding. "
        "When `charge_spin` is missing in the input data, `default_chg_spin` "
        "is used as a fallback if provided."
    )
    doc_default_chg_spin = (
        "Default charge and spin values used as fallback when `charge_spin` "
        "is not provided in the input data. Must be a list of length 2 "
        "[charge, spin]. Only used when `add_chg_spin_ebd` is True."
    )
    doc_activation_function = f"The activation function in the embedding net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())}."
    doc_precision = f"The precision of the embedding net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_exclude_types = "The excluded pairs of types which have no interaction with each other. For example, `[[0, 1]]` means no interaction between type 0 and type 1."
    doc_env_protection = "Protection parameter to prevent division by zero errors during environment matrix calculations. For example, when using paddings, there may be zero distances of neighbors, which may make division by zero error during environment matrix calculations without protection."
    doc_trainable = "Whether the parameters in the embedding net are trainable."
    doc_seed = "Random seed for parameter initialization."
    doc_use_econf_tebd = (
        "Whether to use an electronic-configuration-based type embedding."
    )
    doc_use_tebd_bias = "Whether to use a bias term in the type-embedding layer."
    doc_use_loc_mapping = (
        "Whether to use local atom index mapping in training or non-parallel inference. "
        "When True, local indexing and mapping are applied to neighbor lists and embeddings during descriptor computation."
    )
    return [
        # doc_repflow args
        Argument("repflow", dict, dpa3_repflow_args(), doc=doc_repflow),
        # descriptor args
        Argument(
            "concat_output_tebd",
            bool,
            optional=True,
            default=False,
            doc=doc_concat_output_tebd,
        ),
        Argument(
            "add_chg_spin_ebd",
            bool,
            optional=True,
            default=False,
            doc=doc_add_chg_spin_ebd,
        ),
        Argument(
            "default_chg_spin",
            list[float],
            optional=True,
            default=None,
            doc=doc_default_chg_spin,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="silu",
            doc=doc_activation_function,
        ),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument(
            "exclude_types",
            list[list[int]],
            optional=True,
            default=[],
            doc=doc_exclude_types,
        ),
        Argument(
            "env_protection",
            float,
            optional=True,
            default=0.0,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_env_protection,
        ),
        Argument("trainable", bool, optional=True, default=True, doc=doc_trainable),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
        Argument(
            "use_econf_tebd",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_use_econf_tebd,
        ),
        Argument(
            "use_tebd_bias",
            bool,
            optional=True,
            default=False,
            doc=doc_use_tebd_bias,
        ),
        Argument(
            "use_loc_mapping",
            bool,
            optional=True,
            default=True,
            doc=doc_use_loc_mapping,
        ),
    ]


# repflow for dpa3
def dpa3_repflow_args() -> list[Argument]:
    # repflow args
    doc_n_dim = "Dimension of the node (atom-wise) representation."
    doc_e_dim = "Dimension of the edge (pair-wise) representation."
    doc_a_dim = "Dimension of the angle (three-body/angular) representation."
    doc_nlayers = "Number of `repflow` layers."
    doc_e_rcut = "The edge cut-off radius."
    doc_e_rcut_smth = "Where to start smoothing for edge. For example the 1/r term is smoothed from `rcut` to `rcut_smth`."
    doc_e_sel = 'Maximally possible number of selected edge neighbors. It can be:\n\n\
    - `int`. The maximum number of neighbor atoms to be considered. We recommend it to be less than 200. \n\n\
    - `str`. Can be "auto:factor" or "auto". "factor" is a float number larger than 1. This option will automatically determine the `sel`. In detail it counts the maximal number of neighbors within the cutoff radius for each type of neighbor, then multiply the maximum by the "factor". Finally, the number is rounded up to a multiple of 4. The option "auto" is equivalent to "auto:1.1".'
    doc_a_rcut = "The angle cut-off radius."
    doc_a_rcut_smth = "Where to start smoothing for angle. For example the 1/r term is smoothed from `rcut` to `rcut_smth`."
    doc_a_sel = 'Maximally possible number of selected angle neighbors. It can be:\n\n\
    - `int`. The maximum number of neighbor atoms to be considered. We recommend it to be less than 200. \n\n\
    - `str`. Can be "auto:factor" or "auto". "factor" is a float number larger than 1. This option will automatically determine the `sel`. In detail it counts the maximal number of neighbors within the cutoff radius for each type of neighbor, then multiply the maximum by the "factor". Finally, the number is rounded up to a multiple of 4. The option "auto" is equivalent to "auto:1.1". \n\n\
    For JAX export, DPA3 uses static shapes and materializes angle-pair work arrays with size proportional to `nf * nloc * a_sel^2`. Keep `a_sel` no larger than needed, including when `use_dynamic_sel` is enabled.'
    doc_a_compress_rate = (
        "The compression rate for angular messages. The default value is 0, indicating no compression. "
        " If a non-zero integer c is provided, the node and edge dimensions will be compressed "
        "to a_dim/c and a_dim/2c, respectively, within the angular message."
    )
    doc_a_compress_e_rate = (
        "The extra compression rate for edge in angular message compression. The default value is 1."
        "When using angular message compression with a_compress_rate c and a_compress_e_rate c_e, "
        "the edge dimension will be compressed to (c_e * a_dim / 2c) within the angular message. "
    )
    doc_a_compress_use_split = (
        "Whether to split first sub-vectors instead of linear mapping during angular message compression. "
        "The default value is False."
    )
    doc_n_multi_edge_message = (
        "Number of heads in the multi-edge-message update of node features. "
        "Default is 1, i.e., a single edge-message head."
    )
    doc_axis_neuron = "Size of the submatrix used in the symmetrization operations."
    doc_fix_stat_std = (
        "If non-zero (default is 0.3), use this constant as the normalization standard deviation "
        "instead of computing it from data statistics."
    )
    doc_skip_stat = (
        "(Deprecated, kept only for compatibility.) This parameter is obsolete and will be removed. "
        "If set to True, it forces fix_stat_std=0.3 for backward compatibility. "
        "Transition to fix_stat_std parameter immediately."
    )
    doc_update_angle = "Whether to update the angle representation. If False, only the node and edge representations are updated."
    doc_update_style = (
        "Style to update a representation. "
        "Supported options are: "
        "-'res_avg': Updates a rep `u` with: u = 1/\\sqrt{n+1} (u + u_1 + u_2 + ... + u_n) "
        "-'res_incr': Updates a rep `u` with: u = u + 1/\\sqrt{n} (u_1 + u_2 + ... + u_n)"
        "-'res_residual': Updates a rep `u` with: u = u + (r1*u_1 + r2*u_2 + ... + r3*u_n) "
        "where `r1`, `r2` ... `r3` are residual weights defined by `update_residual` "
        "and `update_residual_init`."
    )
    doc_update_residual = (
        "When update using residual mode, the initial std of residual vector weights."
    )
    doc_update_residual_init = (
        "When update using residual mode, "
        "the initialization mode of residual vector weights."
        "Supported modes are: ['norm', 'const']."
    )
    doc_optim_update = (
        "Whether to enable the optimized update method. "
        "Uses a more efficient implementation when enabled. Default is True."
    )
    doc_smooth_edge_update = (
        "Whether to make edge update smooth. "
        "If True, the edge update from angle message will not use self as padding."
    )
    doc_edge_init_use_dist = (
        "Whether to use direct distance r to initialize the edge features instead of 1/r. "
        "Note that when using this option, the activation function will not be used when initializing edge features."
    )
    doc_use_exp_switch = (
        "Whether to use an exponential switch function instead of a polynomial one in the neighbor update. "
        "The exponential switch function ensures neighbor contributions smoothly diminish as the interatomic distance "
        "`r` approaches the cutoff radius `rcut`. Specifically, the function is defined as: "
        "s(r) = \\exp(-\\exp(20 * (r - rcut_smth) / rcut_smth)) for 0 < r \\leq rcut, and s(r) = 0 for r > rcut. "
        "Here, `rcut_smth` is an adjustable smoothing factor and should be chosen carefully according to `rcut`, "
        "ensuring s(r) approaches zero smoothly at the cutoff. "
        "Typical recommended values are `rcut_smth` = 5.3 for `rcut` = 6.0, and 3.5 for `rcut` = 4.0."
    )
    doc_use_dynamic_sel = (
        "Whether to dynamically select neighbors within the cutoff radius. "
        "If True, the exact number of neighbors within the cutoff radius is used "
        "without padding to a fixed selection numbers. "
        "When enabled, users can safely set larger values for `e_sel` or `a_sel` (e.g., 1200 or 300, respectively) "
        "to guarantee capturing all neighbors within the cutoff radius. "
        "For JAX export, the static upper bound still controls memory use; in particular, angle-pair work arrays "
        "scale as `nf * nloc * a_sel^2`. "
        "Note that when using dynamic selection, the `smooth_edge_update` must be True. "
    )
    doc_sel_reduce_factor = (
        "Reduction factor applied to neighbor-scale normalization when `use_dynamic_sel` is True. "
        "In the dynamic selection case, neighbor-scale normalization will use `e_sel / sel_reduce_factor` "
        "or `a_sel / sel_reduce_factor` instead of the raw `e_sel` or `a_sel` values, "
        "accommodating larger selection numbers."
    )
    doc_sequential_update = (
        "Whether to use sequential update mode within each repflow layer. "
        "When True, updates are applied sequentially: edge self → angle self (using updated edge) "
        "→ edge angle (using updated angle) → node (using final edge), "
        "instead of the default parallel mode where all updates use original embeddings. "
        "Currently only supports update_style='res_residual' and requires update_angle=True."
    )

    return [
        # repflow args
        Argument("n_dim", int, optional=True, default=128, doc=doc_n_dim),
        Argument("e_dim", int, optional=True, default=64, doc=doc_e_dim),
        Argument("a_dim", int, optional=True, default=64, doc=doc_a_dim),
        Argument("nlayers", int, optional=True, default=6, doc=doc_nlayers),
        Argument("e_rcut", float, doc=doc_e_rcut),
        Argument("e_rcut_smth", float, doc=doc_e_rcut_smth),
        Argument("e_sel", [int, str], doc=doc_e_sel),
        Argument("a_rcut", float, doc=doc_a_rcut),
        Argument("a_rcut_smth", float, doc=doc_a_rcut_smth),
        Argument("a_sel", [int, str], doc=doc_a_sel),
        Argument(
            "a_compress_rate", int, optional=True, default=0, doc=doc_a_compress_rate
        ),
        Argument(
            "a_compress_e_rate",
            int,
            optional=True,
            default=1,
            doc=doc_a_compress_e_rate,
        ),
        Argument(
            "a_compress_use_split",
            bool,
            optional=True,
            default=False,
            doc=doc_a_compress_use_split,
        ),
        Argument(
            "n_multi_edge_message",
            int,
            optional=True,
            default=1,
            doc=doc_n_multi_edge_message,
        ),
        Argument(
            "axis_neuron",
            int,
            optional=True,
            default=4,
            doc=doc_axis_neuron,
        ),
        Argument(
            "fix_stat_std",
            float,
            optional=True,
            default=0.3,
            doc=doc_fix_stat_std,
        ),
        Argument(
            "skip_stat",
            bool,
            optional=True,
            default=False,
            doc=doc_skip_stat,
        ),
        Argument(
            "update_angle",
            bool,
            optional=True,
            default=True,
            doc=doc_update_angle,
        ),
        Argument(
            "update_style",
            str,
            optional=True,
            default="res_residual",
            doc=doc_update_style,
        ),
        Argument(
            "update_residual",
            float,
            optional=True,
            default=0.1,
            doc=doc_update_residual,
        ),
        Argument(
            "update_residual_init",
            str,
            optional=True,
            default="const",
            doc=doc_update_residual_init,
        ),
        Argument(
            "optim_update",
            bool,
            optional=True,
            default=True,
            doc=doc_optim_update,
        ),
        Argument(
            "smooth_edge_update",
            bool,
            optional=True,
            default=False,  # For compatability. This will be True in the future
            doc=doc_smooth_edge_update,
        ),
        Argument(
            "edge_init_use_dist",
            bool,
            optional=True,
            default=False,
            alias=["edge_use_dist"],
            doc=doc_edge_init_use_dist,
        ),
        Argument(
            "use_exp_switch",
            bool,
            optional=True,
            default=False,
            alias=["use_env_envelope"],
            doc=doc_use_exp_switch,
        ),
        Argument(
            "use_dynamic_sel",
            bool,
            optional=True,
            default=False,
            doc=doc_use_dynamic_sel,
        ),
        Argument(
            "sel_reduce_factor",
            float,
            optional=True,
            default=10.0,
            doc=doc_sel_reduce_factor,
        ),
        Argument(
            "sequential_update",
            bool,
            optional=True,
            default=False,
            doc=doc_sequential_update,
        ),
    ]


@descrpt_args_plugin.register(
    "se_a_ebd_v2", alias=["se_a_tpe_v2"], doc=supported_backends("tf")
)
def descrpt_se_a_ebd_v2_args() -> list[Argument]:
    return descrpt_se_a_args()


@descrpt_args_plugin.register("se_a_mask", doc=supported_backends("tf") + doc_se_a_mask)
def descrpt_se_a_mask_args() -> list[Argument]:
    doc_sel = 'This parameter sets the number of selected neighbors for each type of atom. It can be:\n\n\
    - `list[int]`. The length of the list should be the same as the number of atom types in the system. `sel[i]` gives the selected number of type-i neighbors. `sel[i]` is recommended to be larger than the maximally possible number of type-i neighbors in the cut-off radius. It is noted that the total sel value must be less than 4096 in a GPU environment.\n\n\
    - `str`. Can be "auto:factor" or "auto". "factor" is a float number larger than 1. This option will automatically determine the `sel`. In detail it counts the maximal number of neighbors within the cutoff radius for each type of neighbor, then multiply the maximum by the "factor". Finally, the number is rounded up to a multiple of 4. The option "auto" is equivalent to "auto:1.1".'

    doc_neuron = "Number of neurons in each hidden layer of the embedding net. When two layers are of the same size or one layer is twice as large as the previous layer, a skip connection is built."
    doc_axis_neuron = "Size of the submatrix of `G` (the embedding matrix) used to build the descriptor."
    doc_activation_function = f'The activation function in the embedding net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Note that "gelu" denotes the custom operator version, and "gelu_tf" denotes the TF standard version. If you set "None" or "none" here, no activation function will be used.'
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection'
    doc_type_one_side = r"If true, the embedding network parameters vary by types of neighbor atoms only, so there will be $N_\text{types}$ sets of embedding network parameters. Otherwise, the embedding network parameters vary by types of centric atoms and types of neighbor atoms, so there will be $N_\text{types}^2$ sets of embedding network parameters."
    doc_exclude_types = "The excluded pairs of types which have no interaction with each other. For example, `[[0, 1]]` means no interaction between type 0 and type 1."
    doc_precision = f"The precision of the embedding net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_trainable = "Whether the parameters in the embedding net are trainable"
    doc_seed = "Random seed for parameter initialization"

    return [
        Argument("sel", [list[int], str], optional=True, default="auto", doc=doc_sel),
        Argument(
            "neuron", list[int], optional=True, default=[10, 20, 40], doc=doc_neuron
        ),
        Argument(
            "axis_neuron",
            int,
            optional=True,
            default=4,
            alias=["n_axis_neuron"],
            doc=doc_axis_neuron,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument("resnet_dt", bool, optional=True, default=False, doc=doc_resnet_dt),
        Argument(
            "type_one_side", bool, optional=True, default=False, doc=doc_type_one_side
        ),
        Argument(
            "exclude_types",
            list[list[int]],
            optional=True,
            default=[],
            doc=doc_exclude_types,
        ),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("trainable", bool, optional=True, default=True, doc=doc_trainable),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
    ]


doc_descrpt_unimol = (
    "The Uni-Mol v1 transformer backbone. Every atom attends to every other atom, so the "
    "descriptor is neither local nor extensive and does not support periodic boundaries; it is "
    "intended for molecular property and self-supervised pretraining work."
)
doc_fitting_unimol_pretrain = (
    "The three self-supervised heads of Uni-Mol v1 pretraining: element prediction, coordinate "
    "denoising and pairwise distance prediction."
)


@descrpt_args_plugin.register(
    "unimol", doc=supported_backends("pt_expt") + doc_descrpt_unimol
)
def descrpt_unimol_args() -> list[Argument]:
    doc_seed = "Random seed for parameter initialization"
    doc_precision = f"The precision of the parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_encoder_layers = "Number of transformer blocks."
    doc_encoder_embed_dim = "Width of the node representation."
    doc_encoder_ffn_embed_dim = "Width of the feed-forward hidden layer."
    doc_encoder_attention_heads = (
        "Number of attention heads, which is also the width of the pair channel."
    )
    doc_max_atoms = "Largest molecule accepted, which fixes the neighbor count."
    doc_max_seq_len = (
        "Upstream's sequence-length guard, including the two virtual tokens."
    )
    doc_activation_function = (
        f"The activation function. Uni-Mol uses the exact GELU, `gelu_erf`. "
        f"Supported: {list_to_doc(ACTIVATION_FN_DICT.keys())}"
    )
    doc_dropout = "Dropout on the residual branches, applied during training."
    doc_emb_dropout = "Dropout on the token embedding, applied during training."
    doc_attention_dropout = (
        "Dropout on the attention probabilities, applied during training."
    )
    doc_activation_dropout = "Dropout after the feed-forward activation."
    doc_no_final_head_layer_norm = "Skip the layer norm on the pair delta. Upstream builds it unless its loss weight is negative."
    doc_single_precision_basis = "Evaluate the Gaussian basis in fp32, as upstream does. Required to reproduce the released weights."
    doc_single_precision_distance = (
        "Round pairwise distances to fp32 before the basis, matching upstream's precomputed distance "
        "matrix. The default computes them in the working precision, which is more accurate."
    )
    doc_virtual_token_position = (
        "Where the two virtual tokens sit: `centroid` of the real atoms, which keeps the sequence "
        "translation invariant, or `origin`, which reproduces upstream for pre-centred data."
    )
    doc_gaussian_kernels = "Number of Gaussian radial basis functions."
    return [
        Argument(
            "encoder_layers", int, optional=True, default=15, doc=doc_encoder_layers
        ),
        Argument(
            "encoder_embed_dim",
            int,
            optional=True,
            default=512,
            doc=doc_encoder_embed_dim,
        ),
        Argument(
            "encoder_ffn_embed_dim",
            int,
            optional=True,
            default=2048,
            doc=doc_encoder_ffn_embed_dim,
        ),
        Argument(
            "encoder_attention_heads",
            int,
            optional=True,
            default=64,
            doc=doc_encoder_attention_heads,
        ),
        Argument("max_atoms", int, optional=True, default=256, doc=doc_max_atoms),
        Argument("max_seq_len", int, optional=True, default=512, doc=doc_max_seq_len),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="gelu_erf",
            doc=doc_activation_function,
        ),
        Argument("dropout", float, optional=True, default=0.1, doc=doc_dropout),
        Argument("emb_dropout", float, optional=True, default=0.1, doc=doc_emb_dropout),
        Argument(
            "attention_dropout",
            float,
            optional=True,
            default=0.1,
            doc=doc_attention_dropout,
        ),
        Argument(
            "activation_dropout",
            float,
            optional=True,
            default=0.0,
            doc=doc_activation_dropout,
        ),
        Argument(
            "no_final_head_layer_norm",
            bool,
            optional=True,
            default=False,
            doc=doc_no_final_head_layer_norm,
        ),
        Argument(
            "single_precision_basis",
            bool,
            optional=True,
            default=True,
            doc=doc_single_precision_basis,
        ),
        Argument(
            "single_precision_distance",
            bool,
            optional=True,
            default=False,
            doc=doc_single_precision_distance,
        ),
        Argument(
            "virtual_token_position",
            str,
            optional=True,
            default="centroid",
            doc=doc_virtual_token_position,
        ),
        Argument(
            "gaussian_kernels",
            int,
            optional=True,
            default=128,
            doc=doc_gaussian_kernels,
        ),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("seed", [int, list, None], optional=True, doc=doc_seed),
    ]


def descrpt_variant_type_args(exclude_hybrid: bool = False) -> Variant:
    doc_descrpt_type = "The type of the descriptor."

    return Variant(
        "type",
        descrpt_args_plugin.get_all_argument(exclude_hybrid=exclude_hybrid),
        doc=doc_descrpt_type,
    )


#  --- Fitting net configurations: --- #
fitting_args_plugin = ArgsPlugin()


@fitting_args_plugin.register("density", doc=supported_backends("pt"))
def fitting_density() -> list[Argument]:
    doc_numb_fparam = "The dimension of the frame parameter. If set to >0, file `fparam.npy` should be included to provided the input fparams."
    doc_default_fparam = "The default frame parameter. If set, when `fparam.npy` files are not included in the data system, this value will be used as the default value for the frame parameter in the fitting net."
    doc_dim_case_embd = "The dimension of the case embedding embedding. When training or fine-tuning a multitask model with case embedding embeddings, this number should be set to the number of model branches."
    doc_neuron = "The number of neurons in each hidden layers of the fitting net. When two hidden layers are of the same size, a skip connection is built."
    doc_activation_function = f'The activation function in the fitting net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Note that "gelu" denotes the custom operator version, and "gelu_tf" denotes the TF standard version. If you set "None" or "none" here, no activation function will be used.'
    doc_precision = f"The precision of the fitting net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection'
    doc_trainable = "Whether the parameters in the fitting net are trainable. This option can be\n\n\
- bool: True if all parameters of the fitting net are trainable, False otherwise.\n\n\
- list of bool: Specifies if each layer is trainable. Since the fitting net is composed by hidden layers followed by a output layer, the length of this list should be equal to len(`neuron`)+1."
    doc_seed = "Random seed for parameter initialization of the fitting net"

    # numb_aparam is deliberately not advertised: the fitting consumes
    # grid-point descriptor rows, which have no per-atom parameters.
    # rcond is deliberately not advertised: the per-type output shift it
    # would control is disabled for density models.
    return [
        Argument("numb_fparam", int, optional=True, default=0, doc=doc_numb_fparam),
        Argument(
            "default_fparam",
            list[float],
            optional=True,
            default=None,
            doc=doc_default_fparam,
        ),
        Argument(
            "dim_case_embd",
            int,
            optional=True,
            default=0,
            doc=doc_dim_case_embd,
        ),
        Argument(
            "neuron",
            list[int],
            optional=True,
            default=[120, 120, 120],
            alias=["n_neuron"],
            doc=doc_neuron,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("resnet_dt", bool, optional=True, default=True, doc=doc_resnet_dt),
        Argument(
            "trainable",
            [list[bool], bool],
            optional=True,
            default=True,
            doc=doc_trainable,
        ),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
    ]


@fitting_args_plugin.register(
    "ener",
    doc=supported_backends("tf", "pt", "jax", "pd", "pt_expt", "tf2") + doc_ener,
)
def fitting_ener() -> list[Argument]:
    doc_numb_fparam = "The dimension of the frame parameter. If set to >0, file `fparam.npy` should be included to provided the input fparams."
    doc_numb_aparam = "The dimension of the atomic parameter. If set to >0, file `aparam.npy` should be included to provided the input aparams."
    doc_default_fparam = "The default frame parameter. If set, when `fparam.npy` files are not included in the data system, this value will be used as the default value for the frame parameter in the fitting net."
    doc_dim_case_embd = "The dimension of the case embedding embedding. When training or fine-tuning a multitask model with case embedding embeddings, this number should be set to the number of model branches."
    doc_neuron = "The number of neurons in each hidden layer of the fitting net. When two hidden layers are of the same size, a skip connection is built."
    doc_activation_function = f'The activation function in the fitting net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Note that "gelu" denotes the custom operator version, and "gelu_tf" denotes the TF standard version. If you set "None" or "none" here, no activation function will be used.'
    doc_precision = f"The precision of the fitting net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection'
    doc_trainable = f"Whether the parameters in the fitting net are trainable. This option can be\n\n\
- bool: True if all parameters of the fitting net are trainable, False otherwise.\n\n\
- list of bool {supported_backends('tf', 'jax', 'pt_expt', 'tf2').strip()}: Specifies if each layer is trainable. Since the fitting net is composed of hidden layers followed by an output layer, the length of this list should be equal to len(`neuron`)+1.\n\n\
- list of bool {supported_backends('pt', 'pd').strip()}: The fitting net is trainable only when all values in the list are True."
    doc_rcond = "The condition number used to determine the initial energy shift for each type of atoms. See `rcond` in :py:meth:`numpy.linalg.lstsq` for more details."
    doc_seed = "Random seed for parameter initialization of the fitting net"
    doc_atom_ener = "Specify the atomic energy in vacuum for each type"
    doc_layer_name = (
        "The name of the each layer. The length of this list should be equal to n_neuron + 1. "
        "If two layers, either in the same fitting or different fittings, "
        "have the same name, they will share the same neural network parameters. "
        "The shape of these layers should be the same. "
        "If null is given for a layer, parameters will not be shared."
    )
    doc_use_aparam_as_mask = (
        "Whether to use the aparam as a mask in input."
        "If True, the aparam will not be used in fitting net for embedding."
        "When descrpt is se_a_mask, the aparam will be used as a mask to indicate the input atom is real/virtual. And use_aparam_as_mask should be set to True."
    )

    return [
        Argument("numb_fparam", int, optional=True, default=0, doc=doc_numb_fparam),
        Argument("numb_aparam", int, optional=True, default=0, doc=doc_numb_aparam),
        Argument(
            "default_fparam",
            list[float],
            optional=True,
            default=None,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_default_fparam,
        ),
        Argument(
            "dim_case_embd",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_dim_case_embd,
        ),
        Argument(
            "neuron",
            list[int],
            optional=True,
            default=[120, 120, 120],
            alias=["n_neuron"],
            doc=doc_neuron,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("resnet_dt", bool, optional=True, default=True, doc=doc_resnet_dt),
        Argument(
            "trainable",
            [list[bool], bool],
            optional=True,
            default=True,
            doc=doc_trainable,
        ),
        Argument(
            "rcond", [float, type(None)], optional=True, default=None, doc=doc_rcond
        ),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
        Argument(
            "atom_ener",
            list[float | None],
            optional=True,
            default=[],
            doc=doc_atom_ener,
        ),
        Argument(
            "vacuum_ref",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt_expt") + doc_vacuum_ref,
        ),
        Argument("layer_name", list[str], optional=True, doc=doc_layer_name),
        Argument(
            "use_aparam_as_mask",
            bool,
            optional=True,
            default=False,
            doc=doc_use_aparam_as_mask,
        ),
        moe_argument(doc_fitting_moe),
    ]


@fitting_args_plugin.register(
    "dpa4_ener",
    alias=["sezm_ener"],
    doc=supported_backends("pt", "pt_expt") + doc_ener,
)
def fitting_sezm_ener() -> list[Argument]:
    doc_numb_fparam = "Dimension of frame parameters. If set to >0, each data system should provide `fparam.npy`."
    doc_numb_aparam = "Dimension of atomic parameters. If set to >0, each data system should provide `aparam.npy`."
    doc_default_fparam = "Default frame parameters used when a data system does not provide `fparam.npy`."
    doc_dim_case_embd = "Dimension of the case embedding. For multitask training or fine-tuning with case embeddings, set this value to the number of model branches."
    doc_neuron = "The number of neurons in each hidden layer of the fitting net. Use 0 as an auto-width placeholder resolved from the descriptor width."
    doc_activation_function = f'The activation function in the fitting net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Note that "gelu" denotes the custom operator version, and "gelu_tf" denotes the TF standard version. If you set "None" or "none" here, no activation function will be used.'
    doc_precision = f"The precision of the fitting net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection'
    doc_trainable = f"Whether the parameters in the fitting net are trainable. This option can be\n\n\
- bool: True if all parameters of the fitting net are trainable, False otherwise.\n\n\
- list of bool {supported_backends('pt', 'pt_expt').strip()}: The DPA4/SeZM fitting net is trainable only when all values in the list are True."
    doc_rcond = "The condition number used to determine the initial energy shift for each type of atoms. See `rcond` in :py:meth:`numpy.linalg.lstsq` for more details."
    doc_seed = "Random seed for parameter initialization of the fitting net"
    doc_atom_ener = "Specify the atomic energy in vacuum for each type"
    doc_layer_name = (
        "The name of the each layer. The length of this list should be equal to n_neuron + 1. "
        "If two layers, either in the same fitting or different fittings, "
        "have the same name, they will share the same neural network parameters. "
        "The shape of these layers should be the same. "
        "If null is given for a layer, parameters will not be shared."
    )
    doc_use_aparam_as_mask = (
        "Whether to use the aparam as a mask in input."
        "If True, the aparam will not be used in fitting net for embedding."
        "When descrpt is se_a_mask, the aparam will be used as a mask to indicate the input atom is real/virtual. And use_aparam_as_mask should be set to True."
    )
    doc_case_film_embd = "Whether to use case FiLM conditioning for shared DPA4/SeZM fitting. When enabled, the case embedding modulates fitting features instead of being concatenated to the fitting input."
    return [
        Argument("numb_fparam", int, optional=True, default=0, doc=doc_numb_fparam),
        Argument("numb_aparam", int, optional=True, default=0, doc=doc_numb_aparam),
        Argument(
            "default_fparam",
            list[float],
            optional=True,
            default=None,
            doc=supported_backends("pt", "pt_expt") + doc_default_fparam,
        ),
        Argument(
            "dim_case_embd",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt", "pt_expt") + doc_dim_case_embd,
        ),
        Argument(
            "neuron",
            list[int],
            optional=True,
            default=[0],
            alias=["n_neuron"],
            doc=doc_neuron,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="silu",
            doc=doc_activation_function,
        ),
        Argument("precision", str, optional=True, default="float32", doc=doc_precision),
        Argument("resnet_dt", bool, optional=True, default=False, doc=doc_resnet_dt),
        Argument(
            "trainable",
            [list[bool], bool],
            optional=True,
            default=True,
            doc=doc_trainable,
        ),
        Argument(
            "rcond", [float, type(None)], optional=True, default=None, doc=doc_rcond
        ),
        Argument("seed", [int, None], optional=True, default=None, doc=doc_seed),
        Argument(
            "atom_ener",
            list[float | None],
            optional=True,
            default=[],
            doc=doc_atom_ener,
        ),
        Argument(
            "vacuum_ref",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "pt_expt") + doc_vacuum_ref,
        ),
        Argument("layer_name", list[str], optional=True, doc=doc_layer_name),
        Argument(
            "use_aparam_as_mask",
            bool,
            optional=True,
            default=False,
            doc=doc_use_aparam_as_mask,
        ),
        moe_argument(doc_fitting_moe),
        Argument(
            "case_film_embd",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "pt_expt") + doc_case_film_embd,
        ),
    ]


@fitting_args_plugin.register(
    "dos", doc=supported_backends("tf", "pt", "pt_expt", "tf2") + doc_dos
)
def fitting_dos() -> list[Argument]:
    doc_numb_fparam = "The dimension of the frame parameter. If set to >0, file `fparam.npy` should be included to provided the input fparams."
    doc_numb_aparam = "The dimension of the atomic parameter. If set to >0, file `aparam.npy` should be included to provided the input aparams."
    doc_default_fparam = "The default frame parameter. If set, when `fparam.npy` files are not included in the data system, this value will be used as the default value for the frame parameter in the fitting net."
    doc_dim_case_embd = "The dimension of the case embedding embedding. When training or fine-tuning a multitask model with case embedding embeddings, this number should be set to the number of model branches."
    doc_neuron = "The number of neurons in each hidden layer of the fitting net. When two hidden layers are of the same size, a skip connection is built."
    doc_activation_function = f'The activation function in the fitting net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Note that "gelu" denotes the custom operator version, and "gelu_tf" denotes the TF standard version. If you set "None" or "none" here, no activation function will be used.'
    doc_precision = f"The precision of the fitting net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection'
    doc_trainable = "Whether the parameters in the fitting net are trainable. This option can be\n\n\
- bool: True if all parameters of the fitting net are trainable, False otherwise.\n\n\
- list of bool: Specifies if each layer is trainable. Since the fitting net is composed of hidden layers followed by an output layer, the length of this list should be equal to len(`neuron`)+1."
    doc_rcond = "The condition number used to determine the initial energy shift for each type of atoms. See `rcond` in :py:meth:`numpy.linalg.lstsq` for more details."
    doc_seed = "Random seed for parameter initialization of the fitting net"
    doc_numb_dos = (
        "The number of gridpoints on which the DOS is evaluated (NEDOS in VASP)"
    )

    return [
        Argument("numb_fparam", int, optional=True, default=0, doc=doc_numb_fparam),
        Argument("numb_aparam", int, optional=True, default=0, doc=doc_numb_aparam),
        Argument(
            "default_fparam",
            list[float],
            optional=True,
            default=None,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_default_fparam,
        ),
        Argument(
            "dim_case_embd",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_dim_case_embd,
        ),
        Argument(
            "neuron", list[int], optional=True, default=[120, 120, 120], doc=doc_neuron
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument("precision", str, optional=True, default="float64", doc=doc_precision),
        Argument("resnet_dt", bool, optional=True, default=True, doc=doc_resnet_dt),
        Argument(
            "trainable",
            [list[bool], bool],
            optional=True,
            default=True,
            doc=doc_trainable,
        ),
        Argument(
            "rcond", [float, type(None)], optional=True, default=None, doc=doc_rcond
        ),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
        Argument("numb_dos", int, optional=True, default=300, doc=doc_numb_dos),
    ]


@fitting_args_plugin.register("population", doc=supported_backends("pt"))
def fitting_population() -> list[Argument]:
    """Return the argument list for the population fitting network."""
    return [
        Argument("numb_fparam", int, optional=True, default=0),
        Argument("numb_aparam", int, optional=True, default=0),
        Argument(
            "dim_case_embd",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt"),
        ),
        Argument(
            "neuron",
            list[int],
            optional=True,
            default=[128, 128, 128],
            alias=["n_neuron"],
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
        ),
        Argument("resnet_dt", bool, optional=True, default=True),
        Argument("precision", str, optional=True, default="default"),
        Argument("seed", [int, None], optional=True),
        Argument(
            "trainable",
            [list[bool], bool],
            optional=True,
            default=True,
        ),
    ]


@fitting_args_plugin.register(
    "property", doc=supported_backends("pt", "pt_expt", "tf2")
)
def fitting_property() -> list[Argument]:
    doc_numb_fparam = "The dimension of the frame parameter. If set to >0, file `fparam.npy` should be included to provided the input fparams."
    doc_numb_aparam = "The dimension of the atomic parameter. If set to >0, file `aparam.npy` should be included to provided the input aparams."
    doc_default_fparam = "The default frame parameter. If set, when `fparam.npy` files are not included in the data system, this value will be used as the default value for the frame parameter in the fitting net."
    doc_dim_case_embd = "The dimension of the case embedding embedding. When training or fine-tuning a multitask model with case embedding embeddings, this number should be set to the number of model branches."
    doc_neuron = "The number of neurons in each hidden layer of the fitting net. When two hidden layers are of the same size, a skip connection is built"
    doc_activation_function = f'The activation function in the fitting net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Note that "gelu" denotes the custom operator version, and "gelu_tf" denotes the TF standard version. If you set "None" or "none" here, no activation function will be used.'
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection'
    doc_precision = f"The precision of the fitting net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_seed = "Random seed for parameter initialization of the fitting net"
    doc_task_dim = "The dimension of outputs of fitting net"
    doc_intensive = "Whether the fitting property is intensive"
    doc_distinguish_types = (
        "Whether to distinguish atom types when computing output statistics."
    )
    doc_property_name = "The names of fitting property, which should be consistent with the property name in the dataset."
    doc_trainable = "Whether the parameters in the fitting net are trainable. This option can be\n\n\
- bool: True if all parameters of the fitting net are trainable, False otherwise.\n\n\
- list of bool: Specifies if each layer is trainable. Since the fitting net is composed of hidden layers followed by an output layer, the length of this list should be equal to len(`neuron`)+1."
    return [
        Argument("numb_fparam", int, optional=True, default=0, doc=doc_numb_fparam),
        Argument("numb_aparam", int, optional=True, default=0, doc=doc_numb_aparam),
        Argument(
            "default_fparam",
            list[float],
            optional=True,
            default=None,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_default_fparam,
        ),
        Argument(
            "dim_case_embd",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_dim_case_embd,
        ),
        Argument(
            "neuron",
            list[int],
            optional=True,
            default=[120, 120, 120],
            alias=["n_neuron"],
            doc=doc_neuron,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument("resnet_dt", bool, optional=True, default=True, doc=doc_resnet_dt),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
        Argument("task_dim", int, optional=True, default=1, doc=doc_task_dim),
        Argument("intensive", bool, optional=True, default=False, doc=doc_intensive),
        Argument(
            "distinguish_types",
            bool,
            optional=True,
            default=True,
            doc=doc_distinguish_types,
        ),
        Argument(
            "property_name",
            str,
            optional=False,
            doc=doc_property_name,
        ),
        Argument(
            "trainable",
            [list[bool], bool],
            optional=True,
            default=True,
            doc=doc_trainable,
        ),
    ]


@fitting_args_plugin.register(
    "polar", doc=supported_backends("tf", "pt", "pt_expt", "tf2") + doc_polar
)
def fitting_polar() -> list[Argument]:
    doc_numb_fparam = "The dimension of the frame parameter. If set to >0, file `fparam.npy` should be included to provided the input fparams."
    doc_numb_aparam = "The dimension of the atomic parameter. If set to >0, file `aparam.npy` should be included to provided the input aparams."
    doc_default_fparam = "The default frame parameter. If set, when `fparam.npy` files are not included in the data system, this value will be used as the default value for the frame parameter in the fitting net."
    doc_dim_case_embd = "The dimension of the case embedding embedding. When training or fine-tuning a multitask model with case embedding embeddings, this number should be set to the number of model branches."
    doc_neuron = "The number of neurons in each hidden layer of the fitting net. When two hidden layers are of the same size, a skip connection is built."
    doc_activation_function = f'The activation function in the fitting net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Note that "gelu" denotes the custom operator version, and "gelu_tf" denotes the TF standard version. If you set "None" or "none" here, no activation function will be used.'
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection'
    doc_precision = f"The precision of the fitting net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_scale = "The output of the fitting net (polarizability matrix) will be scaled by ``scale``"
    # doc_diag_shift = 'The diagonal part of the polarizability matrix  will be shifted by ``diag_shift``. The shift operation is carried out after ``scale``.'
    doc_fit_diag = "Fit the diagonal part of the rotational invariant polarizability matrix, which will be converted to normal polarizability matrix by contracting with the rotation matrix."
    doc_sel_type = "The atom types for which the atomic polarizability will be provided. If not set, all types will be selected."
    doc_seed = "Random seed for parameter initialization of the fitting net"

    # YWolfeee: user can decide whether to use shift diag
    doc_shift_diag = "Whether to shift the diagonal of polar, which is beneficial to training. Default is true."

    return [
        Argument(
            "numb_fparam",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_numb_fparam,
        ),
        Argument(
            "numb_aparam",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_numb_aparam,
        ),
        Argument(
            "default_fparam",
            list[float],
            optional=True,
            default=None,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_default_fparam,
        ),
        Argument(
            "dim_case_embd",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_dim_case_embd,
        ),
        Argument(
            "neuron",
            list[int],
            optional=True,
            default=[120, 120, 120],
            alias=["n_neuron"],
            doc=doc_neuron,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument("resnet_dt", bool, optional=True, default=True, doc=doc_resnet_dt),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("fit_diag", bool, optional=True, default=True, doc=doc_fit_diag),
        Argument(
            "scale", [list[float], float], optional=True, default=1.0, doc=doc_scale
        ),
        # Argument("diag_shift", [list,float], optional = True, default = 0.0, doc = doc_diag_shift),
        Argument("shift_diag", bool, optional=True, default=True, doc=doc_shift_diag),
        Argument(
            "sel_type",
            [list[int], int, None],
            optional=True,
            alias=["pol_type"],
            doc=supported_backends("tf") + doc_sel_type,
        ),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
    ]


# def fitting_global_polar():
#    return fitting_polar()


@fitting_args_plugin.register(
    "dipole", doc=supported_backends("tf", "pt", "pt_expt", "tf2") + doc_dipole
)
def fitting_dipole() -> list[Argument]:
    doc_numb_fparam = "The dimension of the frame parameter. If set to >0, file `fparam.npy` should be included to provided the input fparams."
    doc_numb_aparam = "The dimension of the atomic parameter. If set to >0, file `aparam.npy` should be included to provided the input aparams."
    doc_default_fparam = "The default frame parameter. If set, when `fparam.npy` files are not included in the data system, this value will be used as the default value for the frame parameter in the fitting net."
    doc_dim_case_embd = "The dimension of the case embedding embedding. When training or fine-tuning a multitask model with case embedding embeddings, this number should be set to the number of model branches."
    doc_neuron = "The number of neurons in each hidden layer of the fitting net. When two hidden layers are of the same size, a skip connection is built."
    doc_activation_function = f'The activation function in the fitting net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Note that "gelu" denotes the custom operator version, and "gelu_tf" denotes the TF standard version. If you set "None" or "none" here, no activation function will be used.'
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection'
    doc_precision = f"The precision of the fitting net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_sel_type = "The atom types for which the atomic dipole will be provided. If not set, all types will be selected."
    doc_seed = "Random seed for parameter initialization of the fitting net"
    return [
        Argument(
            "numb_fparam",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_numb_fparam,
        ),
        Argument(
            "numb_aparam",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_numb_aparam,
        ),
        Argument(
            "default_fparam",
            list[float],
            optional=True,
            default=None,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_default_fparam,
        ),
        Argument(
            "dim_case_embd",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_dim_case_embd,
        ),
        Argument(
            "neuron",
            list[int],
            optional=True,
            default=[120, 120, 120],
            alias=["n_neuron"],
            doc=doc_neuron,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument("resnet_dt", bool, optional=True, default=True, doc=doc_resnet_dt),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument(
            "sel_type",
            [list[int], int, None],
            optional=True,
            alias=["dipole_type"],
            doc=supported_backends("tf") + doc_sel_type,
        ),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
    ]


#   YWolfeee: Delete global polar mode, merge it into polar mode and use loss setting to support.
@fitting_args_plugin.register(
    "unimol_pretrain", doc=supported_backends("pt_expt") + doc_fitting_unimol_pretrain
)
def fitting_unimol_pretrain() -> list[Argument]:
    doc_seed = "Random seed for parameter initialization"
    doc_precision = f"The precision of the parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_n_token = (
        "Size of the Uni-Mol vocabulary, which is the width of the element head."
    )
    doc_attention_heads = (
        "Width of the pair channel, which the two pair-reading heads consume."
    )
    doc_max_atoms = (
        "Largest molecule accepted, which fixes the distance head's column count."
    )
    doc_activation_function = f"The activation function of the heads. Supported: {list_to_doc(ACTIVATION_FN_DICT.keys())}"
    doc_mask_token_head = "Build the element-prediction head."
    doc_coord_head = "Build the coordinate-denoising head."
    doc_dist_head = "Build the distance-prediction head."
    return [
        Argument("n_token", int, optional=True, default=31, doc=doc_n_token),
        Argument(
            "attention_heads", int, optional=True, default=64, doc=doc_attention_heads
        ),
        Argument("max_atoms", int, optional=True, default=256, doc=doc_max_atoms),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="gelu_erf",
            doc=doc_activation_function,
        ),
        Argument(
            "mask_token_head",
            bool,
            optional=True,
            default=True,
            doc=doc_mask_token_head,
        ),
        Argument("coord_head", bool, optional=True, default=True, doc=doc_coord_head),
        Argument("dist_head", bool, optional=True, default=True, doc=doc_dist_head),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("seed", [int, list, None], optional=True, doc=doc_seed),
    ]


def fitting_variant_type_args() -> Variant:
    doc_descrpt_type = "The type of the fitting."

    return Variant(
        "type",
        fitting_args_plugin.get_all_argument(),
        optional=True,
        default_tag="ener",
        doc=doc_descrpt_type,
    )


#  --- Long-range module configurations: --- #
long_range_args_plugin = ArgsPlugin()
interaction_kernel_args_plugin = ArgsPlugin()


@interaction_kernel_args_plugin.register(
    "les",
    doc="The latent Ewald summation kernel erf(alpha r) / r, the interaction of "
    "two Gaussian charge clouds: it reaches 1/r beyond a few 1/alpha and stays "
    "finite at contact.",
)
def interaction_kernel_les() -> list[Argument]:
    doc_alpha = "The inverse width alpha of the kernel, in Å^-1. Must be positive."
    doc_trainable = "Whether alpha is trained."
    return [
        Argument("alpha", float, optional=True, default=1.0, doc=doc_alpha),
        Argument("trainable", bool, optional=True, default=True, doc=doc_trainable),
    ]


@interaction_kernel_args_plugin.register(
    "sog",
    doc="The sum-of-Gaussians kernel sum_k a_k exp(-r^2 / (2 sigma_k^2)).",
)
def interaction_kernel_sog() -> list[Argument]:
    doc_amplitude = (
        "The amplitudes a_k of the Gaussians, in Å^-1, of either sign: one value "
        "shared by every Gaussian or one value per Gaussian. Required with "
        "`width`; with the default widths it defaults to "
        "sqrt(2 / pi) ln(`width_ratio`) / sigma_k, the weights of a discretized "
        "1 / r, so that the default kernel follows 1 / r, less a nearly "
        "constant offset, from a few `base_width` to a fraction of the widest "
        "Gaussian. The offset exerts no force between fixed charges; through "
        "charges that respond to the positions it does."
    )
    doc_width = (
        "The widths sigma_k of the Gaussians, in Å, each positive. Defaults to "
        "the geometric sequence `base_width` * `width_ratio`^k for "
        "k = 0, ..., `n_gaussian` - 1."
    )
    doc_n_gaussian = "The number of Gaussians of the default widths."
    doc_base_width = (
        "The width of the first default Gaussian, in Å. Unset leaves the ladder "
        "to the config layer, which applies the SOG library rule "
        "sigma = rcut * 0.3633717409009413 for a bare `sog` kernel, at the "
        "descriptor's single-hop cutoff whatever its depth; "
        "set it to use an explicit ladder instead."
    )
    doc_width_ratio = (
        "The ratio of consecutive default widths. Must exceed one. Unset leaves "
        "the ladder to the config layer, which applies the SOG library rule for "
        "a bare `sog` kernel; set it to use an explicit ladder instead."
    )
    doc_trainable = "Whether the amplitudes and widths are trained."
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
        # The SOG library default, deepmd.dpmodel.long_range.kernel.SOG_DEFAULT_M.
        Argument("n_gaussian", int, optional=True, default=7, doc=doc_n_gaussian),
        Argument(
            "base_width",
            [float, type(None)],
            optional=True,
            default=None,
            doc=doc_base_width,
        ),
        Argument(
            "width_ratio",
            [float, type(None)],
            optional=True,
            default=None,
            doc=doc_width_ratio,
        ),
        Argument("trainable", bool, optional=True, default=True, doc=doc_trainable),
    ]


def latent_charge_net_args() -> list[Argument]:
    doc_neuron = "The number of neurons in each hidden layer of the charge network."
    doc_activation_function = f"The activation function in the charge network. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Defaults to the activation function of the energy fitting."
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection. Defaults to the setting of the energy fitting.'
    doc_precision = f"The precision of the charge network and kernel parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Defaults to the precision of the energy fitting."
    doc_trainable = "Whether the parameters of the charge network are trained. A list sets every hidden layer and the output layer separately."
    doc_seed = "Random seed for parameter initialization of the charge network. Defaults to a seed derived from the seed of the energy fitting."
    doc_bias = (
        "Initial per-type bias of the latent charge, in units of the elementary "
        "charge, one value per atom type. It seeds the charge network's output "
        "bias and remains trainable. The module subtracts the per-frame mean "
        "charge, so a common offset to every type is a gauge freedom."
    )
    return [
        Argument("neuron", list[int], optional=True, default=[64, 64], doc=doc_neuron),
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
        Argument("bias_atom_q", list[float], optional=True, default=None, doc=doc_bias),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
    ]


def charge_constraint_args() -> list[Argument]:
    doc_source = (
        "The source of the total charge of a frame: `neutral` for zero, "
        "`charge_spin` for the charge of the frame charge/spin condition, which "
        "requires a descriptor with `add_chg_spin_ebd`, or `fparam` for the frame "
        "parameter at `fparam_index`."
    )
    doc_fparam_index = "The column of the frame parameters holding the total charge, used when `source` is `fparam`."
    doc_channel = "The latent charge channel that is constrained to the total charge; the other channels stay unconstrained."
    return [
        Argument(
            "source",
            str,
            optional=True,
            default="neutral",
            doc=doc_source,
            extra_check=lambda x: x in ("neutral", "charge_spin", "fparam"),
            extra_check_errmsg="must be one of 'neutral', 'charge_spin' or 'fparam'",
        ),
        Argument("fparam_index", int, optional=True, default=0, doc=doc_fparam_index),
        Argument("channel", int, optional=True, default=0, doc=doc_channel),
    ]


@long_range_args_plugin.register(
    "latent_charge",
    doc="Interaction of latent charges predicted from the descriptor. "
    "For a non-periodic system the kernel is summed directly over every pair "
    "of atoms; for a periodic system (``periodic: true``) it is summed over "
    "the images of the cell in reciprocal space. Every channel interacts "
    "through the same kernel; every atom carries half of the interaction of "
    "its charges with all others.",
)
def long_range_latent_charge() -> list[Argument]:
    doc_channels = "The number of latent charge channels predicted per atom."
    doc_charge_net = (
        "The network predicting the latent charges, in units of the elementary "
        "charge, from the descriptor; it takes the frame and atomic parameters "
        "of the energy fitting."
    )
    doc_kernel = "The pair interaction kernel of the latent charges, in Å^-1."
    doc_charge_constraint = (
        "Shift one latent charge channel uniformly over the atoms of every frame "
        "so that it sums to the total charge of the frame. Unconstrained if not "
        "set."
    )
    doc_periodic = (
        "Evaluate the module on periodic systems as well: the kernel is summed "
        "over the images of the cell in reciprocal space, with the "
        "zero-wave-number mode dropped (the tin-foil convention, which places "
        "a uniform neutralizing background under a channel with a net "
        "charge), less the interaction of every charge with itself. "
        "Non-periodic systems keep the direct sum."
    )
    doc_kspace_tolerance = (
        "The relative weight of the slowest-decaying kernel mode at the "
        "wave-number cutoff k_max of a periodic system."
    )
    doc_k_grid_mode = (
        "How training evaluates the reciprocal sum of a periodic batch: "
        "'pme', the default of a periodic module, by the smooth particle-mesh "
        "Ewald method on a mesh sized by the cells of the batch at "
        "`pme_spacing`, whose cost grows nearly linearly with the system; "
        "'ragged' over the wave numbers of every frame within k_max, "
        "enumerated per batch, so that the k axis is a dynamic dimension; "
        "'fixed' over one integer grid shared by the frames, sized by the "
        "largest cell of the data statistics or by `k_grid_bounds`, with the "
        "points a frame does not reach masked, so that the k axis has a "
        "static length (a frame whose cell needs points beyond the grid is "
        "truncated to it, with a warning); or 'ellipsoid' over the integer "
        "points inside the packed ellipsoid sum_d (n_d / nk_d)^2 <= 1, with "
        "nk from `k_grid_bounds` or the data statistics, which for an "
        "orthogonal cell is exactly the wave-number sphere and keeps the k "
        "axis static. The ellipsoid mode requires orthogonal cells; use "
        "'pme' or 'ragged' for a tilted cell; or 'metric-ellipsoid' over the "
        "integer points inside `k_grid_bounds` that satisfy the physical "
        "|k| <= k_max, which serves a tilted cell at the cost of the sphere "
        "points rather than the box. A frozen model evaluates every periodic "
        "frame on the mesh of its cell, whatever the mode. 'fixed', "
        "'ellipsoid', 'metric-ellipsoid' and 'pme' require `periodic: true`."
    )
    doc_k_grid_bounds = (
        "The per-axis integer bounds [n1, n2, n3] of the fixed k grid, in "
        "place of the data statistics; for `k_grid_mode: ellipsoid` they are "
        "the semi-axes nk of the packed ellipsoid. Only meaningful with "
        "`k_grid_mode: fixed`, `k_grid_mode: ellipsoid` or "
        "`k_grid_mode: metric-ellipsoid`."
    )
    doc_decouple_k_grid = (
        "Decouple the wave-number cutoff of a periodic system from the kernel "
        "parameters: it is derived once from the initial parameters and kept "
        "for the life of the model, so that the k grid and the mesh stay put "
        "while the kernel trains (the kernel values still follow the live "
        "parameters). The frozen cutoff is serialized with the model. "
        "Requires `periodic: true`."
    )
    doc_pme_spacing = (
        "The largest spacing of the mesh of a periodic frame, in Angstrom. "
        "Used when `pme_accuracy` is left at its default; an explicit "
        "`pme_accuracy` wins over it. Requires `periodic: true`."
    )
    doc_pme_accuracy = (
        "Target grid error of a periodic frame, 1e-4 by default. The spacing "
        "is solved from the measured error law eps = C (Delta / sigma_min)^p "
        "in `deepmd/dpmodel/long_range/grid_rule.py`. By default "
        "(`pme_accuracy_metric: 'energy'`), this is the reciprocal-energy "
        "relative error |dE| / |E_k| (normalised by the k-space energy, "
        "p = 2*nu = 6 for order-6 CubeS2/QuadS/B-spline), which gives one "
        "consistent grid for both `ad` and `ik` force modes. Set "
        "`pme_accuracy_metric: 'force'` to size against the measured "
        "force-relative error law for the selected `(mesh_backend, pme_order, "
        "force_mode)` instead. The law alone sizes the grid: it is measured at "
        "the target spacings themselves, so there is no additional Nyquist "
        "ceiling (other than the order>=8 B-spline extrapolation guard) and a "
        "high spline order improves accuracy at the same grid rather than "
        "shrinking it. An explicit `pme_accuracy` wins over an explicit "
        "`pme_spacing`. Requires `periodic: true`."
    )
    doc_pme_accuracy_metric = (
        "Which measured error metric `pme_accuracy` targets: `'energy'` (the "
        "default, k-space-normalised reciprocal-energy error |dE| / |E_k|, "
        "giving the same grid for `ad` and `ik` force modes) or `'force'` "
        "(force-relative error for the selected `mesh_backend`, `pme_order`, "
        "and `force_mode`, using `FORCE_RULE` for `ad` and `IK_FORCE_RULE` "
        "for `ik`). Requires `periodic: true` when set to `'force'`."
    )
    doc_pme_order = (
        "The order of the B-splines that spread the charges to the mesh, 8 "
        "by default; 4 to 12 are accepted, and higher orders are more "
        "accurate per grid point. The midtown backend has a CubeS2 stencil of "
        "order 4 or 6 only: `pme_order: 4` selects order 4 and every other "
        "value selects order 6. Requires `periodic: true`."
    )
    doc_mesh_backend = (
        "The mesh solver of a periodic frame: `bspline` (the smooth "
        "particle-mesh Ewald sum, the default), `midtown` (the CubeS2 splines "
        "and cuFFT of the SOG library) or `quads` (the separable QuadS stencil "
        "of the same solver). The midtown and quads backends serve the SOG "
        "kernel and one channel; they evaluate order 6 or 4 independently of "
        "`pme_order`."
    )
    doc_force_mode = (
        "How the periodic force is differentiated on the mesh: `ad` (weight "
        "differentiation, the default) gathers the derivatives of the "
        "assignment weights, so the force is exactly the gradient of the mesh "
        "energy; `ik` differentiates the potential in Fourier space, one order "
        "more accurate in the mesh spacing but at three extra inverse "
        "transforms and without the exact-gradient property. `ik` requires "
        "`mesh_backend: midtown` or `mesh_backend: quads`. Requires "
        "`periodic: true`."
    )
    return [
        Argument("channels", int, optional=True, default=1, doc=doc_channels),
        Argument(
            "charge_net",
            dict,
            latent_charge_net_args(),
            optional=True,
            doc=doc_charge_net,
        ),
        Argument(
            "kernel",
            dict,
            [],
            [
                Variant(
                    "type",
                    interaction_kernel_args_plugin.get_all_argument(),
                    optional=True,
                    default_tag="les",
                    doc="The type of the kernel.",
                )
            ],
            optional=True,
            default={"type": "les"},
            doc=doc_kernel,
        ),
        Argument(
            "charge_constraint",
            dict,
            charge_constraint_args(),
            optional=True,
            default=None,
            doc=doc_charge_constraint,
        ),
        Argument("periodic", bool, optional=True, default=False, doc=doc_periodic),
        Argument(
            "kspace_tolerance",
            float,
            optional=True,
            default=1e-8,
            doc=doc_kspace_tolerance,
        ),
        Argument(
            "k_grid_mode",
            [str, None],
            optional=True,
            default=None,
            doc=doc_k_grid_mode,
            extra_check=lambda x: (
                x
                in (
                    None,
                    "ragged",
                    "fixed",
                    "pme",
                    "ellipsoid",
                    "metric-ellipsoid",
                )
            ),
            extra_check_errmsg=(
                "must be 'ragged', 'fixed', 'pme', 'ellipsoid' or 'metric-ellipsoid'"
            ),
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
            "pme_accuracy",
            [float, None],
            optional=True,
            default=None,
            doc=doc_pme_accuracy,
        ),
        Argument(
            "pme_accuracy_metric",
            str,
            optional=True,
            default="energy",
            doc=doc_pme_accuracy_metric,
            extra_check=lambda x: x in ("energy", "force"),
            extra_check_errmsg="must be 'energy' or 'force'",
        ),
        Argument(
            "pme_order",
            [int, None],
            optional=True,
            default=None,
            doc=doc_pme_order,
        ),
        Argument(
            "mesh_backend",
            str,
            optional=True,
            default="bspline",
            doc=doc_mesh_backend,
            extra_check=lambda x: x in ("bspline", "midtown", "quads"),
            extra_check_errmsg="must be 'bspline', 'midtown' or 'quads'",
        ),
        Argument(
            "force_mode",
            str,
            optional=True,
            default="ad",
            doc=doc_force_mode,
            extra_check=lambda x: x in ("ad", "ik"),
            extra_check_errmsg="must be 'ad' or 'ik'",
        ),
    ]


def long_range_args(backends: tuple[str, ...] = ("pt_expt",)) -> Argument:
    doc_long_range = (
        "A long-range module added to the atomic energy of the energy fitting. "
        "It reads the same descriptor and is evaluated on complete systems: "
        "non-periodic ones directly, periodic ones in reciprocal space when "
        "the module serves them. Validated with the DPA4C and DPA4 descriptors."
    )
    return Argument(
        "long_range",
        dict,
        [],
        [
            Variant(
                "type",
                long_range_args_plugin.get_all_argument(),
                doc="The type of the long-range module.",
            )
        ],
        optional=True,
        doc=supported_backends(*backends) + doc_long_range,
    )


#  --- Modifier configurations: --- #
modifier_args_plugin = ArgsPlugin()


@modifier_args_plugin.register("dipole_charge", doc=doc_dipole_charge)
def modifier_dipole_charge() -> list[Argument]:
    doc_model_name = "The name of the frozen dipole model file."
    doc_model_charge_map = f"The charge of the WFCC. The list length should be the same as the {make_link('sel_type', 'model[standard]/fitting_net[dipole]/sel_type')}. "
    doc_sys_charge_map = f"The charge of real atoms. The list length should be the same as the {make_link('type_map', 'model/type_map')}"
    doc_ewald_h = "The grid spacing of the FFT grid. Unit is A"
    doc_ewald_beta = f"The splitting parameter of Ewald sum. Unit is A^{-1}"

    return [
        Argument("model_name", str, optional=False, doc=doc_model_name),
        Argument(
            "model_charge_map", list[float], optional=False, doc=doc_model_charge_map
        ),
        Argument("sys_charge_map", list[float], optional=False, doc=doc_sys_charge_map),
        Argument("ewald_beta", float, optional=True, default=0.4, doc=doc_ewald_beta),
        Argument("ewald_h", float, optional=True, default=1.0, doc=doc_ewald_h),
    ]


def modifier_variant_type_args() -> Variant:
    doc_modifier_type = "The type of modifier."
    return Variant(
        "type",
        modifier_args_plugin.get_all_argument(),
        optional=False,
        doc=doc_modifier_type,
    )


#  --- model compression configurations: --- #
def model_compression() -> list[Argument]:
    doc_model_file = "The input model file, which will be compressed by the DeePMD-kit."
    doc_table_config = "The arguments of model compression, including extrapolate(scale of model extrapolation), stride(uniform stride of tabulation's first and second table), and frequency(frequency of tabulation overflow check)."
    doc_min_nbor_dist = (
        "The nearest distance between neighbor atoms saved in the frozen model."
    )

    return [
        Argument("model_file", str, optional=False, doc=doc_model_file),
        Argument("table_config", list[float], optional=False, doc=doc_table_config),
        Argument("min_nbor_dist", float, optional=False, doc=doc_min_nbor_dist),
    ]


#  --- model compression configurations: --- #
def model_compression_type_args() -> Variant:
    doc_compress_type = "The type of model compression, which should be consistent with the descriptor type."

    return Variant(
        "type",
        [Argument("se_e2_a", dict, model_compression(), alias=["se_a"])],
        optional=True,
        default_tag="se_e2_a",
        doc=doc_compress_type,
    )


model_args_plugin = ArgsPlugin()
# for models that require another model as input
hybrid_model_args_plugin = ArgsPlugin()


def model_args(
    exclude_hybrid: bool = False,
    extra_model_types: "list[Argument] | None" = None,
) -> list[Argument]:
    doc_type_map = "A list of strings. Give the name to each type of atoms. It is noted that the number of atom type of training system must be less than 128 in a GPU environment. If not given, type.raw in each system should use the same type indexes, and type_map.raw will take no effect."
    doc_data_stat_nbatch = "The model determines the normalization from the statistics of the data. This key specifies the number of `frames` in each `system` used for statistics."
    doc_data_stat_protect = "Protect parameter for atomic energy regression."
    doc_data_stat_full = (
        "Scan every frame of the training data to compute the output statistics "
        "(bias and standard deviation of the fitting target) exactly, instead of "
        "estimating them from `data_stat_nbatch` batches per system. Recommended "
        "for datasets containing rare elements, whose bias is otherwise fitted "
        "from too few frames. Input statistics still use `data_stat_nbatch`."
    )
    doc_data_bias_nsample = "The number of training samples in a system to compute and change the energy bias."
    doc_type_embedding = "The type embedding. In other backends, the type embedding is already included in the descriptor."
    doc_modifier = "The modifier of model output."
    doc_use_srtab = "The table for the short-range pairwise interaction added on top of DP. The table is a text data file with (N_t + 1) * N_t / 2 + 1 columes. The first colume is the distance between atoms. The second to the last columes are energies for pairs of certain types. For example we have two atom types, 0 and 1. The columes from 2nd to 4th are for 0-0, 0-1 and 1-1 correspondingly."
    doc_smin_alpha = "The short-range tabulated interaction will be switched according to the distance of the nearest neighbor. This distance is calculated by softmin. This parameter is the decaying parameter in the softmin. It is only required when `use_srtab` is provided."
    doc_sw_rmin = "The lower boundary of the interpolation between short-range tabulated interaction and DP. It is only required when `use_srtab` is provided."
    doc_sw_rmax = "The upper boundary of the interpolation between short-range tabulated interaction and DP. It is only required when `use_srtab` is provided."
    doc_srtab_add_bias = "Whether add energy bias from the statistics of the data to short-range tabulated atomic energy. It only takes effect when `use_srtab` is provided."
    doc_compress_config = "Model compression configurations"
    doc_spin = "The settings for systems with spin."
    doc_atom_exclude_types = "Exclude the atomic contribution of the listed atom types"
    doc_pair_exclude_types = "The atom pairs of the listed types are not treated to be neighbors, i.e. they do not see each other."
    doc_preset_out_bias = (
        "Fix the atomic output bias of chosen elements instead of fitting it from the data, keyed by output name. "
        "For an energy model it is the energy of an isolated atom, so with `vacuum_ref` in the fitting net an atom "
        "without neighbors gives exactly this energy. Four forms are accepted: a dict keyed by element symbol, "
        "e.g. `{'energy': {'O': -430.1, 'H': -13.6}}`; the name of a bundled table of isolated-atom energies, e.g. "
        "`{'energy': 'omat24'}`, one of `mptraj`, `omat24`, `omol25`, `omc25`, `odac25`, `openmd` and `domain_cluster`, which takes precedence "
        "over a file of the same name; "
        "the path of a JSON file holding such a dict, e.g. `{'energy': 'e0.json'}`, relative to the working directory; "
        "or a list with one entry per type of the `type_map` (`null` leaves a type unassigned), which is also the form "
        "for tensor outputs, e.g. `{'dipole': [null, [0., 1., 2.]]}`. "
        "An entry may also name the isolated atom the value belongs to. `spin` gives the magnitude of its spin "
        "moment, e.g. `{'energy': {'Fe': {'value': -3.4, 'spin': 3.0}}}`, in the units of the spin input; a "
        "native-spin model with `vacuum_ref` then gives exactly this energy to an atom without neighbors that "
        "carries this moment, and an element without it takes the number of unpaired electrons of its neutral "
        "ground-state atom. `charge` and `multiplicity` give the charge and spin condition of the atom, e.g. "
        "`{'energy': {'H': {'value': -13.4, 'charge': 0, 'multiplicity': 2}}}`; a model with `add_chg_spin_ebd` "
        "and `vacuum_ref` then references the element to this condition, so an atom without neighbors in it has "
        "exactly this energy. An element whose entry names no condition is referenced to `default_chg_spin`. "
        "Elements outside the `type_map` are ignored and every element that occurs in the data must be assigned. "
        "A table is resolved once when the input is processed and its values are stored in the model. An assigned "
        "output is taken from the preset without statistics, both when a model is initialized and when its bias is "
        "changed by fine-tuning. `dp change-bias` fits from its input data without reapplying the model's stored "
        "preset; explicit `--bias-value` values override the bias directly. "
        "Dipole models apply no output bias and take no preset."
    )
    doc_task = (
        "The name of the task of a single-task model. Fine-tuning identifies a "
        "task by its name: in a multi-task model the branch key names the "
        "task. A multi-task fine-tuning from a single-task model continues it "
        "in the branch of the same name, and starts other branches from it "
        "when their `finetune_head` is that name. Without a name the task is "
        "`Default`."
    )
    doc_finetune_head = (
        "The chosen fitting net to fine-tune on, when doing multi-task fine-tuning. "
        "If not set or set to 'RANDOM', the fitting net will be randomly initialized."
    )

    hybrid_models = []
    if not exclude_hybrid:
        hybrid_models.extend(hybrid_model_args_plugin.get_all_argument())
    return Argument(
        "model",
        dict,
        [
            Argument("type_map", list[str], optional=True, doc=doc_type_map),
            Argument(
                "data_stat_nbatch",
                int,
                optional=True,
                default=10,
                doc=doc_data_stat_nbatch,
            ),
            Argument(
                "data_stat_protect",
                float,
                optional=True,
                default=1e-2,
                doc=doc_data_stat_protect,
            ),
            Argument(
                "data_stat_full",
                bool,
                optional=True,
                default=False,
                doc=supported_backends("pt", "pd") + doc_data_stat_full,
            ),
            Argument(
                "data_bias_nsample",
                int,
                optional=True,
                default=10,
                doc=doc_data_bias_nsample,
            ),
            Argument(
                "use_srtab",
                str,
                optional=True,
                doc=doc_use_srtab,
            ),
            Argument(
                "smin_alpha",
                float,
                optional=True,
                doc=doc_smin_alpha,
            ),
            Argument("sw_rmin", float, optional=True, doc=doc_sw_rmin),
            Argument("sw_rmax", float, optional=True, doc=doc_sw_rmax),
            Argument(
                "pair_exclude_types",
                list,
                optional=True,
                default=[],
                doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
                + doc_pair_exclude_types,
            ),
            Argument(
                "atom_exclude_types",
                list,
                optional=True,
                default=[],
                doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
                + doc_atom_exclude_types,
            ),
            Argument(
                "preset_out_bias",
                dict[
                    str,
                    list[float | list | dict | None]
                    | dict[str, float | list | dict]
                    | str,
                ],
                optional=True,
                default=None,
                doc=supported_backends("pt", "pd", "pt_expt", "jax")
                + doc_preset_out_bias,
            ),
            Argument(
                "srtab_add_bias",
                bool,
                optional=True,
                default=True,
                doc=supported_backends("tf") + doc_srtab_add_bias,
            ),
            Argument(
                "type_embedding",
                dict,
                type_embedding_args(),
                [],
                optional=True,
                doc=supported_backends("tf") + doc_type_embedding,
            ),
            Argument(
                "modifier",
                dict,
                [],
                [modifier_variant_type_args()],
                optional=True,
                doc=supported_backends("tf") + doc_modifier,
            ),
            Argument(
                "compress",
                dict,
                [],
                [model_compression_type_args()],
                optional=True,
                doc=supported_backends("tf") + doc_compress_config,
                fold_subdoc=True,
            ),
            Argument(
                "spin",
                dict,
                spin_args(),
                [],
                optional=True,
                doc=supported_backends("tf", "pt", "pt_expt") + doc_spin,
            ),
            Argument(
                "finetune_head",
                str,
                optional=True,
                doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
                + doc_finetune_head,
            ),
            Argument(
                "task",
                str,
                optional=True,
                default=None,
                doc=supported_backends("pt_expt") + doc_task,
            ),
        ],
        [
            Variant(
                "type",
                [
                    *model_args_plugin.get_all_argument(),
                    *hybrid_models,
                    *(extra_model_types or []),
                ],
                optional=True,
                default_tag="standard",
            ),
        ],
    )


@model_args_plugin.register("standard")
def standard_model_args() -> Argument:
    doc_descrpt = "The descriptor of atomic environment."
    doc_fitting = "The fitting of physical properties."
    doc_model_branch_alias = (
        "List of aliases for this model branch. "
        "Multiple aliases can be defined, and any alias can reference this branch throughout the model usage. "
        "Used only in multi-task models."
    )
    doc_info = (
        "Dictionary of metadata for this model or model branch. "
        "Store arbitrary key-value pairs with model- or branch-specific information. "
        "Used in both single- and multi-task models."
    )

    ca = Argument(
        "standard",
        dict,
        [
            Argument(
                "descriptor",
                dict,
                [],
                [descrpt_variant_type_args()],
                doc=doc_descrpt,
            ),
            Argument(
                "fitting_net",
                dict,
                [],
                [fitting_variant_type_args()],
                doc=doc_fitting,
            ),
            Argument(
                "model_branch_alias",
                list[str],
                optional=True,
                default=[],
                doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
                + doc_model_branch_alias,
            ),
            Argument(
                "info",
                dict,
                optional=True,
                default={},
                doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2") + doc_info,
            ),
            long_range_args(),
            *_bridging_method_args(),
        ],
        doc=supported_backends("tf", "pt", "jax", "pd", "pt_expt", "tf2")
        + "Standard model, which contains a descriptor and a fitting.",
    )
    return ca


def _bridging_method_args() -> list[Argument]:
    """The concise analytical-bridging arguments, shared by the model types
    that accept the ``bridging_method`` sugar (``dpa4`` and ``standard``, the
    latter with a DPA4C descriptor).
    """
    doc_bridging_method = (
        "Short-range bridging method. Supports 'ZBL' and 'NLH'. "
        "The value is case-insensitive; set it to 'None' to disable bridging. "
        "This concise form is the recommended interface; it expands to the "
        "equivalent explicit `linear_ener` composition over the learned "
        "model and an `inner_potential` sub-model."
    )
    doc_bridging_truncation = (
        "Radius at which the analytical potential ends, as a fraction of the "
        "covalent bond length of each atom pair. Below it the screened Coulomb "
        "series minus its cubic Taylor polynomial at the end radius is added to "
        "the learned energy, without any switching function: the term is "
        "non-negative, decreasing, convex and C^3, and exactly zero beyond the "
        "end radius. The default 1.1 reaches just beyond first-neighbor bonds, "
        "so the term carries the pressure of every uniform compression."
    )
    doc_bridging_clamp = (
        "Fraction of each atom pair's data edge (the separation set by "
        "`bridging_support` from the training contacts) at and below "
        "which the separation the learned descriptor reads is frozen; between it "
        "and the data edge the read separation rises smoothly to the true one. "
        "The data edges are recorded from the training batches and stored with "
        "the model, so the clamp is the identity on every training contact "
        "except those of the fewer frames below an edge, and below the data the "
        "analytical potential alone carries the repulsion. Set it to null to let "
        "the descriptor read every separation unchanged."
    )
    doc_bridging_support = (
        "Rank, counted from the smallest, of the per-frame shortest separation "
        "of an atom pair that becomes its data edge, capped at the pair's "
        "covalent bond length; separations in the same 1e-6 Å bin count once. "
        "1 takes the shortest contact of any frame; a larger value keeps a "
        "single unusual frame from moving the edge into a range that no other "
        "frame covers, where the learned part would be fitted to that one frame "
        "alone."
    )
    return [
        Argument(
            "bridging_method",
            str,
            optional=True,
            default="None",
            doc=supported_backends("pt", "pt_expt") + doc_bridging_method,
        ),
        Argument(
            "bridging_truncation",
            float,
            optional=True,
            default=DEFAULT_TRUNCATION,
            doc=supported_backends("pt", "pt_expt") + doc_bridging_truncation,
        ),
        Argument(
            "bridging_clamp",
            [float, None],
            optional=True,
            default=DEFAULT_CLAMP,
            doc=supported_backends("pt", "pt_expt") + doc_bridging_clamp,
        ),
        Argument(
            "bridging_support",
            int,
            optional=True,
            default=DEFAULT_SUPPORT,
            doc=supported_backends("pt", "pt_expt") + doc_bridging_support,
        ),
    ]


@model_args_plugin.register(
    "dpa4",
    alias=["DPA4", "SeZM", "sezm"],
)
def sezm_model_args() -> Argument:
    doc_descrpt = "Descriptor configuration for atomic environments. DPA4/SeZM uses the SeZM descriptor."
    doc_fitting = (
        "Fitting network configuration. DPA4/SeZM uses the `dpa4_ener` GLU "
        "energy fitting by default. The PyTorch backend also supports invariant "
        "`property` fitting; PyTorch Exportable currently accepts only "
        "`dpa4_ener`."
    )
    doc_model_branch_alias = (
        "List of aliases for this model branch. "
        "Multiple aliases can be defined, and any alias can reference this branch throughout the model usage. "
        "Used only in multitask models."
    )
    doc_info = (
        "Dictionary of metadata for this model branch. "
        "Store arbitrary key-value pairs with branch-specific information. "
        "Used only in multitask models."
    )
    doc_use_compile = (
        "Experimental feature. If True, use compact sparse edges together with "
        "symbolic make_fx and torch.compile in the DPA4/SeZM model. "
        "This path may still expose PyTorch compiler bugs, but can improve "
        "training speed by roughly 2-3x on supported workloads. "
        "Requires a PyTorch release listed in "
        ":data:`deepmd.pt.utils.compile_compat.SUPPORTED_COMPILE_TORCH` "
        "(currently 2.11.x, 2.12.x, and 2.13.x). "
        "NVIDIA GPUs require CUDA >= 12.6. "
        "Apple Silicon Macs are also supported. Tested with Python 3.13."
    )
    doc_enable_tf32 = (
        "If True, enable TF32 matmul precision for CUDA training forwards. "
        "This training-time setting is independent of `use_compile`; eval-time "
        "TF32 is controlled separately by `validating.tf32_infer` or "
        "`DP_TF32_INFER`."
    )
    doc_lora_rank = "LoRA rank; adapters are injected on every SO3Linear and SO2Linear."
    doc_lora_alpha = (
        "LoRA scaling numerator; effective scaling is alpha / rank. "
        "When omitted, alpha defaults to rank (scaling = 1.0)."
    )
    doc_lora = (
        "Low-rank adaptation for fine-tuning. Single-task only; "
        "setting this in a multi-task input (top-level or per-branch) "
        "raises an error in `preprocess_shared_params` because "
        "`share_params` links descriptor modules across branches to "
        "the same object, which would collapse per-branch LoRA into "
        "one shared adapter. "
        "When set, backbone SO3Linear and SO2Linear weights are frozen and "
        "low-rank A/B adapters are injected alongside them (the adapters share "
        "the base shape family so HybridMuon's slice route applies identically). "
        "fitting_net, env_seed_embedding, radial_embedding, and small parameters "
        "(norm scales, LayerScale, FiLM strength, attention projections, bias terms) "
        "stay fully trainable; type embeddings, radial frequencies, and "
        "GatedActivation gate projections are frozen. mid-train latest checkpoints "
        "include LoRA parameters for resume; best checkpoints from full validation "
        "are saved with LoRA deltas folded into base weights, producing plain "
        "DPA4/SeZM checkpoints suitable for deployment."
    )
    doc_model = (
        "DPA4/SeZM model scaffold with the SeZM descriptor. It supports energy "
        "fitting in PyTorch, PyTorch Exportable and JAX, plus invariant-property "
        "fitting in PyTorch and JAX."
    )

    # ``get_argument`` constructs a fresh Argument, so narrowing this label does
    # not change the generic property fitting used by standard models.
    dpa4_property_fitting = fitting_args_plugin.get_argument("property")
    dpa4_property_fitting.doc = supported_backends("pt", "jax")

    ca = Argument(
        "dpa4",
        dict,
        [
            Argument(
                "descriptor",
                dict,
                [],
                [
                    Variant(
                        "type",
                        [descrpt_args_plugin.get_argument("dpa4")],
                        optional=True,
                        default_tag="dpa4",
                        doc="The type of the descriptor.",
                    )
                ],
                doc=supported_backends("pt", "jax", "pt_expt") + doc_descrpt,
            ),
            Argument(
                "fitting_net",
                dict,
                [],
                [
                    Variant(
                        "type",
                        [
                            fitting_args_plugin.get_argument("dpa4_ener"),
                            dpa4_property_fitting,
                        ],
                        optional=True,
                        default_tag="dpa4_ener",
                        doc="The type of the fitting.",
                    )
                ],
                doc=supported_backends("pt", "jax", "pt_expt") + doc_fitting,
            ),
            Argument(
                "use_compile",
                bool,
                optional=True,
                default=False,
                doc=supported_backends("pt") + doc_use_compile,
            ),
            Argument(
                "enable_tf32",
                bool,
                optional=True,
                default=True,
                doc=supported_backends("pt") + doc_enable_tf32,
            ),
            Argument(
                "model_branch_alias",
                list[str],
                optional=True,
                default=[],
                doc=supported_backends("pt", "pt_expt") + doc_model_branch_alias,
            ),
            Argument(
                "info",
                dict,
                optional=True,
                default={},
                doc=supported_backends("pt", "pt_expt") + doc_info,
            ),
            long_range_args(("pt", "pt_expt")),
            *_bridging_method_args(),
            Argument(
                "lora",
                dict,
                [
                    Argument(
                        "rank",
                        int,
                        doc=supported_backends("jax", "pt") + doc_lora_rank,
                    ),
                    Argument(
                        "alpha",
                        float,
                        optional=True,
                        default=None,
                        doc=supported_backends("jax", "pt") + doc_lora_alpha,
                    ),
                ],
                optional=True,
                default=None,
                doc=supported_backends("jax", "pt") + doc_lora,
            ),
        ],
        alias=["DPA4", "SeZM", "sezm"],
        doc=supported_backends("jax", "pt", "pt_expt") + doc_model,
    )
    return ca


@hybrid_model_args_plugin.register("pairwise_dprc")
def pairwise_dprc() -> Argument:
    qm_model_args = model_args(exclude_hybrid=True)
    qm_model_args.name = "qm_model"
    qm_model_args.fold_subdoc = True
    qmmm_model_args = model_args(exclude_hybrid=True)
    qmmm_model_args.name = "qmmm_model"
    qmmm_model_args.fold_subdoc = True
    ca = Argument(
        "pairwise_dprc",
        dict,
        [
            qm_model_args,
            qmmm_model_args,
        ],
        doc=supported_backends("tf"),
    )
    return ca


@model_args_plugin.register("frozen")
def frozen_model_args() -> Argument:
    doc_model_file = "Path to the frozen model file."
    ca = Argument(
        "frozen",
        dict,
        [
            Argument("model_file", str, optional=False, doc=doc_model_file),
        ],
        doc=supported_backends("tf", "pt", "pd", "pt_expt"),
    )
    return ca


@model_args_plugin.register("pairtab")
def pairtab_model_args() -> Argument:
    doc_tab_file = "Path to the tabulation file."
    doc_rcut = "The cut-off radius."
    doc_sel = 'This parameter sets the number of selected neighbors. Note that this parameter is a little different from that in other descriptors. Instead of separating each type of atoms, only the summation matters. And this number is highly related with the efficiency, thus one should not make it too large. Usually 200 or less is enough, far away from the GPU limitation 4096. It can be:\n\n\
    - `int`. The maximum number of neighbor atoms to be considered. We recommend it to be less than 200. \n\n\
    - `list[int]`. The length of the list should be the same as the number of atom types in the system. `sel[i]` gives the selected number of type-i neighbors. Only the summation of `sel[i]` matters, and it is recommended to be less than 200.\
    - `str`. Can be "auto:factor" or "auto". "factor" is a float number larger than 1. This option will automatically determine the `sel`. In detail it counts the maximal number of neighbors within the cutoff radius for each type of neighbor, then multiply the maximum by the "factor". Finally, the number is rounded up to a multiple of 4. The option "auto" is equivalent to "auto:1.1".'
    ca = Argument(
        "pairtab",
        dict,
        [
            Argument("tab_file", str, optional=False, doc=doc_tab_file),
            Argument("rcut", float, optional=False, doc=doc_rcut),
            Argument("sel", [int, list[int], str], optional=False, doc=doc_sel),
        ],
        doc=supported_backends("tf") + "Pairwise tabulation energy model.",
    )
    return ca


def inner_potential_model_args() -> Argument:
    """Child-only model type: NOT registered in ``model_args_plugin``, so
    ``model.type: "inner_potential"`` is rejected at the top level; it is
    injected only into the ``linear_ener`` ``models`` variant.
    """
    doc_mode = (
        "The analytical pair-potential formula. Supports 'zbl', the ZBL "
        "universal screened repulsion, and 'nlh', a repulsion refitted to "
        "self-consistent density-functional pair energies (case-insensitive)."
    )
    doc_truncation = (
        "Radius at which the analytical potential ends, as a fraction of the "
        "covalent bond length of each atom pair. Below it the screened Coulomb "
        "series minus its cubic Taylor polynomial at the end radius is added to "
        "the learned energy, without any switching function: the term is "
        "non-negative, decreasing, convex and C^3, and exactly zero beyond the "
        "end radius. The default 1.1 reaches just beyond first-neighbor bonds, "
        "so the term carries the pressure of every uniform compression."
    )
    doc_clamp = (
        "Fraction of each atom pair's data edge (the separation set by "
        "`support` from the training contacts) at and below which the "
        "separation the descriptor of the learned sibling reads is frozen; "
        "between it and the data edge the read separation rises smoothly to the "
        "true one. The data edges are recorded from the training batches and "
        "stored with the model, so the clamp is the identity on every training "
        "contact except those of the fewer frames below an edge, and below the "
        "data the analytical potential alone carries the repulsion. Set it to "
        "null to let the descriptor read every separation unchanged."
    )
    doc_support = (
        "Rank, counted from the smallest, of the per-frame shortest separation "
        "of an atom pair that becomes the data edge of the clamp of the learned "
        "sibling, capped at the pair's covalent bond length; separations in the "
        "same 1e-6 Å bin count once."
    )
    ca = Argument(
        "inner_potential",
        dict,
        [
            Argument("mode", str, optional=True, default="zbl", doc=doc_mode),
            Argument(
                "truncation",
                float,
                optional=True,
                default=DEFAULT_TRUNCATION,
                doc=doc_truncation,
            ),
            Argument(
                "clamp",
                [float, None],
                optional=True,
                default=DEFAULT_CLAMP,
                doc=doc_clamp,
            ),
            Argument(
                "support",
                int,
                optional=True,
                default=DEFAULT_SUPPORT,
                doc=doc_support,
            ),
        ],
        doc=supported_backends("pt", "pt_expt")
        + "Analytical close-contact pair potential (e.g. ZBL), usable only as a "
        "sub-model of a `linear_ener` composition over one DPA4 or DPA4C model; "
        "its `clamp` and `support` are derived onto the learned sibling's "
        "descriptor at build time.",
    )
    return ca


@hybrid_model_args_plugin.register("linear_ener")
def linear_ener_model_args() -> Argument:
    doc_weights = (
        "If the type is list of float, a list of weights for each model. "
        'If "mean", the weights are set to be 1 / len(models). '
        'If "sum", the weights are set to be 1.'
    )
    doc_shared_dict = "The definition of the shared parameters used in the `models` within linear model."
    models_args = model_args(
        exclude_hybrid=True,
        # child-only model type: valid inside `models`, rejected at top level
        extra_model_types=[inner_potential_model_args()],
    )
    models_args.name = "models"
    models_args.fold_subdoc = True
    models_args.set_dtype(list)
    models_args.set_repeat(True)
    models_args.doc = "The sub-models."
    ca = Argument(
        "linear_ener",
        dict,
        [
            models_args,
            Argument(
                "weights",
                [list, str],
                optional=False,
                doc=doc_weights,
            ),
            Argument(
                "shared_dict", dict, optional=True, default={}, doc=doc_shared_dict
            ),
        ],
        doc=supported_backends("tf", "pt", "pt_expt"),
    )
    return ca


#  --- Learning rate configurations: --- #
lr_args_plugin = ArgsPlugin()


def _check_lr_stop_args(data: dict[str, Any]) -> bool:
    """
    Check that stop_lr and stop_lr_ratio are mutually exclusive.
    If neither is provided, set a default stop_lr for backward compatibility.

    Parameters
    ----------
    data : dict[str, Any]
        The learning rate configuration dictionary.

    Returns
    -------
    bool
        True if validation passes.

    Raises
    ------
    ValueError
        If both stop_lr and stop_lr_ratio are provided.
    """
    has_stop_lr = "stop_lr" in data and data["stop_lr"] is not None
    has_stop_lr_ratio = "stop_lr_ratio" in data and data["stop_lr_ratio"] is not None

    if has_stop_lr and has_stop_lr_ratio:
        raise ValueError(
            "stop_lr and stop_lr_ratio are mutually exclusive. "
            f"Got stop_lr={data['stop_lr']}, stop_lr_ratio={data['stop_lr_ratio']}"
        )
    # Set default stop_lr for backward compatibility (old default was 5e-8)
    if not has_stop_lr and not has_stop_lr_ratio:
        data["stop_lr"] = 5e-8
    return True


def _check_warmup_args(data: dict[str, Any]) -> bool:
    """
    Check that warmup_steps and warmup_ratio are mutually exclusive.

    Parameters
    ----------
    data : dict[str, Any]
        The learning rate configuration dictionary.

    Returns
    -------
    bool
        True if validation passes.

    Raises
    ------
    ValueError
        If both warmup_steps (non-zero) and warmup_ratio are provided.
    """
    # warmup_steps default is 0, so check for non-zero value
    has_warmup_steps = "warmup_steps" in data and data["warmup_steps"] != 0
    has_warmup_ratio = "warmup_ratio" in data and data["warmup_ratio"] is not None

    if has_warmup_steps and has_warmup_ratio:
        raise ValueError(
            "warmup_steps and warmup_ratio are mutually exclusive. "
            f"Got warmup_steps={data['warmup_steps']}, warmup_ratio={data['warmup_ratio']}"
        )
    return True


def _check_decay_steps_args(data: dict[str, Any]) -> bool:
    """
    Check that decay_steps is positive and decay_rate is valid for exponential learning rate.

    Parameters
    ----------
    data : dict[str, Any]
        The learning rate configuration dictionary.

    Returns
    -------
    bool
        True if validation passes.

    Raises
    ------
    ValueError
        If decay_steps is not positive.
        If decay_rate is not positive.
    """
    lr_type = data.get("type", "exp")
    if lr_type != "exp":
        return True

    decay_steps = data.get("decay_steps")
    if decay_steps is not None and decay_steps <= 0:
        raise ValueError(f"decay_steps ({decay_steps}) must be positive.")

    decay_rate = data.get("decay_rate")
    if decay_rate is not None and (decay_rate <= 0 or decay_rate > 1):
        raise ValueError(
            f"decay_rate ({decay_rate}) must be in (0, 1] for exponential decay."
        )
    return True


def _check_wsd_args(data: dict[str, Any]) -> bool:
    """
    Check WSD-specific learning rate arguments.

    Parameters
    ----------
    data : dict[str, Any]
        The learning rate configuration dictionary.

    Returns
    -------
    bool
        True if validation passes.

    Raises
    ------
    ValueError
        If the WSD-specific arguments are invalid.
    """
    lr_type = data.get("type", "exp")
    if lr_type != "wsd":
        return True

    start_lr = data.get("start_lr")
    if start_lr is not None and start_lr <= 0:
        raise ValueError(f"start_lr ({start_lr}) must be positive for WSD.")

    stop_lr = data.get("stop_lr")
    if stop_lr is not None and stop_lr <= 0:
        raise ValueError(f"stop_lr ({stop_lr}) must be positive for WSD.")

    stop_lr_ratio = data.get("stop_lr_ratio")
    if stop_lr_ratio is not None and stop_lr_ratio <= 0:
        raise ValueError(f"stop_lr_ratio ({stop_lr_ratio}) must be positive for WSD.")

    decay_phase_ratio = data.get("decay_phase_ratio")
    if decay_phase_ratio is not None and (
        decay_phase_ratio <= 0 or decay_phase_ratio > 1
    ):
        raise ValueError(f"decay_phase_ratio ({decay_phase_ratio}) must be in (0, 1].")

    decay_type = data.get("decay_type")
    if decay_type is not None and decay_type not in (
        "inverse_linear",
        "cosine",
        "linear",
    ):
        raise ValueError(
            f"decay_type must be one of {('inverse_linear', 'cosine', 'linear')}. Got decay_type={decay_type}."
        )
    return True


@lr_args_plugin.register(
    "exp", doc=supported_backends("tf", "pt", "jax", "pd", "pt_expt", "tf2")
)
def learning_rate_exp() -> list[Argument]:
    """
    Defines an exponential-decayed learning rate schedule with optional warmup.

    The learning rate starts at `start_lr` (after warmup) and decays exponentially
    to `stop_lr` over the training steps.
    """
    doc_decay_steps = (
        "The learning rate is decaying every this number of training steps. "
        "If decay_steps exceeds the decay phase steps (num_steps - warmup_steps) "
        "and decay_rate is not provided, it will be automatically adjusted to a "
        "sensible default value."
    )
    doc_decay_rate = (
        "The decay rate for the learning rate. "
        "If this is provided, it will be used directly as the decay rate for learning rate "
        "instead of calculating it through interpolation between start_lr and stop_lr."
    )
    doc_smooth = (
        "If True, use smooth exponential decay (lr decays continuously). "
        "If False (default), use stepped decay (lr decays every decay_steps)."
    )

    # Only exp-specific arguments (common args are outside Variant)
    return [
        Argument("decay_steps", int, optional=True, default=5000, doc=doc_decay_steps),
        Argument(
            "decay_rate",
            float,
            optional=True,
            default=None,
            doc=doc_decay_rate,
        ),
        Argument("smooth", bool, optional=True, default=False, doc=doc_smooth),
    ]


@lr_args_plugin.register(
    "cosine", doc=supported_backends("tf", "pt", "jax", "pd", "pt_expt", "tf2")
)
def learning_rate_cosine() -> list[Argument]:
    """
    Defines a cosine annealing learning rate schedule with optional warmup.

    The learning rate starts at `start_lr` (after warmup) and gradually
    decreases to `stop_lr` following a cosine curve over the training steps.
    """
    # Cosine annealing has no type-specific arguments
    # (common args like start_lr, stop_lr, warmup settings are outside Variant)
    return []


@lr_args_plugin.register(
    "wsd", doc=supported_backends("tf", "pt", "jax", "pd", "pt_expt", "tf2")
)
def learning_rate_wsd() -> list[Argument]:
    """
    Defines a warmup-stable-decay learning rate schedule with configurable
    decay rules.

    The learning rate stays at `start_lr` during the stable phase and then
    decays to `stop_lr` with the selected decay rule.
    """
    doc_decay_phase_ratio = (
        "The ratio of the decay phase to total training steps. "
        "The remaining post-warmup steps are used as the stable phase. "
        "Default is 0.1."
    )
    doc_decay_type = "The decay rule used in the decay phase. Supported values are `inverse_linear` (default), `cosine`, and `linear`."
    return [
        Argument(
            "decay_phase_ratio",
            float,
            optional=True,
            default=0.1,
            doc=doc_decay_phase_ratio,
        ),
        Argument(
            "decay_type",
            str,
            optional=True,
            default="inverse_linear",
            doc=doc_decay_type,
        ),
    ]


def learning_rate_variant_type_args() -> Variant:
    doc_lr = "The type of the learning rate."

    return Variant(
        "type",
        lr_args_plugin.get_all_argument(),
        optional=True,
        default_tag="exp",
        doc=doc_lr,
    )


def learning_rate_args(fold_subdoc: bool = False) -> Argument:
    doc_scale_by_worker = "When parallel training or batch size scaled, how to alter learning rate. Valid values are `linear`(default), `sqrt` or `none`."
    doc_lr = "The definition of learning rate"
    doc_start_lr = "The learning rate at the start of the training (after warmup)."
    doc_stop_lr = "The desired learning rate at the end of training. Mutually exclusive with stop_lr_ratio."
    doc_stop_lr_ratio = "The ratio of stop_lr to start_lr. stop_lr = start_lr * stop_lr_ratio. Mutually exclusive with stop_lr."
    doc_warmup_steps = (
        "The number of steps for learning rate warmup. "
        "During warmup, the learning rate increases linearly from "
        "warmup_start_factor * start_lr to start_lr. "
        "Mutually exclusive with warmup_ratio. Default is 0 (no warmup)."
    )
    doc_warmup_ratio = (
        "The ratio of warmup steps to total training steps. "
        "The actual number of warmup steps is int(warmup_ratio * num_steps)."
        "Mutually exclusive with warmup_steps."
    )
    doc_warmup_start_factor = (
        "The factor of start_lr for the initial warmup learning rate. "
        "The warmup learning rate starts from warmup_start_factor * start_lr. "
        "Default is 0.0, meaning the learning rate starts from zero."
    )

    def _check_lr_args(data: dict[str, Any]) -> bool:
        """Check learning rate argument constraints."""
        # Check stop_lr and stop_lr_ratio
        _check_lr_stop_args(data)
        # Check warmup_steps and warmup_ratio
        _check_warmup_args(data)
        # Check decay_steps and decay_rate
        _check_decay_steps_args(data)
        # Check WSD-specific arguments
        _check_wsd_args(data)
        return True

    # Common arguments for all learning rate types (outside Variant)
    common_args = [
        Argument("start_lr", float, optional=False, doc=doc_start_lr),
        Argument(
            "stop_lr",
            float,
            optional=True,
            default=None,
            doc=doc_stop_lr,
        ),
        Argument(
            "stop_lr_ratio",
            float,
            optional=True,
            default=None,
            doc=doc_stop_lr_ratio,
        ),
        Argument(
            "warmup_steps",
            int,
            optional=True,
            default=0,
            doc=doc_warmup_steps,
        ),
        Argument(
            "warmup_ratio",
            float,
            optional=True,
            default=None,
            doc=doc_warmup_ratio,
        ),
        Argument(
            "warmup_start_factor",
            float,
            optional=True,
            default=0.0,
            doc=doc_warmup_start_factor,
        ),
        Argument(
            "scale_by_worker",
            str,
            optional=True,
            default="linear",
            doc=doc_scale_by_worker,
        ),
    ]

    return Argument(
        "learning_rate",
        dict,
        common_args,
        [learning_rate_variant_type_args()],
        optional=True,
        doc=doc_lr,
        fold_subdoc=fold_subdoc,
        extra_check=_check_lr_args,
    )


#  --- Optimizer configurations: --- #
opt_args_plugin = ArgsPlugin()


@opt_args_plugin.register(
    "Adam", doc=supported_backends("tf", "pt", "pd", "pt_expt", "tf2")
)
def optimizer_adam() -> list[Argument]:
    doc_adam_beta1 = "Adam beta1 coefficient for first moment decay."
    doc_adam_beta2 = "Adam beta2 coefficient for second moment decay."
    doc_adam_eps = (
        "Adam epsilon, added for numerical stability. The default is PyTorch's own; "
        "recipes carried over from other frameworks sometimes assume a different one."
    )
    doc_weight_decay = (
        "Weight decay coefficient for Adam, applied as an L2 penalty to gradients."
    )
    return [
        Argument(
            "adam_beta1",
            float,
            optional=True,
            default=0.9,
            doc=supported_backends("jax", "tf", "pt", "pd", "tf2") + doc_adam_beta1,
        ),
        Argument(
            "adam_beta2",
            float,
            optional=True,
            default=0.999,
            doc=supported_backends("jax", "tf", "pt", "pd", "tf2") + doc_adam_beta2,
        ),
        Argument(
            "adam_eps",
            float,
            optional=True,
            default=1e-8,
            doc=supported_backends("jax", "pt_expt") + doc_adam_eps,
        ),
        Argument(
            "weight_decay",
            float,
            optional=True,
            default=0.0,
            doc=supported_backends("jax", "pt", "pd") + doc_weight_decay,
        ),
        Argument(
            "long_range_kernel_lr_scale",
            float,
            optional=True,
            default=1.0,
            doc=supported_backends("pt_expt")
            + "Multiplier on the learning rate of the long-range interaction kernel "
            "parameters (the SOG amplitudes and widths). 1.0 keeps the global rate; "
            "0.3 trains the kernel three times slower than the rest of the model.",
        ),
        Argument(
            "long_range_kernel_amp_floor",
            float,
            optional=True,
            default=0.0,
            doc=supported_backends("pt_expt")
            + "Lower bound applied to the SOG amplitudes after every optimizer step. "
            "The default leaves them unconstrained; a small positive value keeps the "
            "kernel a positive sum of Gaussians.",
        ),
        Argument(
            "long_range_kernel_width_floor",
            float,
            optional=True,
            default=0.0,
            doc=supported_backends("pt_expt")
            + "Lower bound (in Angstrom) applied to the SOG widths after every "
            "optimizer step. The narrowest width sets the wave-number cutoff, so a "
            "floor here keeps the k grid from being outgrown while the kernel "
            "trains. 0 leaves the widths unconstrained.",
        ),
        Argument(
            "long_range_kernel_lr_scale_start",
            [float, type(None)],
            optional=True,
            default=None,
            doc=supported_backends("pt_expt")
            + "Initial multiplier on the long-range kernel learning rate, ramped "
            "geometrically to `long_range_kernel_lr_scale`. Unset keeps the scale "
            "constant. Changing a learning rate leaves the compiled graph untouched, "
            "so this is how the kernel is switched from effectively frozen to "
            "trainable without changing `torch.compile`.",
        ),
        Argument(
            "long_range_kernel_lr_ramp_frac",
            float,
            optional=True,
            default=0.0,
            doc=supported_backends("pt_expt")
            + "Fraction of the training over which the long-range kernel learning "
            "rate ramps from `long_range_kernel_lr_scale_start` to "
            "`long_range_kernel_lr_scale` (geometric, in decades). 0 disables it.",
        ),
        Argument(
            "long_range_kernel_lr_ramp_steps",
            [int, type(None)],
            optional=True,
            default=None,
            doc=supported_backends("pt_expt")
            + "Absolute number of steps over which the long-range kernel learning "
            "rate ramps from `long_range_kernel_lr_scale_start` to "
            "`long_range_kernel_lr_scale` (geometric, in decades). Takes precedence "
            "over `long_range_kernel_lr_ramp_frac` when set; unset falls back to the "
            "fraction of the total step budget.",
        ),
        Argument(
            "long_range_kernel_train_start_step",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt_expt")
            + "Absolute step index at which the long-range interaction kernel "
            "parameters (the SOG amplitudes and widths) become trainable; before "
            "this step they are held fixed. Combined with "
            "`long_range_kernel_lr_ramp_steps` the kernel first freezes, then warms "
            "its learning rate up from `long_range_kernel_lr_scale_start` to "
            "`long_range_kernel_lr_scale`. 0 (the default) trains the kernel from "
            "the first step.",
        ),
    ]


@opt_args_plugin.register(
    "AdamW", doc=supported_backends("jax", "pt", "pd", "pt_expt", "tf2")
)
def optimizer_adamw() -> list[Argument]:
    doc_adam_beta1 = "AdamW beta1 coefficient for first moment decay."
    doc_adam_beta2 = "AdamW beta2 coefficient for second moment decay."
    doc_adam_eps = (
        "AdamW epsilon, added for numerical stability. The default is PyTorch's own; "
        "recipes carried over from other frameworks sometimes assume a different one."
    )
    doc_weight_decay = "Decoupled weight decay coefficient for the AdamW optimizer."
    return [
        Argument(
            "adam_beta1",
            float,
            optional=True,
            default=0.9,
            doc=supported_backends("jax", "pt", "pd", "tf2") + doc_adam_beta1,
        ),
        Argument(
            "adam_beta2",
            float,
            optional=True,
            default=0.999,
            doc=supported_backends("jax", "pt", "pd", "tf2") + doc_adam_beta2,
        ),
        Argument(
            "adam_eps",
            float,
            optional=True,
            default=1e-8,
            doc=supported_backends("jax", "pt_expt") + doc_adam_eps,
        ),
        Argument(
            "weight_decay",
            float,
            optional=True,
            default=0.001,
            doc=supported_backends("jax", "pt", "pd", "pt_expt", "tf2")
            + doc_weight_decay,
        ),
        Argument(
            "long_range_kernel_lr_scale",
            float,
            optional=True,
            default=1.0,
            doc="Multiplier on the learning rate of the long-range interaction kernel "
            "parameters (the SOG amplitudes and widths).",
        ),
        Argument(
            "long_range_kernel_amp_floor",
            float,
            optional=True,
            default=0.0,
            doc="Lower bound applied to the SOG amplitudes after every optimizer step.",
        ),
        Argument(
            "long_range_kernel_width_floor",
            float,
            optional=True,
            default=0.0,
            doc="Lower bound (in Angstrom) applied to the SOG widths after every "
            "optimizer step, keeping the wave-number cutoff inside the k grid.",
        ),
        Argument(
            "long_range_kernel_lr_scale_start",
            [float, type(None)],
            optional=True,
            default=None,
            doc="Initial multiplier on the long-range kernel learning rate, ramped "
            "geometrically to `long_range_kernel_lr_scale`. Unset keeps the scale "
            "constant. Changing a learning rate leaves the compiled graph untouched, "
            "so this is how the kernel is switched from effectively frozen to "
            "trainable without changing `torch.compile`.",
        ),
        Argument(
            "long_range_kernel_lr_ramp_frac",
            float,
            optional=True,
            default=0.0,
            doc="Fraction of the training over which the long-range kernel learning "
            "rate ramps from `long_range_kernel_lr_scale_start` to "
            "`long_range_kernel_lr_scale` (geometric, in decades). 0 disables it.",
        ),
        Argument(
            "long_range_kernel_lr_ramp_steps",
            [int, type(None)],
            optional=True,
            default=None,
            doc="Absolute number of steps over which the long-range kernel learning "
            "rate ramps from `long_range_kernel_lr_scale_start` to "
            "`long_range_kernel_lr_scale` (geometric, in decades). Takes precedence "
            "over `long_range_kernel_lr_ramp_frac` when set; unset falls back to the "
            "fraction of the total step budget.",
        ),
        Argument(
            "long_range_kernel_train_start_step",
            int,
            optional=True,
            default=0,
            doc="Absolute step index at which the long-range interaction kernel "
            "parameters (the SOG amplitudes and widths) become trainable; before "
            "this step they are held fixed. Combined with "
            "`long_range_kernel_lr_ramp_steps` the kernel first freezes, then warms "
            "its learning rate up from `long_range_kernel_lr_scale_start` to "
            "`long_range_kernel_lr_scale`. 0 (the default) trains the kernel from "
            "the first step.",
        ),
    ]


@opt_args_plugin.register("LKF", doc=supported_backends("pt"))
def optimizer_lkf() -> list[Argument]:
    doc_kf_blocksize = "The blocksize for the Kalman filter."
    doc_kf_start_pref_e = (
        "The prefactor of energy loss at the start of Kalman filter updates."
    )
    doc_kf_limit_pref_e = (
        "The prefactor of energy loss at the end of training for Kalman filter updates."
    )
    doc_kf_start_pref_f = (
        "The prefactor of force loss at the start of Kalman filter updates."
    )
    doc_kf_limit_pref_f = (
        "The prefactor of force loss at the end of training for Kalman filter updates."
    )
    return [
        Argument(
            "kf_blocksize",
            int,
            optional=True,
            default=5120,
            doc=supported_backends("pt") + doc_kf_blocksize,
        ),
        Argument(
            "kf_start_pref_e",
            float,
            optional=True,
            default=1.0,
            doc=supported_backends("pt") + doc_kf_start_pref_e,
        ),
        Argument(
            "kf_limit_pref_e",
            float,
            optional=True,
            default=1.0,
            doc=supported_backends("pt") + doc_kf_limit_pref_e,
        ),
        Argument(
            "kf_start_pref_f",
            float,
            optional=True,
            default=1.0,
            doc=supported_backends("pt") + doc_kf_start_pref_f,
        ),
        Argument(
            "kf_limit_pref_f",
            float,
            optional=True,
            default=1.0,
            doc=supported_backends("pt") + doc_kf_limit_pref_f,
        ),
    ]


@opt_args_plugin.register("AdaMuon", doc=supported_backends("pt"))
def optimizer_adamuon() -> list[Argument]:
    return [
        Argument(
            "momentum",
            float,
            optional=True,
            default=0.95,
            alias=["muon_momentum"],
            doc=supported_backends("pt")
            + "Momentum coefficient for AdaMuon optimizer.",
        ),
        Argument(
            "adam_beta1",
            float,
            optional=True,
            default=0.9,
            doc=supported_backends("pt")
            + "Adam beta1 coefficient for AdaMuon optimizer.",
        ),
        Argument(
            "adam_beta2",
            float,
            optional=True,
            default=0.95,
            doc=supported_backends("pt")
            + "Adam beta2 coefficient for AdaMuon optimizer.",
        ),
        Argument(
            "weight_decay",
            float,
            optional=True,
            default=0.001,
            doc=supported_backends("pt")
            + "Weight decay coefficient. Applied only to >=2D parameters (AdaMuon path).",
        ),
        Argument(
            "lr_adjust",
            float,
            optional=True,
            default=10.0,
            doc=supported_backends("pt")
            + "Learning rate adjustment factor for Adam (1D params). "
            "If lr_adjust <= 0: use match-RMS scaling (scale = lr_adjust_coeff * sqrt(max(m, n))), Adam uses lr directly. "
            "If lr_adjust > 0: use rectangular correction (scale = sqrt(max(1.0, m/n))), Adam uses lr/lr_adjust.",
        ),
        Argument(
            "lr_adjust_coeff",
            float,
            optional=True,
            default=0.2,
            doc=supported_backends("pt")
            + "Coefficient for match-RMS scaling. Only effective when lr_adjust <= 0.",
        ),
    ]


@opt_args_plugin.register(
    "HybridMuon",
    doc=supported_backends("jax", "pt", "pt_expt")
    + "HybridMuon optimizer (DeePMD-kit custom implementation). "
    + "This is a Hybrid optimizer that automatically combines Muon and Adam. "
    + "For matrix params: Muon update with Newton-Schulz based on selected muon_mode. "
    + "For 1D params: Standard Adam. "
    + "Name-based Adam routing is enabled: final effective parameter name segment containing 'bias' "
    + "or starting with 'adam_' (case-insensitive) always uses Adam (no weight decay); "
    + "segment starting with 'adamw_' (case-insensitive) uses AdamW-style decoupled decay. "
    + "Trailing numeric ParameterList indices are ignored when deriving the effective segment. "
    + "This is DIFFERENT from PyTorch's torch.optim.Muon which ONLY supports 2D parameters.",
)
def optimizer_hybrid_muon() -> list[Argument]:
    return [
        Argument(
            "momentum",
            float,
            optional=True,
            default=0.95,
            alias=["muon_momentum"],
            doc=supported_backends("jax", "pt", "pt_expt")
            + "Momentum coefficient for HybridMuon optimizer (>=2D params). "
            "Used in Nesterov momentum update: m_t = beta*m_{t-1} + (1-beta)*g_t.",
        ),
        Argument(
            "adam_beta1",
            float,
            optional=True,
            default=0.9,
            doc=supported_backends("jax", "pt", "pt_expt")
            + "Adam beta1 coefficient for 1D parameters (biases, norms).",
        ),
        Argument(
            "adam_beta2",
            float,
            optional=True,
            default=0.95,
            doc=supported_backends("jax", "pt", "pt_expt")
            + "Adam beta2 coefficient for 1D parameters (biases, norms).",
        ),
        Argument(
            "weight_decay",
            float,
            optional=True,
            default=0.001,
            doc=supported_backends("jax", "pt", "pt_expt")
            + "Weight decay coefficient. Applied to Muon-routed parameters and "
            + "the AdamW-style decay path for matrix parameters.",
        ),
        Argument(
            "lr_adjust",
            float,
            optional=True,
            default=0.0,
            doc=supported_backends("jax", "pt", "pt_expt")
            + "Learning rate adjustment mode for HybridMuon scaling and Adam learning rate. "
            "If lr_adjust <= 0: use match-RMS scaling (scale = coeff*sqrt(max(m,n))), Adam uses lr directly. "
            "If lr_adjust > 0: use rectangular correction (scale = sqrt(max(1, m/n))), Adam uses lr/lr_adjust. "
            "Default is 0.0 (match-RMS scaling).",
        ),
        Argument(
            "lr_adjust_coeff",
            float,
            optional=True,
            default=0.18,
            doc=supported_backends("jax", "pt", "pt_expt")
            + "Coefficient for match-RMS scaling. Only effective when lr_adjust <= 0. "
            + "Default 0.18 follows DeepSeek-V4's calibration so Muon update RMS "
            + "matches AdamW's typical RMS; Moonlight's original recipe uses 0.2.",
        ),
        Argument(
            "muon_mode",
            str,
            optional=True,
            default="slice",
            doc=supported_backends("jax", "pt", "pt_expt")
            + "Muon routing mode. "
            + "'2d': only effective-rank-2 params are eligible for Muon; effective rank >2 goes to AdamW-style decoupled decay path. "
            + "'flat': effective-rank >=2 params are flattened to matrix-view (prod(shape[:-1]), shape[-1]) for Muon. "
            + "'slice' (default): effective-rank >=3 params use per-slice Muon on the last two dimensions; no cross-slice mixing. "
            + "Routing uses effective shape after removing singleton dimensions.",
        ),
        Argument(
            "enable_gram",
            bool,
            optional=True,
            default=True,
            doc=supported_backends("jax", "pt", "pt_expt")
            + "Enable the compiled Gram Newton-Schulz path for rectangular Muon matrices. "
            + "Square matrices keep using the current standard Newton-Schulz path.",
        ),
        Argument(
            "flash_muon",
            bool,
            optional=True,
            default=True,
            doc=supported_backends("pt", "pt_expt")
            + "Enable triton-accelerated Newton-Schulz orthogonalization. "
            "Requires triton and CUDA. Falls back to PyTorch implementation "
            "when triton is unavailable or running on CPU. Ignored when enable_gram is true.",
        ),
        Argument(
            "magma_muon",
            bool,
            optional=True,
            default=True,
            doc=supported_backends("jax", "pt", "pt_expt")
            + "Enable Magma-lite damping on the Muon route only. "
            "When enabled, HybridMuon computes momentum-gradient alignment "
            "per Muon block, applies EMA smoothing, and rescales Muon updates "
            "to improve stability. Adam/AdamW routes are unchanged.",
        ),
        Argument(
            "long_range_kernel_lr_scale",
            float,
            optional=True,
            default=1.0,
            doc=supported_backends("pt_expt")
            + "Multiplier on the learning rate of the long-range interaction kernel "
            "parameters (the SOG amplitudes and widths). 1.0 keeps the global rate; "
            "0.3 trains the kernel three times slower than the rest of the model.",
        ),
        Argument(
            "long_range_kernel_amp_floor",
            float,
            optional=True,
            default=0.0,
            doc=supported_backends("pt_expt")
            + "Lower bound applied to the SOG amplitudes after every optimizer step. "
            "The default leaves them unconstrained; a small positive value keeps the "
            "kernel a positive sum of Gaussians.",
        ),
        Argument(
            "long_range_kernel_width_floor",
            float,
            optional=True,
            default=0.0,
            doc=supported_backends("pt_expt")
            + "Lower bound (in Angstrom) applied to the SOG widths after every "
            "optimizer step. The narrowest width sets the wave-number cutoff, so a "
            "floor here keeps the k grid from being outgrown while the kernel "
            "trains. 0 leaves the widths unconstrained.",
        ),
        Argument(
            "long_range_kernel_lr_scale_start",
            [float, type(None)],
            optional=True,
            default=None,
            doc=supported_backends("pt_expt")
            + "Initial multiplier on the long-range kernel learning rate, ramped "
            "geometrically to `long_range_kernel_lr_scale`. Unset keeps the scale "
            "constant. Changing a learning rate leaves the compiled graph untouched, "
            "so this is how the kernel is switched from effectively frozen to "
            "trainable without changing `torch.compile`.",
        ),
        Argument(
            "long_range_kernel_lr_ramp_frac",
            float,
            optional=True,
            default=0.0,
            doc=supported_backends("pt_expt")
            + "Fraction of the training over which the long-range kernel learning "
            "rate ramps from `long_range_kernel_lr_scale_start` to "
            "`long_range_kernel_lr_scale` (geometric, in decades). 0 disables it.",
        ),
        Argument(
            "long_range_kernel_lr_ramp_steps",
            [int, type(None)],
            optional=True,
            default=None,
            doc=supported_backends("pt_expt")
            + "Absolute number of steps over which the long-range kernel learning "
            "rate ramps from `long_range_kernel_lr_scale_start` to "
            "`long_range_kernel_lr_scale` (geometric, in decades). Takes precedence "
            "over `long_range_kernel_lr_ramp_frac` when set; unset falls back to the "
            "fraction of the total step budget.",
        ),
        Argument(
            "long_range_kernel_train_start_step",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt_expt")
            + "Absolute step index at which the long-range interaction kernel "
            "parameters (the SOG amplitudes and widths) become trainable; before "
            "this step they are held fixed. Combined with "
            "`long_range_kernel_lr_ramp_steps` the kernel first freezes, then warms "
            "its learning rate up from `long_range_kernel_lr_scale_start` to "
            "`long_range_kernel_lr_scale`. 0 (the default) trains the kernel from "
            "the first step.",
        ),
    ]


def optimizer_variant_type_args() -> Variant:
    doc_opt_type = "The type of optimizer to use."
    return Variant(
        "type",
        opt_args_plugin.get_all_argument(),
        optional=True,
        default_tag="Adam",
        doc=doc_opt_type,
    )


def optimizer_args(fold_subdoc: bool = False) -> Argument:
    doc_optimizer = (
        "The optimizer definition. See each type and parameter for backend support."
    )
    return Argument(
        "optimizer",
        dict,
        [],
        [optimizer_variant_type_args()],
        optional=True,
        doc=doc_optimizer,
        fold_subdoc=fold_subdoc,
    )


#  --- Loss configurations: --- #
def start_pref(item: str, label: str | None = None, abbr: str | None = None) -> str:
    if label is None:
        label = item
    if abbr is None:
        abbr = item
    return f"The prefactor of {item} loss at the start of the training. Should be larger than or equal to 0. If set to none-zero value, the {label} label should be provided by file {label}.npy in each data system. If both start_pref_{abbr} and limit_pref_{abbr} are set to 0, then the {item} will be ignored."


def limit_pref(item: str) -> str:
    return f"The prefactor of {item} loss at the limit of the training, Should be larger than or equal to 0. i.e. the training step goes to infinity."


loss_args_plugin = ArgsPlugin()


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
    doc_start_pref_h = start_pref("hessian", abbr="h")  # prefactor of hessian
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
            doc=supported_backends("pt", "jax", "pd") + doc_start_pref_h,
        ),
        Argument(
            "limit_pref_h",
            [float, int],
            optional=True,
            default=0.00,
            doc=supported_backends("pt", "jax", "pd") + doc_limit_pref_h,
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


@loss_args_plugin.register("property", doc=supported_backends("pt", "pt_expt", "tf2"))
def loss_property() -> list[Argument]:
    doc_loss_func = "The loss function to minimize, such as 'mae','smooth_mae'."
    doc_metric = "The metric for display. This list can include 'smooth_mae', 'mae', 'mse' and 'rmse'."
    doc_beta = "The 'beta' parameter in 'smooth_mae' loss."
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
        Argument(
            "beta",
            [float, int],
            optional=True,
            default=1.00,
            doc=doc_beta,
        ),
    ]


# YWolfeee: Modified to support tensor type of loss args.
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
    doc_beta = (
        "Transition point of the smooth L1 used by the coordinate and distance terms."
    )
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
        "Seed of the corruption, combined with the frame index and a per-visit "
        "draw so that a molecule is corrupted differently each time it comes "
        "round. A run is reproducible from it only when one process decodes the "
        "data (DP_LMDB_NUM_WORKERS=0); with decoder workers the draws follow how "
        "frames were distributed."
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
        Argument("beta", [float, int], optional=True, default=1.0, doc=doc_beta),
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


def loss_args() -> list[Argument]:
    doc_loss = "The definition of loss function. The loss type should be set to `tensor`, `property`, `ener`, `dens` or left unset. The legacy `ener_hess` type is normalized to `ener`."
    ca = Argument(
        "loss", dict, [], [loss_variant_type_args()], optional=True, doc=doc_loss
    )
    return ca


#  --- Training configurations: --- #
def training_data_args() -> Argument:
    link_sys = make_link("systems", "training/training_data/systems")
    doc_systems = (
        "The data systems for training. "
        "This key can be a list or a str. "
        "When provided as a string, it can be a system directory path (containing 'type.raw') or a parent directory path to recursively search for all system subdirectories. "
        "When provided as a list, each string item is expanded recursively in input order. "
        "The PyTorch and PyTorch Exportable backends also recognize LMDB datasets, "
        "either directly or beneath a parent directory."
    )
    doc_patterns = (
        "The customized patterns used in `rglob` to collect all training systems. "
    )
    doc_batch_size = f'This key can be \n\n\
- list: the length of which is the same as the {link_sys}. The batch size of each system is given by the elements of the list.\n\n\
- int: all {link_sys} use the same batch size.\n\n\
- string "auto": automatically determines the batch size so that the batch_size times the number of atoms in the system is no less than 32.\n\n\
- string "auto:N": automatically determines the batch size so that the batch_size times the number of atoms in the system is no less than N.\n\n\
- string "mixed:N": the batch data will be sampled from all systems and merged into a mixed system with the batch size N. Only support the se_atten descriptor for TensorFlow backend.\n\n\
- string "max:N": automatically determines the batch size so that `batch_size * natoms` is at most `N`. `natoms` is the per-system atom count for npy data and the per-frame nloc for LMDB data. When a single system/frame already has more than `N` atoms, the batch size clamps to 1 and that batch will exceed `N`.\n\n\
- string "filter:N": the same as `"max:N"` but additionally drops data whose atom count exceeds `N`. For npy data this removes whole systems with natoms > `N`; for LMDB data this removes individual frames with nloc > `N`.\n\n\
- string "mix:N": LMDB data only. Frames of different atom counts share a batch, filled until the next frame would push the atom axis of the batch past `N`. How that axis is laid out follows from the model and needs no configuration of its own: a descriptor reading a flat node axis (the graph route of the PyTorch Exportable backend) takes the frames of a batch concatenated, so `N` counts real atoms and nothing is padded; every other descriptor takes them padded to the widest frame of the batch, so `N` counts the padded slots `nframes * max_nloc` and the shorter frames carry phantom atoms with `atype = -1` that the neighbor list, the model and the loss all skip. Unlike `"max:N"`, which leaves an under-filled batch whenever an nloc group is small, this keeps every batch close to `N` atoms. A lone frame with nloc > `N` still forms a batch of its own.\n\n\
If MPI is used, the value should be considered as the batch size per task.'
    doc_auto_prob_style = 'Determine the probability of systems automatically. The method is assigned by this key and can be\n\n\
- "prob_uniform" : each retained system supplies the same long-run share of sampled frames. This includes internal LMDB systems and corrects for differing batch frame counts.\n\n\
- "prob_sys_size" : the probability of a system is proportional to the number of batches in the system\n\n\
- "prob_sys_size;stt_idx:end_idx:weight;stt_idx:end_idx:weight;..." : the list of systems is divided into blocks. A block is specified by `stt_idx:end_idx:weight`, where `stt_idx` is the starting index of the system, `end_idx` is then ending (not including) index of the system, the probabilities of the systems in this block sums up to `weight`, and the relatively probabilities within this block is proportional to the number of batches in the system.'
    doc_sys_probs = (
        "A list of float if specified. Should be of the same length as `systems`, "
        "specifying the probability of each system. A group expanding to multiple "
        "sources including LMDB must omit this option; use separate training_data "
        "groups with prob to assign source probabilities."
    )
    doc_min_pair_dist = (
        "Minimum pairwise atomic distance threshold in Å. "
        "Frames containing any atom pair closer than this distance are excluded "
        "from loss computation, as DFT labels for near-collision configurations "
        "are often unreliable. Set to 0 to disable (default). "
        "A batch left without a valid frame is never trained on: under "
        "distributed training the pt backend skips that step on every rank, and "
        "the pt_expt backend draws the next batch on the rank concerned. "
        "Note: enabling this adds a geometric check per frame on the CPU side "
        "of the data pipeline, which may slow down training for large systems. "
        "To avoid the overhead, consider pre-cleaning the dataset instead."
    )

    args = [
        Argument(
            "systems", [list[str], str], optional=False, default=".", doc=doc_systems
        ),
        Argument(
            "rglob_patterns",
            [list[str]],
            optional=True,
            default=None,
            doc=supported_backends("tf", "pt", "jax", "pd", "pt_expt", "tf2")
            + doc_patterns,
        ),
        Argument(
            "batch_size",
            [list[int], int, str],
            optional=True,
            default="auto",
            doc=doc_batch_size,
        ),
        Argument(
            "auto_prob",
            str,
            optional=True,
            default="prob_sys_size",
            doc=doc_auto_prob_style
            + " When a group expands to multiple sources including LMDB, only "
            "prob_sys_size and prob_uniform are supported. Use separate groups to configure "
            "individual LMDB system probabilities.",
            alias=[
                "auto_prob_style",
            ],
        ),
        Argument(
            "sys_probs",
            list[float],
            optional=True,
            default=None,
            doc=doc_sys_probs,
            alias=["sys_weights"],
        ),
        Argument(
            "min_pair_dist",
            float,
            optional=True,
            default=0.0,
            doc=supported_backends("pt", "pt_expt") + doc_min_pair_dist,
        ),
        Argument(
            "prob",
            [float, None],
            optional=True,
            default=None,
            doc="The probability of selecting a training batch from this entire "
            "group. Applies when training_data is a list of group dictionaries. "
            "Assigned probabilities must be non-negative and sum to at most one. "
            "Groups without prob share the remaining probability in proportion "
            "to their batch counts. If every group specifies prob, their sum "
            "must be one. Within-group auto_prob and sys_probs remain independent.",
        ),
    ]

    doc_training_data = (
        "Training data configured as one dictionary or a nonempty list of group "
        "dictionaries. Each group has its own systems, batch_size and within-group "
        "sampling rules; prob optionally controls the group's total probability."
    )
    return Argument(
        "training_data",
        [dict, list[dict]],
        optional=True,
        sub_fields=args,
        sub_variants=[],
        doc=doc_training_data,
        extra_check=deprecate_argument_extra_check("set_prefix"),
    )


def validation_data_args() -> list[
    Argument
]:  # ! added by Ziyao: new specification style for data systems.
    link_sys = make_link("systems", "training/validation_data/systems")
    doc_systems = (
        "The data systems for validation. "
        "This key can be a list or a str. "
        "When provided as a string, it can be a system directory path (containing 'type.raw') or a parent directory path to recursively search for all system subdirectories. "
        "When provided as a list, each string item in the list is processed the same way as individual string inputs, i.e., each path can be a system directory or a parent directory to recursively search for all system subdirectories. "
        "The PyTorch and PyTorch Exportable backends also recognize LMDB datasets, "
        "including multiple LMDB paths and parent directories containing LMDB datasets."
    )
    doc_patterns = (
        "The customized patterns used in `rglob` to collect all validation systems. "
    )
    doc_batch_size = f'This key can be \n\n\
- list: the length of which is the same as the {link_sys}. The batch size of each system is given by the elements of the list.\n\n\
- int: all {link_sys} use the same batch size.\n\n\
- string "auto": automatically determines the batch size so that the batch_size times the number of atoms in the system is no less than 32.\n\n\
- string "auto:N": automatically determines the batch size so that the batch_size times the number of atoms in the system is no less than N.\n\n\
- string "max:N": automatically determines the batch size so that `batch_size * natoms` is at most `N`. `natoms` is the per-system atom count for npy data and the per-frame nloc for LMDB data. When a single system/frame already has more than `N` atoms, the batch size clamps to 1 and that batch will exceed `N`.\n\n\
- string "filter:N": the same as `"max:N"` but additionally drops data whose atom count exceeds `N`. For npy data this removes whole systems with natoms > `N`; for LMDB data this removes individual frames with nloc > `N`.\n\n\
- string "mix:N": LMDB data only. Frames of different atom counts share a batch, filled until the next frame would push the atom axis of the batch past `N`. How that axis is laid out follows from the model: a descriptor reading a flat node axis takes the frames of a batch concatenated, so `N` counts real atoms and nothing is padded; every other descriptor takes them padded to the widest frame of the batch, so `N` counts the padded slots `nframes * max_nloc` and the shorter frames carry phantom atoms that the neighbor list, the model and the loss all skip.'
    doc_auto_prob_style = 'Determine the probability of systems automatically. The method is assigned by this key and can be\n\n\
- "prob_uniform" : each retained system supplies the same long-run share of sampled frames. This includes internal LMDB systems and corrects for differing batch frame counts.\n\n\
- "prob_sys_size" : the probability of a system is proportional to the number of batches in the system\n\n\
- "prob_sys_size;stt_idx:end_idx:weight;stt_idx:end_idx:weight;..." : the list of systems is divided into blocks. A block is specified by `stt_idx:end_idx:weight`, where `stt_idx` is the starting index of the system, `end_idx` is then ending (not including) index of the system, the probabilities of the systems in this block sums up to `weight`, and the relatively probabilities within this block is proportional to the number of batches in the system.'
    doc_sys_probs = (
        "A list of float if specified. Should be of the same length as `systems`, "
        "specifying the probability of each system. Must be omitted when the "
        "validation data expands to multiple sources including LMDB."
    )
    doc_numb_btch = "An integer that specifies the number of batches to be sampled for each validation period."

    args = [
        Argument(
            "systems", [list[str], str], optional=False, default=".", doc=doc_systems
        ),
        Argument(
            "rglob_patterns",
            [list[str]],
            optional=True,
            default=None,
            doc=supported_backends("tf", "pt", "jax", "pd", "pt_expt", "tf2")
            + doc_patterns,
        ),
        Argument(
            "batch_size",
            [list[int], int, str],
            optional=True,
            default="auto",
            doc=doc_batch_size,
        ),
        Argument(
            "auto_prob",
            str,
            optional=True,
            default="prob_sys_size",
            doc=doc_auto_prob_style
            + " Only prob_sys_size and prob_uniform are supported when systems expands to "
            "multiple sources including LMDB.",
            alias=[
                "auto_prob_style",
            ],
        ),
        Argument(
            "sys_probs",
            list[float],
            optional=True,
            default=None,
            doc=doc_sys_probs,
            alias=["sys_weights"],
        ),
        Argument(
            "numb_btch",
            int,
            optional=True,
            default=1,
            doc=doc_numb_btch,
            alias=[
                "numb_batch",
            ],
        ),
    ]

    doc_validation_data = "Configurations of validation data. Similar to that of training data, except that a `numb_btch` argument may be configured"
    return Argument(
        "validation_data",
        dict,
        optional=True,
        default=None,
        sub_fields=args,
        sub_variants=[],
        doc=doc_validation_data,
        extra_check=deprecate_argument_extra_check("set_prefix"),
    )


def mixed_precision_args() -> list[Argument]:  # ! added by Denghui.
    doc_output_prec = 'The precision for mixed precision params. " \
        "The trainable variables precision during the mixed precision training process, " \
        "supported options are float32 only currently.'
    doc_compute_prec = 'The precision for mixed precision compute. " \
        "The compute precision during the mixed precision training process, "" \
        "supported options are float16 and bfloat16 currently.'

    args = [
        Argument(
            "output_prec",
            str,
            optional=True,
            default="float32",
            doc=supported_backends("tf") + doc_output_prec,
        ),
        Argument(
            "compute_prec",
            str,
            optional=False,
            default="float16",
            doc=supported_backends("tf") + doc_compute_prec,
        ),
    ]

    doc_mixed_precision = "Configurations of mixed precision."
    return Argument(
        "mixed_precision",
        dict,
        optional=True,
        sub_fields=args,
        sub_variants=[],
        doc=supported_backends("tf") + doc_mixed_precision,
    )


def training_args(
    multi_task: bool = False,
) -> list[Argument]:  # ! modified by Ziyao: data configuration isolated.
    doc_numb_steps = (
        "Number of training steps (num_step). Each training uses one batch of data. "
        "Mutually exclusive with num_epoch in single-task mode. In multi-task "
        "mode, this is mutually exclusive with num_epoch_dict. "
        "Accepted names: num_step, num_steps, numb_step, numb_steps, stop_batch."
    )
    doc_num_epoch = (
        "Number of training epochs (num_epoch; can be fractional) for single-task "
        "mode only. Because each step samples the dataset stochastically, this "
        "corresponds to an expected epoch count rather than a deterministic full "
        "pass. When num_step is not set, the total steps are computed as "
        "ceil(num_epoch * total_numb_batch). total_numb_batch is computed as "
        "ceil(max_i(n_bch_i / p_i)), where n_bch_i is the number of batches for "
        "system i and p_i is the sampling probability after sys_probs/auto_prob "
        "normalization. Mutually exclusive with num_step. For multi-task mode, "
        "use num_epoch_dict instead. Accepted names: num_epoch, num_epochs, "
        "numb_epoch, numb_epochs."
    )
    doc_num_epoch_dict = (
        "Number of training epochs for each model branch in multi-task mode "
        "(can be fractional). This is a dictionary mapping model keys to the "
        "number of epochs to train that specific model. When set, model_prob "
        "is derived from the epoch targets and per-task total_numb_batch values: "
        "model_prob[i] = num_epoch_dict[i] * per_task_total[i] / sum_j(num_epoch_dict[j] * per_task_total[j]). "
        "Total training steps are computed as "
        "ceil(sum_i(num_epoch_dict[i] * per_task_total[i])). "
        "This parameter is mutually exclusive with training.model_prob and "
        "training.num_step. All model keys must be specified in the dictionary."
    )
    doc_seed = "The random seed for getting frames from the training data set."
    doc_disp_file = "The file for printing learning curve."
    doc_disp_freq = "The frequency of printing learning curve."
    doc_save_freq = "The frequency of saving check point."
    doc_save_ckpt = "The path prefix of saving check point files."
    doc_reset_data_progress = (
        "On --restart, discard the saved training-data cursors and task/system "
        "selection RNG, retaining their newly initialized state. Model weights, "
        "optimizer, learning-rate schedule and training step still resume. "
        "Use this explicit reset when relocating data or intentionally changing "
        "data settings; batches may repeat and exact data-order continuation "
        "is unavailable. By default, saved data progress is restored strictly, "
        "including dataset locations. Has no effect on fresh training, "
        "initialization, finetuning or checkpoints without data progress."
    )
    doc_save_dir = (
        "The directory in which periodic checkpoint files are written, "
        "including the regular checkpoints (the `save_ckpt` prefix) and, when "
        "EMA is enabled, the EMA checkpoints. It is created recursively if it "
        "does not exist. The latest-checkpoint symlinks (such as "
        "`model.ckpt.pt`) and the `checkpoint` pointer file remain in the "
        "working directory and reference the files in this directory. If not "
        "set, checkpoints are written to the working directory."
    )
    doc_max_ckpt_keep = (
        "The maximum number of recent periodic checkpoints to keep for the "
        "regular checkpoint family. The EMA checkpoint family inherits this "
        "value by default unless `ema_ckpt_keep` overrides it. The oldest "
        "checkpoints are deleted when a family's retention window is exceeded. "
        "Defaults to 5."
    )
    doc_ckpt_keep_ratio = (
        "An alternative to `max_ckpt_keep` that sets the number of retained "
        "checkpoints as a fraction in (0, 1) of the run: the most recent "
        "`ceil(ckpt_keep_ratio * ceil(numb_steps / save_freq))` checkpoints are kept. "
        "When set, it overrides `max_ckpt_keep` and `ema_ckpt_keep`."
    )
    doc_enable_ema = (
        "Whether to maintain an exponential moving average (EMA) of model "
        "parameters during training and save periodic EMA checkpoints with an "
        "`_ema` suffix in the checkpoint prefix."
    )
    doc_ema_decay = (
        "The decay factor used for the exponential moving average of model "
        "parameters. The EMA update is "
        "`ema = ema_decay * ema + (1 - ema_decay) * param`."
    )
    doc_ema_ckpt_keep = (
        "The maximum number of periodic EMA checkpoints to keep. "
        "EMA checkpoints use the same prefix-based cleanup rule as regular "
        "training checkpoints, but with an EMA-specific checkpoint prefix. "
        "When unset, it inherits `max_ckpt_keep`, so both checkpoint families "
        "retain the same number by default."
    )
    doc_change_bias_after_training = (
        "Whether to change the output bias after the last training step, "
        "by performing predictions using trained model on training data and "
        "doing least square on the errors to add the target shift on the bias."
    )
    doc_disp_training = "Displaying verbose information during training."
    doc_time_training = "Timing during training."
    doc_disp_avg = (
        "Display the arithmetic mean of per-step training metrics within each "
        "display interval, separately for each task. Tasks with no training "
        "steps in an interval display NaN. Validation metrics are evaluated "
        "at the display step, not averaged over training steps."
    )
    doc_profiling = (
        "Enable performance profiling. TensorFlow and PyTorch can export a Chrome "
        "JSON trace; PaddlePaddle starts its Nsight Systems profiling flow."
    )
    doc_profiling_file = "Output file for the TensorFlow or PyTorch Chrome JSON trace."
    doc_enable_profiler = (
        "Enable the backend profiler. TensorFlow and PyTorch write profiler data "
        "under `tensorboard_log_dir`; PaddlePaddle starts Nsight Systems profiling."
    )
    doc_tensorboard = "Enable tensorboard"
    doc_tensorboard_log_dir = "The log directory of tensorboard outputs"
    doc_tensorboard_freq = "The frequency of writing tensorboard events."
    doc_gradient_max_norm = (
        "Clips the gradient norm to a maximum value. "
        "If the gradient norm exceeds this value, it will be clipped to this limit. "
        "No gradient clipping will occur if set to 0."
    )
    doc_stat_file = (
        "The file path for saving the data statistics results. "
        "If set, the results will be saved and directly loaded during the next training session, "
        "avoiding the need to recalculate the statistics. "
        "If the file extension is .h5 or .hdf5, an HDF5 file is used to store the statistics; "
        "otherwise, a directory containing NumPy binary files are used."
    )
    doc_stat_file_mode = (
        supported_backends("pt", "jax", "pt_expt", "tf2")
        + "The access mode for `stat_file`. "
        "`update` creates the cache when needed and writes any missing statistics; "
        "this is the behavior used when the option is omitted. "
        "`read` requires a complete existing cache and opens it read-only, allowing "
        "multiple training processes to share an HDF5 statistics file safely."
    )
    doc_model_prob = (
        "The visiting probability of each model for each training step in the "
        "multi-task mode. Only used when num_epoch_dict is not set. If not set "
        "or an empty dict, defaults to each task's native data size: the number "
        "of NPY/HDF5 systems, or retained LMDB frames on the PyTorch and "
        "PyTorch Exportable backends. Grouped inputs sum their native sizes "
        "without applying group probabilities. Batch size and nominal epoch "
        "length do not affect these default weights."
    )
    doc_data_dict = "The multiple definition of the data, used in the multi-task mode."
    doc_acc_freq = "Gradient accumulation steps (number of steps to accumulate gradients before performing an update)."
    doc_zero_stage = (
        "ZeRO optimization stage for distributed training memory reduction. "
        "0: standard DDP, lowest communication overhead but highest memory usage "
        "(full optimizer states, gradients, and parameters replicated on every GPU). "
        "1: DDP + ZeRO stage-1, shards optimizer states across GPUs via "
        "ZeroRedundancyOptimizer; same communication volume as DDP (2x model size) "
        "but reduces optimizer memory to 1/N per GPU. "
        "2: FSDP2 stage-2, shards optimizer states and gradients; same communication "
        "volume as stage-1 but further reduces gradient memory to 1/N per GPU. "
        "Stages 2 and 3 require FSDP2, which is available in PyTorch >= 2.6. "
        "Note: FSDP2 introduces DTensor dispatch overhead that can slow down "
        "models with many small layers; use torch.compile to mitigate. "
        "3: FSDP2 stage-3, shards parameters as well; maximum memory savings but "
        "50% more communication (3x model size) due to parameter all-gather in "
        "both forward and backward passes. "
        "Default is 0. Requires distributed launch via torchrun. "
        "Does not support LKF or change_bias_after_training. "
        "The PyTorch backend supports single-task training only; the PyTorch "
        "Exportable backend also supports multi-task training at stage 1. "
        "In the PyTorch Exportable backend, stages 2 and 3 additionally exclude "
        "`enable_compile`, whose traced graph cannot carry sharded parameters."
    )
    doc_neighbor_graph_method = (
        "Select the carry-all neighbor-graph builder for graph-eligible PyTorch "
        "Experimental energy models. `auto` uses the NV builder on CUDA when "
        "nvalchemiops is available and otherwise uses the in-tree dense builder. "
        "`nv` requires CUDA and nvalchemiops; `dense` always uses the in-tree "
        "all-pairs implementation. The selection is resolved once at training "
        "startup and applies consistently to eager, compiled, and full-validation "
        "forwards."
    )

    arg_training_data = training_data_args()
    arg_validation_data = validation_data_args()
    mixed_precision_data = mixed_precision_args()

    data_args = [
        arg_training_data,
        arg_validation_data,
        Argument(
            "stat_file",
            str,
            optional=True,
            doc=supported_backends("tf", "pt", "pd", "pt_expt", "tf2") + doc_stat_file,
        ),
        Argument(
            "stat_file_mode",
            str,
            optional=True,
            default="update",
            extra_check=lambda x: x in {"read", "update"},
            extra_check_errmsg="must be either 'read' or 'update'",
            doc=doc_stat_file_mode,
        ),
    ]
    args = (
        data_args
        if not multi_task
        else [
            Argument(
                "task_sampling",
                str,
                optional=True,
                extra_check=lambda x: x in ("synchronized", "independent"),
                doc=supported_backends("pt_expt")
                + "Multitask selection across ranks: synchronized or independent. "
                "Requires at least two tasks; omission uses synchronized sampling.",
            ),
            Argument("model_prob", dict, optional=True, default={}, doc=doc_model_prob),
            Argument(
                "num_epoch_dict",
                dict,
                optional=True,
                default={},
                doc=supported_backends("pt", "pd") + doc_num_epoch_dict,
            ),
            Argument("data_dict", dict, data_args, repeat=True, doc=doc_data_dict),
        ]
    )

    args += [
        mixed_precision_data,
        Argument(
            "numb_steps",
            int,
            optional=True,
            doc=doc_numb_steps,
            alias=[
                "stop_batch",
                "num_step",
                "num_steps",
                "numb_step",
            ],
        ),
        Argument(
            "numb_epoch",
            [int, float],
            optional=True,
            doc=supported_backends("tf", "pt", "pd") + doc_num_epoch,
            alias=["num_epochs", "num_epoch", "numb_epochs"],
        ),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
        Argument(
            "disp_file", str, optional=True, default="lcurve.out", doc=doc_disp_file
        ),
        Argument("disp_freq", int, optional=True, default=1000, doc=doc_disp_freq),
        Argument("save_freq", int, optional=True, default=1000, doc=doc_save_freq),
        Argument(
            "save_dir",
            [str, None],
            optional=True,
            default=None,
            doc=supported_backends("pt", "pt_expt") + doc_save_dir,
        ),
        Argument(
            "save_ckpt", str, optional=True, default="model.ckpt", doc=doc_save_ckpt
        ),
        Argument(
            "reset_data_progress",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("jax", "pt_expt") + doc_reset_data_progress,
        ),
        Argument("max_ckpt_keep", int, optional=True, default=5, doc=doc_max_ckpt_keep),
        Argument(
            "ckpt_keep_ratio",
            [float, None],
            optional=True,
            default=None,
            doc=supported_backends("pt", "pt_expt") + doc_ckpt_keep_ratio,
            extra_check=lambda x: x is None or 0.0 < x < 1.0,
            extra_check_errmsg="must be a fraction in the open interval (0, 1)",
        ),
        Argument(
            "enable_ema",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("jax", "pt", "pt_expt") + doc_enable_ema,
        ),
        Argument(
            "ema_decay",
            float,
            optional=True,
            default=0.999,
            doc=supported_backends("jax", "pt", "pt_expt") + doc_ema_decay,
            extra_check=lambda x: 0.0 <= x < 1.0,
            extra_check_errmsg="must be greater than or equal to 0 and less than 1",
        ),
        Argument(
            "ema_ckpt_keep",
            [int, None],
            optional=True,
            default=None,
            doc=supported_backends("pt", "pt_expt") + doc_ema_ckpt_keep,
            extra_check=lambda x: x is None or x > 0,
            extra_check_errmsg="must be greater than 0",
        ),
        Argument(
            "change_bias_after_training",
            bool,
            optional=True,
            default=False,
            doc=doc_change_bias_after_training,
        ),
        Argument(
            "disp_training", bool, optional=True, default=True, doc=doc_disp_training
        ),
        Argument(
            "time_training", bool, optional=True, default=True, doc=doc_time_training
        ),
        Argument(
            "disp_avg",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "pt_expt") + doc_disp_avg,
        ),
        Argument(
            "profiling",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("tf", "pt", "pd") + doc_profiling,
        ),
        Argument(
            "profiling_file",
            str,
            optional=True,
            default="timeline.json",
            doc=supported_backends("tf", "pt") + doc_profiling_file,
        ),
        Argument(
            "enable_profiler",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("tf", "pt", "pd") + doc_enable_profiler,
        ),
        Argument(
            "tensorboard",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("tf", "pt", "pd", "tf2") + doc_tensorboard,
        ),
        Argument(
            "tensorboard_log_dir",
            str,
            optional=True,
            default="log",
            doc=supported_backends("tf", "pt", "pd", "tf2") + doc_tensorboard_log_dir,
        ),
        Argument(
            "tensorboard_freq",
            int,
            optional=True,
            default=1,
            doc=supported_backends("tf", "pt", "pd", "tf2") + doc_tensorboard_freq,
        ),
        Argument(
            "gradient_max_norm",
            float,
            optional=True,
            doc=supported_backends("jax", "pt", "pd", "pt_expt", "tf2")
            + doc_gradient_max_norm,
        ),
        Argument(
            "acc_freq",
            int,
            optional=True,
            default=1,
            doc=supported_backends("pd") + doc_acc_freq,
        ),
        Argument(
            "zero_stage",
            int,
            optional=True,
            default=0,
            doc=supported_backends("jax", "pt", "pt_expt") + doc_zero_stage,
        ),
        Argument(
            "neighbor_graph_method",
            str,
            optional=True,
            default="auto",
            extra_check=lambda x: x in {"auto", "dense", "nv"},
            extra_check_errmsg="must be one of 'auto', 'dense', or 'nv'",
            doc=supported_backends("pt_expt") + doc_neighbor_graph_method,
        ),
        Argument(
            "enable_compile",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt_expt", "tf2")
            + "Enable backend compiler acceleration during training. "
            "PyTorch Exportable uses make_fx to decompose autograd into "
            "primitive ops, then compiles with torch.compile/Inductor for "
            "kernel fusion. TensorFlow 2 enables XLA jit_compile for the "
            "formatted lower-forward path. "
            "The first training step will be slower due to one-time compilation.",
        ),
        Argument(
            "enable_tf32",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("jax", "pt_expt")
            + "Enable TF32 matmul precision for CUDA training forwards. "
            "Independent of `enable_compile`; eval-time TF32 is controlled "
            "separately by `validating.tf32_infer` or `DP_TF32_INFER`. The "
            "PyTorch backend takes the same switch as `model.enable_tf32`, "
            "because there only the SeZM model implements the compile and "
            "precision path, while here it applies to every model.",
        ),
    ]

    def _validate_stat_file_mode(data: dict[str, Any], scope: str) -> None:
        if data.get("stat_file_mode") == "read" and not data.get("stat_file"):
            raise ValueError(
                f"{scope}.stat_file_mode='read' requires {scope}.stat_file."
            )

    def training_extra_check(data: dict | None) -> bool:
        if data is None:
            return True
        if (
            multi_task
            and "task_sampling" in data
            and len(data.get("data_dict", {})) < 2
        ):
            raise ValueError("training.task_sampling requires at least two tasks.")
        if multi_task:
            for model_key, data_dict in data.get("data_dict", {}).items():
                _validate_stat_file_mode(
                    data_dict,
                    f"training.data_dict[{model_key!r}]",
                )
        else:
            _validate_stat_file_mode(data, "training")
        num_steps = data.get("numb_steps")
        num_epoch = data.get("numb_epoch")
        num_epoch_dict = data.get("num_epoch_dict", {})
        model_prob = data.get("model_prob", {})
        zero_stage = int(data.get("zero_stage", 0))
        if data.get("enable_ema", False) and zero_stage >= 2:
            raise ValueError(
                "training.enable_ema currently only supports training.zero_stage < 2."
            )
        if multi_task:
            if num_epoch is not None:
                raise ValueError(
                    "training.num_epoch is only supported in single-task mode."
                )
            if num_epoch_dict:
                if num_steps is not None:
                    raise ValueError(
                        "training.num_epoch_dict is mutually exclusive with training.num_step."
                    )
                if model_prob:
                    raise ValueError(
                        "training.num_epoch_dict is mutually exclusive with training.model_prob."
                    )
            else:
                if num_steps is None:
                    raise ValueError(
                        "Multi-task mode requires either training.numb_steps or training.num_epoch_dict."
                    )
        else:
            if num_steps is not None and num_epoch is not None:
                raise ValueError(
                    "training.num_step and training.num_epoch are mutually exclusive."
                )
            if num_steps is None and num_epoch is None:
                raise ValueError(
                    "Single-task mode requires either training.numb_steps or training.num_epoch."
                )
        return True

    doc_training = "The training options."
    return Argument(
        "training",
        dict,
        args,
        [],
        doc=doc_training,
        extra_check=training_extra_check,
    )


def _full_validation_profile_for_loss(loss_type: str) -> FullValidationMetricProfile:
    """Return the full validation metric profile for a loss type."""
    if loss_type == "ener_spin":
        return SPIN_FULL_VALIDATION_PROFILE
    return ENERGY_FULL_VALIDATION_PROFILE


def normalize_full_validation_metric(metric: str) -> str:
    """Normalize the full validation metric string."""
    return metric.strip().lower()


def is_valid_full_validation_metric(metric: str) -> bool:
    """Check whether a metric is supported by any full validation profile."""
    normalized_metric = normalize_full_validation_metric(metric)
    return any(
        normalized_metric in profile.metric_key_map
        for profile in FULL_VALIDATION_PROFILES.values()
    )


def get_full_validation_metric_prefactors(
    metric: str, profile: FullValidationMetricProfile
) -> tuple[str, str]:
    """Get the loss prefactor keys required by a full validation metric."""
    normalized_metric = normalize_full_validation_metric(metric)
    if normalized_metric not in profile.prefactor_by_metric:
        valid_metrics = ", ".join(item.upper() for item in profile.prefactor_by_metric)
        raise ValueError(
            "validating.validation_metric must be one of "
            f"{valid_metrics} for {profile.name} training, got {metric!r}."
        )
    return profile.prefactor_by_metric[normalized_metric]


def resolve_full_validation_start_step(
    full_val_start: float, num_steps: int
) -> int | None:
    """Resolve the first step at which full validation becomes active."""
    start_value = float(full_val_start)
    if start_value == 1.0:
        return None
    if 0.0 <= start_value < 1.0:
        return int(num_steps * start_value)
    return int(start_value)


def validating_args() -> Argument:
    """Generate full validation arguments."""
    energy_metrics = ", ".join(
        item.upper() for item in ENERGY_FULL_VALIDATION_PROFILE.metric_key_map
    )
    spin_metrics = ", ".join(
        item.upper() for item in SPIN_FULL_VALIDATION_PROFILE.metric_key_map
    )
    valid_metrics = ", ".join(
        sorted(
            {
                metric.upper()
                for profile in FULL_VALIDATION_PROFILES.values()
                for metric in profile.metric_key_map
            }
        )
    )
    doc_full_validation_supported = supported_backends("pt", "jax", "pt_expt", "tf2")
    doc_full_validation = (
        "Whether to run an additional full validation pass over the entire "
        "validation dataset during training. This flow is independent from the "
        "display-time validation controlled by `training.disp_freq`. Only "
        "single-task energy or spin-energy training is supported. Multi-task "
        "and `training.zero_stage >= 2` are not supported."
    )
    doc_validation_freq = (
        "The frequency, in training steps, of running the full validation pass."
    )
    doc_save_best = "Whether to save an extra checkpoint when the selected full validation metric reaches a new best value."
    doc_save_best_dir = (
        "The directory in which the best checkpoints selected by full "
        "validation are written (the `best.ckpt` prefix, and the "
        "`best_ema.ckpt` prefix when EMA full validation is enabled). It is "
        "created recursively if it does not exist. If not set, the best "
        "checkpoints are written to the directory determined by "
        "`training.save_ckpt`."
    )
    doc_ema_full_validation = (
        "Whether to run the full validation flow on the EMA-smoothed model. "
        "This is independent from `validating.full_validation` and may be "
        "enabled on its own to validate only the EMA model. It reuses the full "
        "validation schedule, metric, and start step, writes results to an "
        "EMA-specific validation log such as `val_ema.log`, and saves EMA best "
        "checkpoints with a `best_ema.ckpt` prefix. Requires "
        "`training.enable_ema=true`."
    )
    doc_max_best_ckpt = (
        "The maximum number of top-ranked best checkpoints to keep. The best "
        "checkpoints are ranked by the selected validation metric in ascending "
        "order. Default is 1."
    )
    doc_validation_metric = (
        "Metric used to determine the best checkpoint during full validation. "
        "The string is case-insensitive. For energy training the supported "
        f"values are {energy_metrics}; for spin-energy training they are "
        f"{spin_metrics}. `E` and `V` are per-atom metrics, `S` is stress, the "
        "negated virial divided by the cell volume, `F` and `FR` use "
        "component-wise force errors, and `FM` uses magnetic-force errors, "
        "matching `dp test`. The corresponding loss prefactors must not both "
        "be 0; `S` and `V` are two presentations of the virial and both "
        "require `start_pref_v` and `limit_pref_v`. The validation log reports "
        "whichever of `S` and `V` is selected, defaulting to `S`."
    )
    doc_full_val_file = "The file for writing full validation results only. This file is independent from `training.disp_file`."
    doc_full_val_start = (
        "The starting point of full validation. `0` means the feature is active "
        "from the beginning and will trigger at every `validation_freq` steps. "
        "A value in `(0, 1)` is interpreted as a ratio of `training.numb_steps`. "
        "`1` disables the feature. A value larger than `1` is interpreted as the "
        "starting step after integer conversion."
    )
    doc_compiled_infer = (
        "Whether to route eval-time forwards (including full validation) "
        "through `torch.compile` instead of eager. When `true`, this flag is "
        "translated into `DP_COMPILE_INFER=1` at trainer startup before any "
        "model is constructed. A manually exported `DP_COMPILE_INFER` takes "
        "precedence over this option. In the PyTorch backend it applies when "
        "`model.use_compile=true`; in the PyTorch Exportable backend it applies "
        "when `training.enable_compile=true`."
    )
    doc_tf32_infer = (
        "Whether to enable TF32 `high` matmul precision for eval-time forwards "
        "(including regular validation and full validation). When `true`, this "
        "flag is translated into `DP_TF32_INFER=1` at trainer startup before any "
        "model is constructed. A manually exported `DP_TF32_INFER` takes "
        "precedence over this option. This does not affect training forwards, "
        "which are controlled by `model.enable_tf32` (PyTorch) or "
        "`training.enable_tf32` (PyTorch Exportable)."
    )
    doc_amp_infer = (
        "Whether to enable bf16 automatic mixed precision for eval-time forwards "
        "(including regular validation and full validation). When `true`, this "
        "flag is translated into `DP_AMP_INFER=1` at trainer startup before any "
        "model is constructed. A manually exported `DP_AMP_INFER` takes "
        "precedence over this option. This controls SeZM/DPA4 inference "
        "independently of `descriptor.use_amp`; training AMP remains controlled "
        "by `descriptor.use_amp`."
    )
    args = [
        Argument(
            "full_validation",
            bool,
            optional=True,
            default=False,
            doc=doc_full_validation_supported + doc_full_validation,
        ),
        Argument(
            "ema_full_validation",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "pt_expt") + doc_ema_full_validation,
        ),
        Argument(
            "validation_freq",
            int,
            optional=True,
            default=5000,
            doc=doc_full_validation_supported + doc_validation_freq,
            extra_check=lambda x: x > 0,
            extra_check_errmsg="must be greater than 0",
        ),
        Argument(
            "save_best",
            bool,
            optional=True,
            default=True,
            doc=doc_full_validation_supported + doc_save_best,
        ),
        Argument(
            "save_best_dir",
            [str, None],
            optional=True,
            default=None,
            doc=doc_full_validation_supported + doc_save_best_dir,
        ),
        Argument(
            "max_best_ckpt",
            int,
            optional=True,
            default=1,
            doc=doc_full_validation_supported + doc_max_best_ckpt,
            extra_check=lambda x: x > 0,
            extra_check_errmsg="must be greater than 0",
        ),
        Argument(
            "validation_metric",
            str,
            optional=True,
            default="E:MAE",
            doc=doc_full_validation_supported + doc_validation_metric,
            extra_check=is_valid_full_validation_metric,
            extra_check_errmsg="must be one of " + valid_metrics,
        ),
        Argument(
            "full_val_file",
            str,
            optional=True,
            default="val.log",
            doc=doc_full_validation_supported + doc_full_val_file,
        ),
        Argument(
            "full_val_start",
            [int, float],
            optional=True,
            default=0.5,
            doc=doc_full_validation_supported + doc_full_val_start,
            extra_check=lambda x: x >= 0,
            extra_check_errmsg="must be greater than or equal to 0",
        ),
        Argument(
            "compiled_infer",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "pt_expt") + doc_compiled_infer,
        ),
        Argument(
            "tf32_infer",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("jax", "pt", "pt_expt") + doc_tf32_infer,
        ),
        Argument(
            "amp_infer",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("jax", "pt", "pt_expt") + doc_amp_infer,
        ),
    ]
    return Argument(
        "validating",
        dict,
        sub_fields=args,
        sub_variants=[],
        optional=True,
        default={},
        doc=doc_full_validation_supported
        + "Independent full validation options for single-task energy or "
        + "spin-energy training.",
    )


def validate_full_validation_config(
    data: dict[str, Any], multi_task: bool = False
) -> None:
    """Validate cross-section constraints for full validation."""
    validating = data.get("validating") or {}
    training_params = data.get("training", {}) or {}
    full_validation_enabled = bool(validating.get("full_validation", False))
    # EMA full validation only takes effect when EMA itself is enabled; when
    # `enable_ema` is off the option is silently ignored rather than rejected.
    ema_full_validation_enabled = bool(
        validating.get("ema_full_validation", False)
    ) and bool(training_params.get("enable_ema", False))
    if not full_validation_enabled and not ema_full_validation_enabled:
        return
    if float(validating.get("full_val_start", 0.0)) == 1.0:
        return

    if multi_task:
        raise ValueError(
            "validating.full_validation only supports single-task energy training; multi-task training is not supported."
        )

    loss_params = data.get("loss", {})
    loss_type = loss_params.get("type", "ener")
    if loss_type not in ("ener", "ener_spin"):
        raise ValueError(
            "validating.full_validation only supports single-task energy or "
            f"spin-energy training; got loss.type={loss_type!r}."
        )
    profile = _full_validation_profile_for_loss(loss_type)

    metric = str(validating.get("validation_metric", "E:MAE"))
    if normalize_full_validation_metric(metric) not in profile.metric_key_map:
        valid_metrics = ", ".join(item.upper() for item in profile.metric_key_map)
        raise ValueError(
            "validating.validation_metric must be one of "
            f"{valid_metrics} for {profile.name} training, got {metric!r}."
        )

    if not training_params.get("validation_data"):
        raise ValueError(
            "full validation requires `training.validation_data`. It is only supported for single-task energy or spin-energy training."
        )

    zero_stage = int(training_params.get("zero_stage", 0))
    if zero_stage >= 2:
        raise ValueError(
            "validating.full_validation only supports single-task energy "
            "training with training.zero_stage < 2."
        )

    pref_start_key, pref_limit_key = get_full_validation_metric_prefactors(
        metric, profile
    )
    pref_start = float(loss_params.get(pref_start_key, 0.0))
    pref_limit = float(loss_params.get(pref_limit_key, 0.0))
    if pref_start == 0.0 or pref_limit == 0.0:
        raise ValueError(
            f"validating.validation_metric={metric!r} requires "
            f"`loss.{pref_start_key}` and `loss.{pref_limit_key}` to both "
            "be non-zero."
        )


def multi_model_args() -> list[Argument]:
    model_dict = model_args()
    model_dict.name = "model_dict"
    model_dict.repeat = True
    model_dict.fold_subdoc = True
    model_dict.doc = (
        "The multiple definition of the model, used in the multi-task mode."
    )
    doc_shared_dict = "The definition of the shared parameters used in the `model_dict` within multi-task mode."
    return Argument(
        "model",
        dict,
        [
            model_dict,
            Argument(
                "shared_dict", dict, optional=True, default={}, doc=doc_shared_dict
            ),
        ],
    )


def multi_loss_args() -> list[Argument]:
    loss_dict = loss_args()
    loss_dict.name = "loss_dict"
    loss_dict.repeat = True
    loss_dict.fold_subdoc = True
    loss_dict.doc = "The multiple definition of the loss, used in the multi-task mode."
    return loss_dict


def make_index(keys: list[str]) -> str:
    ret = []
    for ii in keys:
        ret.append(make_link(ii, ii))
    return ", ".join(ret)


def gen_doc(
    *,
    make_anchor: bool = True,
    make_link: bool = True,
    multi_task: bool = False,
    **kwargs: Any,
) -> str:
    if make_link:
        make_anchor = True
    ptr = []
    for ii in gen_args(multi_task=multi_task):
        ptr.append(ii.gen_doc(make_anchor=make_anchor, make_link=make_link, **kwargs))

    key_words = []
    for ii in "\n\n".join(ptr).split("\n"):
        if "argument path" in ii:
            key_words.append(ii.split(":")[1].replace("`", "").strip())
    # ptr.insert(0, make_index(key_words))

    return "\n\n".join(ptr)


def gen_json(multi_task: bool = False, **kwargs: Any) -> str:
    return json.dumps(
        tuple(gen_args(multi_task=multi_task)),
        cls=ArgumentEncoder,
    )


def gen_args(multi_task: bool = False) -> list[Argument]:
    if not multi_task:
        return [
            model_args(),
            learning_rate_args(),
            optimizer_args(),
            loss_args(),
            training_args(multi_task=multi_task),
            validating_args(),
            nvnmd_args(),
        ]
    else:
        return [
            multi_model_args(),
            learning_rate_args(fold_subdoc=True),
            optimizer_args(fold_subdoc=True),
            multi_loss_args(),
            training_args(multi_task=multi_task),
            validating_args(),
            nvnmd_args(fold_subdoc=True),
        ]


def gen_args_multi_task() -> Argument:
    """Generate multi-task arguments."""
    return Argument(
        "multi-task",
        dict,
        sub_fields=gen_args(multi_task=True),
        doc="Multi-task arguments.",
    )


def gen_json_schema(multi_task: bool = False) -> str:
    """Generate JSON schema.

    Returns
    -------
    str
        JSON schema.
    """
    from deepmd.utils.json_schema import (
        with_data_groups,
        with_model_presets,
    )

    arg = Argument(
        "DeePMD-kit",
        dict,
        gen_args(multi_task=multi_task),
        doc=f"DeePMD-kit {__version__}",
    )
    return json.dumps(
        with_model_presets(
            with_data_groups(generate_json_schema(arg), multi_task),
            generate_json_schema(model_args()),
            multi_task,
        )
    )


def _check_dpa3_chg_spin_migration(data: dict[str, Any]) -> None:
    """Warn on likely legacy DPA3 configs that packed charge/spin into fparam.

    Before the charge_spin decoupling, enabling ``add_chg_spin_ebd`` on DPA3
    required ``numb_fparam=2`` on the fitting net so that charge/spin could be
    carried via ``fparam``. After the decoupling, ``charge_spin`` is a
    first-class input that is fully independent of ``fparam``, so users may
    legitimately combine ``add_chg_spin_ebd`` with any ``numb_fparam`` for
    genuine frame parameters.

    We cannot determine from the config alone whether a user's ``numb_fparam``
    is legacy (charge/spin in disguise) or genuine (real frame parameters).
    But the combination ``add_chg_spin_ebd=True`` together with
    ``numb_fparam=2`` is the strongest heuristic for the legacy pattern, since
    that is exactly what the old code required. Emit a warning — not an error
    — so users can audit their setup without breaking legitimate combinations.
    """
    model = data.get("model", {}) if isinstance(data, dict) else {}
    if not isinstance(model, dict):
        return
    submodels = (
        [model] if "descriptor" in model else list(model.get("model_dict", {}).values())
    )
    for m in submodels:
        if not isinstance(m, dict):
            continue
        desc = m.get("descriptor", {})
        fitting = m.get("fitting_net", {})
        if not isinstance(desc, dict) or not isinstance(fitting, dict):
            continue
        if desc.get("type") != "dpa3":
            continue
        if not desc.get("add_chg_spin_ebd", False):
            continue
        if fitting.get("numb_fparam", 0) == 2:
            warnings.warn(
                "DPA3 `add_chg_spin_ebd=True` with `numb_fparam=2` matches the "
                "pre-decoupling pattern where charge/spin was carried via "
                "`fparam`. `charge_spin` is now an independent input, so "
                "`numb_fparam=2` will be treated as two genuine frame "
                "parameters. If you intended to feed charge/spin, remove the "
                "charge/spin part of `fparam` and use the `charge_spin` input "
                "or the descriptor's `default_chg_spin` instead.",
                stacklevel=2,
            )


def validate_moe_configuration(data: dict[str, Any]) -> None:
    """Validate the ``moe`` sections of every descriptor and fitting network.

    The shape of a section is checked by the normalizer the components
    themselves use, so an unusable configuration is refused before any model
    is built: unknown options, values out of range, a router with nothing to
    read, elements outside the type map, and MoE of a fitting network next
    to a case embedding.

    Raises
    ------
    ValueError
        If a ``moe`` section is unusable.
    """
    from deepmd.dpmodel.utils.expert_route import (
        normalize_moe,
    )

    model = data.get("model", {}) if isinstance(data, dict) else {}
    if not isinstance(model, dict):
        return
    branches = (
        {"": model} if "descriptor" in model else dict(model.get("model_dict", {}))
    )
    for key, branch in branches.items():
        if not isinstance(branch, dict):
            continue
        where = f" of branch '{key}'" if key else ""
        type_map = branch.get("type_map")
        for name in ("descriptor", "fitting_net"):
            component = branch.get(name)
            if not isinstance(component, dict) or component.get("moe") is None:
                continue
            # The router of a descriptor reads the charge/spin of a frame.
            charge_spin = name == "descriptor" and bool(
                component.get("add_chg_spin_ebd")
            )
            try:
                moe = normalize_moe(component["moe"], charge_spin=charge_spin)
            except ValueError as err:
                raise ValueError(f"`moe` of the {name}{where}: {err}") from err
            if isinstance(moe["element"], list) and isinstance(type_map, list):
                unknown = sorted(set(moe["element"]) - set(type_map))
                if unknown:
                    raise ValueError(
                        f"`moe.element` of the {name}{where} names {unknown}, "
                        "which the type map does not hold"
                    )
            if name == "fitting_net" and component.get("dim_case_embd"):
                raise ValueError(
                    f"the fitting network{where} configures `moe`, whose task is "
                    "the branch itself; leave `dim_case_embd` at 0"
                )


def validate_no_multitask_lora(
    data: dict[str, Any], multi_task: bool = False, *, backend: str | None = None
) -> None:
    """Reject multi-task LoRA where shared adapters are not supported.

    JAX supports shared adapters and validates their rank, scaling, and freezing
    policy while resolving shared descriptors. Other backends keep the
    single-task constraint because their trainers do not manage shared adapters.
    """
    if not multi_task or backend == "jax":
        return
    model_dict = (data.get("model") or {}).get("model_dict") or {}
    for branch_key, branch in model_dict.items():
        if branch.get("lora") is not None:
            raise ValueError(
                f"`lora` is only supported in single-task training; found in "
                f"branch '{branch_key}' (or inherited from the top-level "
                f"`model` cascade). Remove the `lora` entry, or switch to a "
                f"single-task input."
            )


def _apply_density_env_protection_default(data: dict[str, Any]) -> None:
    """Default env_protection to 1e-6 for density models.

    Applied at normalization time so that the recorded model_def_script and
    the built model agree on this field. Grid points may legitimately
    coincide with atoms, and the default 0.0 would let the 1/r terms in the
    environment matrix produce NaN densities. 1e-6 is chosen as the minimal
    perturbation that keeps those terms finite (order 1e6 at exact
    coincidence) without shifting normal environments measurably; users can
    still set any positive value (e.g. 0.1) explicitly. An explicit
    ``env_protection: 0.0`` cannot be distinguished from the schema default
    (which normalizes to 0.0) and receives the same override with a warning.
    """

    def _fix(model: dict[str, Any]) -> None:
        if model.get("fitting_net", {}).get("type") != "density":
            return
        descriptor = model.get("descriptor", {})
        fill = 1e-6
        # a hybrid descriptor has no top-level env_protection; each
        # sub-descriptor carries its own, and the model build requires all
        # of them to agree. Filling each omitted sub-descriptor with 1e-6
        # while a sibling carries an explicit value (e.g. 0.1) would produce
        # a mixed list that the build then rejects, so omitted entries take
        # the siblings' common explicit value instead.
        if descriptor.get("type") == "hybrid":
            sub_descriptors = descriptor.get("list", [])
            explicit = {sub.get("env_protection", 0.0) for sub in sub_descriptors}
            explicit.discard(0.0)
            if len(explicit) == 1:
                fill = explicit.pop()
        else:
            sub_descriptors = [descriptor]
        for sub in sub_descriptors:
            if sub.get("env_protection", 0.0) == 0.0:
                log.warning(
                    "env_protection is 0.0 for a density model; grid points "
                    "coincident with atoms would produce NaN densities. "
                    "Setting env_protection to %s.",
                    fill,
                )
                sub["env_protection"] = fill

    model = data.get("model", {})
    if "model_dict" in model:
        for sub_model in model["model_dict"].values():
            _fix(sub_model)
    else:
        _fix(model)


def normalize(
    data: dict[str, Any],
    multi_task: bool = False,
    *,
    check: bool = True,
    backend: str | None = None,
) -> dict[str, Any]:
    """Normalize config values and optionally run strict schema checks."""
    base = Argument("base", dict, gen_args(multi_task=multi_task))
    data = base.normalize_value(data, trim_pattern="_*")
    training = data.get("training", {})
    task_configs = training.get("data_dict", {}).values() if multi_task else (training,)
    group_argument = training_data_args()
    for task in task_configs:
        groups = task.get("training_data")
        if groups is None:
            continue
        data_group_configs(groups)
        if isinstance(groups, list):
            normalized = [
                group_argument.normalize_value(group, trim_pattern="_*")
                for group in groups
            ]
            if check:
                for group in normalized:
                    group_argument.check_value(group, strict=True)
            task["training_data"] = normalized
    if check:
        base.check_value(data, strict=True)
    validate_full_validation_config(data, multi_task=multi_task)
    _check_dpa3_chg_spin_migration(data)
    validate_moe_configuration(data)
    validate_no_multitask_lora(data, multi_task=multi_task, backend=backend)
    _apply_density_env_protection_default(data)

    return data


if __name__ == "__main__":
    gen_doc()
