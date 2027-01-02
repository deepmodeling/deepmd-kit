# SPDX-License-Identifier: LGPL-3.0-or-later
"""Declarative architecture tables for named DPA4-family model presets."""

from copy import (
    deepcopy,
)
from typing import (
    Any,
)

from deepmd.atomistic.elements import (
    PERIODIC_TABLE,
)

# === DPA4 (SeZM) ===
# Descriptor and fitting options shared by every DPA4 grade and version.
_DPA4_DESCRIPTOR: dict[str, Any] = {
    "type": "dpa4",
    "rcut": 6.0,
    "n_radial": 16,
    "use_env_seed": True,
    "mmax": 1,
    "radial_so2_mode": "degree_channel",
    "focus_dim": 0,
    "n_atten_head": 1,
    "message_node_so3": True,
    "ffn_neurons": 0,
    "ffn_so3_grid": True,
    "grid_mlp": False,
    "grid_branch": [0, 0, 1],
    "ffn_blocks": 1,
    "so3_readout": "mlp",
    "precision": "float32",
}
_DPA4_FITTING: dict[str, Any] = {
    "type": "dpa4_ener",
    "neuron": [0],
    "precision": "float32",
}
# Scaling knobs of each grade.
_DPA4_GRADES: dict[str, dict[str, dict[str, Any]]] = {
    "nano": {
        "descriptor": {
            "channels": 32,
            "lmax": 1,
            "n_blocks": 2,
            "mixing_layers": 3,
            "radial_so2_mode": "none",
            "n_focus": 1,
        },
    },
    "mini": {
        "descriptor": {
            "channels": 32,
            "lmax": 2,
            "n_blocks": 2,
            "mixing_layers": 3,
            "radial_so2_rank": 1,
            "n_focus": 1,
        },
    },
    "neo": {
        "descriptor": {
            "channels": 32,
            "lmax": 3,
            "n_blocks": 2,
            "mixing_layers": 3,
            "radial_so2_rank": 1,
            "n_focus": 2,
        },
    },
    "air": {
        "descriptor": {
            "channels": 64,
            "lmax": 3,
            "n_blocks": 3,
            "mixing_layers": 4,
            "radial_so2_rank": 1,
            "n_focus": 1,
        },
    },
    "plus": {
        "descriptor": {
            "channels": 64,
            "lmax": 4,
            "n_blocks": 4,
            "mixing_layers": 4,
            "radial_so2_rank": 2,
            "n_focus": 1,
        },
    },
    "pro": {
        "descriptor": {
            "channels": 64,
            "lmax": 5,
            "n_blocks": 6,
            "mixing_layers": 4,
            "radial_so2_rank": 2,
            "n_focus": 2,
            "so3_readout": "none",
        },
    },
    "max": {
        "descriptor": {
            "channels": 96,
            "lmax": 6,
            "n_blocks": 8,
            "mixing_layers": 4,
            "radial_so2_rank": 4,
            "n_focus": 2,
            "so3_readout": "none",
        },
    },
    "ultra": {
        "descriptor": {
            "channels": 128,
            "lmax": 6,
            "n_blocks": 8,
            "mixing_layers": 4,
            "radial_so2_rank": 4,
            "n_focus": 3,
            "message_node_so3": False,
            "ffn_so3_grid": False,
            "grid_branch": 0,
        },
    },
}
# Descriptor options and available grades for each version.
_DPA4_VERSIONS: dict[str, dict[str, Any]] = {
    # Channel RMSNorm on every cutoff-vanishing branch; post-norm after the
    # SO(2) branch and pre-norm before the FFN branch.
    "v20260820": {
        "descriptor": {
            "edge_norm": True,
            "sandwich_norm": [False, True, True, False],
        },
        "grades": ("nano", "mini", "neo", "air", "plus", "pro"),
    },
    # Channel RMSNorm on focus features only, with no radial-site or FiLM
    # RMSNorm. Pre-norm before SO(2) and FFN branches, without post-norm.
    # One C^3 envelope on the messages with no envelope on the radial basis,
    # and fixed Gaussian centres.
    "v20260911": {
        "descriptor": {
            "edge_norm": [False, False, True],
            "sandwich_norm": [True, False, True, False],
            "env_exp": 5,
            "basis_type": "gaussian/fix",
        },
        "grades": ("nano", "mini", "neo", "air", "plus", "pro", "max", "ultra"),
    },
}

# === DPA4.5 ===
# The density floor is measured in units of the mean envelope mass over
# training environments. With kmax=0, the rotation grid reduces to a sphere.
# Parity enforces inversion symmetry in addition to rotational symmetry.
# For both DPA4.5 and DPA4C, vacuum_ref applies to outputs whose isolated
# atom references are supplied in preset_out_bias.
_DPA45_GRADES: dict[str, dict[str, dict[str, Any]]] = {
    "nano": {
        "descriptor": {
            "channels": 32,
            "l_schedule": [1, 2],
            "mixing_layers": [2, 3],
            "radial_so2_mode": "none",
            "n_focus": 1,
        },
    },
    "mini": {
        "descriptor": {
            "channels": 48,
            "focus_dim": 32,
            "l_schedule": [1, 2, 2],
            "mixing_layers": [2, 2, 3],
            "radial_so2_rank": 1,
            "n_focus": 1,
        },
    },
    "neo": {
        "descriptor": {
            "channels": 48,
            "focus_dim": 32,
            "l_schedule": [2, 2, 3],
            "mixing_layers": [2, 2, 3],
            "radial_so2_rank": 1,
            "n_focus": 2,
        },
    },
    "air": {
        "descriptor": {
            "channels": 128,
            "focus_dim": 64,
            "l_schedule": [2, 2, 3, 3],
            "mixing_layers": [2, 3, 3, 4],
            "radial_so2_rank": 1,
            "n_focus": 1,
        },
    },
    "plus": {
        "descriptor": {
            "channels": 128,
            "focus_dim": 64,
            "l_schedule": [3, 3, 4, 4, 4],
            "mixing_layers": [3, 3, 4, 4, 4],
            "radial_so2_rank": 2,
            "n_focus": 1,
        },
    },
    "pro": {
        "descriptor": {
            "channels": 128,
            "focus_dim": 64,
            "l_schedule": [4, 4, 4, 5, 5, 5],
            "mixing_layers": [3, 3, 3, 4, 4, 4],
            "radial_so2_rank": 2,
            "n_focus": 2,
            "so3_readout": "none",
        },
    },
    "max": {
        "descriptor": {
            "channels": 256,
            "focus_dim": 128,
            "l_schedule": [5, 5, 5, 5, 6, 6, 6, 6],
            "mixing_layers": [3, 3, 3, 3, 4, 4, 4, 4],
            "radial_so2_rank": 4,
            "n_focus": 2,
            "so3_readout": "none",
        },
    },
}
# Frames without an explicit charge and spin multiplicity use a neutral singlet.
_DPA45_VERSIONS: dict[str, dict[str, Any]] = {
    "v20261111": {
        "descriptor": {
            **_DPA4_VERSIONS["v20260911"]["descriptor"],
            "density_floor": 8.0,
            "readout_norm": True,
            "parity": True,
            "kmax": 0,
            "message_node_so3": False,
            "add_chg_spin_ebd": True,
            "default_chg_spin": [0.0, 1.0],
        },
        "fitting_net": {"vacuum_ref": True},
        "grades": ("nano", "mini", "neo", "air", "plus", "pro", "max"),
    },
}

# === DPA4C ===
# DPA4C is a descriptor of the standard model, so no model ``type`` is set.
_DPA4C_DESCRIPTOR: dict[str, Any] = {
    "type": "dpa4c",
    "rcut": 6.0,
    "precision": "float32",
}
_DPA4C_FITTING: dict[str, Any] = {
    "type": "ener",
    "resnet_dt": False,
    "activation_function": "silu",
    "precision": "float32",
}
# Single-block grades.
_DPA4C_SINGLE_GRADES: dict[str, dict[str, dict[str, Any]]] = {
    "nano": {
        "descriptor": {"channels": 8, "lmax": 2, "radial_modes": 0},
        "fitting_net": {"neuron": [96, 96, 96]},
    },
    "mini": {
        "descriptor": {"channels": 32, "lmax": 2, "radial_modes": 0},
        "fitting_net": {"neuron": [192, 192, 192]},
    },
    "neo": {
        "descriptor": {"channels": 64, "lmax": 2, "radial_modes": 0},
        "fitting_net": {"neuron": [256, 256, 256]},
    },
    "air": {
        "descriptor": {"channels": 64, "lmax": 3, "radial_modes": 4},
        "fitting_net": {"neuron": [256, 256, 256]},
    },
    "plus": {
        "descriptor": {"channels": 128, "lmax": 3, "radial_modes": 4},
        "fitting_net": {"neuron": [384, 384, 384]},
    },
}


def _with_duo_grades(
    singles: dict[str, dict[str, dict[str, Any]]], *, single_only: str
) -> dict[str, dict[str, dict[str, Any]]]:
    """Add a second message-passing block to each eligible compact grade."""
    grades = singles.copy()
    for grade, spec in singles.items():
        if grade != single_only:
            grades[f"{grade}-duo"] = {
                **spec,
                "descriptor": {**spec["descriptor"], "n_blocks": 2},
            }
    return grades


_DPA4C_GRADES = _with_duo_grades(_DPA4C_SINGLE_GRADES, single_only="nano")
_DPA4C_VERSIONS: dict[str, dict[str, Any]] = {
    "v20260901": {"grades": tuple(_DPA4C_SINGLE_GRADES)},
    # Fixed Gaussian centres in place of trainable Bessel frequencies.
    "v20260911": {
        "descriptor": {"basis_type": "gaussian/fix"},
        "grades": tuple(_DPA4C_GRADES),
    },
    "v20261111": {
        "descriptor": {"basis_type": "gaussian/fix", "density_floor": 8.0},
        "fitting_net": {"vacuum_ref": True},
        "grades": tuple(_DPA4C_GRADES),
    },
}


def _build_family(
    family: str,
    model_options: dict[str, Any],
    descriptor: dict[str, Any],
    fitting_net: dict[str, Any],
    grades: dict[str, dict[str, dict[str, Any]]],
    versions: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """
    Compose the presets ``<family>-<grade>-<version>`` of one family.

    ``model_options`` holds the model-level entries shared by every preset of
    the family (the model ``type`` for DPA4, nothing for DPA4C). ``descriptor``
    and ``fitting_net`` hold the options shared by every grade and version.
    Each grade in ``grades`` adds its own ``descriptor`` and ``fitting_net``
    options, and each version in ``versions`` defines optional ``model``,
    ``descriptor`` and ``fitting_net`` options and available grades.
    """
    presets: dict[str, dict[str, Any]] = {}
    for version, spec in versions.items():
        version_model = spec.get("model", {})
        for grade in spec["grades"]:
            grade_spec = grades[grade]
            presets[f"{family}-{grade}-{version}"] = {
                **model_options,
                **version_model,
                "type_map": list(PERIODIC_TABLE),
                "descriptor": {
                    **descriptor,
                    **spec.get("descriptor", {}),
                    **grade_spec.get("descriptor", {}),
                },
                "fitting_net": {
                    **fitting_net,
                    **spec.get("fitting_net", {}),
                    **grade_spec.get("fitting_net", {}),
                },
            }
    return deepcopy(presets)


def pt_expt_presets() -> dict[str, dict[str, Any]]:
    """Reconstruct the versioned defaults used in pt_expt source definitions.

    The versioned family declarations define the historical meaning of each
    name. Later revisions belong in separate versions. Each expansion owns
    its lists, including the per-block widths and the frame defaults.
    """
    return {
        **_build_family(
            "dpa4",
            {"type": "dpa4"},
            _DPA4_DESCRIPTOR,
            _DPA4_FITTING,
            _DPA4_GRADES,
            _DPA4_VERSIONS,
        ),
        **_build_family(
            "dpa4.5",
            {"type": "dpa4"},
            _DPA4_DESCRIPTOR,
            _DPA4_FITTING,
            _DPA45_GRADES,
            _DPA45_VERSIONS,
        ),
        **_build_family(
            "dpa4c",
            {},
            _DPA4C_DESCRIPTOR,
            _DPA4C_FITTING,
            _DPA4C_GRADES,
            _DPA4C_VERSIONS,
        ),
    }


MODEL_PRESETS = pt_expt_presets()
"""Available presets for new inputs, independent of archive decoding."""
