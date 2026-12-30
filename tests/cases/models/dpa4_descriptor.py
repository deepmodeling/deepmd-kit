# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np

from deepmd.config.presets import (
    get_model_preset,
)

from ..data.cluster import (
    make_inputs,
)


def preset_descriptor_options(preset: str, **overrides: object) -> dict:
    """Use a preset without model-level contact scaling or frame conditions."""
    options = get_model_preset(preset)["descriptor"]
    for key in (
        "type",
        "add_chg_spin_ebd",
        "default_chg_spin",
        "use_element_prior",
    ):
        options.pop(key, None)
    options.update(basis_type="gaussian/fix", n_radial=8, **overrides)
    return options


def descriptor_cluster(
    seed: int, n_atoms: int, nsel: int, rcut: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample one two-species cluster and return its distance-ranked neighbor list."""
    coord, atype, nlist = make_inputs(
        seed=seed, nf=1, nloc=n_atoms, rcut=rcut, nnei=nsel, ntypes=2, extent=3.2
    )
    return coord.reshape(1, -1), atype, nlist
