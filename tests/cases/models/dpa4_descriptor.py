# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np

from deepmd.config.presets import (
    get_model_preset,
)

from ..data.cluster import (
    build_neighbor_list_np,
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
    """A two-element cluster with every neighbor within the cutoff."""
    rng = np.random.default_rng(seed)
    coord = rng.uniform(0.0, 3.2, size=(n_atoms, 3))
    atype = rng.integers(0, 2, size=n_atoms)
    nlist = build_neighbor_list_np(coord[None], rcut, nsel)
    return coord.reshape(1, -1), atype.reshape(1, -1), nlist
