# SPDX-License-Identifier: LGPL-3.0-or-later
"""Numerical and archive checks for native-spin NiO deployments."""

from __future__ import (
    annotations,
)

import json
import zipfile
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from ...data import (
    nio,
    water,
)

if TYPE_CHECKING:
    from deepmd.infer import (
        DeepPot,
    )


def check_native_spin_metadata(
    pt2_path: str, expected_exclude: list[list[int]], *, message_passing: bool
) -> dict:
    """Verify the native spin program, its main halo plan and pair exclusions."""
    with zipfile.ZipFile(pt2_path) as zf:
        md = json.loads(zf.read("model/extra/metadata.json"))
        assert "model/data/deepmd/forward_lower_with_comm.pt2" not in zf.namelist()
    assert md["type_map"] == ["Ni", "O"]
    assert md["lower_input_kind"] == "graph"
    assert md["bounded_neighbors"] is False
    assert md["is_spin"] is True
    assert md["spin_scheme"] == "native"
    assert "virtual_scale" not in md
    assert md["use_spin"] == [True, False]
    assert md["has_message_passing"] is message_passing
    assert md["graph_main_halo"] is message_passing
    assert md["has_comm_artifact"] is False
    assert md["pair_exclude_types"] == expected_exclude
    for key in ("atom_energy", "energy", "force", "force_mag", "virial"):
        assert key in md["output_keys"]
    return md


def lammps_reference(dp: DeepPot) -> dict[str, np.ndarray]:
    """Evaluate the four-atom NiO system used for LAMMPS domain splits."""
    coord = water.COORD[[0, 1, 4, 5]]
    spin = np.zeros_like(coord)
    spin[:2, 2] = 1.2737
    types = np.array([0, 0, 1, 1], dtype=np.int32)
    box = np.eye(3) * 13.0
    e, f, _, ae, av, fm, _ = dp.eval(
        coord[None], box.reshape(1, 9), types, atomic=True, spin=spin[None]
    )
    return {
        "coord": coord,
        "spin": spin,
        "atype": types,
        "box": box,
        "e": e,
        "ae": ae,
        "f": f,
        "fm": fm,
        "av": av,
    }


def nio_reference(
    dp: DeepPot,
    coord: np.ndarray,
    cell: np.ndarray | None,
    label: str,
    **conditions: np.ndarray,
) -> tuple[dict[str, np.ndarray], float]:
    """Check one six-atom prediction and return its native arrays and total energy."""
    e, f, v, ae, av, fm, _ = dp.eval(
        coord, cell, nio.ATYPES, atomic=True, spin=nio.SPINS, **conditions
    )
    arrays = {
        "expected_e": ae[0, :, 0],
        "expected_f": f[0],
        "expected_fm": fm[0],
        "expected_tot_v": v[0],
        "expected_atom_v": av[0],
    }
    for key, values in (("energy", e), *arrays.items()):
        assert np.isfinite(values).all(), f"{label}: non-finite {key}"

    # Vanishing residual projections would also suppress the nickel response.
    # The oxygen mask must instead give exact zeros despite its nonzero input.
    magnetic = nio.ATYPES == 0
    fm = fm.reshape(nio.NATOMS, 3)
    nickel = np.max(np.abs(fm[magnetic]))
    oxygen = np.max(np.abs(fm[~magnetic]))
    assert nickel > 1e-6, f"{label}: insufficient nickel magnetic force {nickel:.3e}"
    assert oxygen == 0.0, f"{label}: nonzero oxygen magnetic force {oxygen:.3e}"
    return arrays, float(e[0, 0])
