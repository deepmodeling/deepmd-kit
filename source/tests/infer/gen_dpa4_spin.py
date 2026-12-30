#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export two native-spin DPA4 graphs that differ only in Ni-O exclusion.

The model-level exclusion belongs to graph construction. Both archives
contain the same compiled program, and the descriptor has no exclusions
of its own. This isolates the mask supplied by the native caller.

Fixed seeds perturb zero-initialized residual projections to make mechanical
and magnetic forces sensitive to their inputs. Both models supply periodic
and nonperiodic C++ references. The baseline also supplies the four-atom
LAMMPS reference.
"""

import copy
import json
import os
import sys
import zipfile
from typing import (
    Any,
)

import numpy as np

# Ensure source/tests is on the path for dpa4_fixtures (this script runs
# standalone, outside pytest's package machinery, so the usual `from
# ...dpa4_fixtures import ...` relative import used by the test suite does
# not apply here).
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dpa4_fixtures import (
    jitter_zero_arrays,
)
from gen_common import (
    derive_pair_exclude_pt2,
    prepare_runtime,
    write_expected_ref,
)

# The second attention block reads features from neighboring atoms. Only
# Ni carries a magnetic moment, so the O rows test the type mask.
NATIVE_SPIN_CONFIG = {
    "type_map": ["Ni", "O"],
    "descriptor": {
        "type": "dpa4",
        "rcut": 4.0,
        "sel": 8,
        "channels": 16,
        "n_radial": 8,
        "lmax": 2,
        "mmax": 1,
        "n_blocks": 2,
        "precision": "float64",
        "seed": 7,
        "random_gamma": False,
    },
    "fitting_net": {
        "type": "dpa4_ener",
        "neuron": [8, 8],
        "precision": "float64",
        "seed": 7,
    },
    "spin": {"use_spin": [True, False], "scheme": "native"},
}

_JITTER_SEED = 20260720
_PAIR_EXCLUDE_TYPES = [[0, 1]]


def _build_model_dict() -> dict:
    """Build the native-spin dpmodel from config+seed and jitter in place."""
    from deepmd.dpmodel.model.model import (
        get_model,
    )

    model = get_model(copy.deepcopy(NATIVE_SPIN_CONFIG))
    model_dict = model.serialize()
    model_dict = jitter_zero_arrays(model_dict, np.random.default_rng(_JITTER_SEED))
    return model_dict


# The input includes moments on O so the descriptor must suppress their
# magnetic response in both the periodic cell and the isolated cluster.
_NATOMS = 6
_ATYPES = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)  # Ni, Ni, Ni, O, O, O
_COORDS = np.array(
    [
        [1.0, 1.0, 1.0],
        [3.2, 1.4, 1.1],
        [1.3, 1.8, 1.0],
        [0.4, 1.2, 1.6],
        [3.6, 2.0, 1.3],
        [3.4, 0.7, 1.7],
    ],
    dtype=np.float64,
).reshape(1, _NATOMS, 3)
_CELL = (np.eye(3, dtype=np.float64) * 6.0).reshape(1, 9)
_SPINS = np.array(
    [
        [0.11, 0.05, -0.02],
        [-0.07, 0.09, 0.03],
        [0.02, -0.06, 0.08],
        [0.01, -0.01, 0.02],
        [-0.02, 0.03, -0.01],
        [0.015, 0.02, -0.03],
    ],
    dtype=np.float64,
).reshape(1, _NATOMS, 3)


def check_native_spin_metadata(pt2_path: str, expected_exclude: list) -> dict:
    """Verify the native spin program, its main halo plan and pair exclusions."""
    with zipfile.ZipFile(pt2_path) as zf:
        md = json.loads(zf.read("model/extra/metadata.json"))
        assert "model/data/deepmd/forward_lower_with_comm.pt2" not in zf.namelist()
    assert md["type_map"] == NATIVE_SPIN_CONFIG["type_map"]
    assert md["lower_input_kind"] == "graph"
    assert md["bounded_neighbors"] is False
    assert md["is_spin"] is True
    assert md["spin_scheme"] == "native"
    assert "virtual_scale" not in md
    assert md["use_spin"] == [True, False]
    assert md["has_message_passing"] is True
    assert md["graph_main_halo"] is True
    assert md["has_comm_artifact"] is False
    assert md["pair_exclude_types"] == expected_exclude
    for key in ("atom_energy", "energy", "force", "force_mag", "virial"):
        assert key in md["output_keys"]
    return md


def lammps_reference(dp: Any) -> dict[str, np.ndarray]:
    """Evaluate the four-atom NiO system used for LAMMPS domain splits."""
    coord = np.array(
        [
            [12.83, 2.56, 2.18],
            [12.09, 2.87, 2.74],
            [3.51, 2.51, 2.60],
            [4.27, 3.22, 1.56],
        ]
    )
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


def _eval_and_write_ref(
    pt2_path: str, ref_path: str, *, include_lammps: bool = False
) -> float:
    """Evaluate one archive (PBC + NoPbc) and write its ``.expected`` sidecar.

    Returns the PBC total energy so the caller can assert that the excluded
    archive is not numerically identical to the baseline.
    """
    from deepmd.infer import (
        DeepPot,
    )

    dp = DeepPot(pt2_path)
    assert dp.has_spin

    e1, f1, v1, ae1, av1, fm1, _mm1 = dp.eval(
        _COORDS, _CELL, _ATYPES, atomic=True, spin=_SPINS
    )
    print(f"\n// {pt2_path} PBC total energy: {e1[0, 0]:.18e}")  # noqa: T201

    e_np, f_np, v_np, ae_np, av_np, fm_np, _mm_np = dp.eval(
        _COORDS, None, _ATYPES, atomic=True, spin=_SPINS
    )
    print(f"// {pt2_path} NoPbc total energy: {e_np[0, 0]:.18e}")  # noqa: T201

    spin_mask = _ATYPES == 0  # Ni carries spin; O does not
    for label, e, f, fm in (
        ("PBC", e1, f1, fm1),
        ("NoPbc", e_np, f_np, fm_np),
    ):
        assert np.all(np.isfinite(e)), f"{label}: non-finite energy"
        assert np.all(np.isfinite(f)), f"{label}: non-finite force"
        assert np.all(np.isfinite(fm)), f"{label}: non-finite force_mag"

        fm_flat = fm.reshape(_NATOMS, 3)
        fm_spin_max = float(np.max(np.abs(fm_flat[spin_mask])))
        fm_nospin_max = float(np.max(np.abs(fm_flat[~spin_mask])))
        print(  # noqa: T201
            f"// {label} max |force_mag| on spin atoms:    {fm_spin_max:.6e}"
        )
        print(  # noqa: T201
            f"// {label} max |force_mag| on non-spin atoms: {fm_nospin_max:.6e}"
        )
        # Anti-vacuity: a fresh (non-jittered) DPA4 zero-initializes its
        # residual projections, making force_mag identically zero on the
        # spin-carrying atoms too -- would silently produce a degenerate
        # fixture (see the jitter docstring above).
        assert fm_spin_max > 1e-6, (
            f"{label}: expected non-trivial force_mag on spin-active (Ni) "
            f"atoms; got max |force_mag| = {fm_spin_max:.3e} (jitter not "
            f"effective -- this fixture would be vacuous)."
        )
        # The non-spin (O) rows must be exactly gated to zero by the
        # model's own type mask -- not merely small.
        assert fm_nospin_max == 0.0, (
            f"{label}: expected force_mag to be EXACTLY zero on non-spin "
            f"(O) atoms; got max |force_mag| = {fm_nospin_max:.3e}."
        )

    sections = {
        "pbc": {
            "expected_e": ae1[0, :, 0],
            "expected_f": f1[0],
            "expected_fm": fm1[0],
            "expected_tot_v": v1[0],
            "expected_atom_v": av1[0],
        },
        "nopbc": {
            "expected_e": ae_np[0, :, 0],
            "expected_f": f_np[0],
            "expected_fm": fm_np[0],
            "expected_tot_v": v_np[0],
            "expected_atom_v": av_np[0],
        },
    }
    if include_lammps:
        sections["lammps"] = lammps_reference(dp)
    write_expected_ref(
        ref_path,
        sections=sections,
        source_script="source/tests/infer/gen_dpa4_spin.py",
    )
    print(f"Wrote {ref_path}")  # noqa: T201
    return float(e1[0, 0])


def main() -> None:
    prepare_runtime()

    from deepmd.pt_expt.export.serialization import (
        deserialize_to_file,
    )

    base_dir = os.path.dirname(__file__)
    base_pt2 = os.path.join(base_dir, "deeppot_dpa4_spin_graph.pt2")
    excl_pt2 = os.path.join(base_dir, "deeppot_dpa4_spin_pairexcl.pt2")

    # A descriptor mask could hide a missing exclusion during graph assembly.
    model_dict = _build_model_dict()
    descrpt_excl = model_dict["descriptor"].get("exclude_types") or []
    assert not descrpt_excl, f"Unexpected descriptor exclusions: {descrpt_excl!r}"
    data = {
        "model": model_dict,
        "model_def_script": NATIVE_SPIN_CONFIG,
    }

    print(f"Exporting to {base_pt2} (lower_kind='graph') ...")  # noqa: T201
    deserialize_to_file(base_pt2, data, do_atomic_virial=True, lower_kind="graph")
    print("Export done.")  # noqa: T201
    check_native_spin_metadata(base_pt2, [])
    e_base = _eval_and_write_ref(
        base_pt2,
        os.path.join(base_dir, "deeppot_dpa4_spin_graph.expected"),
        include_lammps=True,
    )

    print(f"\nDeriving {excl_pt2} from {base_pt2} ...")  # noqa: T201
    derive_pair_exclude_pt2(base_pt2, excl_pt2, _PAIR_EXCLUDE_TYPES)
    check_native_spin_metadata(excl_pt2, _PAIR_EXCLUDE_TYPES)
    e_excl = _eval_and_write_ref(
        excl_pt2, os.path.join(base_dir, "deeppot_dpa4_spin_pairexcl.expected")
    )

    print(  # noqa: T201
        f"\n// baseline PBC energy: {e_base:.18e}\n"
        f"// excluded PBC energy: {e_excl:.18e}\n"
        f"// delta:               {abs(e_excl - e_base):.6e}"
    )
    assert abs(e_excl - e_base) > 1e-6, (
        f"pair_exclude_types={_PAIR_EXCLUDE_TYPES} left the energy unchanged "
        f"({e_base:.18e} vs {e_excl:.18e}); the exclusion is not reaching the "
        f"neighbor-graph build, so both fixtures would be vacuous."
    )

    print("\nDone!")  # noqa: T201


if __name__ == "__main__":
    main()
