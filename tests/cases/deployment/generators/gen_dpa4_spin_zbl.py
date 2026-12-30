#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate the native-spin DPA4 archive with analytical ZBL bridging.

The graph combines learned and analytical energies. Only the learned term
uses the magnetic moments and exchanges features through the main graph's
halo plan. The close Ni-Ni pair exercises both spin and short-range forces.
Fixed seeds perturb the zero-initialized projections so the learned term
contributes a measurable magnetic force.

The six-atom C++ references cover the periodic cell and isolated cluster.
A separate four-atom LAMMPS reference places the close pair inside the
bridging transition region.
"""

import copy
import math
import os

import numpy as np

from deepmd.dpmodel.elements.radii import (
    covalent_radii_from_type_map,
)

from ...data import (
    nio,
)
from ...models.dpa4 import (
    jitter_zero_arrays,
    native_spin_config,
)
from ...paths import (
    model_dir,
)
from .gen_common import (
    prepare_runtime,
    write_expected_ref,
)
from .native_spin import (
    check_native_spin_metadata,
    lammps_reference,
    nio_reference,
)

SPIN_ZBL_CONFIG = {**native_spin_config(), "bridging_method": "ZBL"}
_JITTER_SEED = 20260727

# ZBL screening parameters, repeated here as an INDEPENDENT reference (they
# mirror deepmd/dpmodel/atomic_model/inner_potential.py, deliberately not
# imported from it: a reference that shares its constants with the code under
# test cannot catch a wrong constant).
_ZBL_A_COEFF = (0.18175, 0.50986, 0.28022, 0.028171)
_ZBL_B_COEFF = (3.1998, 0.94229, 0.4029, 0.20162)
_KE_EV_A = 14.3996
_A_BOHR = 0.5291772109
_Z_OF_TYPE = {0: 28.0, 1: 8.0}  # type_map ["Ni", "O"]


def _zbl_derivative(z_a: float, z_b: float, r: float, order: int) -> float:
    """The ``order``-th radial derivative of the ZBL pair energy, in eV/Å^order.

    Every term ``A exp(-c r) / r`` of the screened Coulomb series has the
    closed-form derivatives ``(-1)^n n! A exp(-c r) / r^(n+1) *
    sum_{j<=n} (c r)^j / j!``.
    """
    a_screen = 0.88534 * _A_BOHR / (z_a**0.23 + z_b**0.23)
    total = 0.0
    for a_k, b_k in zip(_ZBL_A_COEFF, _ZBL_B_COEFF, strict=True):
        c = b_k / a_screen
        series = sum((c * r) ** j / math.factorial(j) for j in range(order + 1))
        total += (
            (-1) ** order
            * math.factorial(order)
            * a_k
            * math.exp(-c * r)
            / r ** (order + 1)
            * series
        )
    return _KE_EV_A * z_a * z_b * total


def _analytic_zbl_total(coord: np.ndarray, atype: np.ndarray) -> float:
    """Gas-phase truncated ZBL total energy: a direct double loop over pairs.

    The analytical term of a bridged model ends at ``R = 1.1 (r_a + r_b)``,
    the default truncation times the covalent bond length of the pair, and
    below ``R`` it is the ZBL energy minus its cubic Taylor polynomial at
    ``R``.

    Parameters
    ----------
    coord : np.ndarray
        (natoms, 3) coordinates in Angstrom.  No periodic images are
        considered, so this is only a complete reference for a gas-phase
        (no-box) evaluation.
    atype : np.ndarray
        (natoms,) atom types, indexing ``_Z_OF_TYPE`` and the type map.

    Returns
    -------
    float
        The summed truncated ZBL pair energy in eV.
    """
    radius = covalent_radii_from_type_map(SPIN_ZBL_CONFIG["type_map"])
    zs = [_Z_OF_TYPE[int(t)] for t in atype]
    total = 0.0
    natoms = len(zs)
    for ii in range(natoms):
        for jj in range(ii + 1, natoms):
            r = float(np.linalg.norm(coord[ii] - coord[jj]))
            end = 1.1 * float(radius[int(atype[ii])] + radius[int(atype[jj])])
            if r >= end:
                continue
            taylor = sum(
                _zbl_derivative(zs[ii], zs[jj], end, k)
                * (r - end) ** k
                / math.factorial(k)
                for k in range(4)
            )
            total += _zbl_derivative(zs[ii], zs[jj], r, 0) - taylor
    return total


def _build_model_dict() -> dict:
    """Build the combined native-spin + bridged dpmodel and jitter it.

    Returns
    -------
    dict
        The jittered serialized model tree, ready to be frozen.
    """
    from deepmd.config.factory import (
        get_model,
    )

    model = get_model(copy.deepcopy(SPIN_ZBL_CONFIG))
    assert model.has_spin() is True
    kinds = [type(child).__name__ for child in model.atomic_model.models]
    assert kinds[1] == "InnerPotentialAtomicModel", (
        f"expected the bridged composition's second child to be the "
        f"analytical InnerPotentialAtomicModel, got {kinds!r}; without it "
        f"this fixture is just the plain native-spin model again."
    )
    model_dict = model.serialize()
    model_dict = jitter_zero_arrays(model_dict, np.random.default_rng(_JITTER_SEED))
    return model_dict


def _assert_zbl_term_is_active(model_dict: dict) -> float:
    """Pin that the analytical term genuinely contributes, and by how much.

    Re-builds the jittered model and its LEARNED child alone (the same model
    minus the analytical energy), and checks their gas-phase energy difference
    against the independent double-loop ZBL reference above.

    The identity is exact rather than approximate, but it is not simply
    ``delta == ZBL``: ``jitter_zero_arrays`` also perturbs the all-zero
    ``out_bias`` of the analytical child and of the linear composition itself,
    and neither of those two per-type constants exists in the learned-child-
    only model.  Both are read straight out of the serialized tree and added
    to the reference, so the check stays a bit-level identity (1e-10) instead
    of a hand-tuned tolerance.

    Gas phase (no box) is used because the double-loop reference has no
    periodic images; with this fixture's 6 A cell and 4 A cutoff the PBC case
    would additionally involve images and a binding ``sel``.

    Parameters
    ----------
    model_dict : dict
        The jittered serialized model tree.

    Returns
    -------
    float
        The EAGER gas-phase total energy of the bridged model, so the caller
        can hold the frozen archive to it (see ``main``).
    """
    from deepmd.dpmodel.model.base_model import (
        BaseModel,
    )
    from deepmd.dpmodel.model.native_spin_model import (
        NativeSpinEnergyModel,
    )

    model = BaseModel.deserialize(copy.deepcopy(model_dict))
    # Same wrapper class, same learned child, no analytical term: the ONLY
    # difference from ``model`` is the composition's second child.
    learned_only = NativeSpinEnergyModel(
        atomic_model_=model.atomic_model.models[0], spin=model.spin
    )
    # The dpmodel ``call`` API is framed (nf x nloc x ...); DeepPot.eval below
    # takes the flat atype instead, hence the reshape here only.
    atype_framed = nio.ATYPES.reshape(1, nio.NATOMS)
    e_bridged = float(
        np.reshape(
            model.call(nio.ZBL_COORDS, atype_framed, nio.SPINS)["energy"], (-1,)
        )[0]
    )
    e_learned = float(
        np.reshape(
            learned_only.call(nio.ZBL_COORDS, atype_framed, nio.SPINS)["energy"], (-1,)
        )[0]
    )
    delta = e_bridged - e_learned

    zbl_ref = _analytic_zbl_total(nio.ZBL_COORDS[0], nio.ATYPES)
    # The two per-type constant offsets that live only in the composition.
    bias_inter = np.reshape(np.asarray(model.atomic_model.models[1].out_bias), (-1,))
    bias_linear = np.reshape(np.asarray(model.atomic_model.out_bias), (-1,))
    offset = float(np.sum(bias_inter[nio.ATYPES]) + np.sum(bias_linear[nio.ATYPES]))

    print(  # noqa: T201
        f"\n// gas-phase bridged energy: {e_bridged:.18e}\n"
        f"// gas-phase learned energy: {e_learned:.18e}\n"
        f"// delta:                    {delta:.18e}\n"
        f"// analytic ZBL + jittered out_bias offset: "
        f"{zbl_ref + offset:.18e}"
    )
    # (a) the analytical term must be LARGE -- it is the whole point of the
    #     fixture that a bridged energy is nowhere near the unbridged one.
    assert abs(delta) > 1e-3, (
        f"bridging left the energy essentially unchanged (delta = {delta:.3e}); "
        f"the analytical ZBL term is not reaching the composition, so this "
        f"fixture would be vacuous."
    )
    # (b) and it must be exactly the ZBL energy (plus the two jitter-induced
    #     constants), not merely "something large".
    np.testing.assert_allclose(
        delta,
        zbl_ref + offset,
        rtol=1e-10,
        atol=1e-10,
        err_msg=(
            "the bridged-minus-learned energy is not the analytical ZBL sum; "
            "the composition's analytical child is computing something else."
        ),
    )
    # (c) the learned half must not be swamped into irrelevance either: a
    #     fixture whose learned energy were zero would not test the DPA4 half.
    assert abs(e_learned) > 1e-6, (
        f"learned-child energy is {e_learned:.3e}; the jitter did not take "
        f"effect and the fixture would only exercise the analytical term."
    )
    return e_bridged


def main() -> None:
    prepare_runtime()

    from deepmd.export.serialization import (
        deserialize_to_file,
    )

    base_dir = model_dir(create=True)
    pt2_path = os.path.join(base_dir, "deeppot_dpa4_spin_zbl_graph.pt2")
    ref_path = os.path.join(base_dir, "deeppot_dpa4_spin_zbl_graph.expected")

    # ---- 1. Build the jittered dpmodel dict from config+seed ----
    model_dict = _build_model_dict()

    # ---- 2. Pin that the analytical term is genuinely active (eager) ----
    # Done BEFORE the (slow) inductor compile so a degenerate fixture fails in
    # seconds rather than minutes.
    e_gas_eager = _assert_zbl_term_is_active(model_dict)

    data = {
        "model": model_dict,
        "model_def_script": SPIN_ZBL_CONFIG,
    }

    # ---- 3. Freeze directly to graph-kind .pt2 ----
    print(f"\nExporting to {pt2_path} (lower_kind='graph') ...")  # noqa: T201
    deserialize_to_file(pt2_path, data, do_atomic_virial=True, lower_kind="graph")
    print("Export done.")  # noqa: T201
    check_native_spin_metadata(pt2_path, [], message_passing=True)

    # ---- 4. Evaluate the two reference cases ----
    from deepmd.infer import (
        DeepPot,
    )

    with DeepPot(pt2_path) as dp:
        assert dp.has_spin
        pbc, _ = nio_reference(dp, nio.ZBL_COORDS, nio.CELL, "PBC")
        nopbc, _ = nio_reference(dp, nio.ZBL_COORDS, None, "isolated")
        lammps = lammps_reference(dp)
    for label, arrays in (("PBC", pbc), ("isolated", nopbc)):
        magnitude = np.max(np.abs(arrays["expected_f"]))
        assert magnitude > 1e-3, f"{label}: weak Ni-Ni repulsion {magnitude:.3e}"

    # ---- 5. The freeze must preserve the composition ----
    # The checks above only prove the FROZEN archive is self-consistent; this
    # holds it to the eager dpmodel it was built from, so a freeze that
    # silently dropped the analytical child (or the spin injection) is caught
    # here rather than becoming the "reference" every downstream C++/LAMMPS
    # test then agrees with.  Gas phase, to compare against the same eager
    # evaluation the ZBL identity above used.  1e-10 is the project's
    # fp64 bound for NumPy and the compiled Torch artifact,
    # the observed gap is ~1e-13 relative.
    e_gas_frozen = float(np.sum(nopbc["expected_e"]))
    np.testing.assert_allclose(
        e_gas_frozen,
        e_gas_eager,
        rtol=1e-10,
        atol=0.0,
        err_msg=(
            "the frozen archive's gas-phase energy disagrees with the eager "
            "dpmodel it was built from; the export dropped part of the "
            "native-spin + bridging composition."
        ),
    )

    # ---- 6. Sidecar reference consumed by the C++ test ----
    write_expected_ref(
        ref_path,
        sections={"pbc": pbc, "nopbc": nopbc, "lammps": lammps},
        source_script=__file__,
    )
    print(f"\nWrote {ref_path}")  # noqa: T201

    print("\nDone!")  # noqa: T201


if __name__ == "__main__":
    main()
