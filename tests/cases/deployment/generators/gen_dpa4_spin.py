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
import os

import numpy as np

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
    derive_pair_exclude_pt2,
    prepare_runtime,
    write_expected_ref,
)
from .native_spin import (
    check_native_spin_metadata,
    lammps_reference,
    nio_reference,
)

NATIVE_SPIN_CONFIG = native_spin_config()
_JITTER_SEED = 20260720
_PAIR_EXCLUDE_TYPES = [[0, 1]]


def _build_model_dict() -> dict:
    """Build the native-spin dpmodel from config+seed and jitter in place."""
    from deepmd.config.factory import (
        get_model,
    )

    model = get_model(copy.deepcopy(NATIVE_SPIN_CONFIG))
    model_dict = model.serialize()
    model_dict = jitter_zero_arrays(model_dict, np.random.default_rng(_JITTER_SEED))
    return model_dict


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

    with DeepPot(pt2_path) as dp:
        assert dp.has_spin
        pbc, energy = nio_reference(dp, nio.COORDS, nio.CELL, "PBC")
        isolated, _ = nio_reference(dp, nio.COORDS, None, "isolated")
        sections = {"pbc": pbc, "nopbc": isolated}
        if include_lammps:
            sections["lammps"] = lammps_reference(dp)
    write_expected_ref(ref_path, sections, source_script=__file__)
    return energy


def main() -> None:
    prepare_runtime()

    from deepmd.export.serialization import (
        deserialize_to_file,
    )

    base_dir = model_dir(create=True)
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
    check_native_spin_metadata(base_pt2, [], message_passing=True)
    e_base = _eval_and_write_ref(
        base_pt2,
        os.path.join(base_dir, "deeppot_dpa4_spin_graph.expected"),
        include_lammps=True,
    )

    print(f"\nDeriving {excl_pt2} from {base_pt2} ...")  # noqa: T201
    derive_pair_exclude_pt2(base_pt2, excl_pt2, _PAIR_EXCLUDE_TYPES)
    check_native_spin_metadata(excl_pt2, _PAIR_EXCLUDE_TYPES, message_passing=True)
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
