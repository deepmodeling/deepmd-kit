#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export two native-spin DPA4 graphs that differ only in Ni-O exclusion.

The two source models have identical learned weights and no descriptor
exclusions. The compiled neighbor selection must honor model-level masks.

Fixed seeds perturb zero-initialized residual projections to make mechanical
and magnetic forces sensitive to their inputs. Both models supply periodic
and nonperiodic C++ references. The baseline also supplies the four-atom
LAMMPS reference.
"""

from pathlib import (
    Path,
)

from tests.cases.data import (
    nio,
)
from tests.cases.model_inputs.dpa4 import (
    native_spin_config,
)
from tests.support.deployment.artifacts.expected import (
    write_expected_ref,
)
from tests.support.deployment.artifacts.paths import (
    model_dir,
)
from tests.support.deployment.artifacts.source import (
    model_record,
)
from tests.support.deployment.spin.native_spin import (
    freeze_native_spin,
    lammps_reference,
    nio_reference,
)

NATIVE_SPIN_CONFIG = native_spin_config()
_JITTER_SEED = 20260720
_PAIR_EXCLUDE_TYPES = [[0, 1]]


def _eval_and_write_ref(archive: Path, *, include_lammps: bool = False) -> float:
    """Write both boundary cases and return the periodic energy for comparison."""
    from deepmd.infer import (
        open_session,
    )

    with open_session(archive) as session:
        pbc, energy = nio_reference(session, nio.COORDS, nio.CELL, "PBC")
        isolated, _ = nio_reference(session, nio.COORDS, None, "isolated")
        sections = {"system": nio.system(nio.COORDS), "pbc": pbc, "nopbc": isolated}
        if include_lammps:
            sections["lammps"] = lammps_reference(session)
    write_expected_ref(archive.with_suffix(".expected"), sections, __file__)
    return energy


def main() -> None:

    directory = model_dir(create=True)
    base = directory / "deeppot_dpa4_spin_graph.pt2"
    excluded = directory / "deeppot_dpa4_spin_pairexcl.pt2"

    # A descriptor mask could hide a missing exclusion during graph assembly.
    data = model_record(NATIVE_SPIN_CONFIG, jitter_seed=_JITTER_SEED)
    descrpt_excl = data["model"]["descriptor"]["config"]["exclude_types"]
    assert not descrpt_excl, f"Unexpected descriptor exclusions: {descrpt_excl!r}"
    freeze_native_spin(data, base)
    e_base = _eval_and_write_ref(base, include_lammps=True)

    data["model"]["pair_exclude_types"] = _PAIR_EXCLUDE_TYPES
    data["model_def_script"]["pair_exclude_types"] = _PAIR_EXCLUDE_TYPES
    freeze_native_spin(data, excluded)
    e_excl = _eval_and_write_ref(excluded)
    assert abs(e_excl - e_base) > 1e-6, (
        f"Excluding Ni-O pairs left the energy unchanged ({e_base:.18e} vs {e_excl:.18e})."
    )


if __name__ == "__main__":
    main()
