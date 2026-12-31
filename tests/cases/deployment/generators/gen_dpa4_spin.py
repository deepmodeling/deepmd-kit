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

from pathlib import (
    Path,
)

from ...data import (
    nio,
)
from ...models.dpa4 import (
    native_spin_config,
)
from ...paths import (
    model_dir,
)
from ..expected import (
    write_expected_ref,
)
from .gen_common import (
    derive_pair_exclude_pt2,
    model_record,
    prepare_runtime,
)
from .native_spin import (
    check_native_spin_metadata,
    lammps_reference,
    nio_reference,
)

NATIVE_SPIN_CONFIG = native_spin_config()
_JITTER_SEED = 20260720
_PAIR_EXCLUDE_TYPES = [[0, 1]]


def _eval_and_write_ref(archive: Path, *, include_lammps: bool = False) -> float:
    """Write both boundary cases and return the periodic energy for comparison."""
    from deepmd.infer import (
        DeepPot,
    )

    with DeepPot(str(archive)) as dp:
        assert dp.has_spin
        pbc, energy = nio_reference(dp, nio.COORDS, nio.CELL, "PBC")
        isolated, _ = nio_reference(dp, nio.COORDS, None, "isolated")
        sections = {"system": nio.system(nio.COORDS), "pbc": pbc, "nopbc": isolated}
        if include_lammps:
            sections["lammps"] = lammps_reference(dp)
    write_expected_ref(archive.with_suffix(".expected"), sections, __file__)
    return energy


def main() -> None:
    prepare_runtime()

    from deepmd.export.serialization import (
        deserialize_to_file,
    )

    directory = model_dir(create=True)
    base = directory / "deeppot_dpa4_spin_graph.pt2"
    excluded = directory / "deeppot_dpa4_spin_pairexcl.pt2"

    # A descriptor mask could hide a missing exclusion during graph assembly.
    data = model_record(NATIVE_SPIN_CONFIG, jitter_seed=_JITTER_SEED)
    descrpt_excl = data["model"]["descriptor"]["config"]["exclude_types"]
    assert not descrpt_excl, f"Unexpected descriptor exclusions: {descrpt_excl!r}"
    print(f"Exporting to {base}")  # noqa: T201
    deserialize_to_file(str(base), data, do_atomic_virial=True, lower_kind="graph")
    check_native_spin_metadata(base, [], message_passing=True)
    e_base = _eval_and_write_ref(base, include_lammps=True)

    print(f"Deriving {excluded} from {base}")  # noqa: T201
    derive_pair_exclude_pt2(base, excluded, _PAIR_EXCLUDE_TYPES)
    check_native_spin_metadata(excluded, _PAIR_EXCLUDE_TYPES, message_passing=True)
    e_excl = _eval_and_write_ref(excluded)
    assert abs(e_excl - e_base) > 1e-6, (
        f"Excluding Ni-O pairs left the energy unchanged ({e_base:.18e} vs {e_excl:.18e})."
    )


if __name__ == "__main__":
    main()
