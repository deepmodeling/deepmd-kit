#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export virtual-spin fixtures and their independent native reference values."""

import argparse

from tests.cases.compositions.virtual_spin import (
    nio_virtual_spin,
)
from tests.cases.data.paths import (
    INFERENCE,
)
from tests.cases.data.water import (
    six_atom_inputs,
    six_atom_spins,
)
from tests.support.deployment.artifacts.expected import (
    check_reference,
    energy_reference,
    write_expected_ref,
)
from tests.support.deployment.artifacts.paths import (
    model_dir,
)
from tests.support.deployment.artifacts.predictions import (
    predict,
)
from tests.support.deployment.artifacts.source import (
    export_fixture,
    require_domain,
)


def _export_dpa3() -> None:
    """Hold weights fixed and switch only the treatment of halo atoms."""
    from deepmd.deploy import (
        freeze,
    )
    from deepmd.dpmodel import (
        build,
    )

    directory = model_dir(create=True)
    local = build(nio_virtual_spin(local=True)).eval()
    domain = build(nio_virtual_spin(local=False)).eval()
    domain.load_state_dict(local.state_dict())
    freeze(local, directory / "deeppot_dpa3_spin.pt2")
    freeze(domain, directory / "deeppot_dpa3_spin_mpi.pt2", accept=require_domain)


def _export_baseline() -> None:
    """The single-model potential is also the first member of the deviation pair."""
    from deepmd.infer import (
        open_session,
    )

    archive = model_dir(create=True) / "deeppot_dpa_spin.pt2"
    export_fixture(INFERENCE / "deeppot_dpa_spin.json", archive)
    coord, box, atype = six_atom_inputs()
    spin = six_atom_spins()
    sections = {}
    with open_session(archive) as session:
        for section, cell in (("pbc", box), ("nopbc", None)):
            values = predict(session, coord, cell, atype, spin=spin)
            check_reference(
                "spin",
                section,
                energy=values["energy"],
                force=values["force"],
                virial=values["virial"],
                force_mag=values["force_mag"],
                atomic_energy=values["atom_energy"],
                atomic_virial=values["atom_virial"],
            )
            sections[section] = energy_reference(values)
    write_expected_ref(archive.with_suffix(".expected"), sections, __file__)


def _export_deviation() -> None:
    """Export the second member of the virtual-spin deviation pair."""
    source = INFERENCE / "deeppot_dpa_spin_md1.json"
    target = model_dir(create=True) / source.with_suffix(".pt2").name
    export_fixture(source, str(target))


TASKS = {"base": _export_baseline, "deviation": _export_deviation, "dpa3": _export_dpa3}


def main(task: str) -> None:
    TASKS[task]()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    main(parser.parse_args().task)
