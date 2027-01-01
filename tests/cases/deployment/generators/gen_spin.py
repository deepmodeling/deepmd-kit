#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Export virtual-spin fixtures and their independent native reference values."""

import argparse
import copy

from ...data.water import (
    six_atom_inputs,
    six_atom_spins,
)
from ...paths import (
    DEPLOYMENT_INPUTS,
    model_dir,
)
from ...reference.weights import (
    read_weights,
)
from ..expected import (
    check_reference,
    energy_reference,
    write_expected_ref,
)
from .gen_common import (
    export_fixture,
    predict,
    require_domain,
    source_model,
)


def _export_dpa3() -> None:
    """Hold weights fixed and switch only the treatment of halo atoms."""
    from deepmd.deploy import (
        freeze,
    )

    source = read_weights(DEPLOYMENT_INPUTS / "deeppot_dpa3_spin.json")
    directory = model_dir(create=True)
    for name, local in (("deeppot_dpa3_spin", True), ("deeppot_dpa3_spin_mpi", False)):
        data = copy.deepcopy(source)
        data["model"]["backbone_model"]["descriptor"]["use_loc_mapping"] = local
        data["model_def_script"]["descriptor"]["use_loc_mapping"] = local
        freeze(
            source_model(data),
            directory / f"{name}.pt2",
            accept=None if local else require_domain,
        )


def _export_baseline() -> None:
    """The single-model potential is also the first member of the deviation pair."""
    from deepmd.infer import (
        open_session,
    )

    archive = model_dir(create=True) / "deeppot_dpa_spin.pt2"
    export_fixture(DEPLOYMENT_INPUTS / "deeppot_dpa_spin.json", archive)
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
    source = DEPLOYMENT_INPUTS / "deeppot_dpa_spin_md1.json"
    target = model_dir(create=True) / source.with_suffix(".pt2").name
    export_fixture(source, str(target))


TASKS = {"base": _export_baseline, "deviation": _export_deviation, "dpa3": _export_dpa3}


def main(task: str) -> None:
    TASKS[task]()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    main(parser.parse_args().task)
