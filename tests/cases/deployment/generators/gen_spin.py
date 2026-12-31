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
from ..expected import (
    check_reference,
    energy_reference,
    write_expected_ref,
)
from .gen_common import (
    export_yaml,
    prepare_runtime,
)


def _export_dpa3() -> None:
    """Hold weights fixed and switch only the treatment of halo atoms."""
    from deepmd.dpmodel.serialization import (
        load_dp_model,
    )
    from deepmd.execution.programs.archive import (
        read_archive,
    )
    from deepmd.export.serialization import (
        deserialize_to_file,
    )

    source = load_dp_model(str(DEPLOYMENT_INPUTS / "deeppot_dpa3_spin.yaml"))
    directory = model_dir(create=True)
    for name, local in (("deeppot_dpa3_spin", True), ("deeppot_dpa3_spin_mpi", False)):
        data = copy.deepcopy(source)
        data["model"]["backbone_model"]["descriptor"]["use_loc_mapping"] = local
        data["model_def_script"]["descriptor"]["use_loc_mapping"] = local
        archive = str(directory / f"{name}.pt2")
        deserialize_to_file(archive, data, do_atomic_virial=True)
        assert read_archive(archive).metadata["has_comm_artifact"] is (not local)


def _export_baseline() -> None:
    """The single-model potential is also the first member of the deviation pair."""
    from deepmd.infer import (
        DeepPot,
    )

    archive = model_dir(create=True) / "deeppot_dpa_spin.pt2"
    export_yaml(str(DEPLOYMENT_INPUTS / "deeppot_dpa_spin.yaml"), str(archive))
    coord, box, atype = six_atom_inputs()
    spin = six_atom_spins()
    sections = {}
    with DeepPot(str(archive)) as dp:
        for section, cell in (("pbc", box), ("nopbc", None)):
            e, f, v, ae, av, fm, _ = dp.eval(coord, cell, atype, atomic=True, spin=spin)
            check_reference(
                "spin",
                section,
                energy=e,
                force=f,
                virial=v,
                force_mag=fm,
                atomic_energy=ae,
                atomic_virial=av,
            )
            sections[section] = energy_reference(ae, f, v, av, fm)
    write_expected_ref(archive.with_suffix(".expected"), sections, __file__)


def _export_deviation() -> None:
    """Export the second member of the virtual-spin deviation pair."""
    source = DEPLOYMENT_INPUTS / "deeppot_dpa_spin_md1.yaml"
    target = model_dir(create=True) / source.with_suffix(".pt2").name
    export_yaml(str(source), str(target))


TASKS = {"base": _export_baseline, "deviation": _export_deviation, "dpa3": _export_dpa3}


def main(task: str) -> None:
    prepare_runtime()
    TASKS[task]()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    main(parser.parse_args().task)
