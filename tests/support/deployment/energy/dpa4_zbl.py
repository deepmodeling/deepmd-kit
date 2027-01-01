#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate a DPA4 graph archive with analytical ZBL bridging.

A close Ni-Ni pair activates the repulsion and contact clamp. The
reference file includes a six-atom periodic cell and isolated cluster for
C++ and a larger cell for LAMMPS.
"""

import numpy as np

from tests.cases.data import (
    nio,
)
from tests.cases.model_inputs.dpa4 import (
    nio_model_config,
)
from tests.cases.reference.physics.zbl import (
    ZBLReference,
)
from tests.support.deployment.artifacts.expected import (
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
    model_record,
    source_model,
)

ZBL_CONFIG = {**nio_model_config(), "bridging_method": "ZBL"}
_JITTER_SEED = 20260725


def gas_phase_energy(record: dict) -> float:
    """Compare the gas-phase energy increment with an independent pair sum."""
    import torch

    from deepmd.dpmodel.composition.evaluation.selection import (
        EnergyModel,
        NativeSpinEnergyModel,
    )
    from deepmd.execution.geometry.frames import (
        forward_graph,
    )

    model = source_model(record).cpu()
    learned = model.atomic_model.models[0]
    inputs = (
        torch.from_numpy(nio.ZBL_COORDS),
        torch.from_numpy(nio.ATYPES[None]).long(),
    )
    if model.has_spin():
        learned_only = NativeSpinEnergyModel(atomic_model_=learned, spin=model.spin)
        spin = torch.from_numpy(nio.SPINS)
    else:
        learned_only = EnergyModel(atomic_model_=learned)
        spin = None
    learned_only.cpu().eval()
    request = frozenset({"energy"})
    e_bridged = forward_graph(model, *inputs, spin=spin, request=request)[
        "energy"
    ].item()
    e_learned = forward_graph(learned_only, *inputs, spin=spin, request=request)[
        "energy"
    ].item()
    delta = e_bridged - e_learned
    reference = ZBLReference(record["model_def_script"]["type_map"], truncation=1.1)
    zbl_energy = reference.total(nio.ZBL_COORDS[0], nio.ATYPES)
    assert abs(e_learned) > 1e-6, f"Weak learned energy {e_learned:.3e}"
    assert abs(delta) > 1e-3, f"Weak ZBL energy increment {delta:.3e}"
    np.testing.assert_allclose(delta, zbl_energy, rtol=1e-10, atol=1e-10)
    return e_bridged


def main() -> None:
    from deepmd.deploy import (
        freeze,
    )
    from deepmd.infer import (
        open_session,
    )

    archive = model_dir(create=True) / "deeppot_dpa4_zbl_graph.pt2"
    data = model_record(ZBL_CONFIG, jitter_seed=_JITTER_SEED)
    freeze(source_model(data), archive)
    sections = {"system": nio.system(nio.ZBL_COORDS, spin=False)}
    with open_session(archive) as session:
        for name, cell in (("pbc", nio.CELL), ("nopbc", None)):
            values = predict(session, nio.ZBL_COORDS, cell, nio.ATYPES)
            assert np.isfinite(values["energy"]).all()
            assert np.isfinite(values["force"]).all()
            assert np.max(np.abs(values["force"])) > 1e-3, (
                "Expected a nonzero force for the close Ni-Ni pair."
            )
            sections[name] = energy_reference(values)
        # The larger LAMMPS cell keeps images outside the ghost cutoff.
        values = predict(session, nio.ZBL_COORDS, np.eye(3) * 13.0, nio.ATYPES)
        sections["lammps"] = {
            "e": values["energy"],
            "f": values["force"],
            "ae": values["atom_energy"],
            "av": values["atom_virial"],
        }
    np.testing.assert_allclose(
        np.sum(sections["nopbc"]["expected_e"]),
        gas_phase_energy(data),
        rtol=1e-10,
        atol=0.0,
    )
    write_expected_ref(archive.with_suffix(".expected"), sections, __file__)


if __name__ == "__main__":
    main()
