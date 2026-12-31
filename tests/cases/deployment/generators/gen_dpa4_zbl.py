#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate a DPA4 graph archive with analytical ZBL bridging.

The learned term exchanges ghost features through the embedded communication
program. A close Ni-Ni pair activates the repulsion and contact clamp. The
reference file includes a six-atom periodic cell and isolated cluster for
C++ and a larger cell for LAMMPS.
"""

import copy

import numpy as np

from ...data import (
    nio,
)
from ...models.dpa4 import (
    nio_model_config,
)
from ...paths import (
    model_dir,
)
from ...reference.zbl import (
    ZBLReference,
)
from ..expected import (
    energy_reference,
    write_expected_ref,
)
from .gen_common import (
    archive_entries,
    model_record,
    prepare_runtime,
)

ZBL_CONFIG = {**nio_model_config(), "bridging_method": "ZBL"}
_JITTER_SEED = 20260725


def gas_phase_energy(record: dict) -> float:
    """Compare the gas-phase energy increment with an independent pair sum."""
    from deepmd.dpmodel.model.base_model import (
        BaseModel,
    )
    from deepmd.dpmodel.model.ener_model import (
        EnergyModel,
    )
    from deepmd.dpmodel.model.native_spin_model import (
        NativeSpinEnergyModel,
    )

    model = BaseModel.deserialize(copy.deepcopy(record["model"]))
    learned = model.atomic_model.models[0]
    inputs = (nio.ZBL_COORDS, nio.ATYPES[None])
    if model.has_spin():
        learned_only = NativeSpinEnergyModel(atomic_model_=learned, spin=model.spin)
        inputs = (*inputs, nio.SPINS)
    else:
        learned_only = EnergyModel(atomic_model_=learned)
    e_bridged = float(model.call(*inputs)["energy"].item())
    e_learned = float(learned_only.call(*inputs)["energy"].item())
    delta = e_bridged - e_learned
    reference = ZBLReference(record["model_def_script"]["type_map"], truncation=1.1)
    zbl_energy = reference.total(nio.ZBL_COORDS[0], nio.ATYPES)
    assert abs(e_learned) > 1e-6, f"Weak learned energy {e_learned:.3e}"
    assert abs(delta) > 1e-3, f"Weak ZBL energy increment {delta:.3e}"
    np.testing.assert_allclose(delta, zbl_energy, rtol=1e-10, atol=1e-10)
    return e_bridged


def main() -> None:
    prepare_runtime()

    from deepmd.export.serialization import (
        deserialize_to_file,
    )
    from deepmd.infer import (
        DeepPot,
    )

    archive = model_dir(create=True) / "deeppot_dpa4_zbl_graph.pt2"
    data = model_record(ZBL_CONFIG, jitter_seed=_JITTER_SEED)
    print(f"Exporting to {archive}")  # noqa: T201
    deserialize_to_file(str(archive), data, do_atomic_virial=True, lower_kind="graph")
    md, names = archive_entries(archive)
    assert md["type_map"] == ZBL_CONFIG["type_map"]
    assert md["lower_input_kind"] == "graph"
    assert md["has_comm_artifact"] is True
    assert "model/data/deepmd/forward_lower_with_comm.pt2" in names

    sections = {"system": nio.system(nio.ZBL_COORDS, spin=False)}
    with DeepPot(str(archive)) as dp:
        for name, cell in (("pbc", nio.CELL), ("nopbc", None)):
            e, f, v, ae, av = dp.eval(nio.ZBL_COORDS, cell, nio.ATYPES, atomic=True)
            assert np.isfinite(e).all(), f"{name}: non-finite energy"
            assert np.isfinite(f).all(), f"{name}: non-finite force"
            assert np.max(np.abs(f)) > 1e-3, (
                "Expected a nonzero force for the close Ni-Ni pair."
            )
            sections[name] = energy_reference(ae, f, v, av)
        # The larger LAMMPS cell keeps images outside the ghost cutoff.
        box = (np.eye(3) * 13.0).reshape(1, 9)
        e, f, _, ae, av = dp.eval(nio.ZBL_COORDS, box, nio.ATYPES, atomic=True)
        sections["lammps"] = {"e": e, "f": f, "ae": ae, "av": av}
    np.testing.assert_allclose(
        np.sum(sections["nopbc"]["expected_e"]),
        gas_phase_energy(data),
        rtol=1e-10,
        atol=0.0,
    )
    write_expected_ref(archive.with_suffix(".expected"), sections, __file__)


if __name__ == "__main__":
    main()
