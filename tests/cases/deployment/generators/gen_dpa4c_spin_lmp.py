#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate CPU native-spin LAMMPS fixtures with and without frame/atom parameters."""

from __future__ import (
    annotations,
)

import json
import zipfile

from ...models.dpa4c import (
    native_spin_config,
    native_spin_weights,
)
from ...paths import (
    model_dir,
)
from .gen_common import (
    prepare_runtime,
)


def export(cfg: dict, path: str) -> None:
    from torch._inductor import config as inductor_config

    from deepmd.export.serialization import (
        deserialize_to_file,
    )

    data = {"model": native_spin_weights(cfg), "model_def_script": cfg}
    print(f"Exporting {path}")  # noqa: T201
    # PyTorch 2.11's single-threaded CPU SIMD gather codegen can use an
    # index temporary before declaring it. This tiny fixture checks adapter
    # magnetic-force conventions, so scalar codegen avoids that compiler bug
    # without changing production exports or CUDA compilation.
    with inductor_config.patch({"cpp.simdlen": 1}):
        deserialize_to_file(path, data, do_atomic_virial=True, lower_kind="graph")
    with zipfile.ZipFile(path) as zf:
        meta = json.loads(zf.read("model/extra/metadata.json").decode())
    print(  # noqa: T201
        json.dumps(
            {
                k: meta.get(k)
                for k in (
                    "spin_scheme",
                    "has_comm_artifact",
                    "dim_fparam",
                    "dim_aparam",
                    "dim_chg_spin",
                    "lower_input_kind",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    prepare_runtime()
    directory = model_dir(create=True)
    export(native_spin_config(), str(directory / "deeppot_dpa4c_spin_lmp.pt2"))
    params = native_spin_config()
    params["fitting_net"].update(numb_fparam=2, numb_aparam=1)
    export(params, str(directory / "deeppot_dpa4c_spin_lmp_params.pt2"))
