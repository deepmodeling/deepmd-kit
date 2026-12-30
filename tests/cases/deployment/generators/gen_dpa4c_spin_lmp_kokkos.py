#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate the compressed CUDA fixture for LAMMPS ``dpa4spin/kk``.

The Kokkos adapter requires the compact canonical graph ABI. This fixture
exercises the fused evaluator with a compressed float32 DPA4C model.
Run it with a CUDA-enabled build and a visible GPU.
"""

from __future__ import (
    annotations,
)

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


def _build_model_data() -> dict:
    """Build reproducible weights and compression tables on the CPU."""
    from deepmd.execution.bindings.models import (
        BaseModel,
    )
    from deepmd.execution.programs.contract import (
        resolve_canonical_lower,
    )

    # Jitter before compression so the tabulated snapshot retains the live
    # native-spin branch, including its derivative at exactly zero spin.
    config = native_spin_config()
    config["descriptor"]["precision"] = "float32"
    config["fitting_net"].update(precision="float32", resnet_dt=False)
    model_dict = native_spin_weights(config)
    model = BaseModel.deserialize(model_dict).to("cpu").eval()
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    route = resolve_canonical_lower(model)
    if route.evaluator != "dpa4c":
        raise RuntimeError(
            "The dpa4spin/kk fixture requires the fused DPA4C evaluator "
            f"({route.reason or route.status.name})."
        )
    return {
        "model": model.serialize(),
        "model_def_script": config,
    }


def _check_metadata(path: str) -> None:
    """Reject an archive that would exercise a different deployment route."""
    from deepmd.execution.programs.archive import (
        read_archive,
    )

    metadata = read_archive(path).metadata
    expected = {
        "type_map": ["Ni", "O"],
        "spin_scheme": "native",
        "use_spin": [True, False],
        "has_comm_artifact": False,
        "dim_fparam": 0,
        "dim_aparam": 0,
        "dim_chg_spin": 0,
        "lower_input_kind": "dpa_canonical",
        "canonical_index_dtype": "auto",
        "canonical_index_storage": "byte_words",
        "graph_edge_dtype": "float32",
    }
    for key, value in expected.items():
        assert metadata.get(key) == value, (key, metadata.get(key), value)
    for key in ("energy", "force", "force_mag", "virial", "atom_virial"):
        assert key in metadata["output_keys"], key


def main() -> None:
    prepare_runtime()

    from deepmd.execution.runtime.env import (
        DEVICE,
    )
    from deepmd.export.serialization import (
        deserialize_to_file,
    )

    if DEVICE.type != "cuda":
        raise RuntimeError(
            "The dpa4spin/kk fixture requires a CUDA-enabled DeePMD build "
            "and a visible GPU (without DEVICE=cpu)."
        )
    data = _build_model_data()
    path = str(model_dir(create=True) / "deeppot_dpa4c_spin_lmp_kokkos.pt2")
    print(f"Exporting {path}")  # noqa: T201
    deserialize_to_file(path, data, do_atomic_virial=True, lower_kind="dpa_canonical")
    _check_metadata(path)


if __name__ == "__main__":
    main()
