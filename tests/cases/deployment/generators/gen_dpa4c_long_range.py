#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate long-range models and Python predictions for the native clients.

Graph models use host-built pair lists or periodic meshes. The mesh topology
reference is independent of export. Compressed DPA4C models use
coordinates and cell data on NVIDIA GPUs (DP_VARIANT=cuda).

The six atoms form groups separated by about 9 Å, beyond the descriptor
cutoff. Finite systems compare the default and an explicit charge state.
Periodic models compare an isolated cluster with the same coordinates in
a triclinic cell where the first group interacts across the boundary.
"""

import argparse
import copy
import dataclasses
import os
from pathlib import (
    Path,
)

import numpy as np

from ...data import (
    water,
)
from ...models.dpa4 import (
    dpa4_model_config,
    jitter_zero_arrays,
)
from ...paths import (
    model_dir,
)
from ..expected import (
    atomic_reference,
    write_expected_ref,
)
from .gen_common import (
    model_record,
    prepare_runtime,
)

LONG_RANGE = {
    "type": "latent_charge",
    "channels": 1,
    "charge_net": {"neuron": [8, 8], "seed": 9},
    "kernel": {"type": "les", "alpha": 0.8},
    "charge_constraint": {"source": "charge_spin"},
}

# The uncompressed model is fp64, so that its references hold to the
# precision of the double C++ interface.
CONFIG = {
    "type_map": ["O", "H"],
    "descriptor": {
        "type": "dpa4c",
        "rcut": 4.0,
        "channels": 8,
        "lmax": 2,
        "n_radial": 4,
        "precision": "float64",
        "seed": 7,
        "add_chg_spin_ebd": True,
        "default_chg_spin": [0.0, 1.0],
    },
    "fitting_net": {"neuron": [8, 8], "precision": "float64", "seed": 7},
    "long_range": LONG_RANGE,
}

COMPRESSED_CONFIG = copy.deepcopy(CONFIG)
COMPRESSED_CONFIG["descriptor"].update(n_radial=8, precision="float32")
COMPRESSED_CONFIG["fitting_net"].update(
    neuron=[32, 32], activation_function="silu", resnet_dt=False, precision="float32"
)

# Jitters the zero-initialized arrays, among them the charge-state head of the
# descriptor, so that the charge state reaches the descriptor as well as the
# constraint.
_JITTER_SEED = 20261018

_ATYPES = (water.TYPE_OH - 1).astype(np.int32)
_COORDS = water.COORD[None]
_OTHER_CHG_SPIN = np.array([[1.0, 2.0]], dtype=np.float64)
# A triclinic cell, row-major with the lattice vectors as rows.
BOX = np.array(
    [[13.0, 0.0, 0.0], [0.6, 12.5, 0.0], [-0.4, 0.8, 13.5]], dtype=np.float64
).reshape(1, 9)


def _periodic(config: dict, *, bridged: bool = False) -> dict:
    """The configuration with a long-range module that serves periodic systems."""
    config = copy.deepcopy(config)
    config["long_range"]["periodic"] = True
    if bridged:
        config["bridging_method"] = "ZBL"
    return config


def _model_dict(config: dict) -> dict:
    """Activate the learned projections without changing the analytical interaction."""
    if config.get("type") != "dpa4":
        return model_record(config, jitter_seed=_JITTER_SEED)["model"]

    from deepmd.execution.bindings.factory import (
        get_model,
    )

    weights = get_model(copy.deepcopy(config)).serialize()
    return jitter_zero_arrays(weights, np.random.default_rng(_JITTER_SEED))


def _check_metadata(pt2_path: str, lower: str, config: dict) -> bool:
    """Verify the requested deployment and return its periodicity."""
    from deepmd.execution.programs.archive import (
        read_archive,
    )

    archive = read_archive(pt2_path, for_inference=True)
    md = archive.metadata
    assert md["lower_input_kind"] == lower, md["lower_input_kind"]
    periodic = config["long_range"].get("periodic", False)
    assert md["do_atomic_virial"]
    assert md["has_message_passing"] is (config["descriptor"].get("n_blocks", 1) > 1)
    assert archive.model_def_script is not None
    assert archive.model_def_script.get("bridging_method") == config.get(
        "bridging_method"
    )
    expected = ["all_pairs", "pme_mesh"] if periodic else ["all_pairs"]
    assert md["topologies"] == expected, md["topologies"]
    if lower == "graph":
        assert md["dim_chg_spin"] == 2
    else:
        assert md["dim_chg_spin"] == 0
        # The last rebuild output supplies the long-range charge constraint.
        assert md["charge_state_constants"][-1]
        assert archive.charge_state
        # The fused long-range operator serves the charge network of one
        # channel and reads the source CSR for the per-atom virial alone.
        assert md["canonical_requires_source_csr"] is False
    return periodic


def _write_ref(pt2_path: str, lower: str, config: dict) -> None:
    """Verify the archive and compare both geometries or both charge states."""
    from deepmd.infer import (
        DeepPot,
    )

    if _check_metadata(pt2_path, lower, config):
        cases = (("periodic", BOX, None), ("cluster", None, None))
    else:
        cases = (("default", None, None), ("explicit", None, _OTHER_CHG_SPIN))
    sections = {}
    energies = []
    with DeepPot(pt2_path) as dp:
        for name, box, state in cases:
            e, f, v, ae, av = dp.eval(
                _COORDS, box, _ATYPES, atomic=True, charge_spin=state
            )
            assert all(np.isfinite(value).all() for value in (e, f, v, ae, av))
            energies.append(e.item())
            sections[name] = atomic_reference(ae, f, av)
    assert abs(energies[1] - energies[0]) > 1e-3, (
        f"Insufficient energy response for {pt2_path}: {energies}"
    )
    write_expected_ref(Path(pt2_path).with_suffix(".expected"), sections, __file__)


def _write_mesh_ref(config: dict, ref_path: str) -> None:
    """Write the mesh topology of the reference frame, built in Python, for the C++ twin.

    The graph lower of a periodic archive reads the mesh that the C++
    interface builds from the cell at the spacing of the archive. The
    reference is the mesh of the Python builder at that spacing, in the cell
    :data:`BOX` and without a cell (sections ``periodic`` and ``cluster``).
    It needs no archive, so it is written by every PyTorch release.
    """
    from deepmd.dpmodel.neighbor.graph.reciprocal_graph import (
        build_mesh_grid,
        empty_mesh_grid,
    )
    from deepmd.execution.bindings.models import (
        BaseModel,
    )

    model = BaseModel.deserialize(_model_dict(config))
    module = model.atomic_model.long_range
    module.use_mesh_evaluation()
    spacing = module.topology_params()["pme_mesh"]["spacing"]
    coord = _COORDS[0]
    sections = {}
    for name, mesh in (
        ("periodic", build_mesh_grid(BOX, spacing, coord)),
        ("cluster", empty_mesh_grid(1, coord)),
    ):
        sections[name] = {"spacing": np.array([spacing])}
        for field in dataclasses.fields(mesh):
            sections[name][field.name] = np.asarray(
                getattr(mesh, field.name), dtype=np.float64
            )
    write_expected_ref(
        ref_path,
        sections=sections,
        source_script=__file__,
    )
    print(f"Wrote {ref_path}")  # noqa: T201


def _export_compressed(pt2_path: str, config: dict) -> None:
    """Compress the fp32 model and export it for the CUDA device."""
    import torch

    from deepmd.execution.bindings.models import (
        BaseModel,
    )
    from deepmd.export.serialization import (
        deserialize_to_file,
    )

    model = BaseModel.deserialize(_model_dict(config))
    model.atomic_model.enable_compression(0.5)
    # Isolate the constraint from the descriptor, which also responds to charge.
    learned, _ = model.atomic_model.fused_decomposition()
    constraint = learned.long_range
    (default,) = constraint.charge_state_constants()
    torch.testing.assert_close(
        default,
        default.new_tensor([config["descriptor"]["default_chg_spin"]]),
        rtol=0,
        atol=0,
    )
    state = default.new_tensor(_OTHER_CHG_SPIN)
    (rebuilt,) = constraint.rebuild_charge_state(state)
    torch.testing.assert_close(rebuilt, state, rtol=0, atol=0)
    data = {
        "model": model.serialize(),
        "model_def_script": config,
    }
    print(f"Exporting to {pt2_path} ...")  # noqa: T201
    deserialize_to_file(pt2_path, data, do_atomic_virial=True, lower_kind="auto")


def _export_graph(stem: str, config: dict) -> None:
    from deepmd.export.serialization import (
        deserialize_to_file,
    )

    data = {
        "model": _model_dict(config),
        "model_def_script": config,
    }
    print(f"Exporting to {stem}.pt2 (lower_kind='graph') ...")  # noqa: T201
    deserialize_to_file(f"{stem}.pt2", data, do_atomic_virial=True, lower_kind="graph")
    _write_ref(f"{stem}.pt2", "graph", config)


def _graph_models(directory: Path) -> None:
    """Generate both graph families and the independent mesh topology."""
    prefix = directory / "deeppot_dpa4c_long_range"
    _write_mesh_ref(_periodic(CONFIG), f"{prefix}_periodic_mesh.expected")
    _export_graph(str(prefix), CONFIG)
    _export_graph(f"{prefix}_periodic", _periodic(CONFIG))
    _export_graph(f"{prefix}_periodic_bridged", _periodic(CONFIG, bridged=True))

    config = dpa4_model_config()
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])
    config["long_range"] = copy.deepcopy(LONG_RANGE)
    stem = directory / "deeppot_dpa4_long_range"
    _export_graph(str(stem), config)
    _export_graph(f"{stem}_periodic", _periodic(config))


def _compressed_models(directory: Path) -> None:
    """Generate the CUDA evaluator variants independently of host mesh support."""
    for suffix, config in (
        ("", COMPRESSED_CONFIG),
        ("_periodic", _periodic(COMPRESSED_CONFIG)),
        ("_periodic_bridged", _periodic(COMPRESSED_CONFIG, bridged=True)),
    ):
        archive = str(directory / f"deeppot_dpa4c_long_range{suffix}_compressed.pt2")
        _export_compressed(archive, config)
        _write_ref(archive, "dpa_canonical", config)


TASKS = {"graph": _graph_models, "compressed": _compressed_models}


def main(task: str) -> None:
    if task == "compressed" and os.environ.get("DP_VARIANT") != "cuda":
        raise ValueError("Compressed generation requires DP_VARIANT=cuda")
    prepare_runtime()
    TASKS[task](model_dir(create=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate long-range DPA4 and DPA4C test models and Python reference outputs."
    )
    parser.add_argument(
        "--task",
        choices=TASKS,
        required=True,
        help=(
            "Graph models include a mesh reference. Compressed models "
            "require DP_VARIANT=cuda."
        ),
    )
    main(parser.parse_args().task)
