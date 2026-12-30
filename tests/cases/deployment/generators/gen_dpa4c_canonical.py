#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate the .pt2 test models of the compact canonical lower.

The host entry points construct the compact graph from coordinates.
LAMMPS with Kokkos supplies the graph and output buffers on the model's
device through ``compute_canonical_graph_gpu``. The DeepPot and DeepSpin
cases in ``dpa4c_canonical_test_common.h`` compare both entry points and
check the host outputs against the references generated here.

Compressed single-block DPA4C models exercise graph replay without halos
and the table rebuild triggered by ``set_charge_spin``. Two-block DPA4C
models use the same fused kernels with halo exchange and no conditioning.
The two-block DPA4 models read the charge and spin condition directly and
exchange halo features through the border plan. All fixtures require the
single-precision CUDA kernels.
"""

from __future__ import (
    annotations,
)

import copy
from typing import (
    TYPE_CHECKING,
)

import numpy as np

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )

    import torch

from ...paths import (
    model_dir,
)
from .gen_common import (
    archive_entries,
    prepare_runtime,
    write_expected_ref,
)

# Small fp32 DPA4C with the width set by the block count.
CANONICAL_CONFIG = {
    "type_map": ["O", "H"],
    "descriptor": {
        "type": "dpa4c",
        "rcut": 4.0,
        "lmax": 2,
        "basis_type": "bessel",
        "n_radial": 8,
        "precision": "float32",
        "seed": 11,
    },
    "fitting_net": {
        "type": "ener",
        "neuron": [16, 16],
        "resnet_dt": False,
        "activation_function": "silu",
        "precision": "float32",
        "seed": 11,
    },
}

DPA4_CONFIG = {
    "type_map": ["O", "H"],
    "descriptor": {
        "type": "dpa4",
        "rcut": 4.0,
        "sel": 40,
        "channels": 16,
        "n_radial": 8,
        "lmax": 2,
        "precision": "float32",
        "seed": 11,
    },
    "fitting_net": {
        "type": "dpa4_ener",
        "neuron": [16],
        "precision": "float32",
        "seed": 11,
    },
}

# Jittered simple cubic lattice of 27 atoms with a spacing of 3 Å in a 9 Å
# box: every atom has its six nearest neighbours within the 4 Å cutoff, and
# the box exceeds twice the cutoff, so the single-rank graph has one edge per
# neighbouring pair and no halo node. The lattice sits half a spacing inside
# the box, so that every jittered atom lies in it, as the host neighbour list
# of the C++ suite expects.
_SPACING = 3.0
_CELLS = 3
_NATOMS = _CELLS**3
_GRID = np.stack(
    np.meshgrid(*(np.arange(_CELLS),) * 3, indexing="ij"), axis=-1
).reshape(_NATOMS, 3)
_RNG = np.random.default_rng(20261016)
_COORDS = ((_GRID + 0.5) * _SPACING + _RNG.uniform(-0.2, 0.2, (_NATOMS, 3))).reshape(
    1, _NATOMS, 3
)
_ATYPES = (np.arange(_NATOMS) % 2).astype(np.int32)
_CELL = (np.eye(3) * (_SPACING * _CELLS)).reshape(1, 9)
# The moments of the spin model, on every atom: the gating of the model, not
# the input, keeps the second type non-magnetic.
_SPINS = _RNG.uniform(-0.5, 0.5, (1, _NATOMS, 3))

# The state the archive is frozen with, and one a caller applies at run time.
_DEFAULT_CHG_SPIN = np.array([[0.0, 1.0]])
_OTHER_CHG_SPIN = np.array([[1.0, 2.0]])

# Seed of the charge-state head of the energy model, whose output projection
# starts at zero.
_HEAD_SEED = 5

# Seed and scale of the zero-initialized parameters of the spin model, which
# include its spin gate: a closed gate would make every magnetic force vanish.
_SPIN_REDRAW_SEED = 7
_SPIN_REDRAW_SCALE = 0.3


# Family, block count and charge conditioning select the evaluator.
_CASES = (("dpa4c", 1, True), ("dpa4c", 2, False), ("dpa4", 2, True))


def _build_model(
    family: str, spin: bool, n_blocks: int, charge_conditioned: bool
) -> torch.nn.Module:
    """Build a canonical model with active residual and charge-state projections."""
    import torch

    from deepmd.execution.bindings.factory import (
        get_model,
    )

    from ...models.parameters import (
        resample_zero_parameters,
    )

    config = copy.deepcopy(CANONICAL_CONFIG if family == "dpa4c" else DPA4_CONFIG)
    if spin:
        config["type_map"] = ["Ni", "O"]
        config["spin"] = {"use_spin": [True, False], "scheme": "native"}
    config["descriptor"].update(
        n_blocks=n_blocks,
        add_chg_spin_ebd=charge_conditioned,
        default_chg_spin=_DEFAULT_CHG_SPIN[0].tolist(),
    )
    if family == "dpa4c":
        config["descriptor"]["channels"] = 8 if n_blocks == 1 else 32

    model = get_model(config).eval()
    if spin or family == "dpa4":
        resample_zero_parameters(
            model,
            seed=_SPIN_REDRAW_SEED,
            scale=_SPIN_REDRAW_SCALE,
            sample_dtype=torch.float64,
        )
    if family == "dpa4":
        return model

    descriptor = model.atomic_model.fused_decomposition()[0].descriptor
    if not spin:
        for block in descriptor.attentions:
            resample_zero_parameters(
                block,
                seed=_HEAD_SEED,
                scale=_SPIN_REDRAW_SCALE,
                sample_dtype=torch.float64,
            )
        if charge_conditioned:
            head = descriptor.charge_spin_embedding.network.layers[-1]
            generator = torch.Generator(device=head.w.device).manual_seed(_HEAD_SEED)
            with torch.no_grad():
                head.w.copy_(
                    0.5
                    * torch.randn(
                        head.w.shape,
                        dtype=head.w.dtype,
                        device=head.w.device,
                        generator=generator,
                    )
                )
    descriptor.enable_compression(1.4, table_stride_1=0.01)
    return model


def _check_metadata(
    pt2_path: Path,
    spin: bool,
    n_blocks: int,
    charge_conditioned: bool,
    evaluator: str,
) -> None:
    """Check the canonical ABI, halo capability and the charge-state route."""
    md, names = archive_entries(pt2_path)
    assert md["lower_input_kind"] == "dpa_canonical"
    assert md["canonical_evaluator"] == evaluator
    # Only the fused operators of several DPA4C blocks read reverse edges.
    assert md["canonical_requires_reciprocal"] is (
        evaluator == "dpa4c" and n_blocks > 1
    )
    assert md["do_atomic_virial"] is True
    assert md["has_message_passing"] is (n_blocks > 1)
    assert md["has_comm_artifact"] is False
    assert "model/data/deepmd/forward_lower_with_comm.pt2" not in names
    # The fused DPA4C operators take no condition per call; the state is
    # frozen into their tables, which ``set_charge_spin`` rebuilds. The graph
    # forward of DPA4 reads the condition as an input instead. Without either
    # route a runtime charge state cannot be served, and the C++ cases built
    # on it would not reach the replay.
    if charge_conditioned and evaluator == "dpa4c":
        assert md.get("charge_state_constants"), (
            "the archive carries no charge-state rebuild"
        )
        assert "model/data/deepmd/charge_state.pt2" in names
    if charge_conditioned and evaluator == "graph":
        assert md["dim_chg_spin"] == 2
        assert not md.get("charge_state_constants")
    if spin:
        # The native-spin device entry point returns magnetic forces.
        assert md["spin_scheme"] == "native"
        assert "force_mag" in md["output_keys"]


def _write_ref(archive: Path, spin: bool, charge_conditioned: bool) -> None:
    """Check an omitted state against the explicit default before changing state."""
    from deepmd.infer import (
        DeepPot,
    )

    system = {"coord": _COORDS[0], "atype": _ATYPES, "box": _CELL[0]}
    if spin:
        system["spin"] = _SPINS[0]
    sections = {"system": system}
    inputs = {"spin": _SPINS} if spin else {}
    states = {"default_state": None}
    if charge_conditioned:
        states["other_state"] = _OTHER_CHG_SPIN
    energies = {}
    with DeepPot(str(archive)) as dp:
        assert dp.has_spin is spin
        for name, state in states.items():
            result = dp.eval(
                _COORDS, _CELL, _ATYPES, atomic=True, charge_spin=state, **inputs
            )
            e, f, v, ae, av = result[:5]
            assert np.isfinite(e).all() and np.isfinite(f).all()
            energies[name] = float(e[0, 0])
            sections[name] = {
                "expected_e": ae[0, :, 0],
                "expected_f": f[0],
                "expected_tot_v": v[0],
                "expected_atom_v": av[0],
            }
            if spin:
                magnetic = result[5][0].reshape(_NATOMS, 3)
                assert np.abs(magnetic[_ATYPES == 0]).max() > 1e-6
                assert np.abs(magnetic[_ATYPES == 1]).max() == 0.0
                sections[name]["expected_fm"] = magnetic
            if charge_conditioned and state is None:
                explicit = dp.eval(
                    _COORDS,
                    _CELL,
                    _ATYPES,
                    atomic=True,
                    charge_spin=_DEFAULT_CHG_SPIN,
                    **inputs,
                )
                for actual, expected in zip(result, explicit, strict=True):
                    np.testing.assert_allclose(
                        actual,
                        expected,
                        rtol=0,
                        atol=1e-5 * np.max(np.abs(expected)),
                        equal_nan=False,
                    )

    if charge_conditioned:
        assert abs(energies["other_state"] - energies["default_state"]) > 1e-4
    write_expected_ref(archive.with_suffix(".expected"), sections, __file__)


def main() -> None:
    prepare_runtime()

    from deepmd.export.serialization import (
        deserialize_to_file,
    )

    directory = model_dir(create=True)
    for family, n_blocks, conditioned in _CASES:
        evaluator = "dpa4c" if family == "dpa4c" else "graph"
        for spin in (False, True):
            stem = f"deeppot_{family}_canonical" + ("_spin" if spin else "")
            if family == "dpa4c" and n_blocks > 1:
                stem += "_multiblock"
            archive = directory / f"{stem}.pt2"
            model = _build_model(family, spin, n_blocks, conditioned)
            print(f"Exporting to {archive}")  # noqa: T201
            deserialize_to_file(
                str(archive),
                {"model": model.serialize()},
                lower_kind="dpa_canonical",
                do_atomic_virial=True,
            )
            _check_metadata(archive, spin, n_blocks, conditioned, evaluator)
            _write_ref(archive, spin, conditioned)


if __name__ == "__main__":
    main()
