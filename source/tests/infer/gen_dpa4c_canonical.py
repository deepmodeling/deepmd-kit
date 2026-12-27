#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate the .pt2 test models of the compact canonical lower.

A model frozen with the compact canonical lower is served by two entry
points: the host ones, which build the compact canonical graph from
coordinates, and the device-resident ``compute_canonical_graph_gpu``, which
LAMMPS + Kokkos calls with the graph and the outputs already on the model
device. Energy models reach it through ``DeepPotPTExpt`` and native-spin
models through ``NativeSpinPTExpt``. The C++ cases built on them
(``dpa4c_canonical_test_common.h``) evaluate the graph of the host entry
points through the device-resident one, including the replay of repeated
evaluations of a graph without halo nodes and a charge state applied at run
time, and check the host entry points against the references written here.

Two model families are frozen. The fused operators of a compressed DPA4C
evaluate it: its single-block descriptors are charge-conditioned and carry
the rebuild of their frozen tables that ``set_charge_spin`` runs, and
two-block counterparts without conditioning exercise halo exchange in the
C/C++ and Kokkos suites. The graph forward of a DPA4 evaluates it: its
two-block descriptors read the charge/spin condition as an input and the
features of halo nodes through the border plan. The operators are fp32 CUDA
kernels, so the fixtures are generated only where the suite has a GPU.
"""

from __future__ import (
    annotations,
)

import copy
import json
import os
import sys
import zipfile
from typing import (
    TYPE_CHECKING,
)

import numpy as np

if TYPE_CHECKING:
    import torch

# The gen scripts run standalone, outside pytest's package machinery, so the
# relative imports the test suite uses do not apply here.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from gen_common import (
    ensure_inductor_compiler,
    load_custom_ops,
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
        "add_chg_spin_ebd": True,
        "default_chg_spin": [0.0, 1.0],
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

# The same descriptor with a native spin branch on its first type, which
# carries a magnetic moment, while the second carries none.
SPIN_CONFIG = copy.deepcopy(CANONICAL_CONFIG)
SPIN_CONFIG["type_map"] = ["Ni", "O"]
SPIN_CONFIG["spin"] = {"use_spin": [True, False], "scheme": "native"}

# Small single-precision DPA4 with the same cutoff and conditioning, and its
# native-spin counterpart.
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
        "add_chg_spin_ebd": True,
        "default_chg_spin": [0.0, 1.0],
        "seed": 11,
    },
    "fitting_net": {
        "type": "dpa4_ener",
        "neuron": [16],
        "precision": "float32",
        "seed": 11,
    },
}
DPA4_SPIN_CONFIG = copy.deepcopy(DPA4_CONFIG)
DPA4_SPIN_CONFIG["type_map"] = ["Ni", "O"]
DPA4_SPIN_CONFIG["spin"] = {"use_spin": [True, False], "scheme": "native"}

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


def _compress(model: torch.nn.Module) -> torch.nn.Module:
    """Compress the descriptor of ``model`` as a deployment does."""
    descriptor = model.atomic_model.fused_decomposition()[0].descriptor
    descriptor.enable_compression(1.4, table_stride_1=0.01)
    return model


def _activate_zero_parameters(module: torch.nn.Module, seed: int) -> None:
    """Open zero-initialized maps so the spin and message-passing paths contribute."""
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            if parameter.numel() == 0 or bool((parameter != 0).any()):
                continue
            values = _SPIN_REDRAW_SCALE * torch.randn(
                parameter.shape, generator=generator, dtype=torch.float64
            )
            parameter.copy_(values.to(dtype=parameter.dtype, device=parameter.device))


def _make_dpa4c(
    config: dict, n_blocks: int, charge_conditioned: bool
) -> torch.nn.Module:
    """Use the smallest preset width compiled for each depth by default."""
    from deepmd.pt_expt.model.get_model import (
        get_model,
    )

    config = copy.deepcopy(config)
    config["descriptor"].update(
        channels=8 if n_blocks == 1 else 32,
        n_blocks=n_blocks,
        add_chg_spin_ebd=charge_conditioned,
    )
    return get_model(config).eval()


def _build_model(n_blocks: int = 1, charge_conditioned: bool = True) -> torch.nn.Module:
    """Build, charge-activate and compress the energy model."""
    import torch

    model = _make_dpa4c(CANONICAL_CONFIG, n_blocks, charge_conditioned)
    descriptor = model.atomic_model.fused_decomposition()[0].descriptor
    for block in descriptor.attentions:
        _activate_zero_parameters(block, _HEAD_SEED)
    # The projection of the charge-state head is zero initialized, which
    # would make the state unobservable and every comparison between states
    # vacuous.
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
    return _compress(model)


def _build_spin_model(
    n_blocks: int = 1, charge_conditioned: bool = True
) -> torch.nn.Module:
    """Build the native-spin model, open its zero parameters and compress it."""
    model = _make_dpa4c(SPIN_CONFIG, n_blocks, charge_conditioned)
    _activate_zero_parameters(model, _SPIN_REDRAW_SEED)
    return _compress(model)


def _build_dpa4(
    config: dict, n_blocks: int, charge_conditioned: bool
) -> torch.nn.Module:
    """Build a DPA4 model of ``config`` and open its zero-initialized parameters."""
    from deepmd.pt_expt.model.get_model import (
        get_model,
    )

    config = copy.deepcopy(config)
    config["descriptor"].update(n_blocks=n_blocks, add_chg_spin_ebd=charge_conditioned)
    model = get_model(config).eval()
    _activate_zero_parameters(model, _SPIN_REDRAW_SEED)
    return model


def _build_dpa4_model(n_blocks: int, charge_conditioned: bool) -> torch.nn.Module:
    """Build the DPA4 energy model."""
    return _build_dpa4(DPA4_CONFIG, n_blocks, charge_conditioned)


def _build_dpa4_spin_model(n_blocks: int, charge_conditioned: bool) -> torch.nn.Module:
    """Build the native-spin DPA4 model."""
    return _build_dpa4(DPA4_SPIN_CONFIG, n_blocks, charge_conditioned)


# The archives, grouped by the evaluator their metadata records: stem, builder,
# spin, blocks and charge conditioning of the model.
_CASES = {
    "dpa4c": (
        ("deeppot_dpa4c_canonical", _build_model, False, 1, True),
        ("deeppot_dpa4c_canonical_spin", _build_spin_model, True, 1, True),
        ("deeppot_dpa4c_canonical_multiblock", _build_model, False, 2, False),
        ("deeppot_dpa4c_canonical_spin_multiblock", _build_spin_model, True, 2, False),
    ),
    "graph": (
        ("deeppot_dpa4_canonical", _build_dpa4_model, False, 2, True),
        ("deeppot_dpa4_canonical_spin", _build_dpa4_spin_model, True, 2, True),
    ),
}


def _check_metadata(
    pt2_path: str,
    spin: bool,
    n_blocks: int,
    charge_conditioned: bool,
    evaluator: str,
) -> None:
    """Check the canonical ABI, halo capability and the charge-state route."""
    with zipfile.ZipFile(pt2_path) as zf:
        md = json.loads(zf.read("model/extra/metadata.json").decode("utf-8"))
        names = zf.namelist()
    print("\n// metadata:")  # noqa: T201
    print(  # noqa: T201
        json.dumps(
            {
                k: md.get(k)
                for k in (
                    "type_map",
                    "lower_input_kind",
                    "do_atomic_virial",
                    "has_chg_spin_ebd",
                    "default_chg_spin",
                    "spin_scheme",
                    "has_comm_artifact",
                )
            },
            indent=2,
        )
    )
    assert md["lower_input_kind"] == "dpa_canonical"
    assert md["canonical_evaluator"] == evaluator
    # Only the fused operators of several DPA4C blocks read reverse edges.
    assert md["canonical_requires_reciprocal"] is (
        evaluator == "dpa4c" and n_blocks > 1
    )
    assert md["do_atomic_virial"] is True
    assert md["has_message_passing"] is (n_blocks > 1)
    assert md["has_comm_artifact"] is False
    assert not any(name.endswith("forward_lower_with_comm.pt2") for name in names)
    # The fused DPA4C operators take no condition per call; the state is
    # frozen into their tables, which ``set_charge_spin`` rebuilds. The graph
    # forward of DPA4 reads the condition as an input instead. Without either
    # route a runtime charge state cannot be served, and the C++ cases built
    # on it would not reach the replay.
    if charge_conditioned and evaluator == "dpa4c":
        assert md.get("charge_state_constants"), (
            "the archive carries no charge-state rebuild"
        )
        assert any(name.endswith("charge_state.pt2") for name in names)
    if charge_conditioned and evaluator == "graph":
        assert md["dim_chg_spin"] == 2
        assert not md.get("charge_state_constants")
    if spin:
        # The dispatch serves a native-spin archive without a with-comm
        # artifact through NativeSpinPTExpt, whose device entry is the one
        # the spin cases reach.
        assert md["spin_scheme"] == "native"
        assert "force_mag" in md["output_keys"]


def _write_ref(
    pt2_path: str, ref_path: str, spin: bool, charge_conditioned: bool
) -> None:
    """Write the C++ reference, including both states of a conditioned archive."""
    from deepmd.infer import (
        DeepPot,
    )

    dp = DeepPot(pt2_path)
    assert dp.has_spin is spin
    # The system itself, which the C++ cases read back rather than restate.
    system = {
        "coord": _COORDS[0],
        "atype": _ATYPES.astype(np.float64),
        "box": _CELL[0],
    }
    if spin:
        system["spin"] = _SPINS[0]
    sections = {"system": system}
    energies = {}
    states = (
        (("default_state", _DEFAULT_CHG_SPIN), ("other_state", _OTHER_CHG_SPIN))
        if charge_conditioned
        else (("default_state", None),)
    )
    for name, charge_spin in states:
        if spin:
            e, f, v, ae, av, fm, _ = dp.eval(
                _COORDS,
                _CELL,
                _ATYPES,
                atomic=True,
                spin=_SPINS,
                charge_spin=charge_spin,
            )
        else:
            e, f, v, ae, av = dp.eval(
                _COORDS, _CELL, _ATYPES, atomic=True, charge_spin=charge_spin
            )
        assert np.all(np.isfinite(e)) and np.all(np.isfinite(f))
        energies[name] = float(e[0, 0])
        print(f"// {name} total energy: {e[0, 0]:.18e}")  # noqa: T201
        sections[name] = {
            "expected_e": ae[0, :, 0],
            "expected_f": f[0],
            "expected_tot_v": v[0],
            "expected_atom_v": av[0],
        }
        if spin:
            magnetic = fm[0].reshape(_NATOMS, 3)
            # A closed spin branch yields no magnetic force at all, which
            # would leave the magnetic outputs of the C++ cases unchecked;
            # the gating of the model zeroes those of the second type.
            assert np.abs(magnetic[_ATYPES == 0]).max() > 1e-6, (
                "the magnetic force vanishes on the magnetic atoms"
            )
            assert np.abs(magnetic[_ATYPES == 1]).max() == 0.0, (
                "the magnetic force does not vanish on the non-magnetic atoms"
            )
            sections[name]["expected_fm"] = fm[0]
    # The C++ cases compare evaluations under the two states with each other.
    if charge_conditioned:
        assert abs(energies["other_state"] - energies["default_state"]) > 1e-4, (
            "the two charge states must differ, or a replay that kept the "
            "constants of the first state would still match"
        )
    write_expected_ref(
        ref_path,
        sections=sections,
        source_script="source/tests/infer/gen_dpa4c_canonical.py",
    )
    print(f"Wrote {ref_path}")  # noqa: T201


def main() -> None:
    from deepmd.pt_expt.export.serialization import (
        deserialize_to_file as pt_expt_deserialize_to_file,
    )

    ensure_inductor_compiler()
    load_custom_ops()

    base_dir = os.path.dirname(__file__)
    for evaluator, cases in _CASES.items():
        for stem, build, spin, n_blocks, conditioned in cases:
            pt2_path = os.path.join(base_dir, f"{stem}.pt2")
            print(f"Exporting to {pt2_path} (lower_kind='dpa_canonical') ...")  # noqa: T201
            pt_expt_deserialize_to_file(
                pt2_path,
                {"model": build(n_blocks, conditioned).serialize()},
                lower_kind="dpa_canonical",
                do_atomic_virial=True,
            )
            print("Export done.")  # noqa: T201
            _check_metadata(pt2_path, spin, n_blocks, conditioned, evaluator)
            _write_ref(
                pt2_path, os.path.join(base_dir, f"{stem}.expected"), spin, conditioned
            )
    print("\nDone!")  # noqa: T201


if __name__ == "__main__":
    main()
