#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full-neighborhood DPA4 and compressed DPA4C lattice fixtures.

The single-block DPA4C programs bind one charge state at compression.
DPA4 reads the state at evaluation. Multi-block models require actual
domain programs to exercise inter-layer exchanges.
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
    require_domain,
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

    from deepmd.dpmodel import (
        build,
    )
    from tests.cases.model_inputs.parameters import (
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

    model = build(config).eval()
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
            # A seed selects different random streams on CPU and CUDA.
            generator = torch.Generator(device="cpu").manual_seed(_HEAD_SEED)
            with torch.no_grad():
                head.w.copy_(
                    0.5
                    * torch.randn(
                        head.w.shape,
                        dtype=head.w.dtype,
                        device="cpu",
                        generator=generator,
                    )
                )
    model.min_nbor_dist = 1.4
    return model


def _write_ref(
    archive: Path, spin: bool, charge_conditioned: bool, fixed: bool
) -> None:
    """Check an omitted state against its default and exercise dynamic inputs."""
    from deepmd.infer import (
        open_session,
    )

    system = {"coord": _COORDS[0], "atype": _ATYPES, "box": _CELL[0]}
    if spin:
        system["spin"] = _SPINS[0]
    sections = {"system": system}
    inputs = {"spin": _SPINS} if spin else {}
    with open_session(archive) as session:
        default = predict(session, _COORDS, _CELL, _ATYPES, **inputs)
        sections["default_state"] = energy_reference(default)
        if spin:
            magnetic = default["force_mag"][0]
            assert np.abs(magnetic[_ATYPES == 0]).max() > 1e-6
            assert np.abs(magnetic[_ATYPES == 1]).max() == 0.0
        if charge_conditioned:
            explicit = predict(
                session,
                _COORDS,
                _CELL,
                _ATYPES,
                charge_spin=_DEFAULT_CHG_SPIN,
                **inputs,
            )
            for key, value in default.items():
                np.testing.assert_allclose(
                    explicit[key],
                    value,
                    rtol=0,
                    atol=1e-5 * np.max(np.abs(value)),
                    equal_nan=False,
                )
        if charge_conditioned and not fixed:
            other = predict(
                session, _COORDS, _CELL, _ATYPES, charge_spin=_OTHER_CHG_SPIN, **inputs
            )
            assert abs((other["energy"] - default["energy"]).item()) > 1e-4
            sections["other_state"] = energy_reference(other)
    write_expected_ref(archive.with_suffix(".expected"), sections, __file__)


def main() -> None:
    from deepmd.deploy import (
        freeze,
    )
    from deepmd.tensors.device import (
        resolve_device,
    )

    device = resolve_device().type
    directory = model_dir(create=True)
    for family, n_blocks, conditioned in _CASES:
        compressed = family == "dpa4c"
        if compressed and n_blocks > 1 and device == "cpu":
            # Only the Kokkos halo tests use multi-block DPA4C.
            continue
        for spin in (False, True):
            stem = f"deeppot_{family}_canonical" + ("_spin" if spin else "")
            if compressed and n_blocks > 1:
                stem += "_multiblock"
            archive = directory / f"{stem}.pt2"
            model = _build_model(family, spin, n_blocks, conditioned)
            info = freeze(
                model,
                archive,
                compression="required" if compressed else "off",
                accept=require_domain,
            ).info
            assert not info.bounded_neighbors
            assert info.spin_scheme == ("native" if spin else None)
            assert bool(info.compression) == compressed
            assert all(entry.device == device for entry in info.entries)
            if conditioned and compressed:
                assert info.compression["charge_spin"] == (0, 1)
            _write_ref(archive, spin, conditioned, compressed)


if __name__ == "__main__":
    main()
