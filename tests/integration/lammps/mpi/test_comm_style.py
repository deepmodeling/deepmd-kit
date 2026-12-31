# SPDX-License-Identifier: LGPL-3.0-or-later
"""MPI communication style constraints for host and Kokkos pair styles."""

import re
from pathlib import (
    Path,
)

import pytest

from .. import (
    constants,
)
from ..launch import (
    kokkos_options,
    run_lmp,
)
from ..models import (
    MODEL_DIR,
)

pytestmark = pytest.mark.mpi


@pytest.mark.parametrize(
    ("style", "model_name"),
    [
        ("deepmd", "deeppot_dpa4_graph.pt2"),
        ("deepspin", "deeppot_dpa4_spin_graph.pt2"),
        ("dpa4spin", "deeppot_dpa4c_spin_lmp.pt2"),
    ],
)
@pytest.mark.parametrize("comm", ["brick", "tiled"])
def test_two_rank_graph_communication(
    tmp_path: Path, style: str, model_name: str, comm: str
) -> None:
    model = MODEL_DIR / model_name
    is_spin = style in ("deepspin", "dpa4spin")
    sparse = style == "dpa4spin"
    x = 16 if sparse else 6
    commands = [
        "units metal",
        f"comm_style {comm}",
        "processors 2 1 1",
        f"atom_style {'spin' if is_spin else 'atomic'}",
        "atom_modify map yes",
        # Leave the second rank without local or ghost atoms for the host spin check.
        f"region cell block 0 {64 if sparse else 13} 0 13 0 13 units box",
        "create_box 2 cell",
        f"create_atoms 1 single {x} 6 6 units box",
        f"create_atoms {2 if sparse else 1} single {x + 1} 6 6 units box",
        "mass * 12",
    ]
    if is_spin:
        commands.append("set atom * spin/atom 1.2 0 0 1")
    commands.extend(
        [
            f'pair_style {style} "{model}"',
            "pair_coeff * * Ni O" if style == "dpa4spin" else "pair_coeff * *",
            "run 0",
        ]
    )
    output = run_lmp(
        tmp_path,
        commands,
        ranks=2,
        diagnostic=None if comm == "brick" else "use comm_style brick",
        timeout=180,
    )
    if comm == "brick":
        assert "Loop time" in output
        if sparse:
            for label in ["Nlocal", "Nghost"]:
                assert re.search(rf"^{label}:.*\s0 min$", output, re.MULTILINE)


@pytest.mark.kokkos
@pytest.mark.parametrize("spin", [False, True], ids=["deepmd", "dpa4spin"])
@pytest.mark.parametrize(
    ("newton", "pair_reverse"),
    [(False, "host"), (True, "device")],
    ids=["newton_off_host_reverse", "newton_on_device_reverse"],
)
def test_single_block_kokkos_tiled(
    tmp_path: Path, spin: bool, newton: bool, pair_reverse: str
) -> None:
    import numpy as np
    import torch

    model = MODEL_DIR / (
        "deeppot_dpa4c_spin_lmp_kokkos.pt2" if spin else "deeppot_dpa4c_canonical.pt2"
    )
    snapshots = []
    for comm in ("brick", "tiled"):
        dump = tmp_path / f"{comm}.dump"
        devi = tmp_path / f"{comm}.devi"
        cv_cols = " ".join(f"c_cv[{k}]" for k in range(1, 10))
        commands = f"""units metal
comm_style {comm}
processors 2 1 1
atom_style {"spin" if spin else "atomic"}/kk
atom_modify map yes
region cell block 0 13 0 13 0 13 units box
create_box 2 cell
create_atoms 1 single 6 6 6 units box
create_atoms 2 single 7 6 6 units box
mass * 12
{"set atom 1 spin/atom 1.2 1 0 0" if spin else ""}
{"set atom 2 spin/atom 1.2 0 1 0" if spin else ""}
pair_style {"dpa4spin" if spin else "deepmd"}/kk "{model}" "{model}" out_file "{devi}" out_freq 1
pair_coeff * * {"Ni O" if spin else ""}
compute cv all centroid/stress/atom NULL pair
{"compute fm all property/atom fmx fmy fmz" if spin else ""}
dump d all custom 1 {dump} id fx fy fz {"c_fm[1] c_fm[2] c_fm[3]" if spin else ""} {cv_cols}
dump_modify d sort id format float %.17g
thermo_style custom step pe
thermo_modify format float %.17g
run 0
"""
        output = run_lmp(
            tmp_path,
            commands,
            ranks=2,
            kokkos=[
                *kokkos_options(min(torch.cuda.device_count(), 2), newton=newton),
                "comm/pair/reverse",
                pair_reverse,
            ],
            timeout=180,
        )
        lines = output.splitlines()
        line = next(
            i for i, text in enumerate(lines) if text.split() == ["Step", "PotEng"]
        )
        energy = float(lines[line + 1].split()[1])
        assert np.isfinite(energy), comm
        dump_lines = dump.read_text().splitlines()
        start = next(
            i for i, text in enumerate(dump_lines) if text.startswith("ITEM: ATOMS")
        )
        rows = np.array(
            [
                [float(x) for x in row.split()[1:]]
                for row in dump_lines[start + 1 : start + 3]
            ]
        )
        assert np.any(rows[:, :3]), comm
        if spin:
            assert np.any(rows[:, 3:6]), comm
        assert np.any(rows[:, -9:]), comm
        rows[:, -9:] /= constants.nktv2p
        devi_rows = np.loadtxt(devi, ndmin=2)
        assert devi_rows.shape == (1, 10 if spin else 7), (comm, devi_rows.shape)
        assert np.isfinite(devi_rows).all(), comm
        np.testing.assert_allclose(devi_rows[:, 1:], 0.0, rtol=0, atol=2e-7)
        snapshots.append(np.r_[energy, rows.ravel(), devi_rows.ravel()])
    np.testing.assert_allclose(snapshots[1], snapshots[0], rtol=5e-4, atol=2e-7)


@pytest.mark.kokkos
def test_multiblock_kokkos_rejects_tiled(tmp_path: Path) -> None:
    import torch

    model = MODEL_DIR / "deeppot_dpa4c_canonical_multiblock.pt2"
    commands = f"""units metal
comm_style tiled
processors 2 1 1
atom_style atomic/kk
atom_modify map yes
region cell block 0 13 0 13 0 13 units box
create_box 2 cell
create_atoms 1 single 6 6 6 units box
create_atoms 2 single 7 6 6 units box
mass * 12
pair_style deepmd/kk "{model}"
pair_coeff * *
run 0
"""
    run_lmp(
        tmp_path,
        commands,
        ranks=2,
        kokkos=kokkos_options(min(torch.cuda.device_count(), 2)),
        diagnostic="Kokkos brick communication",
        timeout=180,
    )
