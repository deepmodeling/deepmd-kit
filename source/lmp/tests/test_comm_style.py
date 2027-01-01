# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import re
import shutil
import subprocess
from pathlib import (
    Path,
)

import pytest


@pytest.mark.parametrize(
    ("style", "model_name"),
    [
        ("deepmd", "deeppot_dpa4_graph.pt2"),
        ("deepspin", "deeppot_dpa4_spin_graph.pt2"),
        ("dpa4spin", "deeppot_dpa4c_spin_lmp.pt2"),
    ],
)
@pytest.mark.parametrize("comm", ["brick", "tiled"])
def test_two_rank_graph_communication(tmp_path, style, model_name, comm):
    model = Path(__file__).resolve().parents[2] / "tests/infer" / model_name
    lmp = shutil.which("lmp")
    mpi = shutil.which("mpirun")
    if not (model.is_file() and lmp and mpi):
        if os.environ.get("DPA4SPIN_LMP_REQUIRED") == "1":
            pytest.fail(f"Missing fixture {model}, mpirun or LAMMPS")
        pytest.skip("requires the DPA4 graph fixtures, mpirun and LAMMPS")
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
    infile = tmp_path / "in.lammps"
    infile.write_text("\n".join(commands) + "\n")
    result = subprocess.run(
        [mpi, "-np", "2", lmp, "-in", str(infile)],
        cwd=tmp_path,
        env={
            **os.environ,
            "OMPI_ALLOW_RUN_AS_ROOT": "1",
            "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=180,
    )
    if comm == "brick":
        assert result.returncode == 0, result.stdout
        assert "Loop time" in result.stdout
        if sparse:
            for label in ["Nlocal", "Nghost"]:
                assert re.search(rf"^{label}:.*\s0 min$", result.stdout, re.MULTILINE)
    else:
        assert result.returncode != 0, result.stdout
        assert "use comm_style brick" in result.stdout


@pytest.mark.skipif(
    os.environ.get("DPA4SPIN_KOKKOS_REQUIRED") != "1",
    reason="requires the CUDA Kokkos plugin and spin fixture",
)
@pytest.mark.parametrize("spin", [False, True], ids=["deepmd", "dpa4spin"])
def test_single_block_kokkos_tiled(tmp_path, spin):
    import numpy as np
    import torch

    model = (
        Path(__file__).resolve().parents[2]
        / "tests/infer"
        / (
            "deeppot_dpa4c_spin_lmp_kokkos.pt2"
            if spin
            else "deeppot_dpa4c_canonical.pt2"
        )
    )
    snapshots = []
    for comm in ("brick", "tiled"):
        infile = tmp_path / f"{comm}.in"
        dump = tmp_path / f"{comm}.dump"
        infile.write_text(f"""units metal
comm_style {comm}
processors 2 1 1
atom_style {"spin" if spin else "atomic"}/kk
atom_modify map yes
region cell block 0 13 0 13 0 13 units box
create_box 2 cell
create_atoms 1 single 6 6 6 units box
create_atoms 2 single 7 6 6 units box
mass * 12
{"set atom * spin/atom 1.2 0 0 1" if spin else ""}
pair_style {"dpa4spin" if spin else "deepmd"}/kk "{model}"
pair_coeff * * {"Ni O" if spin else ""}
{"compute fm all property/atom fmx fmy fmz" if spin else ""}
dump d all custom 1 {dump} id fx fy fz {"c_fm[1] c_fm[2] c_fm[3]" if spin else ""}
dump_modify d sort id format float %.17g
thermo_style custom step pe
thermo_modify format float %.17g
run 0
""")
        result = subprocess.run(
            [
                os.environ.get("DPA4SPIN_KOKKOS_MPIEXEC", "mpirun"),
                "-np",
                "2",
                os.environ["DEEPMD_KOKKOS_LMP"],
                "-k",
                "on",
                "g",
                str(min(torch.cuda.device_count(), 2)),
                "-sf",
                "kk",
                "-pk",
                "kokkos",
                "newton",
                "off",
                "neigh",
                "full",
                "comm",
                "host",
                "gpu/aware",
                "off",
                "-in",
                str(infile),
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        lines = result.stdout.splitlines()
        line = next(
            i for i, text in enumerate(lines) if text.split() == ["Step", "PotEng"]
        )
        energy = float(lines[line + 1].split()[1])
        atoms = np.loadtxt(dump, skiprows=9)
        np.testing.assert_array_equal(atoms[:, 0], [1, 2])
        snapshots.append(np.r_[energy, atoms[:, 1:].ravel()])
    np.testing.assert_allclose(snapshots[1], snapshots[0], rtol=5e-4, atol=2e-7)
