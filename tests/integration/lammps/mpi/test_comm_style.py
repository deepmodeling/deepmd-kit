# SPDX-License-Identifier: LGPL-3.0-or-later
"""MPI communication style constraints for host and Kokkos pair styles."""

import re
from pathlib import (
    Path,
)

import numpy as np
import pytest

from tests.cases.data.paths import (
    REFERENCE,
)
from tests.integration.lammps.fixtures import (
    constants,
)
from tests.integration.lammps.fixtures.launch import (
    kokkos_devices,
    kokkos_options,
    read_force_dump,
    run_lmp,
    run_mpi,
)
from tests.integration.lammps.fixtures.models import (
    MODEL_DIR,
)

pytestmark = pytest.mark.mpi
_BRICK_REQUIRED = "DeePMD domain entries require comm_style brick."


@pytest.mark.cpu_ci
def test_first_atom_type(tmp_path: Path) -> None:
    """Preserve the C-first dimer through a row permutation and migration."""
    # The source order is C, N. The LAMMPS IDs are 3, 2 and ID 1 is excluded.
    # After migration the first domain has neither mapped atoms nor ghosts.
    model = MODEL_DIR / "trained.pt2"
    with np.load(REFERENCE / "pt_expt" / "trained.npz") as reference:
        force = reference["force"][0, ::-1]
        energy = reference["energy"][0, 0]
        virial = reference["virial"][0, 0]
    for ranks in (1, 2):
        output = run_lmp(
            tmp_path,
            [
                "units metal",
                "atom_modify sort 0 1",
                f"processors {ranks} 1 1",
                "region box block 0 48 0 48 0 48",
                "create_box 3 box",
                "create_atoms 1 single 10 12 12",
                "create_atoms 2 single 24.75 12 12",
                "create_atoms 3 single 23.5 12 12",
                "mass * 1",
                f'pair_style deepmd "{model}" first_atom_id 3',
                "pair_coeff * * NULL N C",
                "thermo_style custom step pe pxx",
                "thermo_modify format float %.17g",
                "run 0",
                "write_dump all custom first id fx fy fz modify sort id format float %.17g",
                "displace_atoms all move 12 0 0 units box",
                "reset_timestep 1",
                "run 0",
                "write_dump all custom second id fx fy fz modify sort id format float %.17g",
            ],
            ranks=ranks,
        )
        for name in ("first", "second"):
            result = read_force_dump(tmp_path / name, 3)
            np.testing.assert_array_equal(result[0], 0.0)
            np.testing.assert_allclose(result[1:], force, rtol=0, atol=1e-11)
        steps = re.findall(r"^\s*[01]\s+(\S+)\s+(\S+)\s*$", output, re.MULTILINE)
        assert len(steps) == 2
        for pe, pxx in steps:
            assert float(pe) == pytest.approx(energy, abs=1e-11)
            assert float(pxx) * 48**3 / constants.nktv2p == pytest.approx(
                virial, abs=1e-11
            )


@pytest.mark.cpu_ci
def test_rejected_hybrid_step() -> None:
    """All domains reject an invalid force before adding to the LJ forces."""
    run_mpi("rejected_step", 2, MODEL_DIR / "domain.pt2", timeout=120)


@pytest.mark.parametrize(
    "kokkos",
    [
        pytest.param(False, marks=pytest.mark.cpu_ci, id="host"),
        pytest.param(True, marks=pytest.mark.kokkos, id="cuda"),
    ],
)
def test_domain_migration(tmp_path: Path, kokkos: bool) -> None:
    """Two empty domains relay copies before and after a periodic crossing."""
    # Each directed edge contributes one quarter of the squared distance.
    # The three distances are 1, 2 and 3 Å. The SDK returns forces to the
    # owners, global virial replicas and additive energy shares.
    model = MODEL_DIR / ("domain_cuda.pt2" if kokkos else "domain.pt2")
    output = run_lmp(
        tmp_path,
        [
            "units metal",
            "processors 4 1 1",
            "newton off" if kokkos else "newton off on",
            "region box block 0 20 0 20 0 20",
            "create_box 2 box",
            "create_atoms 2 single 8.5 5 5",
            "create_atoms 1 single 9.5 5 5",
            "create_atoms 2 single 11.5 5 5",
            "mass * 1",
            f"pair_style deepmd {model}",
            "pair_coeff * * O H",
            "thermo_style custom step pe pxx",
            "thermo_modify format float %.17g",
            "run 0",
            "write_dump all custom first id fx fy fz modify sort id",
            "displace_atoms all move 9.5 0 0 units box",
            "reset_timestep 1",
            "run 0",
            "write_dump all custom second id fx fy fz modify sort id",
        ],
        ranks=4,
        kokkos=kokkos_options(2) if kokkos else None,
    )
    for name in ("first", "second"):
        force = read_force_dump(tmp_path / name, 3)
        assert force[:, 0] == pytest.approx([4.0, 1.0, -5.0])
        assert not force[:, 1:].any()
    steps = re.findall(r"^\s*[01]\s+(\S+)\s+(\S+)\s*$", output, re.MULTILINE)
    assert len(steps) == 2
    for energy, pressure in steps:
        assert float(energy) == pytest.approx(7.0)
        assert float(pressure) * 20**3 / constants.nktv2p == pytest.approx(-14.0)


@pytest.mark.parametrize(
    ("style", "model_name"),
    [
        ("deepmd", "deeppot_dpa4_graph.pt2"),
        ("deepspin", "deeppot_dpa_spin.pt2"),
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
        diagnostic=None if comm == "brick" else _BRICK_REQUIRED,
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
def test_single_block_kokkos_communication(
    tmp_path: Path, spin: bool, newton: bool, pair_reverse: str
) -> None:
    model = MODEL_DIR / (
        "deeppot_dpa4c_spin_lmp_kokkos.pt2" if spin else "deeppot_dpa4c_canonical.pt2"
    )
    snapshots = []
    for ranks, comm in ((1, "brick"), (2, "brick"), (2, "tiled")):
        dump = tmp_path / f"{comm}-{ranks}.dump"
        devi = tmp_path / f"{comm}-{ranks}.devi"
        cv_cols = " ".join(f"c_cv[{k}]" for k in range(1, 10))
        commands = f"""units metal
comm_style {comm}
processors {ranks} 1 1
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
            ranks=ranks,
            diagnostic=_BRICK_REQUIRED if comm == "tiled" else None,
            kokkos=[
                *kokkos_options(kokkos_devices(ranks), newton=newton),
                "comm/pair/reverse",
                pair_reverse,
            ],
            timeout=180,
        )
        if comm == "tiled":
            assert "Loop time" not in output
            continue
        lines = output.splitlines()
        line = next(
            i for i, text in enumerate(lines) if text.split() == ["Step", "PotEng"]
        )
        energy = float(lines[line + 1].split()[1])
        assert np.isfinite(energy), comm
        atoms = np.loadtxt(dump, skiprows=9, ndmin=2)
        assert atoms.shape == (2, 16 if spin else 13)
        np.testing.assert_array_equal(atoms[:, 0], [1, 2])
        rows = atoms[:, 1:]
        assert np.isfinite(rows).all()
        assert np.any(rows[:, :3]), comm
        if spin:
            assert np.any(rows[:, 3:6]), comm
        assert np.any(rows[:, -9:]), comm
        rows[:, -9:] /= constants.nktv2p
        devi_rows = np.loadtxt(devi, ndmin=2)
        assert devi_rows.shape == (1, 8 if spin else 5), (comm, devi_rows.shape)
        assert np.isfinite(devi_rows).all(), comm
        np.testing.assert_allclose(devi_rows[:, 1:], 0.0, rtol=0, atol=2e-7)
        snapshots.append(np.r_[energy, rows.ravel(), devi_rows.ravel()])
    np.testing.assert_allclose(snapshots[1], snapshots[0], rtol=5e-4, atol=2e-7)


@pytest.mark.kokkos
def test_multiblock_kokkos_rejects_tiled(tmp_path: Path) -> None:
    model = MODEL_DIR / "deeppot_dpa4c_canonical_multiblock.pt2"
    for comm in ("brick", "tiled"):
        commands = f"""units metal
comm_style {comm}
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
        output = run_lmp(
            tmp_path,
            commands,
            ranks=2,
            kokkos=kokkos_options(kokkos_devices(2)),
            diagnostic=_BRICK_REQUIRED if comm == "tiled" else None,
            timeout=180,
        )
        assert ("Loop time" in output) == (comm == "brick")
