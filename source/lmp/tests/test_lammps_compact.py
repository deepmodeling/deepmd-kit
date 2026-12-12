# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for cutoff-based compact ``pair_style deepmd`` evaluation."""

import os
import shutil
import subprocess as sp
from pathlib import (
    Path,
)

import numpy as np
import pytest
from lammps import (
    PyLammps,
)
from lammps_test_utils import (
    require_backend,
)
from model_convert import (
    ensure_converted_pb,
)

pbtxt_file = Path(__file__).parents[2] / "tests" / "infer" / "deeppot.pbtxt"
pbtxt_file2 = Path(__file__).parents[2] / "tests" / "infer" / "deeppot-1.pbtxt"
fparam_pbtxt_file = (
    Path(__file__).parents[2] / "tests" / "infer" / "fparam_aparam.pbtxt"
)


def setup_module() -> None:
    require_backend("ENABLE_TENSORFLOW", "TensorFlow")


@pytest.fixture(scope="module")
def compact_models(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Convert the two standard energy models used by the LAMMPS tests."""
    model_dir = tmp_path_factory.mktemp("lammps_compact")
    model = model_dir / "graph.pb"
    model2 = model_dir / "graph2.pb"
    ensure_converted_pb(pbtxt_file, model)
    ensure_converted_pb(pbtxt_file2, model2)
    return model, model2


@pytest.fixture(scope="module")
def compact_fparam_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Convert the frame-parameter model used for cache-switch coverage."""
    model_dir = tmp_path_factory.mktemp("lammps_compact_fparam")
    model = model_dir / "fparam.pb"
    ensure_converted_pb(fparam_pbtxt_file, model)
    return model


def _make_system(
    models: tuple[Path, ...],
    *,
    with_inactive_molecule: bool,
    compact: bool,
    triclinic: bool,
    deviation_file: Path | None = None,
    relative: float | None = None,
    include_molecule: bool = True,
    interleave: bool = False,
    with_molecule_tail: bool = True,
) -> PyLammps:
    """Build a core, one selected molecule, and an optional distant molecule.

    Atom 2 is across the periodic x boundary from the core. Atom 3 belongs to
    the same molecule but lies outside both the environment and model cutoffs;
    retaining its nonzero atomic bias verifies whole-molecule promotion.
    """
    # At y=z=5, the triclinic tilt shifts the x origin by 19/30.  Apply that
    # shift to the boundary-crossing pair so both points remain inside the
    # tilted prism while preserving their one-angstrom minimum-image distance.
    boundary_shift = 19.0 / 30.0 if triclinic else 0.0
    atom_rows = [
        (1, 0.5 + boundary_shift, 5.0, 5.0, 1),
        (2, 29.5 + boundary_shift, 5.0, 5.0, 10),
    ]
    if with_molecule_tail:
        atom_rows.append((1, 20.0, 10.0, 5.0, 10))
    if with_inactive_molecule:
        atom_rows.extend(
            [
                (2, 12.0, 20.0, 5.0, 20),
                (1, 13.0, 20.0, 5.0, 20),
            ]
        )

    if interleave:
        atom_rows = [
            atom_rows[3],
            atom_rows[0],
            atom_rows[4],
            atom_rows[1],
            atom_rows[2],
        ]

    lammps = PyLammps()
    if plugin := os.environ.get("DEEPMD_TEST_PLUGIN"):
        lammps.lmp.command(f"plugin load {plugin}")
    lammps.units("metal")
    lammps.boundary("p p p")
    lammps.atom_style("molecular")
    lammps.atom_modify("map array")
    if interleave:
        # Preserve the deliberately interleaved owned-atom indices.
        lammps.atom_modify("sort 0 0.0")
    if triclinic:
        lammps.region("box prism 0 30 0 30 0 30 3 1 2 units box")
    else:
        lammps.region("box block 0 30 0 30 0 30 units box")
    lammps.create_box("2 box")
    for atom_type, x, y, z, _ in atom_rows:
        lammps.create_atoms(f"{atom_type} single {x} {y} {z} units box")
    for atom_id, (_, _, _, _, molecule_id) in enumerate(atom_rows, start=1):
        lammps.set(f"atom {atom_id} mol {molecule_id}")
    assert lammps.lmp.get_natoms() == len(atom_rows)
    lammps.group(f"qm id {2 if interleave else 1}")
    lammps.mass("1 16")
    lammps.mass("2 2")
    lammps.neighbor("2.0 bin")
    lammps.neigh_modify("every 10 delay 0 check no")

    style = "deepmd " + " ".join(str(model.resolve()) for model in models)
    if deviation_file is not None:
        style += f" out_file {deviation_file.resolve()} out_freq 1 atomic"
        if relative is not None:
            style += f" relative {relative:g}"
    if compact:
        style += " center_group qm environment_cutoff 1.5 include_molecule "
        style += "yes" if include_molecule else "no"
    lammps.pair_style(style)
    lammps.pair_coeff("* *")
    lammps.compute("peatom all pe/atom pair")
    lammps.variable("peatom atom c_peatom")
    lammps.run(0)
    return lammps


def _pressure_tensor(lammps: PyLammps) -> np.ndarray:
    """Return global pressure and its six symmetric virial-derived components."""
    return np.array(
        [
            float(lammps.eval(name))
            for name in ("press", "pxx", "pyy", "pzz", "pxy", "pxz", "pyz")
        ],
        dtype=np.float64,
    )


def _snapshot(lammps: PyLammps, natoms: int) -> tuple[float, np.ndarray, np.ndarray]:
    """Return energy, force, and atomic energy ordered by global atom ID."""
    atom_ids = np.array(
        lammps.lmp.numpy.extract_atom("id")[:natoms], dtype=np.int64, copy=True
    )
    order = np.argsort(atom_ids)
    force = np.array(
        lammps.lmp.numpy.extract_atom("f")[:natoms], dtype=np.float64, copy=True
    )[order]
    atom_energy = np.asarray(lammps.variables["peatom"].value, dtype=np.float64)[order]
    return float(lammps.eval("pe")), force, atom_energy


def _run_compact_mpi_scenario(
    model: Path, tmp_path: Path, scenario: str, nprocs: int
) -> tuple[float, np.ndarray, np.ndarray]:
    """Run a compact selection scenario through the MPI LAMMPS executable."""
    mpirun = shutil.which("mpirun")
    lmp = shutil.which("lmp")
    if mpirun is None or lmp is None:
        pytest.skip("MPI compact tests require mpirun and the lmp executable")

    if scenario == "cross_domain_molecule":
        # The cutoff hit crosses the x-domain boundary, while atom 3 verifies
        # that the complete molecule is selected on the remote rank.
        atom_rows = [
            (1, 14.5, 5.0, 5.0, 1),
            (2, 15.5, 5.0, 5.0, 10),
            (1, 25.0, 5.0, 5.0, 10),
            (2, 2.0, 20.0, 5.0, 20),
            (1, 3.0, 20.0, 5.0, 20),
        ]
    elif scenario == "empty_selected_rank":
        # With a 2x1x1 processor grid, all selected atoms are owned by rank 0;
        # rank 1 must still participate in the backend call and reductions.
        atom_rows = [
            (1, 2.0, 5.0, 5.0, 1),
            (2, 3.0, 5.0, 5.0, 10),
            (1, 4.0, 5.0, 5.0, 10),
            (2, 22.0, 20.0, 5.0, 20),
            (1, 23.0, 20.0, 5.0, 20),
        ]
    else:
        raise ValueError(f"unknown compact MPI scenario: {scenario}")

    run_dir = tmp_path / f"{scenario}_{nprocs}"
    run_dir.mkdir()
    input_file = run_dir / "in.compact"
    energy_file = run_dir / "energy.out"
    pressure_file = run_dir / "pressure.out"
    force_file = run_dir / "forces.dump"
    commands = []
    if plugin := os.environ.get("DEEPMD_TEST_PLUGIN"):
        commands.append(f"plugin load {Path(plugin).resolve()}")
    commands.extend(
        [
            "units metal",
            f"processors {nprocs} 1 1",
            "boundary p p p",
            "atom_style molecular",
            "atom_modify map array",
            "region box block 0 30 0 30 0 30 units box",
            "create_box 2 box",
        ]
    )
    for atom_type, x, y, z, _ in atom_rows:
        commands.append(f"create_atoms {atom_type} single {x} {y} {z} units box")
    for atom_id, (_, _, _, _, molecule_id) in enumerate(atom_rows, start=1):
        commands.append(f"set atom {atom_id} mol {molecule_id}")
    commands.extend(
        [
            "group qm id 1",
            "mass 1 16",
            "mass 2 2",
            "neighbor 2.0 bin",
            "neigh_modify every 10 delay 0 check no",
            f"pair_style deepmd {model.resolve()} center_group qm "
            "environment_cutoff 1.5 include_molecule yes",
            "pair_coeff * *",
            "run 0",
            "variable compact_energy equal pe",
            "variable compact_press equal press",
            "variable compact_pxx equal pxx",
            "variable compact_pyy equal pyy",
            "variable compact_pzz equal pzz",
            "variable compact_pxy equal pxy",
            "variable compact_pxz equal pxz",
            "variable compact_pyz equal pyz",
            f'print "${{compact_energy}}" file {energy_file} screen no',
            'print "${compact_press} ${compact_pxx} ${compact_pyy} ${compact_pzz} '
            '${compact_pxy} ${compact_pxz} ${compact_pyz}" '
            f"file {pressure_file} screen no",
            f"write_dump all custom {force_file} id fx fy fz modify sort id",
        ]
    )
    input_file.write_text("\n".join(commands) + "\n")

    result = sp.run(
        [mpirun, "-n", str(nprocs), lmp, "-in", str(input_file)],
        cwd=run_dir,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    energy = float(energy_file.read_text().strip())
    pressure = np.fromstring(
        pressure_file.read_text().strip(), sep=" ", dtype=np.float64
    )
    assert pressure.shape == (7,)
    force_rows = np.loadtxt(force_file, skiprows=9, ndmin=2)
    assert force_rows[:, 0].astype(np.int64).tolist() == list(
        range(1, len(atom_rows) + 1)
    )
    return energy, force_rows[:, 1:], pressure


def _make_selection_transition_system(
    model: Path, environment_x: float, *, move_environment: bool
) -> PyLammps:
    """Create a two-atom system for selection cache-invalidation coverage."""
    lammps = PyLammps()
    if plugin := os.environ.get("DEEPMD_TEST_PLUGIN"):
        lammps.lmp.command(f"plugin load {plugin}")
    lammps.lmp.commands_list(
        [
            "units metal",
            "boundary p p p",
            "atom_style molecular",
            "atom_modify map array",
            "region box block 0 20 0 20 0 20 units box",
            "create_box 2 box",
            "create_atoms 1 single 5 5 5 units box",
            f"create_atoms 2 single {environment_x} 5 5 units box",
            "set atom 1 mol 1",
            "set atom 2 mol 10",
            "group qm id 1",
            "group environment id 2",
            "mass 1 16",
            "mass 2 2",
            "neighbor 2.0 bin",
            "neigh_modify every 10 delay 0 check no",
            f"pair_style deepmd {model.resolve()} center_group qm "
            "environment_cutoff 1.5 include_molecule yes",
            "pair_coeff * *",
            "compute peatom all pe/atom pair",
            "variable peatom atom c_peatom",
        ]
    )
    if move_environment:
        lammps.lmp.commands_list(
            [
                "timestep 1.0",
                "fix mover environment move linear -1.0 0.0 0.0 units box",
                "run 1",
            ]
        )
    else:
        lammps.run(0)
    return lammps


def _make_fparam_cache_system(model: Path) -> PyLammps:
    """Create a compact system that also evaluates generic fparam energies."""
    lammps = PyLammps()
    if plugin := os.environ.get("DEEPMD_TEST_PLUGIN"):
        lammps.lmp.command(f"plugin load {plugin}")
    lammps.lmp.commands_list(
        [
            "units metal",
            "boundary p p p",
            "atom_style atomic",
            "atom_modify map array",
            "region box block 0 20 0 20 0 20 units box",
            "create_box 1 box",
            "create_atoms 1 single 5 5 5 units box",
            "create_atoms 1 single 6 5 5 units box",
            "create_atoms 1 single 15 15 15 units box",
            "group qm id 1",
            "mass 1 16",
            "neighbor 2.0 bin",
            "neigh_modify every 10 delay 0 check no",
            "variable fp equal 0.25852028",
            f"pair_style deepmd {model.resolve()} fparam 0.25852028 "
            "aparam 0.25852028 center_group qm environment_cutoff 1.5 "
            "include_molecule no",
            "pair_coeff * *",
            "compute dedn all deepmd/fparam/dedn v_fp",
            "run 0",
        ]
    )
    return lammps


def _make_special_bond_system(model: Path, *, compact: bool) -> PyLammps:
    """Create a bonded center/environment pair excluded from its neighbor list."""
    lammps = PyLammps()
    if plugin := os.environ.get("DEEPMD_TEST_PLUGIN"):
        lammps.lmp.command(f"plugin load {plugin}")
    style = f"deepmd {model.resolve()}"
    if compact:
        style += " center_group qm environment_cutoff 1.5 include_molecule no"
    lammps.lmp.commands_list(
        [
            "units metal",
            "boundary p p p",
            "atom_style molecular",
            "atom_modify map array",
            "region box block 0 20 0 20 0 20 units box",
            "create_box 2 box bond/types 1 extra/bond/per/atom 1 extra/special/per/atom 1",
            "create_atoms 1 single 5 5 5 units box",
            "create_atoms 2 single 6 5 5 units box",
            "set atom 1 mol 1",
            "set atom 2 mol 2",
            "group qm id 1",
            "mass 1 16",
            "mass 2 2",
            "bond_style zero",
            "bond_coeff 1",
            "create_bonds single/bond 1 1 2",
            "special_bonds lj 0 0 0 coul 0 0 0",
            "neighbor 2.0 bin",
            f"pair_style {style}",
            "pair_coeff * *",
            "compute peatom all pe/atom pair",
            "variable peatom atom c_peatom",
            "run 0",
        ]
    )
    return lammps


@pytest.mark.parametrize("triclinic", [False, True])
def test_compact_matches_explicit_selected_subsystem(
    compact_models: tuple[Path, Path], triclinic: bool
) -> None:
    """Compact evaluation preserves whole molecules and scatters zero outputs."""
    model, _ = compact_models
    compact_lmp = _make_system(
        (model,),
        with_inactive_molecule=True,
        compact=True,
        triclinic=triclinic,
    )
    reference_lmp = _make_system(
        (model,),
        with_inactive_molecule=False,
        compact=False,
        triclinic=triclinic,
    )
    try:
        compact_energy, compact_force, compact_atom_energy = _snapshot(compact_lmp, 5)
        reference_energy, reference_force, reference_atom_energy = _snapshot(
            reference_lmp, 3
        )
        assert compact_energy == pytest.approx(reference_energy)
        assert _pressure_tensor(compact_lmp) == pytest.approx(
            _pressure_tensor(reference_lmp)
        )
        assert compact_force[:3] == pytest.approx(reference_force)
        assert compact_atom_energy[:3] == pytest.approx(reference_atom_energy)
        assert compact_force[3:] == pytest.approx(0.0)
        assert compact_atom_energy[3:] == pytest.approx(0.0)
        # Atom 3 is outside the cutoff, so its nonzero atomic bias can enter
        # only through whole-molecule promotion from atom 2.
        assert abs(compact_atom_energy[2]) > 1.0
    finally:
        compact_lmp.close()
        reference_lmp.close()


@pytest.mark.parametrize("interleave", [False, True])
def test_compact_packing_matches_generic_backend_selection(
    compact_models: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, interleave: bool
) -> None:
    """LAMMPS-side packing matches the generic type-minus-one fallback."""
    model, _ = compact_models
    monkeypatch.delenv("DP_LAMMPS_DISABLE_COMPACT_PACKING", raising=False)
    packed_lmp = _make_system(
        (model,),
        with_inactive_molecule=True,
        compact=True,
        triclinic=True,
        interleave=interleave,
    )
    monkeypatch.setenv("DP_LAMMPS_DISABLE_COMPACT_PACKING", "1")
    generic_lmp = _make_system(
        (model,),
        with_inactive_molecule=True,
        compact=True,
        triclinic=True,
        interleave=interleave,
    )
    try:
        assert packed_lmp.lmp.extract_pair("compact_packing") == 1.0
        assert generic_lmp.lmp.extract_pair("compact_packing") == 0.0
        packed = _snapshot(packed_lmp, 5)
        generic = _snapshot(generic_lmp, 5)
        assert packed[0] == pytest.approx(generic[0])
        assert _pressure_tensor(packed_lmp) == pytest.approx(
            _pressure_tensor(generic_lmp)
        )
        assert packed[1] == pytest.approx(generic[1])
        assert packed[2] == pytest.approx(generic[2])
        if interleave:
            atom_ids = np.array(packed_lmp.lmp.numpy.extract_atom("id")[:5])
            selected_positions = np.flatnonzero(np.isin(atom_ids, [2, 4, 5]))
            assert not np.array_equal(selected_positions, np.arange(3))
            assert packed[2][[0, 2]] == pytest.approx(0.0)
            reference_lmp = _make_system(
                (model,),
                with_inactive_molecule=False,
                compact=False,
                triclinic=True,
            )
            try:
                reference = _snapshot(reference_lmp, 3)
                assert packed[0] == pytest.approx(reference[0])
                assert _pressure_tensor(packed_lmp) == pytest.approx(
                    _pressure_tensor(reference_lmp)
                )
                assert packed[1][[1, 3, 4]] == pytest.approx(reference[1])
                assert packed[2][[1, 3, 4]] == pytest.approx(reference[2])
            finally:
                reference_lmp.close()
    finally:
        packed_lmp.close()
        generic_lmp.close()


def test_compact_no_molecule_promotion(
    compact_models: tuple[Path, Path],
) -> None:
    """The no mode must omit the distant member of a selected molecule."""
    model, _ = compact_models
    compact_lmp = _make_system(
        (model,),
        with_inactive_molecule=True,
        compact=True,
        triclinic=False,
        include_molecule=False,
    )
    reference_lmp = _make_system(
        (model,),
        with_inactive_molecule=False,
        compact=False,
        triclinic=False,
        with_molecule_tail=False,
    )
    try:
        compact = _snapshot(compact_lmp, 5)
        reference = _snapshot(reference_lmp, 2)
        assert compact[0] == pytest.approx(reference[0])
        assert compact[1][:2] == pytest.approx(reference[1])
        assert compact[2][:2] == pytest.approx(reference[2])
        assert compact[1][2:] == pytest.approx(0.0)
        assert compact[2][2:] == pytest.approx(0.0)
    finally:
        compact_lmp.close()
        reference_lmp.close()


def test_compact_environment_cutoff_is_strict(
    compact_models: tuple[Path, Path],
) -> None:
    """Exclude the exact boundary and the annulus inside the model cutoff."""
    model, _ = compact_models
    systems = []
    try:
        for compact in (True, False):
            lammps = PyLammps()
            systems.append(lammps)
            if plugin := os.environ.get("DEEPMD_TEST_PLUGIN"):
                lammps.lmp.command(f"plugin load {plugin}")
            lammps.lmp.commands_list(
                [
                    "units metal",
                    "boundary p p p",
                    "atom_style atomic",
                    "atom_modify map array",
                    "region box block 0 20 0 20 0 20 units box",
                    "create_box 2 box",
                    "create_atoms 1 single 5 5 5 units box",
                    "create_atoms 2 single 6.4 5 5 units box",
                    "group qm id 1",
                    "mass 1 16",
                    "mass 2 2",
                ]
            )
            if compact:
                lammps.create_atoms("1 single 6.5 5 5 units box")
                lammps.create_atoms("2 single 8 5 5 units box")
            style = f"deepmd {model.resolve()}"
            if compact:
                style += " center_group qm environment_cutoff 1.5 include_molecule no"
            lammps.lmp.commands_list(
                [
                    f"pair_style {style}",
                    "pair_coeff * *",
                    "compute peatom all pe/atom pair",
                    "variable peatom atom c_peatom",
                    "run 0",
                ]
            )
        compact = _snapshot(systems[0], 4)
        reference = _snapshot(systems[1], 2)
        assert compact[0] == pytest.approx(reference[0])
        assert compact[1][:2] == pytest.approx(reference[1])
        assert compact[2][:2] == pytest.approx(reference[2])
        assert compact[1][2:] == pytest.approx(0.0)
        assert compact[2][2:] == pytest.approx(0.0)
    finally:
        for lammps in systems:
            lammps.close()


@pytest.mark.parametrize("hybrid", [False, True])
def test_deepmd_pppm_cutoff_compatibility(
    compact_models: tuple[Path, Path], hybrid: bool
) -> None:
    """Keep standalone PPPM working without imposing its cutoff on hybrids."""
    model, _ = compact_models
    lammps = PyLammps()
    try:
        if plugin := os.environ.get("DEEPMD_TEST_PLUGIN"):
            lammps.lmp.command(f"plugin load {plugin}")
        lammps.lmp.commands_list(
            [
                "units metal",
                "boundary p p p",
                "atom_style charge",
                "region box block 0 20 0 20 0 20 units box",
                "create_box 2 box",
                "create_atoms 1 single 5 5 5 units box",
                "create_atoms 2 single 6 5 5 units box",
                "set atom 1 charge 1.0",
                "set atom 2 charge -1.0",
                "mass 1 16",
                "mass 2 2",
            ]
        )
        if hybrid:
            lammps.pair_style(f"hybrid/overlay deepmd {model.resolve()} coul/long 9.0")
            lammps.pair_coeff("* * deepmd")
            lammps.pair_coeff("* * coul/long")
        else:
            lammps.pair_style(f"deepmd {model.resolve()}")
            lammps.pair_coeff("* *")
        lammps.kspace_style("pppm 1.0e-5")
        lammps.run(0)
        assert np.isfinite(lammps.eval("pe"))
        assert lammps.lmp.extract_pair("cut_coul") == pytest.approx(
            9.0 if hybrid else 6.0
        )
    finally:
        lammps.close()


@pytest.mark.parametrize(
    ("relative", "with_molecule_tail"),
    [
        (None, True),
        (0.0, False),
    ],
)
def test_compact_model_deviation_uses_selected_atoms_only(
    compact_models: tuple[Path, Path],
    tmp_path: Path,
    relative: float | None,
    with_molecule_tail: bool,
) -> None:
    """Deviation summaries use the compact count while excluded atoms stay zero.

    With ``atomic relative 0`` and nonzero selected forces, excluded atoms must
    stay at zero rather than normalizing ``0 / (0 + 0)`` into NaN.
    """
    compact_output = tmp_path / "compact_devi.out"
    reference_output = tmp_path / "reference_devi.out"
    compact_lmp = _make_system(
        compact_models,
        with_inactive_molecule=True,
        compact=True,
        triclinic=False,
        deviation_file=compact_output,
        relative=relative,
        with_molecule_tail=with_molecule_tail,
    )
    reference_lmp = _make_system(
        compact_models,
        with_inactive_molecule=False,
        compact=False,
        triclinic=False,
        deviation_file=reference_output,
        relative=relative,
        with_molecule_tail=with_molecule_tail,
    )
    try:
        n_selected = 3 if with_molecule_tail else 2
        assert _pressure_tensor(compact_lmp) == pytest.approx(
            _pressure_tensor(reference_lmp)
        )
        if relative is not None:
            # Every selected atom must have a nonzero force so ``relative 0``
            # yields finite reference deviations while excluded atoms verify
            # skipping unselected rows instead of dividing 0 / (0 + 0).
            _, compact_force, _ = _snapshot(compact_lmp, n_selected + 2)
            _, reference_force, _ = _snapshot(reference_lmp, n_selected)
            assert np.all(np.linalg.norm(reference_force, axis=1) > 0.0)
            assert np.all(np.linalg.norm(compact_force[:n_selected], axis=1) > 0.0)
            assert compact_force[n_selected:] == pytest.approx(0.0)
        compact_deviation = np.loadtxt(compact_output, ndmin=1)
        reference_deviation = np.loadtxt(reference_output, ndmin=1)
        assert np.all(np.isfinite(compact_deviation))
        assert np.all(np.isfinite(reference_deviation))
        assert compact_deviation[:7] == pytest.approx(reference_deviation[:7])
        assert compact_deviation[7 : 7 + n_selected] == pytest.approx(
            reference_deviation[7:]
        )
        assert compact_deviation[7 + n_selected :] == pytest.approx(0.0)
    finally:
        compact_lmp.close()
        reference_lmp.close()


@pytest.mark.parametrize("disable_packing", [False, True])
def test_compact_centroid_stress_matches_explicit_subsystem(
    compact_models: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    disable_packing: bool,
) -> None:
    """Per-atom 9-component centroid stress matches active atoms and zeroes inactive ones."""
    model, _ = compact_models
    if disable_packing:
        monkeypatch.setenv("DP_LAMMPS_DISABLE_COMPACT_PACKING", "1")
    else:
        monkeypatch.delenv("DP_LAMMPS_DISABLE_COMPACT_PACKING", raising=False)
    compact_lmp = _make_system(
        (model,),
        with_inactive_molecule=True,
        compact=True,
        triclinic=True,
    )
    reference_lmp = _make_system(
        (model,),
        with_inactive_molecule=False,
        compact=False,
        triclinic=True,
    )
    try:
        for lammps in (compact_lmp, reference_lmp):
            lammps.compute("cstress all centroid/stress/atom NULL virial")
            lammps.run(0)
        compact_ids = np.array(
            compact_lmp.lmp.numpy.extract_atom("id")[:5], dtype=np.int64, copy=True
        )
        reference_ids = np.array(
            reference_lmp.lmp.numpy.extract_atom("id")[:3], dtype=np.int64, copy=True
        )
        compact_stress = np.array(
            compact_lmp.lmp.numpy.extract_compute("cstress", 1, 2)[:5],
            dtype=np.float64,
            copy=True,
        )[np.argsort(compact_ids)]
        reference_stress = np.array(
            reference_lmp.lmp.numpy.extract_compute("cstress", 1, 2)[:3],
            dtype=np.float64,
            copy=True,
        )[np.argsort(reference_ids)]
        assert compact_stress[:3] == pytest.approx(reference_stress)
        assert compact_stress[3:] == pytest.approx(0.0)
        assert _pressure_tensor(compact_lmp) == pytest.approx(
            _pressure_tensor(reference_lmp)
        )
    finally:
        compact_lmp.close()
        reference_lmp.close()


@pytest.mark.parametrize("disable_packing", [False, True])
@pytest.mark.parametrize("out_freq", [1, 2])
def test_compact_model_deviation_clears_atom_leaving_selection(
    compact_models: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    disable_packing: bool,
    out_freq: int,
) -> None:
    """An atom leaving selection before a later deviation step must keep zero force and deviation."""
    if disable_packing:
        monkeypatch.setenv("DP_LAMMPS_DISABLE_COMPACT_PACKING", "1")
    else:
        monkeypatch.delenv("DP_LAMMPS_DISABLE_COMPACT_PACKING", raising=False)

    compact_out = tmp_path / f"compact_leave_{int(disable_packing)}_{out_freq}.out"
    reference_out = tmp_path / f"reference_leave_{int(disable_packing)}_{out_freq}.out"

    compact_lmp = PyLammps()
    reference_lmp = PyLammps()
    try:
        for lammps in (compact_lmp, reference_lmp):
            if plugin := os.environ.get("DEEPMD_TEST_PLUGIN"):
                lammps.lmp.command(f"plugin load {plugin}")
            lammps.lmp.commands_list(
                [
                    "units metal",
                    "boundary p p p",
                    "atom_style molecular",
                    "atom_modify map array",
                    "region box block 0 20 0 20 0 20 units box",
                    "create_box 2 box",
                    "create_atoms 1 single 5 5 5 units box",
                ]
            )
        # Atom 2 starts inside environment_cutoff=1.5 at step 0, then moves out
        # on step 1 without triggering a LAMMPS neighbor rebuild.
        compact_lmp.lmp.commands_list(
            [
                "create_atoms 2 single 6.0 5 5 units box",
                "set atom 1 mol 1",
                "set atom 2 mol 10",
                "group qm id 1",
                "group environment id 2",
                "mass 1 16",
                "mass 2 2",
                "neighbor 2.0 bin",
                "neigh_modify every 10 delay 0 check no",
                "pair_style deepmd "
                + " ".join(str(model.resolve()) for model in compact_models)
                + f" out_file {compact_out.resolve()} out_freq {out_freq} atomic"
                " center_group qm environment_cutoff 1.5 include_molecule yes",
                "pair_coeff * *",
                "compute peatom all pe/atom pair",
                "variable peatom atom c_peatom",
                "compute vpress all pressure NULL virial",
                "timestep 1.0",
                "fix mover environment move linear 1.0 0.0 0.0 units box",
                f"run {out_freq}",
            ]
        )
        reference_lmp.lmp.commands_list(
            [
                "set atom 1 mol 1",
                "mass 1 16",
                "mass 2 2",
                "neighbor 2.0 bin",
                "neigh_modify every 10 delay 0 check no",
                "pair_style deepmd "
                + " ".join(str(model.resolve()) for model in compact_models)
                + f" out_file {reference_out.resolve()} out_freq 1 atomic",
                "pair_coeff * *",
                "compute peatom all pe/atom pair",
                "variable peatom atom c_peatom",
                "compute vpress all pressure NULL virial",
                "run 0",
            ]
        )

        compact = _snapshot(compact_lmp, 2)
        reference = _snapshot(reference_lmp, 1)
        assert compact[0] == pytest.approx(reference[0])
        assert compact[1][0] == pytest.approx(reference[1][0])
        assert compact[1][1] == pytest.approx(0.0)
        assert compact[2][0] == pytest.approx(reference[2][0])
        assert compact[2][1] == pytest.approx(0.0)
        compact_vpress = np.array(
            [float(compact_lmp.eval("c_vpress"))]
            + [float(compact_lmp.eval(f"c_vpress[{i}]")) for i in range(1, 7)],
            dtype=np.float64,
        )
        reference_vpress = np.array(
            [float(reference_lmp.eval("c_vpress"))]
            + [float(reference_lmp.eval(f"c_vpress[{i}]")) for i in range(1, 7)],
            dtype=np.float64,
        )
        assert compact_vpress == pytest.approx(reference_vpress)

        compact_rows = np.loadtxt(compact_out, ndmin=2)
        reference_row = np.loadtxt(reference_out, ndmin=1)
        assert compact_rows.shape[0] == 2
        # Step 0 selected both atoms, so atom 2 initially had nonzero deviation.
        assert compact_rows[0, 8] > 0.0
        # On the later deviation step after leaving selection, atom 2 must have
        # zero atomic deviation and summary statistics match the 1-atom reference.
        assert compact_rows[-1, 1:7] == pytest.approx(reference_row[1:7])
        assert compact_rows[-1, 7] == pytest.approx(reference_row[7])
        assert compact_rows[-1, 8] == pytest.approx(0.0)
    finally:
        compact_lmp.close()
        reference_lmp.close()


def test_compact_selection_change_rebuilds_backend_cache(
    compact_models: tuple[Path, Path],
) -> None:
    """An atom may enter the compact set between LAMMPS neighbor rebuilds."""
    model, _ = compact_models
    moving_lmp = _make_selection_transition_system(model, 7.2, move_environment=True)
    reference_lmp = _make_selection_transition_system(
        model, 6.2, move_environment=False
    )
    try:
        moving = _snapshot(moving_lmp, 2)
        reference = _snapshot(reference_lmp, 2)
        assert moving[0] == pytest.approx(reference[0])
        assert moving[1] == pytest.approx(reference[1])
        assert moving[2] == pytest.approx(reference[2])
    finally:
        moving_lmp.close()
        reference_lmp.close()


def test_auxiliary_fparam_evaluation_invalidates_packed_backend_cache(
    compact_fparam_model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Packed and generic calls must not reuse each other's atom indexing."""
    monkeypatch.delenv("DP_LAMMPS_DISABLE_COMPACT_PACKING", raising=False)
    packed_lmp = _make_fparam_cache_system(compact_fparam_model)
    monkeypatch.setenv("DP_LAMMPS_DISABLE_COMPACT_PACKING", "1")
    generic_lmp = _make_fparam_cache_system(compact_fparam_model)
    try:
        assert packed_lmp.lmp.extract_pair("compact_packing") == 1.0
        assert generic_lmp.lmp.extract_pair("compact_packing") == 0.0
        results = []
        for lammps in (packed_lmp, generic_lmp):
            lammps.run(1)
            dedn = float(lammps.eval("c_dedn"))
            # This force evaluation switches the packed instance back from the
            # generic auxiliary representation without a neighbor rebuild.
            lammps.run(1)
            force = np.array(
                lammps.lmp.numpy.extract_atom("f")[:3], dtype=np.float64, copy=True
            )
            results.append((dedn, float(lammps.eval("pe")), force))

        assert results[0][0] == pytest.approx(results[1][0])
        assert results[0][1] == pytest.approx(results[1][1])
        assert results[0][2] == pytest.approx(results[1][2])
    finally:
        packed_lmp.close()
        generic_lmp.close()


def test_compact_selection_recovers_special_bonds_excluded_from_neighbor_list(
    compact_models: tuple[Path, Path],
) -> None:
    """Selection remains independent of zero-valued special_bonds factors."""
    model, _ = compact_models
    compact_lmp = _make_special_bond_system(model, compact=True)
    reference_lmp = _make_special_bond_system(model, compact=False)
    try:
        compact = _snapshot(compact_lmp, 2)
        reference = _snapshot(reference_lmp, 2)
        assert compact[0] == pytest.approx(reference[0])
        assert compact[1] == pytest.approx(reference[1])
        assert compact[2] == pytest.approx(reference[2])
        assert abs(compact[2][1]) > 1.0
    finally:
        compact_lmp.close()
        reference_lmp.close()


def test_compact_rejects_center_type_not_represented_by_model(
    compact_models: tuple[Path, Path],
) -> None:
    """A nonnegative pair mapping is insufficient if the model lacks the type."""
    model, _ = compact_models
    lammps = PyLammps()
    if plugin := os.environ.get("DEEPMD_TEST_PLUGIN"):
        lammps.lmp.command(f"plugin load {plugin}")
    lammps.lmp.commands_list(
        [
            "units metal",
            "boundary p p p",
            "atom_style atomic",
            "region box block 0 20 0 20 0 20 units box",
            "create_box 3 box",
            "create_atoms 3 single 5 5 5 units box",
            "group qm id 1",
            "mass 1 16",
            "mass 2 2",
            "mass 3 1",
            f"pair_style deepmd {model.resolve()} center_group qm "
            "environment_cutoff 1.5 include_molecule no",
            "pair_coeff * *",
        ]
    )
    try:
        with pytest.raises(
            Exception,
            match=r"center_group.*type is not represented by the DeepMD model",
        ):
            lammps.run(0)
    finally:
        lammps.close()


@pytest.mark.parametrize(
    "exclusion",
    [
        "exclude type 1 2",
        "exclude group qm environment",
        "exclude molecule/intra all",
        "exclude molecule/inter all",
    ],
)
def test_compact_rejects_neighbor_exclusions(
    compact_models: tuple[Path, Path], exclusion: str
) -> None:
    """Compact selection must not silently omit user-excluded environments."""
    model, _ = compact_models
    lammps = PyLammps()
    if plugin := os.environ.get("DEEPMD_TEST_PLUGIN"):
        lammps.lmp.command(f"plugin load {plugin}")
    lammps.lmp.commands_list(
        [
            "units metal",
            "boundary p p p",
            "atom_style molecular",
            "atom_modify map array",
            "region box block 0 20 0 20 0 20 units box",
            "create_box 2 box",
            "create_atoms 1 single 5 5 5 units box",
            "create_atoms 2 single 6 5 5 units box",
            "set atom 1 mol 1",
            "set atom 2 mol 2",
            "group qm id 1",
            "group environment id 2",
            "mass 1 16",
            "mass 2 2",
            "neighbor 2.0 bin",
            f"neigh_modify {exclusion}",
            f"pair_style deepmd {model.resolve()} center_group qm "
            "environment_cutoff 1.5 include_molecule no",
            "pair_coeff * *",
        ]
    )
    try:
        with pytest.raises(
            Exception,
            match=r"compact pair_style deepmd does not support neigh_modify exclude",
        ):
            lammps.run(0)
    finally:
        lammps.close()


@pytest.mark.parametrize("include_molecule", ["yes", "no"])
def test_compact_rejects_neighbor_inclusion_groups(
    compact_models: tuple[Path, Path], include_molecule: str
) -> None:
    """Reject a center without a populated row before compact packing reads it."""
    model, _ = compact_models
    lammps = PyLammps()
    try:
        if plugin := os.environ.get("DEEPMD_TEST_PLUGIN"):
            lammps.lmp.command(f"plugin load {plugin}")
        lammps.lmp.commands_list(
            [
                "units metal",
                "boundary p p p",
                "atom_style molecular",
                "atom_modify map array",
                "region box block 0 20 0 20 0 20 units box",
                "create_box 1 box",
                "create_atoms 1 single 5 5 5 units box",
                "create_atoms 1 single 6 5 5 units box",
                "set atom 1 mol 1",
                "set atom 2 mol 1",
                "group active id 1",
                "group qm id 2",
                "atom_modify first active",
                "mass 1 16",
                "neighbor 2.0 bin",
                "neigh_modify include active",
                f"pair_style deepmd {model.resolve()} center_group qm "
                f"environment_cutoff 1.5 include_molecule {include_molecule}",
                "pair_coeff * *",
            ]
        )
        with pytest.raises(
            Exception,
            match=r"compact pair_style deepmd does not support neigh_modify include",
        ):
            lammps.run(0)
    finally:
        lammps.close()


@pytest.mark.parametrize(
    "hybrid_coeffs",
    [
        ["pair_coeff * * deepmd", "pair_coeff 1 2 lj/cut 1.0 1.0"],
        [
            "pair_coeff * * deepmd",
            "pair_coeff 1 1 lj/cut 1.0 1.0",
            "pair_coeff 1 2 lj/cut 1.0 1.0",
        ],
    ],
)
def test_compact_rejects_hybrid_skipped_model_pairs(
    compact_models: tuple[Path, Path], hybrid_coeffs: list[str]
) -> None:
    """Reject hybrid sub-style skip lists that omit pairs between model types."""
    model, _ = compact_models
    lammps = PyLammps()
    try:
        if plugin := os.environ.get("DEEPMD_TEST_PLUGIN"):
            lammps.lmp.command(f"plugin load {plugin}")
        lammps.lmp.commands_list(
            [
                "units metal",
                "boundary p p p",
                "atom_style atomic",
                "atom_modify map array",
                "region box block 0 20 0 20 0 20 units box",
                "create_box 2 box",
                "create_atoms 1 single 5 5 5 units box",
                "create_atoms 2 single 6 5 5 units box",
                "group qm id 1",
                "mass 1 16",
                "mass 2 2",
                "neighbor 2.0 bin",
                f"pair_style hybrid deepmd {model.resolve()} center_group qm "
                "environment_cutoff 1.5 include_molecule no lj/cut 5.0",
                *hybrid_coeffs,
            ]
        )
        with pytest.raises(
            Exception,
            match=r"compact pair_style deepmd does not support hybrid neighbor "
            r"lists that skip model atom types or pairs",
        ):
            lammps.run(0)
    finally:
        lammps.close()


def test_compact_allows_hybrid_skipping_non_model_type(
    compact_models: tuple[Path, Path],
) -> None:
    """Skipping only non-model atom types in hybrid mode must remain valid."""
    model, _ = compact_models
    hybrid_lmp = PyLammps()
    reference_lmp = PyLammps()
    try:
        for lammps in (hybrid_lmp, reference_lmp):
            if plugin := os.environ.get("DEEPMD_TEST_PLUGIN"):
                lammps.lmp.command(f"plugin load {plugin}")
            lammps.lmp.commands_list(
                [
                    "units metal",
                    "boundary p p p",
                    "atom_style atomic",
                    "atom_modify map array",
                    "region box block 0 20 0 20 0 20 units box",
                ]
            )
        hybrid_lmp.lmp.commands_list(
            [
                "create_box 3 box",
                "create_atoms 1 single 5 5 5 units box",
                "create_atoms 2 single 6 5 5 units box",
                "create_atoms 3 single 6.2 5 5 units box",
                "create_atoms 2 single 15 15 15 units box",
                "group qm id 1",
                "mass 1 16",
                "mass 2 2",
                "mass 3 40",
                "neighbor 2.0 bin",
                f"pair_style hybrid deepmd {model.resolve()} center_group qm "
                "environment_cutoff 1.5 include_molecule no lj/cut 5.0",
                "pair_coeff * * deepmd",
                "pair_coeff * 3 lj/cut 0.0 1.0",
                "compute peatom all pe/atom pair",
                "variable peatom atom c_peatom",
                "run 0",
            ]
        )
        reference_lmp.lmp.commands_list(
            [
                "create_box 2 box",
                "create_atoms 1 single 5 5 5 units box",
                "create_atoms 2 single 6 5 5 units box",
                "mass 1 16",
                "mass 2 2",
                "neighbor 2.0 bin",
                f"pair_style deepmd {model.resolve()}",
                "pair_coeff * *",
                "compute peatom all pe/atom pair",
                "variable peatom atom c_peatom",
                "run 0",
            ]
        )
        hybrid_snap = _snapshot(hybrid_lmp, 4)
        ref_snap = _snapshot(reference_lmp, 2)
        assert hybrid_snap[0] == pytest.approx(ref_snap[0])
        assert hybrid_snap[1][:2] == pytest.approx(ref_snap[1])
        assert hybrid_snap[1][2:] == pytest.approx(0.0)
        assert hybrid_snap[2][:2] == pytest.approx(ref_snap[2])
        assert hybrid_snap[2][2:] == pytest.approx(0.0)
        assert _pressure_tensor(hybrid_lmp) == pytest.approx(
            _pressure_tensor(reference_lmp)
        )
    finally:
        hybrid_lmp.close()
        reference_lmp.close()


@pytest.mark.parametrize("scenario", ["cross_domain_molecule", "empty_selected_rank"])
def test_compact_mpi_matches_serial(
    compact_models: tuple[Path, Path], tmp_path: Path, scenario: str
) -> None:
    """Two-rank selection matches serial, including remote and empty ranks."""
    model, _ = compact_models
    serial_energy, serial_force, serial_pressure = _run_compact_mpi_scenario(
        model, tmp_path, scenario, 1
    )
    mpi_energy, mpi_force, mpi_pressure = _run_compact_mpi_scenario(
        model, tmp_path, scenario, 2
    )
    assert mpi_energy == pytest.approx(serial_energy)
    assert mpi_force == pytest.approx(serial_force)
    assert mpi_pressure == pytest.approx(serial_pressure)
