# SPDX-License-Identifier: LGPL-3.0-or-later
"""Folded periodic images, model replacement and pair-style composition."""

from collections.abc import (
    Iterator,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest

from tests.cases.data import (
    nio,
    water,
)
from tests.integration.lammps.fixtures import (
    constants,
)
from tests.integration.lammps.fixtures.models import (
    MODEL_DIR,
)
from tests.integration.lammps.fixtures.pair import (
    CENTROID_ORDER,
    Lammps,
    atomic_lammps_commands,
    check_water,
    check_water_outputs,
    run_pressure,
)
from tests.integration.lammps.fixtures.systems import (
    write_lmp_data,
)
from tests.support.deployment.artifacts.expected import (
    read_expected_ref,
)

DPA4 = MODEL_DIR / "deeppot_dpa4_graph.pt2"


@pytest.fixture
def lammps() -> Iterator[Lammps]:
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        yield lmp


@pytest.mark.parametrize(
    ("stem", "section", "system", "units", "coeff"),
    [
        ("dpa1_graph", "pbc", "metal", "metal", "* *"),
        ("dpa3", "pbc", "type-map", "metal", "* * H O"),
        ("dpa3", "pbc", "real", "real", "* *"),
        ("dpa3", "nopbc", "metal", "metal", "* *"),
        # The full graph must reproduce the larger-sel eager reference.
        ("dpa4_graph", "pbc", "metal", "metal", "* *"),
        ("dpa4_graph", "pbc", "si", "si", "* *"),
        ("dpa4_graph", "pbc", "type-map", "metal", "* * H O"),
    ],
)
def test_graph_outputs(
    water_data: dict[str, Path],
    stem: str,
    section: str,
    system: str,
    units: str,
    coeff: str,
) -> None:
    model = MODEL_DIR / f"deeppot_{stem}.pt2"
    reference = read_expected_ref(model.with_suffix(".expected"))[section]
    check_water(
        water_data[system],
        model,
        reference,
        units=units,
        coeff=coeff,
        boundary="p p p" if section == "pbc" else "f f f",
    )


def test_pair_style_reload(lammps: Lammps, water_data: dict[str, Path]) -> None:
    """A repeated pair_style replaces the driving model and retains pair_coeff."""
    model = MODEL_DIR / "deeppot_dpa1_graph.pt2"
    reference = read_expected_ref(model.with_suffix(".expected"))["pbc"]
    other = MODEL_DIR / "deeppot_sea.pt2"
    lammps.commands_list(atomic_lammps_commands(water_data["type-map"], atom_map="yes"))
    lammps.command(f"pair_style deepmd {other} {model} out_freq 0")
    lammps.command("pair_coeff * * H O")
    lammps.command("run 0")
    first = lammps.get_thermo("pe")
    lammps.command(f"pair_style deepmd {model}")
    lammps.command("run 0")
    expected = reference["expected_e"].sum()
    assert first != pytest.approx(expected)
    assert lammps.get_thermo("pe") == pytest.approx(expected)
    np.testing.assert_allclose(
        lammps.gather_atoms("f", 1, 3), reference["expected_f"], rtol=1e-6, atol=1e-12
    )


def test_full_and_bounded_graph(lammps: Lammps, water_data: dict[str, Path]) -> None:
    """Compare full and bounded DPA2 energies and forces without neighbor truncation."""
    model = MODEL_DIR / "deeppot_dpa2_graph.pt2"
    reference = read_expected_ref(model.with_suffix(".expected"))["pbc"]
    data = water_data["metal"]
    energy, forces = check_water(data, model, reference)
    bounded = MODEL_DIR / "deeppot_dpa2_graph_bounded_ref.pt2"
    lammps.commands_list(atomic_lammps_commands(data, atom_map="yes"))
    lammps.command(f"pair_style deepmd {bounded}")
    lammps.command("pair_coeff * *")
    lammps.command("run 0")
    assert energy == pytest.approx(lammps.get_thermo("pe"), rel=0, abs=1e-6)
    np.testing.assert_allclose(
        forces, lammps.gather_atoms("f", 1, 3), atol=1e-6, rtol=0
    )


@pytest.mark.parametrize("stem", ["dpa3", "dpa3_mpi", "dpa4_graph"])
def test_periodic_images_without_host_map(
    lammps: Lammps, water_data: dict[str, Path], stem: str
) -> None:
    """Resolve periodic images by tag when LAMMPS has no local atom map."""
    model = MODEL_DIR / f"deeppot_{stem}.pt2"
    lammps.commands_list(atomic_lammps_commands(water_data["metal"]))
    lammps.command(f"pair_style deepmd {model}")
    lammps.command("pair_coeff * *")
    lammps.command("run 0")
    path = MODEL_DIR / f"deeppot_{stem.removesuffix('_mpi')}.expected"
    check_water_outputs(lammps, read_expected_ref(path)["pbc"], "metal", centroid=False)


def test_hybrid_preserves_cross_interactions(lammps: Lammps) -> None:
    """Mapping only type 1 must preserve the force of both cross-type LJ pairs."""
    model = MODEL_DIR / "deeppot_sea.pt2"
    lammps.commands_list(
        [
            "units metal",
            "atom_style atomic",
            "atom_modify map yes",
            "region cell block 0 12 0 12 0 12",
            "create_box 2 cell",
            "create_atoms 1 single 5 5 5",
            "create_atoms 1 single 6 5 5",
            "create_atoms 2 single 5 7 5",
            "mass * 1",
            f"pair_style hybrid lj/cut 6 deepmd {model}",
            "pair_coeff * * lj/cut 0.1 1",
            "pair_coeff 1*2 1*2 deepmd O NULL",
            "pair_coeff 2 2 lj/cut 0.1 1",
            "run 0",
        ]
    )
    # For sigma = 1 angstrom, the force on atom 3 comes only from LJ pairs.
    displacement = np.array([[0.0, 2, 0], [-1.0, 2, 0]])
    inverse_r2 = 1 / np.sum(displacement**2, axis=1)
    inverse_r6 = inverse_r2**3
    factors = 24 * 0.1 * inverse_r2 * inverse_r6 * (2 * inverse_r6 - 1)
    force = np.array(lammps.gather_atoms("f", 1, 3)).reshape(-1, 3)
    np.testing.assert_allclose(force[2], factors @ displacement, atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    "style", ["hybrid/overlay", "hybrid/scaled", "hybrid/scaled/omp"]
)
def test_hybrid_global_pressure(
    lammps: Lammps, water_data: dict[str, Path], style: str
) -> None:
    scaled = style.startswith("hybrid/scaled")
    lammps.commands_list(atomic_lammps_commands(water_data["metal"], atom_map="yes"))
    lammps.command("thermo_style custom step pe pxx pyy pzz pxy pxz pyz")
    lammps.command(f"pair_style deepmd {DPA4}")
    lammps.command("pair_coeff * *")
    standalone = run_pressure(lammps)
    assert np.linalg.norm(standalone) > 0
    if scaled:
        factor = "0.5"
        if style.endswith("/omp"):
            lammps.command("variable scale equal 0.5")
            factor = "v_scale"
        lammps.command(f"pair_style {style} {factor} deepmd {DPA4}")
        lammps.command("pair_coeff * * deepmd")
    else:
        lammps.command(f"pair_style {style} deepmd {DPA4} zero 4.0")
        lammps.command("pair_coeff * * deepmd")
        lammps.command("pair_coeff * * zero")
    expected = 0.5 * standalone if scaled else standalone
    np.testing.assert_allclose(run_pressure(lammps), expected, rtol=1e-6, atol=1e-6)


def test_zbl_atomic_tallies(lammps: Lammps, tmp_path: Path) -> None:
    """Compare the force and both atomic tallies for the same close pair."""
    model = MODEL_DIR / "deeppot_dpa4_zbl_graph.pt2"
    ref = read_expected_ref(model.with_suffix(".expected"))["lammps"]
    assert np.max(np.abs(ref["f"])) > 1e2
    data = tmp_path / "nio.lmp"
    write_lmp_data(water.BOX, nio.ZBL_COORDS[0], nio.ATYPES + 1, data)
    lammps.commands_list(atomic_lammps_commands(data, atom_map="yes", masses=(58, 16)))
    lammps.commands_list(
        [
            f"pair_style deepmd {model}",
            "pair_coeff * *",
            "compute eatom all pe/atom pair",
            "compute v all centroid/stress/atom NULL pair",
            "compute totals all reduce sum c_eatom c_v[1]",
            "thermo_style custom step pe c_totals[1] c_totals[2]",
            "run 0",
        ]
    )
    assert lammps.get_thermo("pe") == pytest.approx(ref["e"].item(), rel=1e-10)
    np.testing.assert_allclose(
        lammps.gather_atoms("f", 1, 3), ref["f"], atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(
        lammps.gather("c_eatom", 1, 1), ref["ae"], atol=1e-8, rtol=0
    )
    stress = np.array(lammps.gather("c_v", 1, 9)).reshape(-1, 9)
    np.testing.assert_allclose(
        -stress / constants.nktv2p,
        ref["av"].reshape(-1, 9)[:, CENTROID_ORDER],
        atol=1e-8,
        rtol=0,
    )
    lammps.command("run 1")


def test_single_rank_exchange_archive(
    lammps: Lammps, water_data: dict[str, Path]
) -> None:
    """The MPI archive uses its regular program when there are no communication swaps."""
    model = MODEL_DIR / "deeppot_dpa3_mpi.pt2"
    reference = read_expected_ref(MODEL_DIR / "deeppot_dpa3.expected")["pbc"]
    lammps.commands_list(atomic_lammps_commands(water_data["metal"], atom_map="yes"))
    lammps.command(f"pair_style deepmd {model}")
    lammps.command("pair_coeff * *")
    lammps.command("run 0")
    check_water_outputs(lammps, reference, "metal", centroid=False)
