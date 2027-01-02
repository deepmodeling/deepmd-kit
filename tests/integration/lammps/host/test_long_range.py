# SPDX-License-Identifier: LGPL-3.0-or-later
"""Cell conventions, boundary validation and MPI exchange for long-range models."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from tests.cases.data import (
    water,
)
from tests.integration.lammps.fixtures.launch import (
    run_mpi,
    run_pair,
)
from tests.integration.lammps.fixtures.models import (
    MODEL_DIR,
)
from tests.integration.lammps.fixtures.pair import (
    CENTROID_COMMANDS,
    CENTROID_ORDER,
    Lammps,
    atomic_lammps_commands,
    centroid_virials,
)
from tests.integration.lammps.fixtures.systems import (
    write_lmp_data,
)
from tests.support.deployment.artifacts.expected import (
    read_expected_ref,
)

CLUSTER = MODEL_DIR / "deeppot_dpa4c_long_range.pt2"
PERIODIC = MODEL_DIR / "deeppot_dpa4c_long_range_periodic.pt2"
COMPRESSED = MODEL_DIR / "deeppot_dpa4c_long_range_compressed.pt2"
TRICLINIC = np.array([0, 13, 0, 12.5, 0, 13.5, 0.6, -0.4, 0.8])
UNSUPPORTED_ENTRY = (
    "No external-neighbor entry supports the device, boundary and requested outputs."
)


def _write_cell(path: Path, triclinic: bool, *, translated: bool = False) -> None:
    # A common translation leaves even the origin-dependent atomic virials
    # unchanged when the adapter passes positions relative to the cell.
    origin = np.array([-4.0, 2.5, 7.0]) if translated else np.zeros(3)
    box = TRICLINIC.copy() if triclinic else water.BOX.astype(float)
    box[:6] += np.repeat(origin, 2)
    write_lmp_data(box, water.COORD + origin, water.TYPE_OH, path)


@pytest.fixture(scope="module")
def triclinic_data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("triclinic") / "water.lmp"
    _write_cell(path, True, translated=True)
    return path


def _lammps(data: Path, boundary: str) -> Lammps:
    lmp = Lammps(cmdargs=["-log", "none", "-screen", "none"])
    lmp.commands_list(atomic_lammps_commands(data, boundary=boundary, atom_map="yes"))
    return lmp


def _check_reference(
    lmp: Lammps, model: Path, section: str, *, atol: float | None = None
) -> None:
    ref = read_expected_ref(model.with_suffix(".expected"))[section]
    lmp.commands_list(CENTROID_COMMANDS)
    lmp.command("run 0")
    assert centroid_virials(lmp) == pytest.approx(
        ref["expected_v"].reshape(-1, 9)[:, CENTROID_ORDER], abs=atol
    )
    assert lmp.get_thermo("pe") == pytest.approx(np.sum(ref["expected_e"]))
    forces = np.array(lmp.gather_atoms("f", 1, 3))
    assert forces == pytest.approx(ref["expected_f"].reshape(-1), abs=atol)


@pytest.mark.parametrize(
    ("archive", "section"),
    [
        ("dpa4c_long_range", "default"),
        ("dpa4c_long_range", "explicit"),
        ("dpa4_long_range", "default"),
        ("dpa4_long_range_periodic", "periodic"),
        ("dpa4c_long_range_periodic", "periodic"),
        ("dpa4c_long_range_periodic", "cluster"),
        ("dpa4c_long_range_periodic_bridged", "periodic"),
        ("dpa4c_long_range_periodic_bridged", "cluster"),
    ],
)
def test_graph_cell(
    water_data: dict[str, Path], triclinic_data: Path, archive: str, section: str
) -> None:
    """Periodic modules accept both a triclinic lattice and an isolated cluster."""
    mesh = section in ("periodic", "cluster")
    model = MODEL_DIR / f"deeppot_{archive}.pt2"
    options = "charge_spin 1.0 2.0" if section == "explicit" else ""
    data = triclinic_data if mesh else water_data["metal"]
    boundary = "p p p" if section == "periodic" else "f f f"
    with _lammps(data, boundary) as lmp:
        lmp.command(f"pair_style deepmd {model} {options}")
        lmp.command("pair_coeff * *")
        _check_reference(lmp, model, section, atol=None if model == CLUSTER else 1e-8)
        if archive.startswith("dpa4c") and section != "explicit":
            lmp.command("run 1")


@pytest.mark.parametrize(
    ("model", "boundary", "message"),
    [
        (CLUSTER, "p p p", "No external-neighbor entry supports"),
        (CLUSTER, "p p f", "entirely periodic or open"),
        (PERIODIC, "p p f", "entirely periodic or open"),
    ],
)
def test_unsupported_boundaries(
    triclinic_data: Path, model: Path, boundary: str, message: str
) -> None:
    with _lammps(triclinic_data, boundary) as lmp:
        lmp.command(f"pair_style deepmd {model}")
        lmp.command("pair_coeff * *")
        with pytest.raises(Exception, match=message):
            lmp.command("run 0")


@pytest.mark.parametrize(
    ("boundary", "long_range_first"),
    [("p p p", True), ("p p p", False), ("f f f", True), ("f f f", False)],
)
def test_mixed_boundaries(
    water_data: dict[str, Path],
    tmp_path: Path,
    boundary: str,
    long_range_first: bool,
) -> None:
    """Both members must accept the physical boundary of the current frame."""
    models = [CLUSTER, PERIODIC]
    if not long_range_first:
        models.reverse()
    with _lammps(water_data["metal"], boundary) as lmp:
        lmp.command(
            f"pair_style deepmd {models[0]} {models[1]} "
            f"out_freq 1 out_file {tmp_path / 'model_devi.out'}"
        )
        lmp.command("pair_coeff * *")
        if boundary == "p p p":
            with pytest.raises(Exception, match="No external-neighbor entry supports"):
                lmp.command("run 0")
        else:
            _check_reference(
                lmp, models[0], "default" if long_range_first else "cluster"
            )


def test_cluster_deviation(water_data: dict[str, Path], tmp_path: Path) -> None:
    """An ensemble of cluster modules accepts isolated boundary conditions."""
    output = tmp_path / "model_devi.out"
    with _lammps(water_data["metal"], "f f f") as lmp:
        lmp.command(
            f"pair_style deepmd {CLUSTER} {CLUSTER} out_freq 1 out_file {output}"
        )
        lmp.command("pair_coeff * *")
        _check_reference(lmp, CLUSTER, "default")
    row = np.loadtxt(output)
    assert len(row) == 5
    np.testing.assert_allclose(row[1:], 0.0, atol=1e-10)


@pytest.mark.mpi
@pytest.mark.parametrize("ranks", [1, 2])
def test_uncompressed_cluster(water_data: dict[str, Path], ranks: int) -> None:
    """Both layouts return global virial and forces for the open cluster."""
    run_mpi("cluster", ranks, water_data["metal"], CLUSTER)


@pytest.mark.mpi
def test_uncompressed_mpi_rejected(water_data: dict[str, Path]) -> None:
    """The domain entry cannot supply the requested atomic virials."""
    args = ["--boundary", "f f f", "--tallies", "atomic"]
    reference = read_expected_ref(CLUSTER.with_suffix(".expected"))["default"]
    single = run_pair(water_data["metal"], CLUSTER, nprocs=1, args=args)
    _check_tallies(single, reference, atomic=True)
    run_pair(
        water_data["metal"],
        CLUSTER,
        args=args,
        diagnostic=UNSUPPORTED_ENTRY,
    )


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(False, id="host"),
        pytest.param(True, id="kk", marks=pytest.mark.kokkos),
    ],
)
def kokkos(request: pytest.FixtureRequest) -> bool:
    return request.param


def _check_tallies(result: dict, reference: dict, *, atomic: bool) -> None:
    virials = reference["expected_v"].reshape(-1, 9)[:, CENTROID_ORDER]
    assert result["pe"] == pytest.approx(
        float(np.sum(reference["expected_e"])), rel=1e-6
    )
    np.testing.assert_allclose(
        result["atom_energy"], reference["expected_e"].ravel(), rtol=0, atol=1e-5
    )
    np.testing.assert_allclose(
        result["forces"], reference["expected_f"].reshape(-1, 3), rtol=0, atol=1e-5
    )
    np.testing.assert_allclose(
        result["virial"], virials[:, :6].sum(axis=0), rtol=1e-6, atol=1e-5
    )
    if atomic:
        np.testing.assert_allclose(result["virials"], virials, rtol=0, atol=1e-5)


def _check_domain(model: Path, kokkos: bool) -> None:
    """Require remote sources and the exchanges of a complete open-frame sum."""
    from deepmd.deploy.package import (
        inspect,
    )

    device = "cuda" if kokkos else "cpu"
    assert any(
        entry.device == device
        and entry.layout == "domain"
        and entry.boundary == "open"
        and entry.remote_sources
        and {"energy", "atom_energy", "force", "virial"} <= entry.output_specs.keys()
        and entry.exchange
        == {
            "energy": "frame_sum",
            "virial": "frame_sum",
            "force": "add_to_owners",
        }
        for entry in inspect(model).entries
    ), model


@pytest.mark.mpi
@pytest.mark.parametrize(
    ("section", "bridged", "grid"),
    [
        ("default", False, "2 1 1"),
        ("explicit", False, "2 1 1"),
        ("explicit", False, "1 1 4"),
        ("periodic", False, "2 1 1"),
        ("periodic", True, "1 1 4"),
        ("cluster", False, "2 1 1"),
        ("cluster", True, "1 2 1"),
        ("cluster", True, "2 1 1"),
    ],
)
def test_compressed_cell(
    tmp_path: Path, section: str, bridged: bool, grid: str, kokkos: bool
) -> None:
    """Verify the same model on one rank before exercising its domain contract."""
    mesh = section in ("periodic", "cluster")
    suffix = "_periodic" if mesh else ""
    if bridged:
        suffix += "_bridged"
    model = MODEL_DIR / f"deeppot_dpa4c_long_range{suffix}_compressed.pt2"
    reference = read_expected_ref(model.with_suffix(".expected"))[section]
    data = tmp_path / "water.lmp"
    _write_cell(data, mesh, translated=kokkos)
    args = ["--boundary", "p p p" if section == "periodic" else "f f f"]
    if section == "explicit":
        args += ["--pair-extra", "charge_spin 0 1"]
    if kokkos:
        args.append("--kokkos")
    single = [*args, "--tallies", "atomic"]
    if section == "periodic":
        single.append("--check-reentry")
    _check_tallies(run_pair(data, model, nprocs=1, args=single), reference, atomic=True)

    ranks = int(np.prod([int(size) for size in grid.split()]))
    if grid == "1 1 4" and section != "periodic":
        args += ["--partition", "empty"]
    # Periodic sums need a distributed mesh. ZBL combinations have no domain
    # entry. Both must reject even without a request for per-atom virials.
    supported = not bridged and section != "periodic"
    diagnostic = (
        "has no external-neighbor entry for this device"
        if bridged
        else UNSUPPORTED_ENTRY
    )
    if supported:
        _check_domain(model, kokkos)
        frame = [*args, "--tallies", "frame"]
        if grid == "2 1 1":
            frame.append("--check-reentry")
        result = run_pair(data, model, nprocs=ranks, processors=grid, args=frame)
        _check_tallies(result, reference, atomic=False)
    run_pair(
        data,
        model,
        nprocs=ranks,
        processors=grid,
        args=[*args, "--tallies", "atomic" if supported else "frame"],
        diagnostic=diagnostic,
    )


@pytest.fixture(scope="module")
def replicated_reference(
    tmp_path_factory: pytest.TempPathFactory, kokkos: bool
) -> tuple[Path, dict]:
    """The 1,008 atoms span several blocks of the long-range operator."""
    from deepmd.infer import (
        open_session,
    )
    from tests.support.deployment.artifacts.expected import (
        atomic_reference,
    )
    from tests.support.deployment.artifacts.predictions import (
        predict,
    )

    _check_domain(COMPRESSED, kokkos)
    shifts = np.stack(
        np.meshgrid(
            18.0 * np.arange(4), 6.0 * np.arange(7), 6.0 * np.arange(6), indexing="ij"
        ),
        axis=-1,
    ).reshape(-1, 1, 3)
    coord = (water.COORD[None] + shifts).reshape(-1, 3)
    types = np.tile(water.TYPE_OH, shifts.shape[0])
    data = tmp_path_factory.mktemp("grid") / "grid.lmp"
    write_lmp_data([0, 72, 0, 42, 0, 60, 0, 0, 0], coord, types, data)
    args = ["--boundary", "f f f", "--tallies", "atomic"]
    if kokkos:
        args.append("--kokkos")
    single = run_pair(data, COMPRESSED, nprocs=1, args=args)
    with open_session(COMPRESSED) as session:
        reference = atomic_reference(predict(session, coord, None, types - 1))
    _check_tallies(single, reference, atomic=True)
    return data, single


@pytest.mark.mpi
@pytest.mark.parametrize("ranks,grid", [(3, "3 1 1"), (4, "1 1 4")])
def test_compressed_domains(
    replicated_reference: tuple[Path, dict], ranks: int, grid: str, kokkos: bool
) -> None:
    """Uneven slabs and a completely empty slab both match the same single rank."""
    data, reference = replicated_reference
    args = ["--boundary", "f f f", "--tallies", "frame"]
    if kokkos:
        args.append("--kokkos")
    if grid == "1 1 4":
        args += ["--partition", "empty"]
    result = run_pair(data, COMPRESSED, nprocs=ranks, processors=grid, args=args)
    assert result["pe"] == pytest.approx(reference["pe"], rel=1e-6)
    for name in ("atom_energy", "forces"):
        np.testing.assert_allclose(result[name], reference[name], rtol=0, atol=1e-5)
    np.testing.assert_allclose(
        result["virial"], reference["virial"], rtol=1e-6, atol=1e-5
    )
