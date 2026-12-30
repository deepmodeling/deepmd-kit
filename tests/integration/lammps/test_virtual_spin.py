# SPDX-License-Identifier: LGPL-3.0-or-later
"""LAMMPS virtual-spin forces and deviations for periodic and isolated NiO."""

from collections.abc import (
    Iterator,
)
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest

from ...cases.data import (
    water,
)
from . import (
    constants,
)
from .launch import (
    run_mpi_model_deviation,
)
from .models import (
    MODEL_DIR,
)
from .pair import (
    CENTROID_ORDER,
    Lammps,
    deviation_row,
)
from .systems import (
    NIO_COORD,
    NIO_SPIN,
    NIO_TYPES,
    write_lmp_data,
)

MODEL = MODEL_DIR / "deeppot_dpa_spin.pt2"
SECOND_MODEL = MODEL_DIR / "deeppot_dpa_spin_md1.pt2"

# Reference values from the seed=1 .pt2 model (PBC, Model 0)
expected_e = 3.5053686886040974e-01
expected_ae = np.array(
    [
        6.8203336981159180e-02,
        6.4899945717305470e-02,
        1.0867432727951952e-01,
        1.0875925888242556e-01,
    ]
)
expected_f = np.array(
    [
        [3.9965859059739960e-03, -1.5714685255928385e-03, 2.5489246986054267e-03],
        [-3.2538293505478910e-03, 1.5372892024705638e-03, -2.6183962915675120e-03],
        [-5.8572951970559290e-04, 1.2789559354576532e-04, -8.4978782279560860e-05],
        [-1.5702703572051152e-04, -9.3716270423490900e-05, 1.5445037524164582e-04],
    ]
)
expected_fm = np.array(
    [
        [3.5882891345325510e-03, -1.4332293643181068e-03, 2.1309512069449844e-03],
        [-2.2686566316524877e-04, 1.1563585411337640e-04, -1.5585998391414227e-03],
        [0.0000000000000000e00, 0.0000000000000000e00, 0.0000000000000000e00],
        [0.0000000000000000e00, 0.0000000000000000e00, 0.0000000000000000e00],
    ]
)

# Reference values from the seed=2 .pt2 model (PBC, Model 1)
expected_f2 = np.array(
    [
        [-3.0262814573947916e-02, 1.3107838688513508e-02, 2.7456572609621283e-02],
        [3.2096308278552410e-02, -1.3110841000027918e-02, -2.7788457969008994e-02],
        [-8.0682873449542990e-04, 5.2994010571133857e-04, -4.9511667664325060e-04],
        [-1.0266649701090702e-03, -5.2693779419693080e-04, 8.2700203603093960e-04],
    ]
)

expected_fm2 = np.array(
    [
        [-6.7580350367321040e-03, 3.1210297243763260e-03, -2.0248402789380206e-02],
        [1.0009759711324267e-02, -4.1032469729948700e-03, -1.7144003722544775e-02],
        [0.0000000000000000e00, 0.0000000000000000e00, 0.0000000000000000e00],
        [0.0000000000000000e00, 0.0000000000000000e00, 0.0000000000000000e00],
    ]
)

expected_v = -np.array(
    [
        -6.5442162870715910e-04,
        3.3133477241365930e-04,
        3.9883281200020510e-04,
        3.5002780951132103e-04,
        -1.1589573685630256e-04,
        -2.2265549504892014e-04,
        3.4055402098896265e-04,
        -1.9139376762381335e-04,
        -3.3133994148957030e-04,
        3.1589094549377213e-03,
        -1.3741877857714818e-03,
        -2.5227682918535005e-03,
        -1.4131573474734480e-03,
        6.0225037103514220e-04,
        1.0902107277722482e-03,
        1.4702420402848647e-03,
        -6.1977156785934680e-04,
        -1.1144364605899786e-03,
        -2.1325917337790670e-03,
        7.0758382747778870e-05,
        -1.2848658004242357e-05,
        1.0290158078156647e-04,
        -2.7842261103620382e-05,
        3.2953845020209020e-05,
        2.2234591227388966e-04,
        2.2930239123112260e-05,
        -3.1997128170916170e-05,
        -8.1674704416169310e-04,
        -1.1094383565005458e-04,
        1.6599006542109280e-04,
        -1.2281050907954750e-04,
        -5.0200238466137690e-05,
        7.2193112591762430e-05,
        2.7750902949636390e-04,
        8.2718432747583720e-05,
        -1.1997871423457964e-04,
    ]
).reshape(4, 9)

# Reference values from the seed=1 .pt2 model (NoPBC, Model 0)
cluster_e = 3.5101080091096860e-01
cluster_f = np.array(
    [
        [3.9007324220254663e-03, -1.6340906092268837e-03, 2.4784543132550553e-03],
        [-3.9007324220254660e-03, 1.6340906092268837e-03, -2.4784543132550550e-03],
        [1.0879565176984952e-04, 1.0163804310078055e-04, -1.4887826031663627e-04],
        [-1.0879565176984952e-04, -1.0163804310078055e-04, 1.4887826031663627e-04],
    ]
)
cluster_fm = np.array(
    [
        [3.4589594972289518e-03, -1.4490235731634794e-03, 2.3561281037953720e-03],
        [-3.0400436796538990e-04, 1.2735318117469008e-04, -1.4949786028183132e-03],
        [0.0000000000000000e00, 0.0000000000000000e00, 0.0000000000000000e00],
        [0.0000000000000000e00, 0.0000000000000000e00, 0.0000000000000000e00],
    ]
)

# Reference values from the seed=2 .pt2 model (NoPBC, Model 1)
cluster_f2 = np.array(
    [
        [-3.0870239868329980e-02, 1.2932127512408504e-02, 2.7561357633479750e-02],
        [3.0870239868329978e-02, -1.2932127512408506e-02, -2.7561357633479742e-02],
        [4.5712656471395960e-04, 4.2705244861435744e-04, -6.2554161487173430e-04],
        [-4.5712656471395960e-04, -4.2705244861435744e-04, 6.2554161487173430e-04],
    ]
)

cluster_fm2 = np.array(
    [
        [-7.2838456252868870e-03, 3.0513407349174793e-03, -1.9672009896273334e-02],
        [9.7240358761389140e-03, -4.0735825967608950e-03, -1.7012161861151297e-02],
        [0.0000000000000000e00, 0.0000000000000000e00, 0.0000000000000000e00],
        [0.0000000000000000e00, 0.0000000000000000e00, 0.0000000000000000e00],
    ]
)

# Total virials for the four-atom frame from the two eager spin models.
expected_total_v2 = np.array(
    [
        -3.1278790336356325e-02,
        9.3125981228040396e-03,
        1.8271596848968879e-02,
        9.3125981228040187e-03,
        -4.4386366594641961e-03,
        -6.7927946832147734e-03,
        2.2413318566996982e-02,
        -8.0438447927801797e-03,
        -1.6282226729174364e-02,
    ]
)
cluster_total_v = np.array(
    [
        2.8038572969537713e-03,
        -1.2864719635844865e-03,
        -2.0712626784936093e-03,
        -1.2864719635844839e-03,
        4.3440507825877615e-04,
        1.0207943059918623e-03,
        1.9472036696493763e-03,
        -6.6261727228425537e-04,
        -1.5427678061521359e-03,
    ]
)
cluster_total_v2 = np.array(
    [
        -2.3191393691746810e-02,
        9.2452144982353816e-03,
        1.7762745953567298e-02,
        9.2452144982353591e-03,
        -4.3121667673628331e-03,
        -6.7978568603898311e-03,
        2.0870816276077613e-02,
        -8.0998863198197442e-03,
        -1.6084923554215241e-02,
    ]
)


@dataclass(frozen=True)
class SpinReference:
    boundary: str
    energy: float
    forces: np.ndarray
    magnetic: np.ndarray
    virials: np.ndarray


PERIODIC = SpinReference(
    "p p p",
    expected_e,
    np.stack([expected_f, expected_f2]),
    np.stack([expected_fm, expected_fm2]),
    np.stack([-expected_v.sum(axis=0), expected_total_v2]),
)
CLUSTER = SpinReference(
    "f f f",
    cluster_e,
    np.stack([cluster_f, cluster_f2]),
    np.stack([cluster_fm, cluster_fm2]),
    np.stack([cluster_total_v, cluster_total_v2]),
)


@pytest.fixture
def data_file(reference: SpinReference, tmp_path: Path) -> Path:
    data = tmp_path / "nio.lmp"
    width = 13 if reference is PERIODIC else 100
    box = np.array([0, width, 0, width, 0, width, 0, 0, 0])
    write_lmp_data(box, NIO_COORD, NIO_TYPES, data, spin=NIO_SPIN)
    return data


@pytest.fixture
def lmp(reference: SpinReference, data_file: Path) -> Iterator[Lammps]:
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as instance:
        instance.commands_list(
            [
                "units metal",
                f"boundary {reference.boundary}",
                "atom_style spin",
                "neighbor 2.0 bin",
                "neigh_modify every 10 delay 0 check no",
                f"read_data {data_file}",
                "mass 1 58",
                "mass 2 16",
                "timestep 0.0005",
                "fix 1 all nve",
            ]
        )
        yield instance


def _check_driving_model(lmp: Lammps, reference: SpinReference) -> None:
    assert lmp.get_thermo("pe") == pytest.approx(reference.energy)
    forces = np.array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3)
    assert forces == pytest.approx(reference.forces[0])


@pytest.mark.parametrize("reference", [PERIODIC, CLUSTER], ids=["pbc", "nopbc"])
def test_pair_deepmd(lmp: Lammps, reference: SpinReference) -> None:
    lmp.commands_list([f"pair_style deepspin {MODEL}", "pair_coeff * *", "run 0"])
    _check_driving_model(lmp, reference)
    lmp.command("run 1")


@pytest.mark.parametrize("reference", [PERIODIC], ids=["pbc"])
def test_pair_deepmd_virial(lmp: Lammps, reference: SpinReference) -> None:
    lmp.commands_list(
        [
            f"pair_style deepspin {MODEL}",
            "pair_coeff * *",
            "compute eatom all pe/atom pair",
            "compute p all pressure NULL pair",
            "compute v all centroid/stress/atom NULL pair",
            "compute totals all reduce sum c_eatom c_v[1]",
            "thermo_style custom step pe c_totals[1] c_totals[2] c_p[*]",
            "run 0",
        ]
    )
    _check_driving_model(lmp, reference)
    assert np.array(lmp.gather("c_eatom", 1, 1)) == pytest.approx(expected_ae)
    pressure = lmp.numpy.extract_compute("p", 0, 1)[:6] / constants.nktv2p
    stress = expected_v[:, CENTROID_ORDER]
    assert pressure == pytest.approx(-stress[:, :6].sum(axis=0) / lmp.get_thermo("vol"))
    atomic = np.array(lmp.gather("c_v", 1, 9)).reshape(-1, 9)
    assert atomic / constants.nktv2p == pytest.approx(stress)


@pytest.mark.parametrize("reference", [PERIODIC], ids=["pbc"])
def test_model_deviation_requires_the_selected_elements(lmp: Lammps) -> None:
    """Only the first model defines H in addition to Ni and O."""
    other = MODEL_DIR / "deeppot_dpa4_spin_graph.pt2"
    lmp.command(f"pair_style deepspin {MODEL} {other} out_freq 0")
    with pytest.raises(Exception, match="must designate the same element"):
        lmp.command("pair_coeff * * H O")


def _check_deviation(output: Path, reference: SpinReference, mode: str) -> None:
    expected = deviation_row(
        reference.forces,
        reference.virials,
        magnetic=reference.magnetic,
        mode=mode,
        atomic=mode != "absolute",
    )
    assert np.loadtxt(output)[1:] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("reference", "mode"),
    [
        pytest.param(PERIODIC, "absolute", id="periodic-absolute"),
        pytest.param(PERIODIC, "relative", id="periodic-relative"),
        pytest.param(CLUSTER, "relative_v", id="cluster-relative-virial"),
    ],
)
def test_pair_deepmd_model_devi(
    lmp: Lammps, reference: SpinReference, tmp_path: Path, mode: str
) -> None:
    output = tmp_path / "md.out"
    options = "" if mode == "absolute" else f"atomic {mode} 1.0"
    lmp.commands_list(
        [
            f"pair_style deepspin {MODEL} {SECOND_MODEL} out_file {output} "
            f"out_freq 1 {options}",
            "pair_coeff * *",
            "run 0",
        ]
    )
    _check_driving_model(lmp, reference)
    _check_deviation(output, reference, mode)


@pytest.mark.mpi
@pytest.mark.parametrize(
    ("reference", "balance"),
    [(PERIODIC, True), (PERIODIC, False), (CLUSTER, False)],
    ids=["periodic", "ghosts-only", "empty"],
)
def test_pair_deepmd_mpi(
    reference: SpinReference, data_file: Path, tmp_path: Path, balance: bool
) -> None:
    output = tmp_path / "md.out"
    args = ["--balance"] if balance else []
    if reference is CLUSTER:
        args.append("--nopbc")
    pe = run_mpi_model_deviation(
        data_file,
        MODEL,
        SECOND_MODEL,
        output,
        extra_args=["--spin", *args],
    )
    assert pe == pytest.approx(reference.energy)
    _check_deviation(output, reference, "relative")


@pytest.mark.parametrize(
    ("units", "length", "frequency"),
    [("metal", 1.0, 1.0), ("real", 1.0, 1e-3), ("si", constants.dist_metal2si, 1e12)],
)
def test_precession_units(
    tmp_path: Path, units: str, length: float, frequency: float
) -> None:
    """SPIN stores an inverse time. One ps equals 1,000 fs or 1e-12 s."""
    data = tmp_path / "nio.lmp"
    write_lmp_data(
        water.BOX * length, NIO_COORD * length, NIO_TYPES, data, spin=NIO_SPIN
    )
    with Lammps(cmdargs=["-log", "none", "-screen", "none"]) as lmp:
        lmp.commands_list(
            [
                f"units {units}",
                "atom_style spin",
                "atom_modify map yes",
                f"read_data {data}",
                "mass * 12",
                f"neighbor {2 * length} bin",
                f"pair_style deepspin {MODEL}",
                "pair_coeff * *",
                "compute fmprop all property/atom fmx fmy fmz",
                "run 0",
            ]
        )
        precession = np.array(lmp.gather("c_fmprop", 1, 3)).reshape(-1, 3)
    magnitude = np.linalg.norm(NIO_SPIN, axis=1, keepdims=True)
    expected = expected_fm * magnitude / constants.HBAR_METAL
    np.testing.assert_allclose(precession / frequency, expected, rtol=1e-10, atol=1e-9)
