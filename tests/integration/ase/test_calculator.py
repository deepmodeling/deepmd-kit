# SPDX-License-Identifier: LGPL-3.0-or-later
"""ASE source selection, physical state and deployment lifetime."""

import logging
import shutil
from pathlib import (
    Path,
)
from unittest import (
    mock,
)

import numpy as np
import pytest
import torch
from ase import (
    Atoms,
)

from deepmd import (
    deploy,
    execution,
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.atomistic.quantities import (
    ENERGY,
    FORCE,
    ModelOutputs,
)
from deepmd.deploy.package import (
    inspect,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.integrations.ase import (
    DP,
)
from tests.cases.data.paths import (
    REFERENCE,
)
from tests.cases.model_inputs.dpa4c import (
    water_model,
)
from tests.cases.model_inputs.parameters import (
    resample_zero_parameters,
)
from tests.cases.model_inputs.water import (
    _config,
)
from tests.support.checkpoint.writing import (
    _write_checkpoint,
)

_CHECKPOINT = REFERENCE / "pt_expt" / "hybrid.pt"


@pytest.mark.parametrize("skin", [-1.0, float("inf"), float("nan")])
def test_invalid_neighbor_skin_rejected(skin: float) -> None:
    with pytest.raises(ValueError, match="neighbor_skin"):
        DP("unused.pt", neighbor_skin=skin)


@pytest.mark.parametrize(
    ("kind", "device"),
    [
        pytest.param("dpa4", "cpu", marks=pytest.mark.cpu_ci),
        pytest.param("dpa4c", "cuda", marks=pytest.mark.cuda_ci),
        pytest.param("se_e2_a", "cpu", marks=pytest.mark.cpu_ci),
        pytest.param("se_e2_a", "cuda", marks=pytest.mark.cuda_ci),
    ],
)
def test_type_map_and_cell_changes(tmp_path: Path, kind: str, device: str) -> None:
    """Cell, row order and explicit type map edits agree with a fresh calculator."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    path = _write_checkpoint(tmp_path / "model.pt", _config(kind))
    calc = DP(path, device=device)
    atoms = Atoms(
        "OH2",
        positions=[[0, 0, 0], [0.9, 0, 0], [-0.3, 0.8, 0]],
        cell=[8] * 3,
        pbc=True,
        calculator=calc,
    )
    for change in ("initial", "position", "order", "cell", "mapping"):
        if change == "position":
            atoms.positions[1, 0] += 0.1
        if change == "order":
            atoms.numbers[[0, 1]] = atoms.numbers[[1, 0]]
        if change == "cell":
            atoms.cell[0, 0] = 3.8
        if change == "mapping":
            calc.type_dict.update(O=1, H=0)
        other = atoms.copy()
        other.calc = DP(path, type_dict=calc.type_dict, device=device)
        np.testing.assert_allclose(atoms.get_forces(), other.get_forces())
        np.testing.assert_allclose(atoms.get_stress(), other.get_stress())
        assert atoms.get_potential_energy() == pytest.approx(
            other.get_potential_energy()
        )
    for invalid in (False, 0.0, -1, 0.5, 2):
        calc.type_dict["H"] = invalid
        with pytest.raises(ValueError, match="type index"):
            atoms.get_potential_energy()


def test_atomic_parameters_follow_atom_order(tmp_path: Path) -> None:
    """A scalar array is per atom even when the shared width equals the count."""
    config = water_model()
    config["fitting_net"]["numb_aparam"] = 1
    path = _write_checkpoint(tmp_path / "params.pt", config)
    calc = DP(path, device="cpu")
    atoms = Atoms(
        "OH2", positions=[[0, 0, 0], [0.8, 0.5, 0], [0.4, 1.3, 0.5]], calculator=calc
    )
    atoms.set_array("aparam", np.array([0.25, 0.5, 0.75]))
    initial = atoms.get_potential_energy()
    atoms.arrays["aparam"][1] = 1.1
    assert calc.check_state(atoms) == ["aparam"]
    changed = atoms.get_potential_energy()
    assert abs(initial - changed) > 1e-6
    force = atoms.get_forces()
    order = [2, 0, 1]
    reordered = atoms[order]
    reordered.calc = calc
    assert reordered.get_potential_energy() == pytest.approx(changed)
    np.testing.assert_allclose(reordered.get_forces(), force[order], atol=1e-6)
    reordered.info["aparam"] = atoms.arrays["aparam"]
    with pytest.raises(ValueError, match="aparam"):
        reordered.get_potential_energy()
    config["fitting_net"]["numb_aparam"] = 2
    dimer = atoms[:2]
    dimer.calc = DP(build(config))
    with pytest.raises(ValueError, match="aparam"):
        dimer.get_potential_energy()
    dimer.info["aparam"] = dimer.arrays.pop("aparam")
    assert np.isfinite(dimer.get_potential_energy())


def test_live_model_update() -> None:
    model = build(_config("se_e2_a")).eval()
    resample_zero_parameters(model, seed=17, scale=0.05)
    atoms = Atoms("OH", positions=[[0, 0, 0], [1, 0, 0]], calculator=DP(model))
    energy = atoms.get_potential_energy()
    with torch.no_grad():
        model.atomic_model.out_bias.add_(0.5)
    assert atoms.get_potential_energy() == pytest.approx(energy + 1.0)


def test_charge_spin_cache(tmp_path: Path) -> None:
    """An equal-valued noninteger condition must not hit the energy cache."""
    config = _config("dpa4")
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0, 1])
    atoms = Atoms("OH", positions=[[0, 0, 0], [1, 0, 0]])
    atoms.calc = DP(_write_checkpoint(tmp_path / "model.pt", config), device="cpu")
    atoms.info["charge_spin"] = [0, 1]
    energy = atoms.get_potential_energy()
    for invalid in ([False, 1], [0, 1 + 0j]):
        atoms.info["charge_spin"] = invalid
        with pytest.raises(ValueError, match="real integers"):
            atoms.get_potential_energy()
    atoms.info["charge_spin"] = [0.0, 1.0]
    assert not atoms.calc.check_state(atoms)
    assert atoms.get_potential_energy() == energy


def test_failed_structure_switch(tmp_path: Path) -> None:
    """The saved frame parameters and properties belong to one successful call."""
    config = water_model()
    config["fitting_net"]["numb_fparam"] = 1
    path = _write_checkpoint(tmp_path / "model.pt", config)
    calc = DP(path, device="cpu")
    atoms = Atoms(
        "OH",
        positions=[[0, 0, 0], [1, 0, 0]],
        cell=[8.0] * 3,
        pbc=True,
        info={"fparam": np.array([1.0])},
        calculator=calc,
    )
    energy = atoms.get_potential_energy()
    other = calc.get_atoms()
    other.info["fparam"][0] = 2.0
    assert calc.check_state(other) == ["fparam"]
    other.info["fparam"] = np.array([1.0, 2.0])
    other.positions[1, 0] += 0.25
    with pytest.raises(ValueError, match="fparam"):
        calc.calculate(other, properties=["energy"])
    assert set(calc.check_state(other)) == {"positions", "fparam"}
    assert not calc.check_state(atoms)
    assert calc.results["energy"] == energy
    atoms.info["fparam"][0] = 2.0
    assert calc.check_state(atoms) == ["fparam"]
    changed = atoms.get_potential_energy()
    assert changed != energy
    atoms.calc = DP(path, device="cpu")
    assert atoms.get_potential_energy() == changed


def test_missing_force_row() -> None:
    """An incomplete force request must not replace an earlier energy."""
    session = mock.Mock(
        spec=infer.Session,
        type_map=("H",),
        borrowed=False,
        input_specs={},
        output_specs={"energy": ENERGY, "force": FORCE},
    )
    session.predict.side_effect = [
        ModelOutputs({"energy": np.ones(1)}, session.output_specs),
        ModelOutputs(
            {"energy": np.zeros(1), "force": np.zeros((1, 2, 3))},
            session.output_specs,
            {"force": np.array([[True, False]])},
        ),
        ModelOutputs({"energy": np.zeros(1)}, session.output_specs),
    ]
    calc = DP(session)
    calc.use_cache = True
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], calculator=calc)
    assert atoms.get_potential_energy() == 1
    for _ in range(2):
        with pytest.raises(ValueError, match="force"):
            atoms.get_forces()
        assert atoms.get_potential_energy() == 1
        assert "forces" not in calc.results


@pytest.mark.cpu_ci
def test_automatic_freeze(tmp_path: Path) -> None:
    """The accepted program remains usable after publication and replacement."""
    link = tmp_path / "model.pt"
    link.symlink_to(_CHECKPOINT)
    original = link.read_bytes()
    atoms = Atoms("CN", positions=[[0, 0, 0], [1.25, 0, 0]], cell=[12] * 3, pbc=True)
    atoms.calc = DP(link, device="cpu")
    expected = atoms.get_properties(["energy", "forces", "stress"])
    atoms.calc = DP(link, device="cpu", freeze=True)
    published = tmp_path / "model-ase_single.pt2"
    assert atoms.calc.artifact.path == published
    assert link.read_bytes() == original
    other = DP(published, device="cpu")
    with pytest.raises(FileExistsError, match="destination"):
        DP(link, freeze=True)
    with pytest.raises(ValueError, match=r"\.pt"):
        DP(published, freeze=True)
    replacement = tmp_path / "other"
    replacement.write_bytes(b"unrelated")
    replacement.replace(published)
    for calculator in (atoms.calc, other):
        atoms.calc = calculator
        actual = atoms.get_properties(["energy", "forces", "stress"])
        for name in ("energy", "forces", "stress"):
            np.testing.assert_allclose(
                actual[name], expected[name], rtol=1e-10, atol=1e-11
            )


@pytest.mark.cpu_ci
def test_float64_automatic_freeze_preserves_precision(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DPA4C tables require float32, but ASE can deploy the float64 equations."""
    monkeypatch.setenv("DP_INTERFACE_PREC", "high")
    source = _write_checkpoint(tmp_path / "water.pt", water_model(precision="float64"))
    outputs = ("energy", "force", "virial")
    entry = execution.Request(outputs), execution.Target(torch.device("cpu"))
    explicit = tmp_path / "compressed.pt2"
    reason = "requires descriptor precision `float32`"
    with pytest.raises(ValueError, match=reason):
        deploy.freeze(source, explicit, entries=(entry,), compression="required")
    assert not explicit.exists()

    atoms = Atoms(
        "OH2",
        positions=[[0, 0, 0], [0.93, 0.12, -0.17], [-0.28, 0.84, 0.31]],
        cell=[7, 8, 9],
        pbc=True,
    )
    frames = AtomicFrames(atoms.positions, [0, 1, 1], pbc=True, cell=atoms.cell.array)
    with infer.open_session(source, device="cpu") as session:
        reference = session.predict(frames, outputs=outputs)
    virial = reference["virial"][0]
    stress = -(virial + virial.T) / (2 * atoms.get_volume())
    expected = {
        "energy": reference["energy"][0],
        "forces": reference["force"][0],
        "stress": stress.flat[[0, 4, 8, 5, 2, 1]],
    }
    with caplog.at_level(logging.INFO, logger="deepmd.deploy.compression"):
        calculator = DP(source, device="cpu", freeze=True)
    assert any(reason in message for message in caplog.messages)
    path = calculator.artifact.path
    assert inspect(path).compression is None
    for deployed in (calculator, DP(path, device="cpu")):
        atoms.calc = deployed
        actual = atoms.get_properties(list(expected))
        for name, value in expected.items():
            np.testing.assert_allclose(
                actual[name], value, rtol=1e-10, atol=1e-11, equal_nan=False
            )


def test_freeze_requires_separate_destination(tmp_path: Path) -> None:
    """A model file cannot alias its destination; live models need an explicit path."""
    source = tmp_path / "source.pt"
    shutil.copyfile(_CHECKPOINT, source)
    destination = tmp_path / "model.pt2"
    destination.hardlink_to(source)
    with pytest.raises(ValueError, match="conflicts with input"):
        DP(source, freeze=True, destination=destination)
    assert destination.read_bytes() == _CHECKPOINT.read_bytes()
    with pytest.raises(ValueError, match="destination"):
        DP(build(_config("se_e2_a")), freeze=True)


@pytest.mark.cpu_ci
def test_cached_parameter_kind(tmp_path: Path) -> None:
    """Both fresh and cached evaluations reject non-real parameters."""
    config = water_model()
    config["fitting_net"].update(numb_fparam=1, numb_aparam=1)
    path = _write_checkpoint(tmp_path / "params.pt", config)
    atoms = Atoms("OH", positions=[[0, 0, 0], [1, 0, 0]])
    atoms.info.update(fparam=[1.0], aparam=[1.0])
    cached = DP(path, device="cpu")
    energy = cached.get_potential_energy(atoms)
    for name in ("fparam", "aparam"):
        for invalid in (True, 1 + 0j):
            atoms.info[name] = [invalid]
            for calculator in (DP(path, device="cpu"), cached):
                with pytest.raises(ValueError, match=name):
                    calculator.get_potential_energy(atoms)
        atoms.info[name] = [1.0]
        assert cached.get_potential_energy(atoms) == energy
