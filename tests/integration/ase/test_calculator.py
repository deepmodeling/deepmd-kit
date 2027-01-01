# SPDX-License-Identifier: LGPL-3.0-or-later
"""ASE checkpoint export and eager-inference behavior."""

import copy
import gc
import inspect
import json
import logging
import os
import zipfile
from concurrent.futures import (
    ThreadPoolExecutor,
)
from pathlib import (
    Path,
)
from threading import (
    Barrier,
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
from ase.calculators.calculator import (
    PropertyNotImplementedError,
)

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.state import (
    ModelState,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.infer import (
    DeepEval,
    DeepPot,
)
from deepmd.infer.session.base import (
    ModelEvaluator,
)
from deepmd.integrations import (
    single_domain,
)
from deepmd.integrations.ase import (
    DP,
)

from ...cases.models.parameters import (
    resample_zero_parameters,
)
from ...cases.models.water_model import (
    _config,
    _write_checkpoint,
)

_LEVELS = ("DP_CUDA_INFER", "DP_TRITON_INFER", "DP_CUTILE_INFER", "DP_CUTE_INFER")


@pytest.fixture(autouse=True, params=["cpu"])
def inference_device(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> str:
    device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    monkeypatch.setattr(env, "DEVICE", torch.device(device))
    for name in _LEVELS:
        monkeypatch.delenv(name, raising=False)
    return device


@pytest.fixture
def file_freezer(monkeypatch: pytest.MonkeyPatch) -> mock.Mock:
    """Exercise artifact ownership without running threaded compilation."""
    from deepmd.infer.session.loader import (
        LiveWeights,
    )

    model = get_model(_config("dpa1"))

    class FileEvaluator:
        device = torch.device("cpu")

        def __init__(self, model_file: Path) -> None:
            self.model_path = model_file

        def serialize(self) -> str:
            return self.model_path.read_text()

    def restore(source: object, head: str | None, device: object) -> LiveWeights:
        return LiveWeights(model, torch.device("cpu"), {}, {"task": head})

    def load(model_file: Path, **kwargs: object) -> mock.Mock:
        assert model_file.suffix == ".pt2"
        return mock.Mock(
            model_path=model_file,
            session=FileEvaluator(model_file),
            metadata={"bounded_neighbors": False},
            has_spin=False,
            available_outputs=frozenset({"energy", "force", "virial"}),
            get_type_map=mock.Mock(return_value=["O", "H"]),
            get_ntypes=mock.Mock(return_value=2),
        )

    def export(output: str, record: dict, *, compress: bool) -> list[str]:
        Path(output).write_text(record["model_def_script"]["task"] or "Default")
        return []

    freezer = mock.Mock(side_effect=export)
    monkeypatch.setattr(single_domain, "_freeze", freezer)
    monkeypatch.setattr(single_domain, "DeepPot", load)
    monkeypatch.setattr("deepmd.infer.session.loader.restore_live_model", restore)
    return freezer


def test_concurrent_automatic_freeze_loads_each_head(
    tmp_path: Path, file_freezer: mock.Mock
) -> None:
    barrier = Barrier(2)

    def export(output: str, record: dict, *, compress: bool) -> list[str]:
        Path(output).write_text(record["model_def_script"]["task"])
        barrier.wait(timeout=10)
        return []

    file_freezer.side_effect = export

    def construct(head: str) -> DP:
        return DP(tmp_path / "model.pt", head=head, freeze=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(construct, ["first", "second"])
    published = tmp_path / "model-ase_single.pt2"
    assert published.read_text() in {"first", "second"}
    evaluator = first.dp.session
    private = Path(evaluator.model_path)
    published.write_text("external overwrite")
    assert evaluator.serialize() == "first"
    assert second.dp.session.serialize() == "second"
    del first
    gc.collect()
    assert private.exists()
    del evaluator
    gc.collect()
    assert not private.parent.exists()


def test_automatic_freeze_beside_link(tmp_path: Path, file_freezer: mock.Mock) -> None:
    """The checkpoint link selects the destination without changing its target."""
    shared = tmp_path / "shared"
    shared.mkdir()
    checkpoint = shared / "original.pt"
    checkpoint.touch()
    previous = shared / "original-ase_single.pt2"
    previous.write_text("shared")
    job = tmp_path / "job"
    (job / "sub").mkdir(parents=True)
    (job / "alias.pt").symlink_to(checkpoint)
    link = tmp_path / "link"
    link.symlink_to(job / "sub", target_is_directory=True)
    DP(link / ".." / "alias", freeze=True)
    assert (job / "alias-ase_single.pt2").read_text() == "Default"
    assert previous.read_text() == "shared"


@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_automatic_freeze_protects_input(
    tmp_path: Path, file_freezer: mock.Mock, link: str
) -> None:
    """A published name cannot also identify the checkpoint being frozen."""
    source = tmp_path / "model.pt"
    output = tmp_path / "model-ase_single.pt2"
    output.write_text("checkpoint")
    if link == "symlink":
        source.symlink_to(output)
    else:
        source.hardlink_to(output)
    with pytest.raises(ValueError, match="conflicts with input"):
        DP(source, freeze=True)
    file_freezer.assert_not_called()
    assert source.read_text() == output.read_text() == "checkpoint"


@pytest.mark.parametrize("stage", ["export", "load", "bind", "publish"])
def test_failed_automatic_freeze_preserves_published_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    file_freezer: mock.Mock,
    caplog: pytest.LogCaptureFixture,
    stage: str,
) -> None:
    output = tmp_path / "model-ase_single.pt2"
    output.write_text("original")

    def fail_export(output: str, record: dict, **kwargs: object) -> None:
        Path(output).write_text("incomplete")
        raise RuntimeError("export failed")

    def fail_load(model_file: Path, **kwargs: object) -> object:
        raise RuntimeError("load failed")

    if stage == "export":
        file_freezer.side_effect = fail_export
    elif stage == "load":
        monkeypatch.setattr(single_domain, "DeepPot", fail_load)
    elif stage == "publish":
        monkeypatch.setattr(
            Path, "replace", mock.Mock(side_effect=RuntimeError("publish failed"))
        )
    caplog.set_level(logging.INFO, logger="deepmd.citation")
    failure = (
        pytest.raises(ValueError, match="type index")
        if stage == "bind"
        else pytest.raises(RuntimeError, match=f"{stage} failed")
    )
    with failure:
        DP(
            tmp_path / "model.pt",
            freeze=True,
            type_dict={"O": 2} if stage == "bind" else None,
        )
    assert "Please cite" not in caplog.text
    assert output.read_text() == "original"
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("skin", [-1.0, float("inf"), float("nan")])
def test_invalid_neighbor_skin_rejected(skin: float) -> None:
    with pytest.raises(ValueError, match="neighbor_skin"):
        DP("unused.pt", neighbor_skin=skin)


@pytest.mark.parametrize(
    ("kind", "inference_device"),
    [
        ("dpa4", "cpu"),
        ("dpa4c", "cuda"),
        ("se_e2_a", "cpu"),
        ("se_e2_a", "cuda"),
    ],
    indirect=["inference_device"],
)
def test_cached_neighbors_and_types_match_fresh_evaluation(
    tmp_path: Path, kind: str, inference_device: str
) -> None:
    checkpoint = _write_checkpoint(tmp_path / "model.pt", _config(kind))
    options = (
        {"nlist_backend": "vesin"}
        if kind == "se_e2_a"
        else {"neighbor_graph_method": "vesin"}
    )
    cached = DP(checkpoint, **options)
    fresh = DP(checkpoint, neighbor_skin=0.0, **options)
    positions = np.array([[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [-0.3, 0.8, 0.0]])
    previous = None
    for step in range(5):
        points = positions.copy()
        points[1, 0] += 0.1 * min(step, 2)
        symbols = "OH2" if step < 2 else "HOH"
        # At fixed positions the nearest x image moves from outside the
        # neighbor skin to within the shortest model cutoff (3 Å).
        cell = [8.0 if step < 3 else 3.8, 8.0, 8.0]
        if step == 4:
            cached.type_dict.update(O=1, H=0)
            fresh = DP(fresh.dp, type_dict={"O": 1, "H": 0})
        atoms = Atoms(symbols, positions=points, cell=cell, pbc=True)
        results = []
        for calculator in (cached, fresh):
            atoms.calc = calculator
            results.append(
                (atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress())
            )
        fp32 = kind == "dpa4c" or inference_device == "cuda"
        rtol, atol = (1e-4, 1e-5) if fp32 else (1e-7, 1e-8)
        for actual, expected in zip(*results, strict=True):
            np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)
        if step == 3:
            assert not np.allclose(results[1][1], previous[1][1], rtol=rtol, atol=atol)
        if step == 4:
            assert not np.isclose(results[0][0], previous[0][0], rtol=rtol, atol=atol)
        previous = results


def test_calculator_input_snapshot() -> None:
    """In-place edits invalidate physical inputs and leave unrelated fields alone."""
    model = get_model(_config("dpa4c")).eval()
    resample_zero_parameters(model, seed=17, scale=0.05)
    model.enable_hessian()
    calc = DP(DeepPot(model, neighbor_skin=1.0, auto_batch_size=False))
    atoms = Atoms("OH", positions=[[0, 0, 0], [1, 0, 0]], cell=[8] * 3, pbc=True)
    atoms.calc = calc
    assert calc.dp.has_hessian
    reference = calc.dp.predict(
        atoms.positions, atoms.cell.array, [0, 1], output="force"
    )
    assert np.max(np.abs(reference["force"])) > 1e-8
    with mock.patch.object(calc.dp, "predict", wraps=calc.dp.predict) as evaluate:
        np.testing.assert_allclose(atoms.get_forces(), reference["force"][0])
        assert set(evaluate.call_args.kwargs["output"]) == {"energy", "force"}
        atoms.get_potential_energy()
        assert evaluate.call_count == 1 and "virial" not in calc.results
        atoms.get_stress()
        assert evaluate.call_count == 2
        atoms.positions[1, 0] += 0.01
        atoms.get_forces()
        atoms.get_stress()
        assert evaluate.call_count == 3
        atoms.pbc[1] = False
        with pytest.raises(ValueError, match="fully periodic"):
            atoms.get_forces()
        assert evaluate.call_count == 3
        atoms.pbc = False
        atoms.get_forces()
        assert "stress" not in calc.results
    calc.reset()
    with mock.patch.object(torch.autograd, "grad", wraps=torch.autograd.grad) as grad:
        atoms.get_potential_energy()
        grad.assert_not_called()
    assert "forces" not in calc.results
    atoms.get_forces()
    assert "virial" not in calc.results
    atoms.positions[1, 0] += 0.01
    atoms.get_potential_energy()
    assert "forces" in calc.results
    atoms.set_initial_charges([1.0, -1.0])
    atoms.set_initial_magnetic_moments([1.0, 0.0])
    atoms.positions[1, 0] += 1e-12
    assert not calc.check_state(atoms, tol=1e-10)
    assert calc.check_state(atoms) == ["positions"]
    atoms.get_forces()
    assert np.array_equal(calc.get_atoms().positions, atoms.positions)
    calc.calculate()
    for key in ("fparam", "aparam", "charge_spin"):
        atoms.info[key] = np.array([1.0, 2.0])
        assert calc.check_state(atoms) == [key]
        del atoms.info[key]
    calc.atoms.info["charge_spin"] = np.array([0.0, 1.0])
    other = calc.get_atoms()
    other.info["charge_spin"][0] += 1
    assert calc.check_state(other) == ["charge_spin"]


def test_atomic_parameters_follow_atom_order() -> None:
    """Slicing and in-place edits preserve the association with each atom."""
    config = _config("dpa4c")
    config["fitting_net"]["numb_aparam"] = 1
    model = get_model(config).eval()
    resample_zero_parameters(model, seed=17, scale=0.05)
    atoms = Atoms("OH2", positions=[[0, 0, 0], [0.8, 0.5, 0], [0.4, 1.3, 0.5]])
    atoms.set_array("aparam", np.array([0.25, 0.5, 0.75]))
    with DeepPot(model) as potential:
        calc = atoms.calc = DP(potential)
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


def test_charge_spin_cache() -> None:
    """Equal-valued booleans and complex inputs cannot reuse a valid prediction."""
    config = _config("dpa4")
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0, 1])
    atoms = Atoms("OH", positions=[[0, 0, 0], [1, 0, 0]])
    with DeepPot(get_model(config)) as dp:
        atoms.calc = DP(dp)
        atoms.info["charge_spin"] = [0, 1]
        energy = atoms.get_potential_energy()
        for invalid in ([False, 1], [0, 1 + 0j]):
            atoms.info["charge_spin"] = invalid
            with pytest.raises(ValueError, match="real integers"):
                atoms.get_potential_energy()
        atoms.info["charge_spin"] = [0.0, 1.0]
        assert not atoms.calc.check_state(atoms)
        assert atoms.get_potential_energy() == energy


@pytest.fixture
def periodic() -> Atoms:
    """A structure with a mutable physical condition and a live calculator."""
    config = _config("dpa4c")
    config["fitting_net"]["numb_fparam"] = 1
    return Atoms(
        "OH",
        positions=[[0, 0, 0], [1, 0, 0]],
        cell=[8.0, 8.0, 8.0],
        pbc=True,
        info={"fparam": np.array([1.0])},
        calculator=DP(DeepPot(get_model(config))),
    )


def test_nonperiodic_stress_failure(periodic: Atoms) -> None:
    """Non-periodic stress cannot trigger or retain a cell derivative."""
    atoms = periodic.copy()
    calc = atoms.calc = periodic.calc
    atoms.pbc = False
    with mock.patch.object(calc.dp, "predict", wraps=calc.dp.predict) as evaluate:
        with pytest.raises(PropertyNotImplementedError):
            atoms.get_stress()
        evaluate.assert_not_called()
        first_energy = atoms.get_potential_energy()
        with pytest.raises(PropertyNotImplementedError):
            atoms.get_stress()
        assert atoms.get_potential_energy() == first_energy
        assert evaluate.call_count == 1
    atoms.positions[1, 0] += 0.05
    with mock.patch.object(torch.autograd, "grad", wraps=torch.autograd.grad) as grad:
        assert atoms.get_potential_energy() != first_energy
        grad.assert_not_called()

    # A stress request at fixed periodic geometry only persists for periodic cells.
    periodic.get_forces()
    periodic.get_stress()
    periodic.pbc = False
    with mock.patch.object(calc.dp, "predict", wraps=calc.dp.predict) as evaluate:
        periodic.get_forces()
        with pytest.raises(PropertyNotImplementedError):
            periodic.get_stress()
        assert evaluate.call_count == 1
        assert "virial" not in evaluate.call_args.kwargs["output"]
    assert "stress" not in calc.results
    assert "virial" not in calc.results
    virial = calc.get_property("virial", periodic)
    assert virial.shape == (3, 3) and np.isfinite(virial).all()


def test_failed_structure_switch(periodic: Atoms) -> None:
    """Direct evaluation retains committed results, whereas ASE clears changed inputs."""
    calc = periodic.calc
    periodic_energy = periodic.get_potential_energy()
    other = periodic.copy()
    other.positions[1, 0] += 0.25
    other.info["fparam"] = np.array([1.0, 2.0])
    with pytest.raises(RuntimeError):
        calc.calculate(
            other, properties=["energy"], system_changes=["positions", "fparam"]
        )
    assert calc.check_state(other) == ["positions", "fparam"]
    assert calc.check_state(periodic) == []
    assert calc.results["energy"] == periodic_energy
    other.calc = calc
    with pytest.raises(RuntimeError):
        other.get_potential_energy()
    assert calc.atoms is None and calc.results == {}

    assert periodic.get_potential_energy() == periodic_energy
    periodic.positions[1, 0] += 0.2
    periodic.cell[:] = 0.0
    with pytest.raises(ValueError):
        calc.calculate(
            periodic, properties=["energy"], system_changes=["positions", "cell"]
        )
    assert calc.check_state(periodic) == ["positions", "cell"]
    periodic.cell = [8.0, 8.0, 8.0]
    periodic.numbers[0] = 6
    with pytest.raises(KeyError):
        calc.calculate(
            periodic, properties=["energy"], system_changes=["positions", "numbers"]
        )
    assert calc.check_state(periodic) == ["positions", "numbers"]
    periodic.numbers[0] = 8
    periodic.positions[1, 0] -= 0.2
    assert calc.check_state(periodic) == []
    assert periodic.get_potential_energy() == periodic_energy
    assert periodic.get_forces().shape == (2, 3)
    assert periodic.get_stress().shape == (6,)

    calc.type_dict = {"O": 1, "H": 0}
    with pytest.raises(RuntimeError):
        calc.calculate(
            other,
            properties=["energy"],
            system_changes=["positions", "numbers", "fparam"],
        )
    assert "numbers" in calc.check_state(periodic)

    calc.type_dict["O"] = 0
    changed = calc.get_potential_energy()
    assert changed != periodic_energy
    assert periodic.get_potential_energy() == changed
    for invalid in (False, 0.0, -1, 0.5, 2):
        calc.type_dict["H"] = invalid
        with pytest.raises(ValueError, match="type index"):
            calc.get_potential_energy()
        calc.type_dict["H"] = 0
        assert periodic.get_potential_energy() == changed
    calc.type_dict.update(O=0, H=np.int32(1))
    assert periodic.get_potential_energy() == periodic_energy


def test_failed_property_request(periodic: Atoms) -> None:
    """A failed force request neither loses energy nor schedules future derivatives."""
    calc = periodic.calc
    calc.use_cache = True
    energy = periodic.get_potential_energy()
    with mock.patch.object(calc.dp, "predict", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            periodic.get_forces()
        assert periodic.get_potential_energy() == energy
    periodic.info["fparam"][0] = 2.0
    assert calc.check_state(periodic) == ["fparam"]
    with mock.patch.object(torch.autograd, "grad", wraps=torch.autograd.grad) as grad:
        periodic.get_potential_energy()
        grad.assert_not_called()


def test_checkpoint_default_warns_without_export(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    checkpoint = _write_checkpoint(tmp_path / "model.pt", _config("dpa4c"))
    with caplog.at_level(logging.WARNING, logger="deepmd.integrations.ase"):
        calculator = DP(checkpoint)

    assert calculator.dp.session.model_path == str(checkpoint)
    assert not checkpoint.with_name("model-ase_single.pt2").exists()
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.name == "deepmd.integrations.ase"
    ]
    assert len(warnings) == 1
    assert "slower" in warnings[0].lower()
    assert "freeze=True" in warnings[0]
    assert ".pt2" in warnings[0]


def test_automatic_freeze_reuses_kernel_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nvidia_target: torch.device
) -> None:
    from deepmd.execution.runtime.target import (
        kernel_setting,
    )
    from deepmd.export import (
        snapshot,
    )

    checkpoint = _write_checkpoint(
        tmp_path / "model.pt", _config("dpa4"), head="branch"
    )
    expected = {"DP_CUDA_INFER": "2", "DP_TRITON_INFER": "3"}
    for name, value in expected.items():
        monkeypatch.setenv(name, value)

    def capture(
        selected: snapshot.ExportSnapshot, *, do_atomic_virial: bool, with_comm: bool
    ) -> None:
        assert selected.lower_kind in ("graph", "dpa_canonical")
        assert do_atomic_virial and not with_comm
        assert {name: kernel_setting(name) for name in expected} == expected
        assert {name: os.environ[name] for name in expected} == expected
        raise RuntimeError("stop before tracing")

    # Only the export target is CUDA. Tracing parameters stay on the host.
    monkeypatch.setattr(snapshot, "backend_device", lambda device: nvidia_target)
    monkeypatch.setattr(snapshot, "prepare_model", capture)
    with pytest.raises(RuntimeError, match="stop before tracing"):
        DP(checkpoint, freeze=True, head="branch")
    assert {name: os.environ[name] for name in expected} == expected


@pytest.mark.parametrize(
    ("head", "expected"),
    [("materialalias", "first"), (None, "second"), ("Default", None)],
)
def test_freeze_uses_one_snapshot(
    tmp_path: Path, head: str | None, expected: str | None
) -> None:
    """Alias resolution, bias and task identity survive replacement of the source."""
    from deepmd.execution.bindings.records import (
        deserialize_export_model,
    )

    config = _config("dpa1")
    if expected is None:
        chosen = get_model(copy.deepcopy(config))
        params = config
        wrapper = ModelState(chosen, model_params=params)
    else:
        branches = {
            "first": {**config, "model_branch_alias": ["MaterialAlias"]},
            "second": {**config, "model_branch_alias": ["Default"]},
        }
        models = {
            name: get_model(copy.deepcopy(branch)) for name, branch in branches.items()
        }
        with torch.no_grad():
            models["first"].atomic_model.out_bias.fill_(1.5)
            models["second"].atomic_model.out_bias.fill_(-2.0)
        params = {**branches[expected], "task": expected}
        chosen = models[expected]
        wrapper = ModelState(models, model_params={"model_dict": branches})
    checkpoint = tmp_path / "model.pt"
    torch.save({"model": wrapper.state_dict()}, checkpoint)
    if expected is not None:
        atoms = Atoms("OH", positions=[[0, 0, 0], [1, 1, 1]], cell=[10] * 3, pbc=True)
        atoms.calc = DP(checkpoint, head=head)
        with DeepPot(checkpoint, head=expected) as reference:
            named = reference.predict(atoms.positions, atoms.cell.array, [0, 1])
        np.testing.assert_array_equal(atoms.get_forces(), named["force"][0])
        np.testing.assert_array_equal(
            atoms.get_potential_energy(), named["energy"][0, 0]
        )

    load = torch.load

    def read_once(path: str, **kwargs: object) -> dict:
        data = load(path, **kwargs)
        checkpoint.rename(checkpoint.with_suffix(".moved"))
        return data

    with (
        mock.patch("torch.load", side_effect=read_once) as read,
        mock.patch.object(single_domain, "DeepPot", wraps=DeepPot) as load_potential,
        mock.patch.object(
            single_domain,
            "_freeze",
            side_effect=RuntimeError("stop before tracing"),
        ) as export,
        pytest.raises(RuntimeError, match="stop before tracing"),
    ):
        DP(checkpoint, head=head, freeze=True)
    read.assert_called_once()
    load_potential.assert_not_called()
    export.assert_called_once()
    record = export.call_args.args[1]
    assert record["model_def_script"] == params
    assert record["lower_input_kind"] == "graph"
    model = deserialize_export_model(record)
    torch.testing.assert_close(model.get_out_bias(), chosen.get_out_bias())


@pytest.mark.parametrize(("kind", "freeze"), [("se_e2_a", False), ("dpa3", True)])
def test_bounded_checkpoint_keeps_eager_inference(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, kind: str, freeze: bool
) -> None:
    checkpoint = _write_checkpoint(tmp_path / "model.pt", _config(kind))
    with caplog.at_level(logging.WARNING, logger="deepmd.integrations.ase"):
        calculator = DP(checkpoint, freeze=freeze)
    assert calculator.dp.session.model_path == str(checkpoint)
    assert calculator.dp.session.metadata["lower_input_kind"] == "graph"
    assert calculator.dp.session.metadata["bounded_neighbors"]
    assert not any(
        record.name == "deepmd.integrations.ase" for record in caplog.records
    )
    assert not checkpoint.with_name("model-ase_single.pt2").exists()


@pytest.mark.parametrize(
    ("kind", "inference_device", "exclude_pairs"),
    [
        pytest.param("dpa2", "cpu", False, marks=pytest.mark.cpu_ci),
        pytest.param("dpa4", "cpu", True, marks=pytest.mark.cpu_ci),
        ("dpa4", "cuda", True),
        pytest.param("dpa4c", "cpu", False, marks=pytest.mark.cpu_ci),
        ("dpa4c", "cuda", False),
    ],
    indirect=["inference_device"],
)
def test_automatic_freeze_single_artifact_matches_eager(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    kind: str,
    inference_device: str,
    exclude_pairs: bool,
) -> None:
    config = _config(kind)
    atoms = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [-0.3, 0.8, 0.0]],
        cell=[8.0, 8.0, 8.0],
        pbc=True,
    )
    if kind == "dpa2":
        # The dimer supplies 30 directed edges. Both axes of the gradient
        # scatter span a full vector tile on AVX2 and AVX512.
        config["descriptor"]["repformer"]["g1_dim"] = 16
        partner = atoms.copy()
        partner.translate([0.1, 0.2, 2.4])
        atoms += partner
    options = {}
    if exclude_pairs:
        config["descriptor"]["sel"] = [1, 0]
        config["pair_exclude_types"] = [[0, 1]]
        options["neighbor_graph_method"] = "vesin"
        # Each H has two H neighbors after excluding O-H, exceeding sum(sel).
        atoms += Atoms("H", positions=[[0.2, -0.85, 0.2]])
    checkpoint = _write_checkpoint(tmp_path / "model.pt", config)
    original = checkpoint.read_bytes()

    def evaluate() -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        return (
            atoms.get_potential_energy(),
            atoms.get_forces(),
            atoms.get_stress(),
            atoms.calc.results["virial"],
        )

    atoms.calc = DP(checkpoint, **options)
    expected = evaluate()
    fp32 = inference_device == "cuda" or kind == "dpa4c"
    rtol, atol = (1e-4, 1e-5) if fp32 else (1e-6, 1e-8)
    if exclude_pairs:
        np.testing.assert_array_equal(expected[1][0], 0.0)
        wide = torch.load(checkpoint, map_location="cpu", weights_only=True)
        wide["model"]["_extra_state"]["model_params"]["descriptor"]["sel"] = [4, 4]
        wide_path = tmp_path / "wide.pt"
        torch.save(wide, wide_path)
        atoms.calc = DP(wide_path, neighbor_graph_method="dense")
        for reference, result in zip(evaluate(), expected, strict=True):
            np.testing.assert_allclose(result, reference, rtol=rtol, atol=atol)
    caplog.clear()
    caplog.set_level(logging.INFO, logger="deepmd.citation")
    with mock.patch(
        "torch._inductor.aoti_compile_and_package",
        wraps=torch._inductor.aoti_compile_and_package,
    ) as compile_package:
        atoms.calc = DP(checkpoint, freeze=True, **options)
    assert compile_package.call_count == 1
    if kind == "dpa4c":
        exported = compile_package.call_args.args[0]
        targets = {str(node.target) for node in exported.graph_module.graph.nodes}
        assert any("dpa4c_" in target and "compress" in target for target in targets)
    frozen = tmp_path / "model-ase_single.pt2"
    assert checkpoint.read_bytes() == original
    private = Path(atoms.calc.dp.session.model_path)
    assert private != frozen
    assert private.read_bytes() == frozen.read_bytes()
    with zipfile.ZipFile(frozen) as archive:
        metadata = json.loads(archive.read("model/extra/metadata.json"))
        assert metadata["has_comm_artifact"] is False
        assert "model/data/deepmd/forward_lower_with_comm.pt2" not in archive.namelist()
    actual = evaluate()
    assert np.max(np.abs(expected[1])) > 1e-8
    for reference, result in zip(expected, actual, strict=True):
        np.testing.assert_allclose(result, reference, rtol=rtol, atol=atol)
    assert not any(
        record.name == "deepmd.integrations.ase" and record.levelno >= logging.WARNING
        for record in caplog.records
    )
    atoms.calc = DP(frozen, freeze=True)
    reload_tol = 1e-6 if fp32 else 1e-12
    np.testing.assert_allclose(
        atoms.get_forces(), actual[1], rtol=reload_tol, atol=reload_tol
    )
    assert not (tmp_path / "model-ase_single-ase_single.pt2").exists()
    assert caplog.text.count("Please cite DeePMD-kit") == 1
    for key in metadata["citation_keys"]:
        assert caplog.text.count("{" + key + ",") == 1


def test_predict_signature_and_host_cell_boundaries() -> None:
    """Public predict omits private version parameters and validates periodic cells."""
    assert "_input_versions" not in inspect.signature(DeepEval.predict).parameters
    assert "_input_versions" not in inspect.signature(DeepPot.predict).parameters
    assert "_input_versions" not in inspect.signature(ModelEvaluator.eval).parameters

    model = get_model(_config("dpa4c")).eval()
    calc = DP(DeepPot(model, auto_batch_size=False))
    atoms = Atoms("OH", positions=[[0, 0, 0], [1, 0, 0]], cell=[8] * 3, pbc=True)
    atoms.calc = calc
    with mock.patch.object(calc.dp, "predict", wraps=calc.dp.predict) as predict:
        periodic_energy = atoms.get_potential_energy()
        assert "_input_versions" not in predict.call_args.kwargs

    # Non-periodic structures ignore a zero cell matrix.
    isolated = Atoms("OH", positions=[[0, 0, 0], [1, 0, 0]], cell=[0] * 3, pbc=False)
    isolated.calc = calc
    isolated_energy = isolated.get_potential_energy()
    assert np.isfinite(isolated_energy)

    # Valid oblique cells with relative volume below 1e-6 remain accepted.
    oblique = Atoms(
        "OH",
        positions=[[0, 0, 0], [1, 0, 0]],
        cell=[[15000.0, 0.0, 0.0], [15000.0, 10.0, 0.0], [15000.0, 10.0, 10.0]],
        pbc=True,
    )
    oblique.calc = calc
    assert oblique.get_potential_energy() == pytest.approx(periodic_energy, rel=1e-6)

    # Return to periodic, then reject singular and nonfinite cells without losing state.
    assert atoms.get_potential_energy() == periodic_energy
    bad_cells = (
        np.zeros((3, 3)),
        np.array([[2.0, 2.0, 0.0], [2.0, 2.0, 0.0], [0.0, 0.0, 3.0]]),
        np.diag([np.nan, 8.0, 8.0]),
        np.diag([np.inf, 8.0, 8.0]),
    )
    for bad in bad_cells:
        candidate = atoms.copy()
        candidate.set_cell(bad)
        with pytest.raises(ValueError, match="nonfinite or singular"):
            calc.calculate(candidate, properties=["energy"], system_changes=["cell"])
        assert calc.results["energy"] == periodic_energy

    # Empty periodic structures still validate the cell, then recover cleanly.
    empty_bad = Atoms("", cell=[0] * 3, pbc=True)
    with pytest.raises(ValueError, match="nonfinite or singular"):
        calc.calculate(empty_bad, properties=["energy"], system_changes=["cell"])
    empty_ok = Atoms("", cell=[8] * 3, pbc=True)
    empty_ok.calc = calc
    assert empty_ok.get_potential_energy() == 0.0
    assert atoms.get_potential_energy() == periodic_energy
