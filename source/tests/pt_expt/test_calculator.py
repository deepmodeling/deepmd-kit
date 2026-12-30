# SPDX-License-Identifier: LGPL-3.0-or-later
"""ASE checkpoint export and eager-inference behavior."""

import copy
import gc
import json
import logging
import os
import sys
import zipfile
from collections.abc import (
    Callable,
)
from concurrent.futures import (
    ThreadPoolExecutor,
)
from functools import (
    partial,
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

from deepmd import calculator as calculator_module
from deepmd.calculator import (
    DP,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.pt_expt.export import (
    serialization,
)
from deepmd.pt_expt.runtime import (
    env,
)

from ..common.sezm_config import (
    _tiny_sezm_model_params,
    _tiny_sezm_native_spin_model_params,
)
from .compile_utils import (
    _COMPILE_SUPPORT_ERROR,
)
from .model.test_dpa4_export import (
    _DPA4_CONFIG,
)
from .model.test_dpa4c_graph_lower import _config as dpa4c_config
from .model.test_export_with_comm import (
    _DPA3_CONFIG,
)
from .model.test_graph_export_with_comm import (
    DPA1_CONFIG,
    DPA2_CONFIG,
)
from .test_dp_freeze import (
    model_se_e2_a,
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
    for name in (*_LEVELS, "DP_COMPILE_INFER"):
        monkeypatch.delenv(name, raising=False)
    return device


def _config(kind: str) -> dict:
    if kind in ("pt", "pt-dpa4"):
        config = _tiny_sezm_model_params()
        if kind == "pt-dpa4":
            config["type"] = config["descriptor"]["type"] = "dpa4"
    elif kind == "dpa4":
        config = copy.deepcopy(_DPA4_CONFIG)
        config["descriptor"].update(channels=4, n_radial=3, lmax=1, n_blocks=1)
        config["fitting_net"]["neuron"] = [8]
    elif kind == "dpa4c":
        config = dpa4c_config()
        config["descriptor"].update(channels=8, lmax=2, precision="float32")
        config["fitting_net"]["neuron"] = [8]
        config["fitting_net"]["precision"] = "float32"
    else:
        config = copy.deepcopy(
            {
                "dpa1": DPA1_CONFIG,
                "dpa2": DPA2_CONFIG,
                "dpa3": _DPA3_CONFIG,
                "dense": model_se_e2_a,
                "pt-dense": model_se_e2_a,
            }[kind]
        )
    config["type_map"] = ["O", "H"]
    if kind in ("dense", "pt-dense"):
        config["descriptor"]["sel"] = config["descriptor"]["sel"][:2]
    if env.DEVICE.type == "cuda":
        config["descriptor"]["precision"] = "float32"
        config["fitting_net"]["precision"] = "float32"
        if kind in ("pt", "pt-dpa4", "dpa4"):
            config["descriptor"]["channels"] = 32
    return config


def _write_checkpoint(
    path: Path,
    kind: str,
    head: str | None = None,
    *,
    config: dict | None = None,
) -> Path:
    if kind.startswith("pt"):
        from deepmd.pt.model.model import (
            get_model,
        )
        from deepmd.pt.train.wrapper import ModelWrapper as ModelState
    else:
        from deepmd.pt_expt.model.get_model import (
            get_model,
        )
        from deepmd.pt_expt.model.state import (
            ModelState,
        )

    params = _config(kind) if config is None else copy.deepcopy(config)
    model = get_model(copy.deepcopy(params)).to("cpu").eval()
    generator = torch.Generator(device="cpu").manual_seed(17)
    with torch.no_grad():
        for parameter in model.parameters():
            if torch.count_nonzero(parameter) == 0:
                parameter.copy_(
                    0.05
                    * torch.randn(
                        parameter.shape,
                        generator=generator,
                        dtype=parameter.dtype,
                        device="cpu",
                    )
                )
    wrapper = ModelState(
        model if head is None else {head: model},
        model_params=params if head is None else {"model_dict": {head: params}},
    )
    torch.save({"model": wrapper.state_dict()}, path)
    return path


@pytest.fixture
def file_freezer(monkeypatch: pytest.MonkeyPatch) -> mock.Mock:
    """Exercise artifact ownership without running threaded compilation."""

    class FileEvaluator:
        def __init__(self, model_file: str, head: str | None) -> None:
            self.model_path = model_file
            self.head = head

        def graph_freezer(self, freeze_requested: bool) -> Callable[[str], list[str]]:
            return partial(freezer, head=self.head)

        def serialize(self) -> str:
            return Path(self.model_path).read_text()

    def load(model_file: str, head: str | None = None, **kwargs: object) -> mock.Mock:
        return mock.Mock(
            deep_eval=FileEvaluator(model_file, head),
            get_type_map=mock.Mock(return_value=["O", "H"]),
            get_ntypes=mock.Mock(return_value=2),
        )

    def export(output: str, *, head: str | None) -> list[str]:
        Path(output).write_text(head or "Default")
        return []

    freezer = mock.Mock(side_effect=export)

    monkeypatch.setattr(calculator_module, "DeepPot", load)
    return freezer


def test_automatic_freeze_retains_owned_artifact(
    tmp_path: Path, file_freezer: mock.Mock
) -> None:
    checkpoint = tmp_path / "model.pt"
    with mock.patch(
        "deepmd.pretrained.download.resolve_model_path", return_value=checkpoint
    ):
        first = DP("DPA-3.2-5M", head="first", freeze=True)
    second = DP(checkpoint, head="second", freeze=True)
    evaluator = first.dp.deep_eval
    private = Path(evaluator.model_path)
    assert evaluator.serialize() == "first"
    assert second.dp.deep_eval.serialize() == "second"
    assert (tmp_path / "model-ase_single.pt2").read_text() == "second"
    (tmp_path / "model-ase_single.pt2").write_text("external overwrite")
    assert evaluator.serialize() == "first"
    assert second.dp.deep_eval.serialize() == "second"
    del first
    gc.collect()
    assert private.exists()
    del evaluator
    gc.collect()
    assert not private.parent.exists()


def test_concurrent_automatic_freeze_loads_each_head(
    tmp_path: Path, file_freezer: mock.Mock
) -> None:
    barrier = Barrier(2)

    def export(output: str, *, head: str) -> list[str]:
        Path(output).write_text(head)
        barrier.wait(timeout=10)
        return []

    file_freezer.side_effect = export

    def construct(head: str) -> DP:
        return DP(tmp_path / "model.pt", head=head, freeze=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(construct, ["first", "second"])
    assert first.dp.deep_eval.serialize() == "first"
    assert second.dp.deep_eval.serialize() == "second"
    assert (tmp_path / "model-ase_single.pt2").read_text() in {"first", "second"}


@pytest.mark.parametrize("stage", ["export", "load", "publish"])
def test_failed_automatic_freeze_preserves_published_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    file_freezer: mock.Mock,
    caplog: pytest.LogCaptureFixture,
    stage: str,
) -> None:
    output = tmp_path / "model-ase_single.pt2"
    output.write_text("original")

    def fail_export(output: str, **kwargs: object) -> None:
        Path(output).write_text("incomplete")
        raise RuntimeError("export failed")

    load = calculator_module.DeepPot

    def fail_load(model_file: str, **kwargs: object) -> object:
        if model_file.endswith(".pt2"):
            raise RuntimeError("load failed")
        return load(model_file, **kwargs)

    if stage == "export":
        file_freezer.side_effect = fail_export
    elif stage == "load":
        monkeypatch.setattr(calculator_module, "DeepPot", fail_load)
    else:
        monkeypatch.setattr(
            Path, "replace", mock.Mock(side_effect=RuntimeError("publish failed"))
        )
    caplog.set_level(logging.INFO, logger="deepmd.utils.bibliography")
    with pytest.raises(RuntimeError, match=f"{stage} failed"):
        DP(tmp_path / "model.pt", freeze=True)
    assert "Please cite" not in caplog.text
    assert output.read_text() == "original"
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("skin", [None, 0.75])
def test_graph_neighbor_options_reach_evaluator(
    tmp_path: Path, skin: float | None
) -> None:
    checkpoint = _write_checkpoint(tmp_path / "model.pt", "dpa4")
    options = {"neighbor_skin": skin} if skin is not None else {}
    with mock.patch("deepmd.calculator.DeepPot", wraps=DeepPot) as deep_pot:
        DP(checkpoint, neighbor_graph_method="vesin", **options)
    deep_pot.assert_called_once_with(
        str(checkpoint.resolve()),
        auto_batch_size=False,
        neighbor_list=None,
        head=None,
        nlist_backend="auto",
        neighbor_graph_method="vesin",
        neighbor_skin=1.0 if skin is None else skin,
    )


def test_pt_freeze_rejects_nonportable_spin(tmp_path: Path) -> None:
    """The PT native-spin wrapper cannot be exported as a spin-free model."""
    checkpoint = _write_checkpoint(
        tmp_path / "native.pt", "pt", config=_tiny_sezm_native_spin_model_params()
    )
    assert DP(checkpoint).dp.has_spin
    with pytest.raises(RuntimeError, match="sezm_native_spin"):
        DP(checkpoint, freeze=True)
    assert not (tmp_path / "native-ase_single.pt2").exists()


@pytest.mark.parametrize("skin", [-1.0, float("inf"), float("nan")])
def test_invalid_neighbor_skin_rejected(skin: float) -> None:
    with pytest.raises(ValueError, match="neighbor_skin"):
        DP("unused.pt", neighbor_skin=skin)


@pytest.mark.parametrize(
    ("kind", "inference_device"),
    [
        ("pt", "cpu"),
        ("pt-dpa4", "cuda"),
        ("dpa4", "cpu"),
        ("dpa4c", "cuda"),
        ("dpa1", "cpu"),
        ("dpa2", "cuda"),
        ("pt-dense", "cpu"),
        ("dense", "cuda"),
    ],
    indirect=["inference_device"],
)
def test_cached_neighbors_and_types_match_fresh_evaluation(
    tmp_path: Path, kind: str, inference_device: str
) -> None:
    checkpoint = _write_checkpoint(tmp_path / "model.pt", kind)
    options = (
        {"nlist_backend": "vesin"}
        if kind in ("pt-dense", "dense")
        else {"neighbor_graph_method": "vesin"}
    )
    cached = DP(checkpoint, **options)
    fresh = DP(checkpoint, neighbor_skin=0.0, **options)
    positions = np.array([[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [-0.3, 0.8, 0.0]])
    for step in range(5):
        points = positions.copy()
        points[1, 0] += 0.1 * step
        symbols = "OH2" if step < 2 else "HOH"
        cell = [8.0, 8.0, 8.0] if step < 3 else [7.5, 8.0, 8.0]
        if step == 4:
            cached.type_dict = fresh.type_dict = {"O": 1, "H": 0}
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


def test_calculator_input_snapshot(tmp_path: Path) -> None:
    """In-place edits invalidate physical inputs and leave unrelated fields alone."""
    path = _write_checkpoint(tmp_path / "model.pt", "dpa4")
    calc = DP(path)
    atoms = Atoms("OH", positions=[[0, 0, 0], [1, 0, 0]], cell=[8] * 3, pbc=True)
    atoms.calc = calc
    with mock.patch.object(calc.dp, "eval", wraps=calc.dp.eval) as evaluate:
        atoms.get_potential_energy()
        atoms.get_forces()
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
    atoms.get_forces()
    assert "virial" not in calc.results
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


@pytest.mark.parametrize("kind", ["pt-dpa4", "dpa4", "dpa4c"])
def test_checkpoint_default_warns_without_export(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, kind: str
) -> None:
    checkpoint = _write_checkpoint(tmp_path / "model.pt", kind)
    with caplog.at_level(logging.WARNING, logger="deepmd.calculator"):
        calculator = DP(checkpoint)

    assert calculator.dp.deep_eval.model_path == str(checkpoint)
    assert not checkpoint.with_name("model-ase_single.pt2").exists()
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.name == "deepmd.calculator"
    ]
    assert len(warnings) == 1
    assert "SUBSTANTIALLY slower" in warnings[0]
    assert "freeze=True" in warnings[0]
    assert "manually" in warnings[0]
    assert "debugging" in warnings[0]


@pytest.mark.parametrize(
    ("kind", "head", "override"),
    [
        ("pt", "branch", ("2", "3")),
        ("dpa4", "branch", ("0", "0")),
        ("dpa4", None, None),
        ("dpa4c", "branch", ("0", "0")),
    ],
)
def test_automatic_freeze_reuses_kernel_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    head: str | None,
    override: tuple[str, str] | None,
) -> None:
    from deepmd.pt_expt.export import (
        snapshot,
    )
    from deepmd.pt_expt.kernels.utils import (
        kernel_setting,
    )

    checkpoint = _write_checkpoint(tmp_path / "model.pt", kind, head=head or "Default")
    if override is not None:
        for name, value in zip(_LEVELS[:2], override, strict=True):
            monkeypatch.setenv(name, value)

    expected = override or ("2", "2")
    if kind == "dpa4c":
        expected = ("2", "0" if override is None else override[1])

    def capture(
        selected: snapshot.ExportSnapshot,
        *,
        do_atomic_virial: bool,
        with_comm: bool,
        fitting_precision: str,
    ) -> None:
        assert selected.graph and do_atomic_virial and not with_comm
        assert fitting_precision == "auto"
        assert tuple(kernel_setting(name) for name in _LEVELS[:2]) == expected
        assert tuple(os.environ.get(name) for name in _LEVELS[:2]) == (
            override or (None, None)
        )
        raise RuntimeError("stop before tracing")

    # Only the export target is CUDA. Tracing parameters stay on the host.
    monkeypatch.setattr(snapshot, "backend_device", lambda device: torch.device("cuda"))
    monkeypatch.setattr(snapshot, "prepare_model", capture)
    with pytest.raises(RuntimeError, match="stop before tracing"):
        DP(checkpoint, freeze=True, head=head)
    assert tuple(os.environ.get(name) for name in _LEVELS[:2]) == (
        override or (None, None)
    )


def _assert_pt_expt_freeze_handoff(
    checkpoint: Path,
    head: str | None,
    expected: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from deepmd.pt_expt.export.archive import (
        deserialize_export_model,
    )
    from deepmd.pt_expt.model import checkpoint as checkpoint_module

    def write_artifact(output: str, data: dict, **kwargs: object) -> list[str]:
        Path(output).write_bytes(b"export")
        return []

    exporter = mock.Mock(side_effect=write_artifact)
    monkeypatch.setattr(serialization, "deserialize_to_file", exporter)
    selected = {}

    def load(model_file: str, **kwargs: object) -> object:
        if model_file.endswith(".pt"):
            result = DeepPot(model_file, **kwargs)
            evaluator = result.deep_eval
            assert evaluator.metadata["lower_input_kind"] == "graph"
            assert evaluator._selected_head == expected
            script = result.get_model_def_script()
            selected["params"] = (
                script if expected is None else script["model_dict"][expected]
            )
            selected["bias"] = evaluator._model.get_out_bias().detach().clone()
            # A concurrent replacement cannot change the branch being exported.
            checkpoint.rename(checkpoint.with_suffix(".moved"))
            return result
        result = mock.Mock()
        result.get_type_map.return_value = ["O", "H"]
        result.get_ntypes.return_value = 2
        return result

    with (
        mock.patch("deepmd.calculator.DeepPot", side_effect=load),
        mock.patch("torch.load", wraps=torch.load) as read,
        mock.patch.object(
            checkpoint_module, "get_model", wraps=checkpoint_module.get_model
        ) as build,
    ):
        DP(checkpoint, head=head, freeze=True)
    read.assert_called_once()
    build.assert_called_once()
    exporter.assert_called_once_with(
        mock.ANY,
        mock.ANY,
        lower_kind="auto",
        with_comm=False,
        do_atomic_virial=True,
    )
    data = exporter.call_args.args[1]
    assert data["model_def_script"] == selected["params"]
    model = deserialize_export_model(data)
    torch.testing.assert_close(model.get_out_bias(), selected["bias"])
    assert checkpoint.with_name("model-ase_single.pt2").read_bytes() == b"export"


@pytest.mark.parametrize(
    ("head", "expected"),
    [
        ("MaterialAlias", "first"),
        ("materialalias", "first"),
        ("FIRST", "first"),
        ("SECOND", "second"),
        ("Default", "second"),
        (None, "second"),
    ],
)
def test_pt_expt_freeze_reuses_resolved_head(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    head: str | None,
    expected: str,
) -> None:
    """Named aliases and Default target different graph-eligible branches."""
    from deepmd.pt_expt.model.get_model import (
        get_model,
    )
    from deepmd.pt_expt.model.state import (
        ModelState,
    )

    first = _config("dpa1")
    first["model_branch_alias"] = ["MaterialAlias"]
    second = copy.deepcopy(first)
    second["model_branch_alias"] = ["Default"]
    params = {"model_dict": {"first": first, "second": second}}
    models = {
        name: get_model(copy.deepcopy(config)).to("cpu").eval()
        for name, config in params["model_dict"].items()
    }
    with torch.no_grad():
        models["first"].atomic_model.out_bias.fill_(1.5)
        models["second"].atomic_model.out_bias.fill_(-2.0)
    wrapper = ModelState(models, model_params=params)
    checkpoint = tmp_path / "model.pt"
    torch.save({"model": wrapper.state_dict()}, checkpoint)
    _assert_pt_expt_freeze_handoff(checkpoint, head, expected, monkeypatch)


@pytest.mark.parametrize("head", [None, "Default"])
def test_single_task_pt_expt_freeze_keeps_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, head: str | None
) -> None:
    for module in tuple(sys.modules):
        if module.startswith("deepmd.pt."):
            monkeypatch.setitem(sys.modules, module, None)
    monkeypatch.setitem(sys.modules, "deepmd.pt", None)
    checkpoint = _write_checkpoint(tmp_path / "model.pt", "dpa1")
    _assert_pt_expt_freeze_handoff(checkpoint, head, None, monkeypatch)


@pytest.mark.parametrize("kind", ["pt-dense", "dense", "dpa3"])
@pytest.mark.parametrize("freeze", [False, True])
def test_ineligible_checkpoint_keeps_eager_inference(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, kind: str, freeze: bool
) -> None:
    checkpoint = _write_checkpoint(tmp_path / "model.pt", kind)
    with caplog.at_level(logging.WARNING, logger="deepmd.calculator"):
        calculator = DP(checkpoint, freeze=freeze)
    assert calculator.dp.deep_eval.model_path == str(checkpoint)
    assert not any(record.name == "deepmd.calculator" for record in caplog.records)
    assert not checkpoint.with_name("model-ase_single.pt2").exists()


def test_pt_freeze_uses_loaded_branch(tmp_path: Path) -> None:
    """A resolved single-task model needs no second checkpoint load."""
    checkpoint = _write_checkpoint(tmp_path / "model.pt", "pt")
    loaded = DeepPot(str(checkpoint), head="Default")

    def write_artifact(output: str, data: dict, **kwargs: object) -> list[str]:
        Path(output).write_bytes(b"export")
        return []

    with (
        mock.patch("deepmd.calculator.DeepPot", return_value=loaded) as deep_pot,
        mock.patch.object(
            serialization, "deserialize_to_file", side_effect=write_artifact
        ) as export,
        mock.patch("torch.load") as load,
    ):
        DP(
            checkpoint,
            head="Default",
            freeze=True,
            neighbor_graph_method="vesin",
            neighbor_skin=0.75,
        )
    assert deep_pot.call_count == 2
    assert deep_pot.call_args.kwargs["neighbor_graph_method"] == "vesin"
    assert deep_pot.call_args.kwargs["neighbor_skin"] == 0.75
    load.assert_not_called()
    export.assert_called_once_with(
        mock.ANY, mock.ANY, lower_kind="auto", with_comm=False, do_atomic_virial=True
    )
    data = export.call_args.args[1]
    assert data["model_def_script"] == loaded.deep_eval.input_param
    assert data["lower_input_kind"] == "graph"


_requires_pt_compile = pytest.mark.skipif(
    bool(_COMPILE_SUPPORT_ERROR), reason=_COMPILE_SUPPORT_ERROR
)


@pytest.mark.parametrize(
    ("kind", "inference_device"),
    [
        pytest.param("pt", "cpu", marks=[_requires_pt_compile, pytest.mark.cpu_ci]),
        pytest.param("pt", "cuda", marks=_requires_pt_compile),
        pytest.param("dpa2", "cpu", marks=pytest.mark.cpu_ci),
        ("dpa4", "cuda"),
        pytest.param("dpa4c", "cpu", marks=pytest.mark.cpu_ci),
        ("dpa4c", "cuda"),
    ],
    indirect=["inference_device"],
)
def test_automatic_freeze_single_artifact_matches_eager(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    kind: str,
    inference_device: str,
) -> None:
    config = _config(kind)
    options = {}
    if kind == "pt":
        config["descriptor"]["sel"] = [1, 0]
        config["pair_exclude_types"] = [[0, 1]]
        options["nlist_backend"] = "vesin"
    checkpoint = _write_checkpoint(tmp_path / "model.pt", kind, config=config)
    original = checkpoint.read_bytes()
    atoms = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [-0.3, 0.8, 0.0]],
        cell=[8.0, 8.0, 8.0],
        pbc=True,
    )
    if kind == "pt":
        # Each H has two H neighbors after excluding O-H, exceeding sum(sel).
        atoms += Atoms("H", positions=[[0.2, -0.85, 0.2]])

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
    if kind == "pt":
        np.testing.assert_array_equal(expected[1][0], 0.0)
        wide = torch.load(checkpoint, map_location="cpu", weights_only=True)
        wide["model"]["_extra_state"]["model_params"]["descriptor"]["sel"] = [4, 4]
        wide_path = tmp_path / "wide.pt"
        torch.save(wide, wide_path)
        atoms.calc = DP(wide_path, neighbor_graph_method="vesin")
        for reference, result in zip(evaluate(), expected, strict=True):
            np.testing.assert_allclose(result, reference, rtol=rtol, atol=atol)
    caplog.clear()
    caplog.set_level(logging.INFO, logger="deepmd.utils.bibliography")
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
    private = Path(atoms.calc.dp.deep_eval.model_path)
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
        record.name == "deepmd.calculator" and record.levelno >= logging.WARNING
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
