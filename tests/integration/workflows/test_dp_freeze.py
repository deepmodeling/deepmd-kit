# SPDX-License-Identifier: LGPL-3.0-or-later
"""Train a bounded potential, freeze it and evaluate the deployed program."""

import json
import shutil
from copy import (
    deepcopy,
)
from dataclasses import (
    dataclass,
    replace,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd import (
    checkpoint,
    deploy,
    execution,
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.cli.main import (
    main,
)
from deepmd.deploy.package import (
    inspect,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.device import (
    resolve_device,
)
from tests.cases.compositions.bridging import (
    ZBL_CONFIG,
)
from tests.cases.model_inputs.se_a import (
    model_se_e2_a,
)
from tests.cases.sources.npy import (
    _create_small_system,
)
from tests.cases.training.config import (
    _make_config,
)
from tests.support.checkpoint.writing import (
    _save_pt_checkpoint,
)


@pytest.fixture(scope="module")
def bounded_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train on two six-atom frames and validate on three H-O-H frames."""
    root = tmp_path_factory.mktemp("bounded")
    train, valid = root / "train", root / "validation"
    config = _make_config(str(train), str(valid), numb_steps=1, model=model_se_e2_a)
    config["model"]["data_stat_nbatch"] = 1
    config["model"]["descriptor"]["sel"][1] = 1
    _create_small_system(str(train), nframes=2)
    _create_small_system(str(valid), natoms_o=1, natoms_h=2, nframes=3)
    # Interleaved species expose any type sorting in the force detail rows.
    (valid / "type.raw").write_text("1 0 1\n")
    (root / "input.json").write_text(json.dumps(config))
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        main(["train", "input.json"])
    return root / "model.ckpt.pt"


@pytest.fixture(scope="module")
def bounded_program(bounded_checkpoint: Path) -> Path:
    """Resolve the checkpoint directory and preserve a numeric output suffix."""
    root = bounded_checkpoint.parent
    main(["freeze", "-c", str(root), "-o", str(root / "model.001")])
    return root / "model.001.pt2"


def test_failed_freeze_keeps_published_program(
    bounded_program: Path, tmp_path: Path
) -> None:
    """A missing table domain must not replace a verified program."""
    source = tmp_path / "untrained.pt"
    checkpoint.write(source, build(deepcopy(model_se_e2_a)))
    output = tmp_path / "published.pt2"
    shutil.copyfile(bounded_program, output)
    identity = inspect(output).identity
    with pytest.raises(ValueError, match="--training-script"):
        main(["freeze", "-c", str(source), "-o", str(output), "--compress"])
    with pytest.raises(ValueError, match=r"\.pt2"):
        main(["freeze", "-c", str(source), "-o", str(tmp_path / "invalid.pt")])
    with pytest.raises(ValueError, match=r"Expected .*\.pt\b"):
        main(["freeze", "-c", str(output), "-o", str(source)])
    frames = AtomicFrames(np.array([[0, 0, 0], [1, 0, 0]]), [0, 1], type_map=("O", "H"))
    with infer.open_session(output, expected=identity) as session:
        assert np.isfinite(session.predict(frames, outputs=("energy",))["energy"]).all()


def test_freeze_bounded(bounded_checkpoint: Path, bounded_program: Path) -> None:
    """An O center with one H slot responds only to the nearer H."""
    info = inspect(bounded_program)
    # Boron occurs in the type map but not in the training set.
    assert info.type_map == ("O", "H", "B")
    assert info.cutoff == model_se_e2_a["descriptor"]["rcut"]
    cluster = np.array([[[0, 0, 0], [2.2, 0.4, 0.1], [1.1, 0, 0.2]]] * 3)
    cluster[1, 1, 0] = 6.0
    cluster[2, 2, 0] = 1.5
    frames = AtomicFrames(cluster, [0, 1, 1], type_map=info.type_map)
    with (
        infer.open_session(bounded_checkpoint) as source,
        infer.open_session(bounded_program) as frozen,
    ):
        for session in (source, frozen):
            result = session.predict(frames, outputs=("atom_energy",))
            oxygen = result["atom_energy"][:, 0]
            np.testing.assert_allclose(oxygen[0], oxygen[1], rtol=0, atol=1e-10)
            assert abs(oxygen[0] - oxygen[2]) > 1e-8
        with pytest.raises(ValueError, match="spin"):
            frozen.predict(
                replace(frames, conditions={"spin": np.zeros_like(cluster)}),
                outputs=("energy",),
            )


def test_unobserved_species_outputs(
    bounded_checkpoint: Path, bounded_program: Path
) -> None:
    """The program supports both cell boundaries and every declared element."""
    shapes = {
        "energy": (1,),
        "force": (1, 3, 3),
        "virial": (1, 3, 3),
        "atom_energy": (1, 3),
        "atom_virial": (1, 3, 3, 3),
    }
    with (
        infer.open_session(bounded_checkpoint) as source,
        infer.open_session(bounded_program) as frozen,
    ):
        for positions, cell in (
            ([[0, 0, 0.1], [1.0, 0.3, 0.2], [0.1, 1.9, 3.4]], np.eye(3) * 5),
            ([[-1, -2, 0.5], [1.0, 0.3, -0.2], [0.1, -1.9, 3.4]], None),
        ):
            frames = AtomicFrames(
                np.array(positions),
                [0, 1, 2],
                type_map=source.type_map,
                pbc=cell is not None,
                cell=cell,
            )
            expected = source.predict(frames, outputs=tuple(shapes))
            actual = frozen.predict(frames, outputs=tuple(shapes))
            for name, shape in shapes.items():
                assert actual[name].shape == shape
                np.testing.assert_array_equal(actual.valid(name), expected.valid(name))
                np.testing.assert_allclose(
                    actual[name],
                    expected[name],
                    rtol=1e-10,
                    atol=1e-10,
                    equal_nan=False,
                )


def _frames(system: Path) -> AtomicFrames:
    data = system / "set.000"
    types = np.loadtxt(system / "type.raw", dtype=np.int64)
    return AtomicFrames(
        np.load(data / "coord.npy").reshape(-1, len(types), 3),
        types,
        type_map=tuple((system / "type_map.raw").read_text().split()),
        pbc=True,
        cell=np.load(data / "box.npy").reshape(-1, 3, 3),
    )


@pytest.mark.parametrize(
    ("option", "system"), [("-s", "train"), ("--valid-data", "validation")]
)
def test_bounded_test_details(
    bounded_checkpoint: Path,
    bounded_program: Path,
    tmp_path: Path,
    option: str,
    system: str,
) -> None:
    """The CLI writes all original labels and predictions in frame and slot order."""
    root = bounded_checkpoint.parent
    source = root / system if option == "-s" else root / "input.json"
    detail = tmp_path / "detail"
    main(["test", "-m", str(bounded_program), option, str(source), "-d", str(detail)])

    frames = _frames(root / system)
    fields = {"energy": 1, "force": 3, "virial": 9}
    with infer.open_session(bounded_checkpoint, device="cpu") as session:
        expected = session.predict(frames, outputs=tuple(fields), batch_size=1)
    for name, width in fields.items():
        actual = np.loadtxt(detail.with_suffix(f".{name[0]}.out"))
        labels = np.load(root / system / "set.000" / f"{name}.npy").reshape(-1, width)
        if name == "force":
            slots = frames.positions.shape[1]
            np.testing.assert_array_equal(
                actual[:, 1], np.repeat(np.arange(frames.nframes), slots)
            )
            np.testing.assert_array_equal(
                actual[:, 2], np.tile(np.arange(slots), frames.nframes)
            )
        else:
            np.testing.assert_array_equal(actual[:, 1], np.arange(frames.nframes))
        np.testing.assert_array_equal(actual[:, -2 * width : -width], labels)
        np.testing.assert_allclose(
            actual[:, -width:],
            expected[name].reshape(-1, width),
            rtol=1e-10,
            atol=1e-10,
        )


def test_multitask_data_selection(
    bounded_checkpoint: Path,
    bounded_program: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Select data and weights independently when default task identities differ."""
    root = bounded_checkpoint.parent
    trained = checkpoint.read(bounded_checkpoint)
    assert trained.definition["info"]["observed_type"] == ["H", "O"]
    branches = {
        "other": deepcopy(model_se_e2_a),
        "water": {**trained.definition, "model_branch_alias": ["Default", "H2O"]},
    }
    models = {
        "other": build(deepcopy(model_se_e2_a)),
        "water": trained.restore(),
    }
    multitask = tmp_path / "multi.pt"
    _save_pt_checkpoint(models, {"model_dict": branches}, multitask)

    # Relative systems resolve at command launch, outside the JSON directory.
    monkeypatch.chdir(root)
    train = {"systems": ["train"]}
    valid = {"systems": ["validation"]}
    branches["other"]["model_branch_alias"] = ["Default"]
    branches["water"]["model_branch_alias"] = ["H2O"]
    config = {
        "model": {"model_dict": branches},
        "training": {
            "data_dict": {
                "other": {"training_data": valid, "validation_data": train},
                "water": {"training_data": train, "validation_data": valid},
            }
        },
    }
    source = tmp_path / "multi.json"
    source.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=r"Default.*water.*other"):
        main(["test", "-m", str(multitask), "--train-data", str(source)])

    expected = {}
    with infer.open_session(bounded_checkpoint, device="cpu") as session:
        for system in ("train", "validation"):
            path = root / system
            energy = session.predict(_frames(path), outputs=("energy",))["energy"]
            labels = np.load(path / "set.000" / "energy.npy")
            expected[system] = np.column_stack((labels.ravel(), energy))

    for index, (model, option, selection, system) in enumerate(
        (
            (multitask, "--train-data", ["--task", "h2o"], "train"),
            (bounded_checkpoint, "--valid-data", ["--data-task", "h2o"], "validation"),
            (bounded_program, "--train-data", ["--data-task", "h2o"], "train"),
            (
                multitask,
                "--train-data",
                ["--task", "water", "--data-task", "other"],
                "validation",
            ),
        )
    ):
        detail = tmp_path / f"selected_{index}"
        main(
            [
                "test",
                "-m",
                str(model),
                option,
                str(source),
                *selection,
                "-d",
                str(detail),
            ]
        )
        actual = np.loadtxt(detail.with_suffix(".e.out"))[:, -2:]
        np.testing.assert_array_equal(actual[:, 0], expected[system][:, 0])
        np.testing.assert_allclose(
            actual[:, 1], expected[system][:, 1], rtol=1e-10, atol=1e-10
        )


@dataclass(frozen=True)
class ContactProgram:
    checkpoint: Path
    program: Path
    frames: AtomicFrames
    reference: dict[str, np.ndarray]


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(False, marks=pytest.mark.shard_group("zbl")),
        pytest.param(True, marks=pytest.mark.shard_group("native-spin-zbl")),
    ],
    ids=["zbl", "native-spin-zbl"],
)
def contact_program(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> ContactProgram:
    """Freeze one saved contact state for both whole-frame and domain checks."""
    native_spin = request.param
    tmp_path = tmp_path_factory.mktemp("contact")
    config = deepcopy(ZBL_CONFIG)
    if native_spin:
        config["spin"] = {"use_spin": [True, False], "scheme": "native:exchange"}
    model = build(config).eval()
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(2024)
    # The learned energy must respond to the contact geometry.
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad and not torch.count_nonzero(parameter):
                parameter.normal_(std=0.05, generator=generator)

    coord = np.array(
        [[[0.0, 0.0, 0.0], [1.55, 0.0, 0.0], [0.0, 1.62, 0.0], [1.55, 1.62, 0.0]]]
    )
    atype = np.array([0, 1, 0, 1], dtype=np.int64)
    cells = (np.eye(3) * 12.0).reshape(1, 9)
    extra = {}
    if native_spin:
        extra["spin"] = np.array(
            [[[1.0, 0.0, 0.3], [0.0, 0.0, 0.0], [0.0, -0.8, 0.0], [0.0, 0.0, 0.7]]]
        )
    inputs = {
        "coord": torch.as_tensor(coord, device=device),
        "atype": torch.as_tensor(atype[None], device=device),
        "box": torch.as_tensor(cells, device=device),
        **{key: torch.as_tensor(value, device=device) for key, value in extra.items()},
    }
    initial = forward_graph(model, **inputs)["energy"]
    edges = model.atomic_model.models[0].descriptor.contact_clamp.edges
    with torch.no_grad():
        edges[:2, :2] = edges.new_tensor([[1.0, 1.9], [1.9, 1.5]])
    expected = forward_graph(model, **inputs, do_atomic_virial=True)
    assert (initial - expected["energy"]).abs().max() > 1e-6

    checkpoint = tmp_path / "model.pt"
    _save_pt_checkpoint(model, config, checkpoint)
    prefix = tmp_path / "frozen"
    main(["freeze", "-c", str(checkpoint), "-o", str(prefix)])
    frames = AtomicFrames(
        coord,
        atype,
        type_map=tuple(config["type_map"]),
        pbc=True,
        cell=cells.reshape(3, 3),
        conditions=extra,
    )
    shapes = {
        "energy": (1,),
        "force": (1, 4, 3),
        "virial": (1, 3, 3),
        "atom_energy": (1, 4),
        "atom_virial": (1, 4, 3, 3),
    }
    if native_spin:
        shapes["force_mag"] = (1, 4, 3)
    reference = {
        name: expected[name].detach().cpu().numpy().reshape(shape)
        for name, shape in shapes.items()
    }
    return ContactProgram(checkpoint, prefix.with_suffix(".pt2"), frames, reference)


def test_freeze_preserves_contact_responses(contact_program: ContactProgram) -> None:
    """Compare spatial and magnetic responses with the in-memory contact model."""
    case = contact_program
    info = inspect(case.program)
    native_spin = "spin" in case.frames.conditions
    assert info.spin_scheme == ("native" if native_spin else None)
    assert info.virtual_scale is None
    for path in (case.checkpoint, case.program):
        with infer.open_session(path) as session:
            actual = session.predict(case.frames, outputs=tuple(case.reference))
        if native_spin:
            np.testing.assert_array_equal(
                actual.valid("force_mag"), [[True, False, True, False]]
            )
        for name, value in case.reference.items():
            np.testing.assert_allclose(
                actual[name],
                value,
                rtol=1e-10,
                atol=1e-10,
                equal_nan=False,
                err_msg=name,
            )


class _ReverseCopies:
    """Read each neighbor from a copy in reverse atom order."""

    def read_rows(self, owned: torch.Tensor) -> torch.Tensor:
        return owned.flip(0)

    def add_to_owners(self, copies: torch.Tensor) -> torch.Tensor:
        return copies.flip(0)

    def frame_sum(self, share: torch.Tensor) -> torch.Tensor:
        return share


def test_contact_program_declares_domain_exchange(
    contact_program: ContactProgram,
) -> None:
    """Force every message to cross a copy and return all endpoint responses."""
    case = contact_program
    device = resolve_device()
    evaluate = deploy.load(
        case.program,
        request=execution.Request(outputs=tuple(case.reference)),
        target=execution.Target(device, "domain"),
    )
    required = {"energy": "frame_sum", "force": "add_to_owners"}
    if "force_mag" in case.reference:
        required["force_mag"] = "add_to_owners"
    assert required.items() <= evaluate.entry(True).exchange.items()
    original = case.frames
    rows = torch.tensor([0, 1, 2, 3, 3, 2, 1, 0], device=device)
    frames = AtomicFrames(
        torch.as_tensor(original.positions, device=device)[:, rows],
        torch.as_tensor(original.atom_types, device=device)[rows],
        pbc=True,
        cell=torch.as_tensor(original.cell, device=device),
        conditions={
            name: torch.as_tensor(data.values, device=device)[:, rows]
            for name, data in original.conditions.items()
        },
    )
    source = [7 - j for i in range(4) for j in range(4) if i != j]
    actual = evaluate(
        frames,
        offsets=torch.arange(5, device=device) * 3,
        source=torch.tensor(source, device=device),
        image_shifts=torch.zeros(len(source), 3, dtype=torch.int64, device=device),
        partition=_ReverseCopies(),
    )
    for name, expected in case.reference.items():
        torch.testing.assert_close(
            actual[name],
            torch.as_tensor(expected, device=device),
            rtol=1e-10,
            atol=1e-10,
        )
    if "force_mag" in actual:
        assert actual.valid("force_mag").tolist() == [[True, False, True, False]]
