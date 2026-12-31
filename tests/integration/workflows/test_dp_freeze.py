# SPDX-License-Identifier: LGPL-3.0-or-later
import json
import zipfile
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.cli.main import (
    main,
)
from deepmd.execution.bindings.factory import (
    get_model,
    restore_model_state,
)
from deepmd.execution.bindings.state import (
    ModelState,
)
from deepmd.execution.checkpoint import (
    load_model_state,
    select_checkpoint_head,
)
from deepmd.infer import (
    DeepPot,
)

from ...cases.models.se_e2_a import (
    model_se_e2_a,
)


@pytest.fixture(scope="module")
def bounded_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train on two six-atom frames and validate on three H-O-H frames."""
    from ...cases.training.config import (
        _create_small_system,
        _make_config,
    )

    root = tmp_path_factory.mktemp("bounded")
    config = _make_config(str(root / "data_0"), str(root / "data_3"), numb_steps=1)
    config["model"] = deepcopy(model_se_e2_a)
    config["model"]["data_stat_nbatch"] = 1
    config["model"]["descriptor"]["sel"][1] = 1
    _create_small_system(str(root / "data_0"), nframes=2)
    valid = root / "data_3"
    _create_small_system(str(valid), natoms_o=1, natoms_h=2, nframes=3)
    # Interleaved species expose any type sorting in the force detail rows.
    (valid / "type.raw").write_text("1 0 1\n")
    (root / "input.json").write_text(json.dumps(config))
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        main(["train", "input.json"])
    return root / "model.ckpt.pt"


@pytest.fixture(scope="module")
def bounded_pte(bounded_checkpoint: Path) -> Path:
    output = bounded_checkpoint.parent / "model.pte"
    main(["freeze", "-c", str(bounded_checkpoint), "-o", str(output)])
    return output


def test_freeze_bounded(
    bounded_checkpoint: Path, bounded_pte: Path, tmp_path: Path
) -> None:
    """Default and explicit graph exports preserve the checkpoint's selection."""
    prefix = str(tmp_path / "model.001")
    compiled = prefix + ".pt2"
    main(
        [
            "freeze",
            "-c",
            str(bounded_checkpoint),
            "-o",
            prefix,
            "--lower-kind",
            "graph",
        ]
    )
    with (
        DeepPot(str(bounded_checkpoint)) as eager,
        DeepPot(str(bounded_pte)) as pte,
        DeepPot(compiled) as pt2,
    ):
        params = json.loads((bounded_checkpoint.parent / "out.json").read_text())[
            "model"
        ]
        assert pt2.get_type_map() == ["O", "H", "B"]
        assert pt2.get_rcut() == model_se_e2_a["descriptor"]["rcut"]
        # Boron is declared in the type map but absent from the training data.
        params["info"]["observed_type"] = ["H", "O"]
        for model in (eager, pte, pt2):
            assert model.get_model_def_script() == params
            metadata = model.session.metadata
            assert metadata["lower_input_kind"] == "graph"
            assert metadata["bounded_neighbors"] is True
            assert metadata["graph_selection_limit"] == sum(params["descriptor"]["sel"])

        # The O center has one H slot. Moving the farther H out of range must
        # preserve its site energy, while moving the nearer H must change it.
        cluster = np.array([[[0, 0, 0], [2.2, 0.4, 0.1], [1.1, 0, 0.2]]] * 3)
        cluster[1, 1, 0] = 6.0
        cluster[2, 2, 0] = 1.5
        for model in (eager, pte, pt2):
            energy = model.eval(cluster, None, [0, 1, 1], atomic=True)[3][:, 0, 0]
            np.testing.assert_allclose(energy[0], energy[1], rtol=0, atol=1e-10)
            assert abs(energy[0] - energy[2]) > 1e-8

        types = [0, 1, 2]
        for coords, cell in (
            ([0.0, 0.0, 0.1, 1.0, 0.3, 0.2, 0.1, 1.9, 3.4], np.eye(3) * 5),
            ([-1.0, -2.0, 0.5, 1.0, 0.3, -0.2, 0.1, -1.9, 3.4], None),
        ):
            expected = eager.eval(np.array(coords), cell, types, atomic=True)
            for frozen in (pte, pt2):
                actual = frozen.eval(np.array(coords), cell, types, atomic=True)
                assert [value.shape for value in actual] == [
                    (1, 1),
                    (1, 3, 3),
                    (1, 9),
                    (1, 3, 1),
                    (1, 3, 9),
                ]
                for observed, reference in zip(actual, expected, strict=True):
                    np.testing.assert_allclose(
                        observed, reference, rtol=1e-10, atol=1e-10
                    )

        with pytest.raises(ValueError, match="does not accept spin vectors"):
            pt2.eval(np.zeros(9), None, types, spin=np.zeros(9))


@pytest.mark.parametrize(
    ("option", "system"), [("-s", "data_0"), ("--valid-data", "data_3")]
)
def test_bounded_test_details(
    bounded_checkpoint: Path,
    bounded_pte: Path,
    tmp_path: Path,
    option: str,
    system: str,
) -> None:
    """Check reference and predicted E/F/V columns in frame and atom order."""
    root = bounded_checkpoint.parent
    source = root / system if option == "-s" else root / "input.json"
    detail = tmp_path / "detail"
    main(["test", "-m", str(bounded_pte), option, str(source), "-d", str(detail)])

    types = np.loadtxt(root / system / "type.raw", dtype=np.int32)
    data = root / system / "set.000"
    coords = np.load(data / "coord.npy")
    cells = np.load(data / "box.npy")
    with DeepPot(str(bounded_checkpoint)) as eager:
        frames = [
            eager.eval(coord, cell, types)
            for coord, cell in zip(coords, cells, strict=True)
        ]
    fields = (("energy", 1), ("force", 3), ("virial", 9))
    for (name, width), predictions in zip(
        fields, zip(*frames, strict=True), strict=True
    ):
        actual = np.loadtxt(detail.with_suffix(f".{name[0]}.out"))
        labels = np.load(data / f"{name}.npy").reshape(-1, width)
        expected = np.concatenate(predictions).reshape(-1, width)
        np.testing.assert_array_equal(actual[:, :width], labels)
        np.testing.assert_allclose(actual[:, width:], expected, rtol=1e-10, atol=1e-10)


def test_multitask_data_selection(
    bounded_checkpoint: Path,
    bounded_pte: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shared task must agree across sources unless the data task is explicit."""
    root = bounded_checkpoint.parent
    trained = select_checkpoint_head(load_model_state(str(bounded_checkpoint)))
    branches = {
        "other": {**model_se_e2_a, "model_branch_alias": []},
        "water": {**trained.params, "model_branch_alias": ["Default", "H2O"]},
    }
    models = {
        "other": get_model(deepcopy(model_se_e2_a)),
        "water": restore_model_state(trained.state),
    }
    state = ModelState(models, model_params={"model_dict": branches})
    checkpoint = tmp_path / "multi.pt"
    torch.save({"model": state.state_dict()}, checkpoint)

    # Only the default differs. The explicit alias still identifies the trained head.
    branches["other"]["model_branch_alias"] = ["Default"]
    del branches["water"]["model_branch_alias"]
    # Both training and testing resolve relative systems from the working
    # directory even when the configuration lives in a different directory.
    monkeypatch.chdir(root)
    train = {"systems": ["data_0"]}
    valid = {"systems": ["data_3"]}
    data = {
        "other": {"training_data": valid, "validation_data": train},
        "water": {"training_data": train, "validation_data": valid},
    }
    config = {
        "model": {"model_dict": branches, "model_branch_alias": ["H2O"]},
        "training": {"data_dict": data},
    }
    source = tmp_path / "multi.json"
    source.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=r"Default.*water.*other"):
        main(["test", "-m", str(checkpoint), "--train-data", str(source)])

    expected = {}
    with DeepPot(str(bounded_checkpoint)) as eager:
        for system in ("data_0", "data_3"):
            folder = root / system / "set.000"
            energy = eager.eval(
                np.load(folder / "coord.npy"),
                np.load(folder / "box.npy"),
                np.loadtxt(root / system / "type.raw", dtype=np.int32),
            )[0]
            expected[system] = np.column_stack(
                (np.load(folder / "energy.npy").reshape(-1), energy.ravel())
            )

    shared = ["--task", "h2o"]
    independent = ["--task", "water", "--data-task", "other"]
    for index, (model, option, selection, system) in enumerate(
        (
            (checkpoint, "--train-data", shared, "data_0"),
            (bounded_checkpoint, "--valid-data", shared, "data_3"),
            (bounded_pte, "--train-data", shared, "data_0"),
            (checkpoint, "--train-data", independent, "data_3"),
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
        actual = np.loadtxt(detail.with_suffix(".e.out"))
        np.testing.assert_array_equal(actual[:, 0], expected[system][:, 0])
        np.testing.assert_allclose(
            actual[:, 1], expected[system][:, 1], rtol=1e-10, atol=1e-10
        )


@pytest.mark.parametrize("native_spin", [False, True], ids=["zbl", "native-spin-zbl"])
def test_dpa4_variant_default_freeze_is_multi_rank(
    tmp_path: Path, native_spin: bool
) -> None:
    """Preserve the recorded contacts, graph communication and atomic derivatives."""
    from ...cases.models.bridging import (
        ZBL_CONFIG,
    )

    config = deepcopy(ZBL_CONFIG)
    if native_spin:
        config["spin"] = {"use_spin": [True, False], "scheme": "native:exchange"}
    model = get_model(config).eval()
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
    initial = model(**inputs)["energy"]
    edges = model.atomic_model.models[0].descriptor.contact_clamp.edges
    with torch.no_grad():
        edges[:2, :2] = edges.new_tensor([[1.0, 1.9], [1.9, 1.5]])
    expected = model(**inputs, do_atomic_virial=True)
    assert (initial - expected["energy"]).abs().max() > 1e-6

    checkpoint = tmp_path / "model.pt"
    state = ModelState(model, model_params=config)
    torch.save({"model": state.state_dict()}, checkpoint)
    output = tmp_path / "frozen"
    main(["freeze", "-c", str(checkpoint), "-o", str(output)])
    compiled = output.with_suffix(".pt2")
    with zipfile.ZipFile(compiled) as archive:
        metadata = json.loads(archive.read("model/extra/metadata.json"))
        nested = "model/data/deepmd/forward_lower_with_comm.pt2" in archive.namelist()
    assert metadata["lower_input_kind"] == "graph"
    assert metadata["bounded_neighbors"] is False
    assert metadata["is_spin"] is native_spin
    assert metadata["has_message_passing"] is True
    assert metadata["graph_main_halo"] is native_spin
    assert metadata["has_comm_artifact"] is nested is (not native_spin)
    keys = ("energy", "force", "virial", "atom_energy", "atom_virial")
    if native_spin:
        assert metadata["spin_scheme"] == "native"
        assert metadata["use_spin"] == [True, False]
        assert "virtual_scale" not in metadata
        keys += ("force_mag", "mask_mag")

    for path in (checkpoint, compiled):
        with DeepPot(str(path), auto_batch_size=False) as potential:
            assert potential.has_spin is native_spin
            actual = potential.eval(coord, cells, atype, atomic=True, **extra)
        for key, value in zip(keys, actual, strict=True):
            np.testing.assert_allclose(
                value,
                expected[key].detach().cpu().numpy(),
                rtol=1e-10,
                atol=1e-10,
                err_msg=key,
            )
