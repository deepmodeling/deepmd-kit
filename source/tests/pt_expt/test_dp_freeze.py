# SPDX-License-Identifier: LGPL-3.0-or-later
import json
import os
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.infer import (
    DeepPot,
)
from deepmd.main import (
    main,
)
from deepmd.pt_expt.checkpoint import (
    load_model_state,
)
from deepmd.pt_expt.entrypoints.main import (
    freeze,
)
from deepmd.pt_expt.model.checkpoint import (
    restore_checkpoint,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.model.state import (
    ModelState,
)

model_se_e2_a = {
    "type_map": ["O", "H", "B"],
    "descriptor": {
        "type": "se_e2_a",
        "sel": [46, 92, 4],
        "rcut_smth": 0.50,
        "rcut": 4.00,
        "neuron": [25, 50, 100],
        "resnet_dt": False,
        "axis_neuron": 16,
        "seed": 1,
    },
    "fitting_net": {
        "neuron": [24, 24, 24],
        "resnet_dt": True,
        "seed": 1,
    },
    "data_stat_nbatch": 20,
}


@pytest.fixture(scope="module")
def bounded_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train on two six-atom frames and validate on three H-O-H frames."""
    from .test_training import (
        _create_small_system,
        _make_config,
    )

    root = tmp_path_factory.mktemp("bounded")
    config = _make_config(str(root), numb_steps=1)
    config["model"] = {**model_se_e2_a, "data_stat_nbatch": 1}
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
    compiled = str(tmp_path / "model.pt2")
    main(
        [
            "freeze",
            "-c",
            str(bounded_checkpoint),
            "-o",
            compiled,
            "--lower-kind",
            "graph",
        ]
    )
    eager = DeepPot(str(bounded_checkpoint))
    pte = DeepPot(str(bounded_pte))
    pt2 = DeepPot(compiled)
    params = json.loads((bounded_checkpoint.parent / "out.json").read_text())["model"]
    assert pt2.get_type_map() == ["O", "H", "B"]
    assert pt2.get_rcut() == model_se_e2_a["descriptor"]["rcut"]
    # Boron is declared in the type map but absent from the training data.
    params["info"]["observed_type"] = ["H", "O"]
    for model in (eager, pte, pt2):
        assert model.get_model_def_script() == params
        metadata = model.deep_eval.metadata
        assert metadata["lower_input_kind"] == "graph"
        assert metadata["bounded_neighbors"] is True
        assert metadata["graph_selection_limit"] == sum(params["descriptor"]["sel"])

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
                np.testing.assert_allclose(observed, reference, rtol=1e-10, atol=1e-10)

    with pytest.raises(ValueError, match="not a spin model"):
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

    eager = DeepPot(str(bounded_checkpoint))
    types = np.loadtxt(root / system / "type.raw", dtype=np.int32)
    data = root / system / "set.000"
    coords = np.load(data / "coord.npy")
    cells = np.load(data / "box.npy")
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
    bounded_checkpoint: Path, bounded_pte: Path, tmp_path: Path
) -> None:
    """The checkpoint and the data must agree on the selected task."""
    root = bounded_checkpoint.parent
    trained = restore_checkpoint(load_model_state(str(bounded_checkpoint)))
    branches = {
        "other": {**model_se_e2_a, "model_branch_alias": []},
        "water": {**trained.params, "model_branch_alias": ["Default", "H2O"]},
    }
    models = {"other": get_model(deepcopy(model_se_e2_a)), "water": trained.model}
    state = ModelState(models, model_params={"model_dict": branches})
    checkpoint = tmp_path / "multi.pt"
    torch.save({"model": state.state_dict()}, checkpoint)

    # Only the default differs. The explicit alias still identifies the trained head.
    branches["other"]["model_branch_alias"] = ["Default"]
    del branches["water"]["model_branch_alias"]
    train = {"systems": [str(root / "data_0")]}
    valid = {"systems": [str(root / "data_3")]}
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

    for option, system in (("--train-data", "data_0"), ("--valid-data", "data_3")):
        reference = tmp_path / f"{system}_reference"
        args = ["test", "-m", str(bounded_checkpoint), "-s", str(root / system)]
        main([*args, "-d", str(reference)])
        expected = np.loadtxt(reference.with_suffix(".e.out"))
        for index, model in enumerate((checkpoint, bounded_checkpoint, bounded_pte)):
            detail = tmp_path / f"{system}_{index}"
            args = ["test", "-m", str(model), option, str(source), "--task", "h2o"]
            main([*args, "-d", str(detail)])
            actual = np.loadtxt(detail.with_suffix(".e.out"))
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def _save_dpa4_checkpoint(
    path: Path, model: torch.nn.Module, config: dict, *, seed: int
) -> None:
    """Activate zero-initialized projections so miscompiled paths affect predictions."""
    generator = torch.Generator(device=next(model.parameters()).device)
    generator.manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad and not torch.count_nonzero(parameter):
                parameter.normal_(std=0.05, generator=generator)
    state = ModelState(model, model_params=deepcopy(config))
    torch.save({"model": state.state_dict()}, path)


def _assert_frozen_outputs(
    ckpt: Path,
    pt2: Path,
    coord: np.ndarray,
    cells: np.ndarray,
    atype: np.ndarray,
    **extra: np.ndarray,
) -> None:
    eager = DeepPot(str(ckpt), auto_batch_size=False)
    frozen = DeepPot(str(pt2), auto_batch_size=False)
    want = eager.eval(coord[None], cells, atype, **extra)
    got = frozen.eval(coord[None], cells, atype, **extra)
    assert len(got) == len(want)
    for index, (reference, deployed) in enumerate(zip(want, got, strict=True)):
        np.testing.assert_allclose(
            deployed, reference, rtol=1e-6, atol=1e-8, err_msg=f"frozen output {index}"
        )


@pytest.mark.skipif(
    os.environ.get("CI") == "true",
    reason="AOTInductor compile is slow (minutes); run locally only by default.",
)
@pytest.mark.parametrize(
    "add_native_spin",
    [
        pytest.param(False, id="zbl"),  # ZBL composition (Linear over [DPA4, ZBL])
        pytest.param(True, id="native_spin"),  # native-spin variant of the same
    ],
)
def test_dpa4_variant_default_freeze_is_multi_rank(
    tmp_path: Path, add_native_spin: bool
) -> None:
    """Bridged models use a separate border program or a native-spin main halo.

    A tuned CUDA target also exercises runtime constant folding, whose strides
    must agree with the compiled program for numerical parity.
    """
    import zipfile

    from .model.test_zbl_bridging import (
        ZBL_CONFIG,
    )

    config = deepcopy(ZBL_CONFIG)
    if add_native_spin:
        config["spin"] = {"use_spin": [True, False], "scheme": "native:exchange"}

    model = get_model(deepcopy(config))
    ckpt = tmp_path / "model.pt"
    _save_dpa4_checkpoint(ckpt, model, config, seed=2024)

    output = tmp_path / "frozen_dpa4_variant"  # suffixless: default CLI form
    freeze(model=str(ckpt), output=str(output))

    pt2 = output.with_suffix(".pt2")
    assert pt2.exists(), "default suffix must follow the resolved graph kind"
    with zipfile.ZipFile(pt2) as zf:
        metadata = json.loads(zf.read("model/extra/metadata.json"))
        nested = "model/data/deepmd/forward_lower_with_comm.pt2" in zf.namelist()
        assert nested is (not add_native_spin)
    assert metadata["lower_input_kind"] == "graph"
    assert metadata["has_message_passing"] is True
    assert metadata["has_comm_artifact"] is (not add_native_spin)

    coord = np.array(
        [[0.0, 0.0, 0.0], [1.55, 0.0, 0.0], [0.0, 1.62, 0.0], [1.55, 1.62, 0.0]]
    )
    atype = np.array([0, 1, 0, 1], dtype=np.int32)
    cells = (np.eye(3) * 12.0).reshape(1, 9)
    extra = {}
    if add_native_spin:
        extra["spin"] = np.array(
            [
                [
                    [1.0, 0.0, 0.3],
                    [0.0, 0.0, 0.0],
                    [0.0, -0.8, 0.0],
                    [0.0, 0.0, 0.7],
                ]
            ],
            dtype=np.float64,
        )
    _assert_frozen_outputs(ckpt, pt2, coord, cells, atype, **extra)
