# SPDX-License-Identifier: LGPL-3.0-or-later
"""Joint training configuration and the inherited auxiliary potential."""

import json
from pathlib import (
    Path,
)

import pytest

from deepmd.train.session.workflow import (
    resolve_training,
)
from dpa_adapt.neural.joint_task import (
    MFTFineTuner,
)
from tests.integration.dpa_adapt.fixtures.pretrained import pretrained as pretrained
from tests.integration.dpa_adapt.fixtures.pretrained import systems_npy as systems_npy


def _recipe(tuner: MFTFineTuner, params: dict) -> dict:
    aux_batch, downstream_batch = tuner._batch_sizes()
    return tuner._build_config(
        params,
        {"systems": ["d1", "d2"], "batch_size": downstream_batch},
        {"systems": ["a1", "a2", "a3"], "batch_size": aux_batch},
        {"systems": ["valid1", "valid2"], "batch_size": downstream_batch},
        tuner.aux_branch,
    )


@pytest.mark.parametrize(
    ("name", "width", "intensive", "embedding"),
    [("total_charge", 1, False, None), ("homo_lumo", 2, True, 17)],
)
@pytest.mark.cpu_ci
def test_property_config(
    name: str, width: int, intensive: bool, embedding: int | None
) -> None:
    """The property task gets a fresh fitting network and the source descriptor."""
    auxiliary = {"type": "ener", "neuron": [32, 32], "seed": 1}
    if embedding is not None:
        auxiliary["dim_case_embd"] = embedding
    tuner = MFTFineTuner(
        "model.pt",
        aux_branch="SPICE2",
        type_map=["H", "C", "N", "O"],
        fitting_net_params=auxiliary,
        property_name=name,
        task_dim=width,
        intensive=intensive,
    )
    descriptor = {
        "type": "dpa3",
        "activation_function": "silu",
        "repflow": {"fix_stat_std": 0.7},
    }
    params = {"type_map": tuner.type_map, "descriptor": descriptor}
    config = json.loads(json.dumps(_recipe(tuner, params)))
    model = config["model"]
    assert model["shared_dict"]["shared_descriptor"] == {
        **descriptor,
        "trainable": True,
    }
    heads = model["model_dict"]
    assert set(heads) == {"auxiliary", "property"}
    assert heads["auxiliary"]["finetune_head"] == "SPICE2"
    assert heads["auxiliary"]["fitting_net"] == auxiliary
    assert heads["property"]["finetune_head"] == "RANDOM"
    fitting = heads["property"]["fitting_net"]
    assert fitting["type"] == "property"
    assert fitting["property_name"] == name
    assert fitting["task_dim"] == width
    assert fitting["intensive"] is intensive
    assert fitting["neuron"] == [240, 240, 240]
    assert fitting["activation_function"] == "tanh"
    assert fitting["seed"] == 42
    assert fitting["dim_case_embd"] == 31

    assert config["loss_dict"]["property"] == {
        "type": "property",
        "loss_func": "mse",
        "metric": ["mae", "rmse"],
    }
    assert config["loss_dict"]["auxiliary"]["type"] == "ener"
    assert "start_pref_f" in config["loss_dict"]["auxiliary"]
    assert config["learning_rate"]["decay_steps"] == 1000
    training = config["training"]
    assert training["gradient_max_norm"] == 5.0
    assert training["model_prob"] == {"auxiliary": 0.5, "property": 0.5}
    data = training["data_dict"]
    assert data["auxiliary"]["training_data"]["batch_size"] == "auto:128"
    assert data["property"]["training_data"]["batch_size"] == "auto:512"
    tuner.aux_batch_size = 2
    tuner.downstream_batch_size = 3
    data = _recipe(tuner, params)["training"]["data_dict"]
    assert data["auxiliary"]["training_data"]["batch_size"] == 2
    assert data["property"]["training_data"]["batch_size"] == 3
    tuner.downstream_batch_size = 0
    with pytest.raises(ValueError, match="positive integer"):
        _recipe(tuner, params)


@pytest.mark.cpu_ci
def test_energy_config(tmp_path: Path) -> None:
    """Both energy tasks inherit the source potential in the target element order."""
    tuner = MFTFineTuner(
        "model.pt",
        aux_branch="auxiliary",
        downstream_task_type="ener",
        type_map=["Cu", "O"],
        fitting_net_params={"type": "ener", "neuron": [240, 240, 240]},
        output_dir=str(tmp_path),
    )
    params = {
        "type_map": ["O", "Cu"],
        "descriptor": {
            "type": "hybrid",
            "list": [
                {
                    "type": "dpa4",
                    "exclude_types": [[1, 1]],
                    "moe": {"n_experts": 0, "element": True},
                    "trainable": False,
                },
                {"type": "dpa4", "exclude_types": [[0, 0]]},
            ],
        },
        "pair_exclude_types": [[0, 0]],
        "atom_exclude_types": [0],
        "preset_out_bias": {"energy": [-4.5, -3.0]},
        "fitting_net": {"vacuum_ref": True, "dim_case_embd": 31},
    }
    config = _recipe(tuner, params)
    model = config["model"]
    assert set(model["model_dict"]) == {"auxiliary", "DOWNSTREAM"}
    for branch in model["model_dict"].values():
        assert branch["finetune_head"] == "auxiliary"
        assert branch["type_map"] == "type_map"
        assert branch["descriptor"] == "shared_descriptor"
        assert branch["pair_exclude_types"] == [[1, 1]]
        assert branch["atom_exclude_types"] == [1]
        assert branch["preset_out_bias"]["energy"] == [[-3.0], [-4.5]]
        assert branch["fitting_net"] == {
            "type": "ener",
            "neuron": [240, 240, 240],
            "vacuum_ref": True,
            "dim_case_embd": 31,
        }
    assert config["learning_rate"]["decay_steps"] == 5000
    loss = config["loss_dict"]
    assert loss["DOWNSTREAM"] == loss["auxiliary"]
    assert loss["auxiliary"] == {
        "type": "ener",
        "start_pref_e": 0.2,
        "limit_pref_e": 20,
        "start_pref_f": 100,
        "limit_pref_f": 60,
        "start_pref_v": 0.02,
        "limit_pref_v": 1,
    }
    training = config["training"]
    assert training["model_prob"] == {"auxiliary": 0.5, "DOWNSTREAM": 1.0}
    assert training["save_ckpt"] == str(tmp_path / "model.ckpt")
    data = training["data_dict"]
    for group in data.values():
        assert group["training_data"]["batch_size"] == "auto:32"
    assert data["DOWNSTREAM"]["training_data"]["systems"] == ["d1", "d2"]
    assert data["auxiliary"]["training_data"]["systems"] == ["a1", "a2", "a3"]
    assert data["DOWNSTREAM"]["validation_data"] == {
        "systems": ["valid1", "valid2"],
        "batch_size": "auto:32",
    }

    # Exclusions follow the target map, but element slots identify source weights.
    normalized, _ = resolve_training(config)
    descriptor = normalized["model"]["model_dict"]["auxiliary"]["descriptor"]
    first, second = descriptor["list"]
    assert first["trainable"] and second["trainable"]
    assert first["exclude_types"] == [[0, 0]]
    assert second["exclude_types"] == [[1, 1]]
    tuner.aux_batch_size = 0
    with pytest.raises(ValueError, match="positive integer"):
        _recipe(tuner, params)
    assert first["moe"]["element"] == ["O", "Cu"]


@pytest.mark.cpu_ci
def test_energy_reference_overrides() -> None:
    """Only inherited references follow checkpoint indices in either energy head."""
    params = {
        "type_map": ["H", "O"],
        "descriptor": {"type": "dpa3"},
        "fitting_net": {"atom_ener": [None, 0.0]},
    }
    tuner = MFTFineTuner(
        "model.pt",
        downstream_task_type="ener",
        type_map=["O", "H"],
        fitting_net_params={"seed": 17},
    )

    def check(expected: list[float | None]) -> None:
        heads = _recipe(tuner, params)["model"]["model_dict"]
        for head in heads.values():
            assert head["fitting_net"]["atom_ener"] == expected

    check([0.0, None])
    tuner.fitting_net_params = {"atom_ener": [None, 0.0]}
    check([None, 0.0])
    tuner.type_map = ["O"]
    tuner.fitting_net_params = {"atom_ener": [-2.0]}
    check([-2.0])
    tuner.type_map = ["H"]
    tuner.fitting_net_params = {}
    with pytest.raises(ValueError, match=r"atom_ener.*zero descriptor"):
        _recipe(tuner, params)
    tuner.fitting_net_params = {"atom_ener": []}
    check([])
    tuner.fitting_net_params = {"atom_ener": [0.0]}
    check([0.0])


@pytest.mark.cpu_ci
def test_explicit_fitting_net_params_skip_checkpoint() -> None:
    custom = {"type": "ener", "neuron": [123, 456], "resnet_dt": True}
    tuner = MFTFineTuner(
        pretrained="unavailable.pt",
        property_name="homo",
        fitting_net_params=custom,
    )
    assert tuner.fitting_net_params == custom


def test_read_auxiliary_fitting_net(pretrained: str) -> None:
    tuner = MFTFineTuner(pretrained, aux_branch="source", property_name="gap")
    first = MFTFineTuner(pretrained, aux_branch="first", property_name="gap")
    for key in ("numb_fparam", "numb_aparam"):
        assert first.fitting_net_params[key] == 1
        assert tuner.fitting_net_params.get(key, 0) == 0

    invalid = MFTFineTuner(pretrained, aux_branch="missing", property_name="gap")
    with pytest.raises(ValueError, match=r"missing.*first.*selected"):
        _ = invalid.fitting_net_params


def test_check_shared_type_map(pretrained: str, systems_npy: list[str]) -> None:
    """The inferred or supplied map must cover both training datasets."""
    tuner = MFTFineTuner(pretrained, aux_branch="selected", property_name="gap")
    (Path(systems_npy[1]) / "type_map.raw").write_text("O\nC\n")
    with pytest.raises(ValueError, match=r"Model type map does not include \['C'\]"):
        tuner.fit(systems_npy[0], systems_npy[1])
    assert tuner.type_map is None

    explicit = MFTFineTuner(
        pretrained, aux_branch="selected", property_name="gap", type_map=["H"]
    )
    with pytest.raises(ValueError, match=r"Model type map does not include \['O'\]"):
        explicit.fit(systems_npy[0], systems_npy[0])
    assert explicit.type_map == ["H"]


@pytest.mark.parametrize("name", [None, "homo lumo"])
@pytest.mark.cpu_ci
def test_property_task_requires_identifier(name: str | None) -> None:
    with pytest.raises(ValueError, match="property_name"):
        MFTFineTuner(
            pretrained="/does/not/exist.pt",
            aux_branch="SPICE2",
            downstream_task_type="property",
            property_name=name,
        )


@pytest.mark.cpu_ci
def test_invalid_downstream_task_type_raises() -> None:
    with pytest.raises(ValueError, match="downstream_task_type"):
        MFTFineTuner(
            pretrained="/does/not/exist.pt",
            aux_branch="SPICE2",
            downstream_task_type="properties",
        )


@pytest.mark.parametrize("aux_prob", [-0.1, 1.2, "not-a-number"])
@pytest.mark.cpu_ci
def test_aux_prob_must_be_probability(aux_prob: float | str) -> None:
    """Invalid MFT branch probabilities must fail at construction time."""
    with pytest.raises(ValueError, match="aux_prob"):
        MFTFineTuner(
            pretrained="/does/not/exist.pt",
            aux_branch="SPICE2",
            downstream_task_type="property",
            property_name="homo",
            aux_prob=aux_prob,
        )


@pytest.mark.cpu_ci
def test_fit_validates_batch_size_before_loading() -> None:
    """Reject invalid batch-size rules before touching datasets or checkpoints."""
    for field in ("aux_batch_size", "downstream_batch_size"):
        tuner = MFTFineTuner(
            pretrained="/does/not/exist.pt",
            property_name="homo",
            **{field: 0},
        )
        with pytest.raises(ValueError, match="positive integer"):
            tuner.fit("missing_train", "missing_aux")
