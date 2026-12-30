# SPDX-License-Identifier: LGPL-3.0-or-later
from pathlib import (
    Path,
)

import pytest

from dpa_adapt.config.manager import (
    MFTConfigManager,
)
from dpa_adapt.mft import (
    MFTFineTuner,
)


def test_training_systems_and_outputs(tmp_path: Path) -> None:
    tuner = MFTFineTuner(
        "model.pt",
        aux_branch="auxiliary",
        downstream_task_type="ener",
        type_map=["Cu", "O"],
        fitting_net_params={"type": "ener", "neuron": [240, 240, 240]},
        output_dir=str(tmp_path),
    )
    tuner.train_data = ["d1", "d2"]
    tuner.aux_data = ["a1", "a2", "a3"]
    tuner.valid_data = ["valid1", "valid2"]
    params = {
        "type_map": ["O", "Cu"],
        "descriptor": {"type": "dpa3", "exclude_types": [[1, 1]]},
        "pair_exclude_types": [[0, 0]],
        "atom_exclude_types": [0],
        "preset_out_bias": {"energy": [-4.5, -3.0]},
        "fitting_net": {"vacuum_ref": True},
    }
    config = MFTConfigManager(tuner).build(params)
    model = config["model"]
    assert model["shared_dict"]["shared_descriptor"]["exclude_types"] == [[0, 0]]
    for branch in model["model_dict"].values():
        assert branch["pair_exclude_types"] == [[1, 1]]
        assert branch["atom_exclude_types"] == [1]
        assert branch["preset_out_bias"]["energy"] == [[-3.0], [-4.5]]
        assert branch["fitting_net"]["vacuum_ref"]
    assert config["training"]["save_ckpt"] == str(tmp_path / "model.ckpt")
    data = config["training"]["data_dict"]
    assert data["DOWNSTREAM"]["training_data"]["systems"] == ["d1", "d2"]
    assert data["auxiliary"]["training_data"]["systems"] == ["a1", "a2", "a3"]
    assert data["DOWNSTREAM"]["validation_data"] == {
        "systems": ["valid1", "valid2"],
        "batch_size": "auto:32",
    }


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
    manager = MFTConfigManager(tuner)

    def check(expected: list[float | None]) -> None:
        heads = manager.build(params)["model"]["model_dict"]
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
        manager.build(params)
    tuner.fitting_net_params = {"atom_ener": []}
    check([])
    tuner.fitting_net_params = {"atom_ener": [0.0]}
    check([0.0])


@pytest.mark.parametrize("interaction", ["long_range", "use_srtab", "atom_ener"])
def test_auxiliary_potential(
    interaction: str, tmp_path: Path, pretrained: str, systems_npy: list[str]
) -> None:
    """Before training, the selected energy, force and virial survive joint setup."""
    import torch

    from deepmd.model import (
        get_model,
    )
    from deepmd.model.state import (
        ModelState,
    )
    from deepmd.train.commands import (
        resolve_training,
    )
    from deepmd.train.finetune import (
        transfer_finetune_weights,
    )
    from dpa_adapt.trainer import (
        load_pretrained,
    )

    _, params, _ = load_pretrained(pretrained, "selected")
    if interaction == "long_range":
        params["descriptor"] = {
            "type": "dpa4c",
            "rcut": 3.0,
            "channels": 8,
            "lmax": 2,
            "n_radial": 4,
            "precision": "float64",
            "seed": 17,
        }
        params["long_range"] = {
            "type": "latent_charge",
            "charge_net": {"neuron": [8], "seed": 43},
            "kernel": {"type": "les", "alpha": 0.8},
        }
        params["preset_out_bias"] = {"energy": [-1.0, -2.0]}
        params["fitting_net"]["vacuum_ref"] = True
    elif interaction == "use_srtab":
        table = tmp_path / "table.txt"
        table.write_text("0 3 2 1\n1 1 1 1\n2 0 0 0\n")
        params.update(use_srtab=str(table), sw_rmin=0.6, sw_rmax=2.0, smin_alpha=0.37)
    else:
        params["fitting_net"]["atom_ener"] = [None, 0.0]
        params["descriptor"]["exclude_types"] = []

    original = get_model(params).eval()
    checkpoint = tmp_path / "energy.pt"
    torch.save({"model": ModelState(original, params).state_dict()}, checkpoint)
    tuner = MFTFineTuner(
        str(checkpoint),
        property_name="gap",
        type_map=params["type_map"],
        fitting_net_params={"n_neuron": [16, 16], "seed": 97},
    )
    source, params, _ = load_pretrained(tuner.pretrained, tuner.aux_branch)
    if interaction == "atom_ener":
        tuner.fitting_net_params = None
        tuner.type_map = ["O", "H"]
        manager = MFTConfigManager(tuner)

        def aux_references() -> list[float | None]:
            heads = manager.build(params)["model"]["model_dict"]
            return heads["Default"]["fitting_net"]["atom_ener"]

        tuner.fitting_net_params |= {"seed": 17}
        assert aux_references() == [0.0, None]
        tuner.fitting_net_params["atom_ener"][1] = 0.5
        assert aux_references() == [None, 0.5]
        tuner.fitting_net_params["atom_ener"] = [None, 0.0]
        assert aux_references() == [None, 0.0]
        tuner.type_map = ["H"]
        tuner.fitting_net_params = None
        with pytest.raises(ValueError, match=r"atom_ener.*zero descriptor"):
            MFTConfigManager(tuner).build(params)
        tuner.fitting_net_params["atom_ener"] = [0.0]
    tuner.train_data = tuner.aux_data = systems_npy
    config = MFTConfigManager(tuner).build(params)
    assert "preset_out_bias" not in config["model"]["model_dict"]["property"]
    config, _, rules = resolve_training(config, source)
    heads = config["model"]["model_dict"]
    assert interaction not in heads["property"]
    assert heads["property"]["preset_out_bias"] is None
    target = get_model(heads["Default"]).eval()
    transfer_finetune_weights(source, target, heads["Default"], rules["Default"])
    coords = original.atomic_model.out_bias.new_tensor(
        [[[0.0, 0.0, 0.0], [1.15, 0.0, 0.0], [0.0, 1.4, 0.0]]]
    )
    types = torch.tensor([[0, 1, 0]], device=coords.device)
    if interaction == "atom_ener":
        types = torch.zeros_like(types)
    expected = original(coords, types)
    actual = target(coords, types)
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(actual[key], expected[key])

    if interaction == "use_srtab":
        tuner.type_map = list(reversed(params["type_map"]))
        with pytest.raises(ValueError, match=r"use_srtab.*type_map"):
            MFTConfigManager(tuner).build(params)


def test_mft_delegate_preserves_omitted_type_map_as_none():
    """DPAFineTuner(strategy='mft') without type_map must hand None (not []) to
    the MFT delegate, so it auto-detects the type_map from the checkpoint.
    """
    from dpa_adapt.finetuner import (
        DPAFineTuner,
    )

    ft = DPAFineTuner("model.pt", strategy="mft", property_name="homo")
    assert ft.type_map == []  # frozen-sklearn path keeps a concrete list
    assert ft._ensure_mft().type_map is None  # MFT delegate gets None


def test_mft_fit_type_map_updates_delegate(monkeypatch):
    """fit(..., type_map=...) must override the constructor MFT type_map."""
    from dpa_adapt.finetuner import (
        DPAFineTuner,
    )

    ft = DPAFineTuner(
        "model.pt", strategy="mft", property_name="homo", type_map=["Cu", "O"]
    )
    ft._ensure_mft()

    captured = {}

    def _fake_fit_mft(self, train_data, aux_data, valid_data=None):
        captured["self_type_map"] = self.type_map
        captured["delegate_type_map"] = self._mft.type_map
        return self.output_dir

    monkeypatch.setattr(DPAFineTuner, "_fit_mft", _fake_fit_mft)

    result = ft.fit(
        "train",
        aux_data="aux",
        type_map=["H", "C", "N", "O"],
    )

    assert result == ft.output_dir
    assert captured["self_type_map"] == ["H", "C", "N", "O"]
    assert captured["delegate_type_map"] == ["H", "C", "N", "O"]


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
    assert tuner.fitting_net_params["neuron"] == [16, 16]

    invalid = MFTFineTuner(pretrained, aux_branch="missing", property_name="gap")
    with pytest.raises(ValueError, match=r"missing.*first.*selected"):
        _ = invalid.fitting_net_params


def test_check_shared_type_map(pretrained: str, systems_npy: list[str]) -> None:
    """The inferred or supplied map must cover both training datasets."""
    tuner = MFTFineTuner(pretrained, aux_branch="selected", property_name="gap")
    (Path(systems_npy[1]) / "type_map.raw").write_text("O\nC\n")
    with pytest.raises(ValueError, match=r"Elements.*C"):
        tuner.fit(systems_npy[0], systems_npy[1])
    assert tuner.type_map == ["H", "O"]

    explicit = MFTFineTuner(
        pretrained, aux_branch="selected", property_name="gap", type_map=["H"]
    )
    with pytest.raises(ValueError, match=r"Elements.*O"):
        explicit.fit(systems_npy[0], systems_npy[0])
    assert explicit.type_map == ["H"]
