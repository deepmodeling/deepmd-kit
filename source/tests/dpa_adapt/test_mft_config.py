# SPDX-License-Identifier: LGPL-3.0-or-later
import os
from typing import (
    ClassVar,
)

import pytest

from dpa_adapt.config.manager import (
    MFTConfigManager,
)
from dpa_adapt.mft import (
    MFTFineTuner,
)


class FakeTuner:
    pretrained = "/share/DPA-3.1-3M.pt"
    aux_branch = "MP_traj_v024_alldata_mixu"
    aux_prob = 0.5
    type_map: ClassVar[list[str]] = ["Cu", "O"]
    fitting_net_params: ClassVar[dict[str, object]] = {
        "type": "ener",
        "neuron": [240, 240, 240],
    }
    downstream_task_type = "ener"
    learning_rate = 1e-3
    stop_lr = 1e-5
    max_steps = 1000
    batch_size = "auto:32"
    seed = 42
    output_dir = "/tmp/mft_test"
    save_freq = 500
    disp_freq = 100
    train_data = "/data/downstream"
    aux_data = "/data/aux"
    valid_data = None


def test_training_save_ckpt_under_output_dir():
    """save_ckpt pins the checkpoint prefix under output_dir, so DeePMD writes
    model.ckpt-*.pt where _freeze_ckpt()/evaluate()/predict() later look.
    """
    config = MFTConfigManager(FakeTuner()).build()
    assert config["training"]["save_ckpt"] == os.path.join(
        "/tmp/mft_test", "model.ckpt"
    )


def test_mft_delegate_preserves_omitted_type_map_as_none():
    """DPAFineTuner(strategy='mft') without type_map must hand None (not []) to
    the MFT delegate, so it auto-detects the type_map from the checkpoint.
    """
    from dpa_adapt.finetuner import (
        DPAFineTuner,
    )

    ft = DPAFineTuner(strategy="mft", property_name="homo")
    assert ft.type_map == []  # frozen-sklearn path keeps a concrete list
    assert ft._ensure_mft().type_map is None  # MFT delegate gets None


def test_mft_fit_type_map_updates_delegate(monkeypatch):
    """fit(..., type_map=...) must override the constructor MFT type_map."""
    from dpa_adapt.finetuner import (
        DPAFineTuner,
    )

    ft = DPAFineTuner(strategy="mft", property_name="homo", type_map=["Cu", "O"])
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


def test_build_cmd_flags():
    cm = MFTConfigManager(FakeTuner())
    cmd = cm.build_cmd("input.json")
    assert "--use-pretrain-script" not in cmd
    assert "--model-branch" not in cmd
    assert "--finetune" in cmd
    assert cmd[cmd.index("--finetune") + 1] == "/share/DPA-3.1-3M.pt"
    assert "--skip-neighbor-stat" in cmd


def test_systems_accepts_list():
    t = FakeTuner()
    t.train_data = ["/data/d1", "/data/d2"]
    t.aux_data = ["/data/a1", "/data/a2", "/data/a3"]
    config = MFTConfigManager(t).build()
    dd = config["training"]["data_dict"]
    assert dd["DOWNSTREAM"]["training_data"]["systems"] == ["/data/d1", "/data/d2"]
    assert dd["MP_traj_v024_alldata_mixu"]["training_data"]["systems"] == [
        "/data/a1",
        "/data/a2",
        "/data/a3",
    ]


def test_validation_data_written_to_downstream_branch():
    t = FakeTuner()
    t.valid_data = ["/data/valid1", "/data/valid2"]
    config = MFTConfigManager(t).build()
    downstream = config["training"]["data_dict"]["DOWNSTREAM"]
    assert downstream["validation_data"] == {
        "systems": ["/data/valid1", "/data/valid2"],
        "batch_size": "auto:32",
    }


def test_aux_prob_out_of_range_raises():
    t = FakeTuner()
    t.aux_prob = 1.5
    with pytest.raises(ValueError, match="aux_prob"):
        MFTConfigManager(t).build()


def test_fitting_net_default_when_none():
    t = FakeTuner()
    t.fitting_net_params = None
    config = MFTConfigManager(t).build()
    md = config["model"]["model_dict"]
    assert md["MP_traj_v024_alldata_mixu"]["fitting_net"] == {"type": "ener"}
    assert md["DOWNSTREAM"]["fitting_net"] == {"type": "ener"}


# --- MFTFineTuner.__init__ auto-reading fitting_net from checkpoint ----------


def _fake_sd(branches):
    """Build a minimal state_dict mirroring the real checkpoint layout."""
    return {
        "model": {
            "_extra_state": {
                "model_params": {
                    "model_dict": {
                        name: {"fitting_net": fn} for name, fn in branches.items()
                    }
                }
            }
        }
    }


def test_explicit_fitting_net_params_skips_ckpt_load(monkeypatch):
    """Backward compat: when user supplies fitting_net_params, the
    checkpoint is not touched and the user's value is kept verbatim.
    """
    import torch

    def _explode(*args, **kwargs):
        raise AssertionError(
            "torch.load must not be called when fitting_net_params is provided"
        )

    monkeypatch.setattr(torch, "load", _explode)

    custom = {"type": "ener", "neuron": [123, 456], "resnet_dt": True}
    t = MFTFineTuner(
        pretrained="/does/not/exist.pt",
        aux_branch="Domains_Alloy",
        property_name="homo",
        fitting_net_params=custom,
    )
    assert t.fitting_net_params == custom


def test_fitting_net_params_auto_read_from_ckpt(monkeypatch):
    """When fitting_net_params is omitted, MFTFineTuner pulls it out of the
    checkpoint at the documented nested path.
    """
    import torch

    expected = {"type": "ener", "neuron": [240, 240, 240], "resnet_dt": True}
    fake = _fake_sd(
        {
            "Domains_Alloy": expected,
            "MP_traj_v024_alldata_mixu": {"type": "ener", "neuron": [120, 120]},
        }
    )
    monkeypatch.setattr(torch, "load", lambda *a, **kw: fake)

    t = MFTFineTuner(
        pretrained="/does/not/exist.pt",
        aux_branch="Domains_Alloy",
        property_name="homo",
    )
    assert t.fitting_net_params == expected


class TestAutoTypeMap:
    """When type_map is not provided, MFTFineTuner auto-detects it from the
    checkpoint and validates data type_maps.
    """

    def _fake_ckpt_sd(self, type_map=None):
        """Minimal DPA-3.1-3M-like state_dict with a shared type_map."""
        if type_map is None:
            type_map = ["H", "He", "Li", "Be", "B", "C", "N", "O"]
        return {
            "model": {
                "_extra_state": {
                    "model_params": {
                        "shared_dict": {
                            "dpa3_descriptor": {"type": "dpa3"},
                            "type_map": type_map,
                        },
                        "model_dict": {
                            "Domains_Alloy": {
                                "fitting_net": {"type": "ener"},
                            },
                        },
                    }
                }
            }
        }

    def test_resolved_type_map_reaches_config(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The checkpoint type map is shared by the generated training heads."""
        import torch

        monkeypatch.setattr(torch, "load", lambda *a, **kw: self._fake_ckpt_sd())
        tuner = MFTFineTuner(
            pretrained="/fake.pt",
            aux_branch="Domains_Alloy",
            property_name="homo",
        )
        assert tuner.type_map is None
        tuner.train_data = "/data/downstream"
        tuner.aux_data = "/data/aux"
        tuner._validate_and_resolve_type_map(tuner.train_data, tuner.aux_data)
        assert tuner.type_map == ["H", "He", "Li", "Be", "B", "C", "N", "O"]

        config = MFTConfigManager(tuner).build()
        assert config["model"]["shared_dict"]["type_map"] == tuner.type_map

    def test_explicit_type_map_still_respected(self, monkeypatch):
        """When user passes type_map explicitly, it is used verbatim."""
        import torch

        monkeypatch.setattr(
            torch,
            "load",
            lambda *a, **kw: self._fake_ckpt_sd(),
        )

        t = MFTFineTuner(
            pretrained="/fake.pt",
            aux_branch="Domains_Alloy",
            property_name="homo",
            type_map=["Cu", "O"],
        )
        t.train_data = "/data/downstream"
        t.aux_data = "/data/aux"

        config = MFTConfigManager(t).build()
        shared = config["model"]["shared_dict"]
        assert shared["type_map"] == ["Cu", "O"]

    def test_data_type_map_validated_against_checkpoint(self, monkeypatch, tmp_path):
        """If data type_map.raw contains elements not in the checkpoint,
        _validate_and_resolve_type_map raises ValueError.
        """
        import numpy as np
        import torch

        monkeypatch.setattr(
            torch,
            "load",
            lambda *a, **kw: self._fake_ckpt_sd(),
        )

        t = MFTFineTuner(
            pretrained="/fake.pt",
            aux_branch="Domains_Alloy",
            property_name="homo",
        )

        # Create a system with an unsupported element
        sysdir = tmp_path / "sys"
        sysdir.mkdir()
        (sysdir / "type.raw").write_text("0\n1\n")
        (sysdir / "type_map.raw").write_text("Pu\nU\n")
        sd = sysdir / "set.000"
        sd.mkdir()
        np.save(sd / "coord.npy", np.zeros((1, 6)))
        np.save(sd / "box.npy", np.eye(3).reshape(1, 9))

        with pytest.raises(ValueError, match="Pu"):
            t._validate_and_resolve_type_map(str(sysdir), str(tmp_path))


def test_unknown_aux_branch_raises_with_branch_list(monkeypatch):
    """If aux_branch is not in the checkpoint, the error names the bad
    branch and lists what IS available.  With lazy loading the error is
    raised on first access to ``fitting_net_params``, not at construction.
    """
    import torch

    fake = _fake_sd(
        {
            "Domains_Alloy": {"type": "ener"},
            "MP_traj_v024_alldata_mixu": {"type": "ener"},
            "Omat24": {"type": "ener"},
        }
    )
    monkeypatch.setattr(torch, "load", lambda *a, **kw: fake)

    t = MFTFineTuner(
        pretrained="/does/not/exist.pt",
        aux_branch="NotARealBranch",
        property_name="homo",
    )
    with pytest.raises(ValueError) as exc_info:
        _ = t.fitting_net_params  # triggers lazy load
    msg = str(exc_info.value)
    assert "NotARealBranch" in msg
    assert "Domains_Alloy" in msg
    assert "MP_traj_v024_alldata_mixu" in msg
    assert "Omat24" in msg
