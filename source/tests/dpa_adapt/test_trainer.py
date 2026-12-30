# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for dpa_adapt.trainer.DPATrainer."""

from __future__ import (
    annotations,
)

from unittest.mock import (
    patch,
)

import pytest

from dpa_adapt.trainer import (
    DPATrainer,
)

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

DUMMY_TYPE_MAP = ["H", "C", "N", "O"]


def _make_systems(tmp_path, prefix: str, n: int) -> str:
    """Create n empty system dirs and return a glob pattern matching them."""
    root = tmp_path / prefix
    root.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        (root / f"sys_{i:03d}").mkdir()
    return str(root / "sys_*")


@pytest.fixture
def systems(tmp_path):
    """Build train + valid system globs in a tmp directory."""
    train_glob = _make_systems(tmp_path, "train", 60)
    valid_glob = _make_systems(tmp_path, "valid", 60)
    return train_glob, valid_glob


def test_init_validation(tmp_path, systems):
    train_glob, valid_glob = systems

    # train_systems is None
    with pytest.raises(ValueError, match="train_systems"):
        DPATrainer(
            valid_systems=valid_glob,
            type_map=DUMMY_TYPE_MAP,
        )

    # type_map is None
    with pytest.raises(ValueError, match="type_map"):
        DPATrainer(
            train_systems=train_glob,
            valid_systems=valid_glob,
        )

    # freeze_backbone=True without pretrained
    with pytest.raises(ValueError, match="LP requires"):
        DPATrainer(
            train_systems=train_glob,
            valid_systems=valid_glob,
            type_map=DUMMY_TYPE_MAP,
            freeze_backbone=True,
        )

    # pretrained path does not exist
    with pytest.raises(ValueError, match="not found"):
        DPATrainer(
            pretrained=str(tmp_path / "does_not_exist.pt"),
            train_systems=train_glob,
            valid_systems=valid_glob,
            type_map=DUMMY_TYPE_MAP,
        )


# ---------------------------------------------------------------------------
# Pretrained single-task configuration
# ---------------------------------------------------------------------------


def test_explicit_case_embedding(pretrained: str) -> None:
    trainer = DPATrainer(
        pretrained=pretrained,
        train_systems=["/data/sys"],
        valid_systems=["/data/sys"],
        type_map=DUMMY_TYPE_MAP,
        fitting_net_params={"dim_case_embd": 99, "n_neuron": [32]},
    )
    fitting = trainer._build_fitting_net()
    assert fitting["dim_case_embd"] == 99
    assert fitting["neuron"] == [32]
    assert "n_neuron" not in fitting


# ---------------------------------------------------------------------------
# 5. Glob expansion
# ---------------------------------------------------------------------------


def test_glob_expansion(tmp_path):
    train_glob = _make_systems(tmp_path, "train", 70)
    valid_glob = _make_systems(tmp_path, "valid", 70)

    t = DPATrainer(
        train_systems=train_glob,
        valid_systems=valid_glob,
        type_map=DUMMY_TYPE_MAP,
        output_dir=str(tmp_path / "out"),
    )
    config = t._build_config()
    assert len(config["training"]["training_data"]["systems"]) == 70
    assert len(config["training"]["validation_data"]["systems"]) == 70

    # Empty glob raises
    empty_glob = str(tmp_path / "nope" / "*")
    t_empty = DPATrainer(
        train_systems=empty_glob,
        valid_systems=valid_glob,
        type_map=DUMMY_TYPE_MAP,
        output_dir=str(tmp_path / "out2"),
    )
    with pytest.raises(ValueError, match="resolved to 0 systems"):
        t_empty._build_config()


# ---------------------------------------------------------------------------
# Checkpoint selection
# ---------------------------------------------------------------------------


def test_idempotency_skip_when_longer_ckpt_exists(systems, tmp_path):
    train_glob, valid_glob = systems
    out_dir = tmp_path / "out_skip"
    out_dir.mkdir()
    # Place a model.ckpt-100.pt; ask for max_steps=50 → should skip.
    longer_ckpt = out_dir / "model.ckpt-100.pt"
    longer_ckpt.write_bytes(b"")

    t = DPATrainer(
        train_systems=train_glob,
        valid_systems=valid_glob,
        type_map=DUMMY_TYPE_MAP,
        max_steps=50,
        output_dir=str(out_dir),
    )
    with patch("dpa_adapt.trainer.train_model") as run_mock:
        result = t.fit()
        run_mock.assert_not_called()
    assert result == str(longer_ckpt)


def test_seed_propagation(systems, tmp_path):
    train_glob, valid_glob = systems
    t = DPATrainer(
        pretrained=None,
        train_systems=train_glob,
        valid_systems=valid_glob,
        type_map=DUMMY_TYPE_MAP,
        seed=12345,
        output_dir=str(tmp_path / "out_seed"),
    )
    cfg = t._build_config()
    assert cfg["model"]["descriptor"]["seed"] == 12345
    assert cfg["model"]["fitting_net"]["seed"] == 12345
    assert cfg["training"]["seed"] == 12345
    assert "seed" not in cfg
    assert cfg["model"]["descriptor"]["activation_function"] == "silut:3.0"
    assert cfg["model"]["descriptor"]["repflow"]["fix_stat_std"] == 0.3
