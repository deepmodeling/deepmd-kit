# SPDX-License-Identifier: LGPL-3.0-or-later
# Tests for fparam (frame-level condition input) support.

from __future__ import (
    annotations,
)

from unittest.mock import (
    patch,
)

import numpy as np
import pytest

from dpa_adapt.data.errors import (
    DPADataError,
)
from dpa_adapt.trainer import (
    DPATrainer,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DUMMY_TYPE_MAP = ["H", "C", "N", "O"]


def _make_systems(tmp_path, prefix: str, n: int) -> str:
    """Create n empty system dirs and return a glob pattern matching them."""
    root = tmp_path / prefix
    root.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        (root / f"sys_{i:03d}").mkdir()
    return str(root / "sys_*")


def _make_dummy_trainer(fparam_dim=0, **kwargs):
    """Construct a DPATrainer with minimal valid args."""
    defaults = {
        "pretrained": None,
        "train_systems": "dummy_train",
        "valid_systems": "dummy_valid",
        "type_map": DUMMY_TYPE_MAP,
        "fparam_dim": fparam_dim,
    }
    defaults.update(kwargs)
    return DPATrainer(**defaults)


# ---------------------------------------------------------------------------
# Tests: trainer fparam_dim validation in __init__
# ---------------------------------------------------------------------------


def test_trainer_fparam_dim_negative_raises():
    """DPATrainer(fparam_dim=-1) raises ValueError."""
    with pytest.raises(ValueError, match="fparam_dim must be a non-negative"):
        _make_dummy_trainer(fparam_dim=-1)


def test_trainer_fparam_dim_non_int_raises():
    """DPATrainer(fparam_dim='3') raises ValueError."""
    with pytest.raises(ValueError, match="fparam_dim must be a non-negative"):
        _make_dummy_trainer(fparam_dim="3")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Tests: trainer._build_fitting_net fparam injection
# ---------------------------------------------------------------------------


def test_trainer_fparam_dim_injected_in_fitting_net():
    """DPATrainer(fparam_dim=3)._build_fitting_net() includes numb_fparam=3."""
    t = _make_dummy_trainer(fparam_dim=3)
    fn = t._build_fitting_net()
    assert fn["numb_fparam"] == 3


def test_trainer_fparam_dim_zero_not_injected():
    """DPATrainer(fparam_dim=0)._build_fitting_net() does NOT contain 'fparam_dim'."""
    t = _make_dummy_trainer(fparam_dim=0)
    fn = t._build_fitting_net()
    assert "fparam_dim" not in fn


# ---------------------------------------------------------------------------
# Tests: trainer._validate_fparam
# ---------------------------------------------------------------------------


def test_validate_fparam_missing_file_raises(tmp_path):
    """_validate_fparam raises DPADataError when fparam.npy is missing."""
    sys_dir = tmp_path / "system"
    set_dir = sys_dir / "set.000"
    set_dir.mkdir(parents=True)

    with pytest.raises(DPADataError, match="is missing"):
        DPATrainer._validate_fparam([str(sys_dir)], fparam_dim=2)


def test_validate_fparam_wrong_shape_raises(tmp_path):
    """_validate_fparam raises DPADataError when shape[1] != fparam_dim."""
    sys_dir = tmp_path / "system"
    set_dir = sys_dir / "set.000"
    set_dir.mkdir(parents=True)
    # shape (5, 3), expected dim 2
    np.save(str(set_dir / "fparam.npy"), np.zeros((5, 3)))

    with pytest.raises(DPADataError, match="has shape"):
        DPATrainer._validate_fparam([str(sys_dir)], fparam_dim=2)


def test_validate_fparam_correct_passes(tmp_path):
    """_validate_fparam does NOT raise when shape matches."""
    sys_dir = tmp_path / "system"
    set_dir = sys_dir / "set.000"
    set_dir.mkdir(parents=True)
    np.save(str(set_dir / "fparam.npy"), np.zeros((5, 2)))

    # Should not raise
    DPATrainer._validate_fparam([str(sys_dir)], fparam_dim=2)


def test_validate_fparam_1d_raises_dpadataerror(tmp_path):
    """A malformed 1-D fparam.npy raises DPADataError, not a bare IndexError."""
    sys_dir = tmp_path / "system"
    set_dir = sys_dir / "set.000"
    set_dir.mkdir(parents=True)
    np.save(str(set_dir / "fparam.npy"), np.zeros((5,)))  # 1-D, not (n, dim)

    with pytest.raises(DPADataError, match="2-D"):
        DPATrainer._validate_fparam([str(sys_dir)], fparam_dim=2)


def test_validate_fparam_row_count_mismatch_raises(tmp_path):
    """Row count must match the set's frame count (coord.npy)."""
    sys_dir = tmp_path / "system"
    set_dir = sys_dir / "set.000"
    set_dir.mkdir(parents=True)
    np.save(str(set_dir / "fparam.npy"), np.zeros((5, 2)))  # 5 rows
    np.save(str(set_dir / "coord.npy"), np.zeros((4, 6)))  # 4 frames

    with pytest.raises(DPADataError, match="rows but set"):
        DPATrainer._validate_fparam([str(sys_dir)], fparam_dim=2)


def test_validate_fparam_multiple_systems(tmp_path):
    """_validate_fparam checks all set.* dirs across multiple systems."""
    for i in range(2):
        sys_dir = tmp_path / f"sys_{i}"
        for s in ("set.000", "set.001"):
            (sys_dir / s).mkdir(parents=True)
            np.save(str(sys_dir / s / "fparam.npy"), np.zeros((10, 3)))

    DPATrainer._validate_fparam(
        [str(tmp_path / "sys_0"), str(tmp_path / "sys_1")],
        fparam_dim=3,
    )


# ---------------------------------------------------------------------------
# Tests: DPAFineTuner forwards fparam_dim to DPATrainer
# ---------------------------------------------------------------------------


def test_finetuner_fparam_forwarded_to_trainer():
    """DPAFineTuner(fparam_dim=4, strategy='finetune') passes fparam_dim=4 to DPATrainer."""
    with patch("dpa_adapt.trainer.DPATrainer") as mock_trainer_cls:
        from dpa_adapt.finetuner import (
            DPAFineTuner,
        )

        ft = DPAFineTuner(
            pretrained="dummy.pt",
            strategy="finetune",
            fparam_dim=4,
        )

        # Call _fit_training directly (skip type_map resolution, skip actual fit)
        ft._fit_training("dummy_train", "dummy_valid", DUMMY_TYPE_MAP)

        mock_trainer_cls.assert_called_once()
        _, kwargs = mock_trainer_cls.call_args
        assert kwargs["fparam_dim"] == 4


def test_finetuner_fparam_zero_not_forwarded():
    """DPAFineTuner(fparam_dim=0) passes fparam_dim=0 (default, disabled)."""
    with patch("dpa_adapt.trainer.DPATrainer") as mock_trainer_cls:
        from dpa_adapt.finetuner import (
            DPAFineTuner,
        )

        ft = DPAFineTuner(
            pretrained="dummy.pt",
            strategy="finetune",
        )

        ft._fit_training("dummy_train", "dummy_valid", DUMMY_TYPE_MAP)

        mock_trainer_cls.assert_called_once()
        _, kwargs = mock_trainer_cls.call_args
        assert kwargs["fparam_dim"] == 0


# ---------------------------------------------------------------------------
# Tests: CLI --fparam-dim parsing
# ---------------------------------------------------------------------------


def test_cli_fparam_dim_parsed():
    """--fparam-dim 3 is parsed to args.fparam_dim == 3."""
    from dpa_adapt.cli import (
        get_parser,
    )

    parser = get_parser()
    args = parser.parse_args(
        [
            "fit",
            "--pretrained",
            "model.pt",
            "--train-data",
            "x",
            "--fparam-dim",
            "3",
        ]
    )
    assert args.fparam_dim == 3


def test_cli_fparam_dim_default_zero():
    """Without --fparam-dim, args.fparam_dim defaults to 0."""
    from dpa_adapt.cli import (
        get_parser,
    )

    parser = get_parser()
    args = parser.parse_args(
        [
            "fit",
            "--pretrained",
            "model.pt",
            "--train-data",
            "x",
        ]
    )
    assert args.fparam_dim == 0


def test_mft_requires_downstream_fparam(systems_npy: list[str]) -> None:
    """The property branch validates its conditions before loading the source."""
    from dpa_adapt import (
        MFTFineTuner,
    )

    tuner = MFTFineTuner("model.pt", property_name="gap", fparam_dim=3)
    with pytest.raises(DPADataError, match="is missing"):
        tuner.fit(train_data=systems_npy, aux_data=systems_npy)


def test_mft_energy_input_width(pretrained: str, systems_npy: list[str]) -> None:
    """A transferred energy head must accept the requested frame parameters."""
    from pathlib import (
        Path,
    )

    from dpa_adapt import (
        MFTFineTuner,
    )

    data = Path(systems_npy[0]) / "set.000"
    np.save(data / "fparam.npy", np.zeros((2, 2)))
    tuner = MFTFineTuner(
        pretrained, aux_branch="source", downstream_task_type="ener", fparam_dim=2
    )
    with pytest.raises(ValueError, match=r"numb_fparam=0.*fparam_dim=2"):
        tuner.fit(systems_npy[0], systems_npy[1])
