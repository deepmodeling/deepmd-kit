# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compression prerequisites and state isolation during deployment."""

from pathlib import (
    Path,
)

import pytest

from deepmd import (
    deploy,
)
from deepmd.deploy.compression import (
    compress,
)
from deepmd.dpmodel import (
    build,
)

from ...cases.models.water_model import (
    _config,
)


def test_invalid_compression_preserves_training_model(tmp_path: Path) -> None:
    """A bad destination or an invalid condition leaves the source trainable."""
    model = build(_config("dpa4c")).train()
    with pytest.raises(ValueError, match=r"\.pt2"):
        deploy.freeze(model, tmp_path / "model.pt", compression="required")
    output = tmp_path / "model.pt2"
    with pytest.raises(ValueError, match="charge_spin"):
        deploy.freeze(model, output, compression="auto", charge_spin=(1, 2))
    assert not output.exists()
    assert model.training and not model.get_descriptor().compress


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"exclude_types": [[0, 1]]}, "non-empty `exclude_types`"),
        ({"add_chg_spin_ebd": True, "default_chg_spin": None}, "--charge-spin"),
        ({"radial_modes": 3}, "radial_modes"),
    ],
    ids=["exclusions", "charge", "width"],
)
def test_unsupported_compression(options: dict, error: str) -> None:
    """Automatic freezing can omit a table that explicit compression requires."""
    config = _config("dpa4c")
    config["descriptor"].update(options)
    model = build(config).eval()
    assert compress(model, mode="auto") is None
    with pytest.raises(ValueError, match=error):
        compress(model, mode="required")
    assert not model.get_descriptor().compress


def test_dynamic_and_fixed_charge_tables() -> None:
    """A two-block model can use its tables only with the selected charge state."""
    config = _config("dpa4c")
    config["descriptor"].update(
        n_blocks=2, add_chg_spin_ebd=True, default_chg_spin=[0, 1]
    )
    model = build(config).eval()
    assert compress(model, mode="auto", dynamic_charge_spin=True) is None
    assert not model.get_descriptor().compress
    report = compress(model, mode="required", charge_spin=(1, 2))
    assert report["charge_spin"] == [1, 2]
    assert report["charge_spin_source"] == "explicit"
    assert model.get_descriptor().compress


def test_compression_respects_required_vectors(monkeypatch: pytest.MonkeyPatch) -> None:
    """A bridged model checks vector availability before compression."""
    config = _config("dpa4c")
    config.update(bridging_method="ZBL", long_range={"type": "latent_charge"})
    scalar = build(config).eval()
    assert compress(scalar, mode="auto") is not None

    model = build(config).eval()
    learned, _ = model.atomic_model.fused_decomposition()
    monkeypatch.setattr(type(learned.long_range), "requires_l1", lambda self: True)
    assert compress(model, mode="auto") is None
    with pytest.raises(NotImplementedError, match="degree-one"):
        model.enable_compression()
    assert not learned.descriptor.compress


@pytest.mark.parametrize("mode", ["off", "auto", "required"])
def test_dynamic_state_requires_charge_input(mode: str) -> None:
    model = build(_config("dpa4c")).eval()
    with pytest.raises(ValueError, match="does not use charge_spin"):
        compress(model, mode=mode, dynamic_charge_spin=True)
