# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compression requirements for graph and canonical export targets."""

from pathlib import (
    Path,
)

import pytest
import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.export import compress as compression
from deepmd.export import (
    snapshot,
)

from ...cases.models.water_model import (
    _config,
)


def test_invalid_compression_preserves_training_model(tmp_path: Path) -> None:
    """Invalid targets and spacings leave the supplied model trainable."""
    model = get_model(_config("dpa4c")).train()
    with pytest.raises(ValueError, match="output path"):
        compression.compress_model(model, str(tmp_path / "model.pt"))
    for step in (float("inf"), float("nan"), 0.0):
        with pytest.raises(ValueError, match="finite positive table stride"):
            compression.compress_model(model, str(tmp_path / "model.pte"), stride=step)
    with pytest.raises(ValueError, match="Unsupported lower_kind"):
        compression.compress_model(
            model, str(tmp_path / "model.pte"), lower_kind="unknown"
        )
    assert model.training and not model.get_descriptor().compress


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"exclude_types": [[0, 1]]}, "non-empty `exclude_types`"),
        (
            {"add_chg_spin_ebd": True, "default_chg_spin": None},
            "requires `default_chg_spin`",
        ),
        ({"radial_modes": 3}, "radial_modes"),
        (
            {"n_blocks": 2, "add_chg_spin_ebd": True, "default_chg_spin": [0, 1]},
            "compact canonical",
        ),
    ],
    ids=["exclusions", "charge", "width", "blocks"],
)
def test_unsupported_compression(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    options: dict,
    error: str,
) -> None:
    """Automatic and explicit export agree on the unsupported configuration."""
    monkeypatch.setattr(env, "DEVICE", torch.device("cpu"))
    config = _config("dpa4c")
    config["descriptor"].update(options)
    model = get_model(config).eval()
    assert snapshot.select_auto_export(model) is False
    assert "Freezing without compression" in caplog.text
    assert error in caplog.text
    output = tmp_path / "explicit.pt2"
    with pytest.raises(ValueError, match=error):
        compression.compress_model(model, str(output))
    assert not output.exists()


def test_compression_respects_required_vectors(monkeypatch: pytest.MonkeyPatch) -> None:
    """A bridged model checks vector availability before compression and on reload."""
    monkeypatch.setattr(env, "DEVICE", torch.device("cpu"))
    config = _config("dpa4c")
    config.update(bridging_method="ZBL", long_range={"type": "latent_charge"})
    scalar = get_model(config).eval()
    assert snapshot.select_auto_export(scalar)
    scalar.enable_compression()
    record = {"model": scalar.serialize()}

    model = get_model(config).eval()
    learned, _ = model.atomic_model.fused_decomposition()
    monkeypatch.setattr(type(learned.long_range), "requires_l1", lambda self: True)
    assert snapshot.select_auto_export(model) is False
    with pytest.raises(NotImplementedError, match="degree-one"):
        model.enable_compression()
    assert not learned.descriptor.compress
    with pytest.raises(NotImplementedError, match="degree-one"):
        snapshot.resolve_export("model.pt2", record, "auto")
