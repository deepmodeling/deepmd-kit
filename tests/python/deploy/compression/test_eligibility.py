# SPDX-License-Identifier: LGPL-3.0-or-later
from pathlib import (
    Path,
)

import pytest
import torch

from deepmd import (
    deploy,
)
from deepmd.deploy.compression import (
    compress,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from tests.cases.compositions.long_range import (
    _compressible_config,
)
from tests.cases.model_inputs.dpa3 import (
    deployment_config,
)
from tests.cases.model_inputs.dpa4c import (
    activate_blocks,
    water_model,
)
from tests.cases.model_inputs.se_a import (
    se_e2_a_child,
)


@pytest.mark.cpu_ci
def test_folded_charge_and_multiblock_response() -> None:
    """The frame constraint and both descriptor blocks use the same fixed condition."""
    config = _compressible_config("les", {"source": "charge_spin"})
    config["descriptor"].update(n_blocks=2, add_chg_spin_ebd=True)
    model = build(config).eval().requires_grad_(False)
    activate_blocks(model.get_descriptor())
    pos = torch.tensor(
        [[[0, 0, 0], [1.4, 0, 0]], [[0, 0, 0], [1.3, 0, 0]]], dtype=torch.float64
    )
    types = torch.tensor([[0, 1], [1, 0]])
    state = torch.tensor([[1, 2], [1, 2]])
    expected = forward_graph(model, pos, types, charge_spin=state)
    assert compress(model, mode="auto") is None
    assert compress(model, mode="auto", dynamic_charge_spin=True) is None
    with pytest.raises(ValueError, match="integer"):
        compress(model, mode="auto", charge_spin=[1.0000000001, 2])
    info = compress(model, mode="required", charge_spin=[1, 2])
    assert info["charge_spin"] == [1, 2]
    assert info["charge_spin_source"] == "explicit"
    actual = forward_graph(model, pos, types)
    for name in ("energy", "force", "virial"):
        torch.testing.assert_close(actual[name], expected[name], rtol=2e-5, atol=2e-6)
    with pytest.raises(ValueError, match="folded"):
        forward_graph(model, pos, types, charge_spin=torch.tensor([[1, 2], [0, 1]]))
    model.get_descriptor().compress_data.zero_()
    changed = forward_graph(model, pos, types)
    assert not torch.allclose(actual["energy"], changed["energy"])
    assert not torch.allclose(actual["force"], changed["force"])


@pytest.mark.cpu_ci
def test_fixed_state_with_untabulated_consumer(monkeypatch: pytest.MonkeyPatch) -> None:
    """A hybrid specializes the DPA3 input even when only SE-A is tabulated."""
    config = deployment_config()
    dpa3 = config["descriptor"]
    dpa3.update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])
    config["descriptor"] = {"type": "hybrid", "list": [se_e2_a_child(), dpa3]}
    model = build(config).eval().requires_grad_(False)
    model.min_nbor_dist = 0.7
    pos = torch.tensor(
        [[[0, 0, 0], [1.28, 0, 0]], [[0, 0, 0], [1.45, 0, 0]]], dtype=torch.float64
    )
    types = torch.tensor([[0, 1], [1, 0]])
    fixed = torch.tensor([[1, 2], [1, 2]])
    mixed = torch.tensor([[1, 2], [2, 3]])
    expected = forward_graph(model, pos, types, charge_spin=fixed)["energy"]
    assert not torch.allclose(
        forward_graph(model, pos, types, charge_spin=mixed)["energy"], expected
    )

    def veto() -> None:
        raise NotImplementedError("The combination requires unmodified embeddings")

    with monkeypatch.context() as patch:
        patch.setattr(model.get_descriptor(), "validate_compression", veto)
        assert compress(model, mode="auto") is None
        with pytest.raises(ValueError, match="combination"):
            compress(model, mode="required")
        assert not model.get_descriptor().descrpt_list[0].compress

    info = compress(model, mode="required", charge_spin=[1, 2])
    assert model.fixed_charge_spin == tuple(info["charge_spin"]) == (1, 2)
    for state in (None, fixed):
        actual = forward_graph(model, pos, types, charge_spin=state)
        torch.testing.assert_close(actual["energy"], expected)
    with pytest.raises(ValueError, match="folded"):
        forward_graph(model, pos, types, charge_spin=mixed)
    with pytest.raises(ValueError, match="fixed charge_spin"):
        compress(model, mode="off", dynamic_charge_spin=True)
    with pytest.raises(ValueError, match="fixed charge_spin"):
        compress(model, mode="auto", charge_spin=[0, 1])


def test_invalid_compression_preserves_training_model(tmp_path: Path) -> None:
    """A bad destination or an invalid condition leaves the source trainable."""
    model = build(water_model()).train()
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
    config = water_model()
    config["descriptor"].update(options)
    model = build(config).eval()
    assert compress(model, mode="auto") is None
    with pytest.raises(ValueError, match=error):
        compress(model, mode="required")
    assert not model.get_descriptor().compress


def test_dynamic_and_fixed_charge_tables() -> None:
    """A two-block model can use its tables only with the selected charge state."""
    config = water_model()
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
    config = water_model()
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
    model = build(water_model()).eval()
    with pytest.raises(ValueError, match="does not use charge_spin"):
        compress(model, mode=mode, dynamic_charge_spin=True)
