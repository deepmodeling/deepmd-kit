# SPDX-License-Identifier: LGPL-3.0-or-later
"""Adapt a real checkpoint with a frozen or trainable descriptor."""

import json
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest

from deepmd.infer import (
    DeepEval,
)
from dpa_adapt import (
    DPAFineTuner,
    DPATrainer,
)


def test_strategy_validation() -> None:
    with pytest.raises(ValueError, match="strategy"):
        DPAFineTuner("model.pt", strategy="nonexistent")
    assert DPAFineTuner("model.pt").strategy == "frozen_sklearn"


@pytest.mark.parametrize("strategy", ["frozen_head", "finetune"])
def test_train_selected_descriptor(
    strategy: str, pretrained: str, systems_npy: list[str], tmp_path: Path
) -> None:
    """A fresh property head must use the chosen descriptor, including its weights."""
    output = tmp_path / "out"
    output.mkdir()
    # A shorter checkpoint does not satisfy the requested training length.
    (output / "model.ckpt-1.pt").touch()
    tuner = DPAFineTuner(
        pretrained,
        strategy=strategy,
        init_branch="source",
        type_map=["O", "H"] if strategy == "frozen_head" else None,
        property_name="gap",
        fitting_net_params={"neuron": [8, 8], "precision": "float64"},
        max_steps=2,
        batch_size=1,
        output_dir=str(output),
    )
    checkpoint = tuner.fit(systems_npy, valid_data=systems_npy)
    assert checkpoint == str(output / "model.ckpt-2.pt")
    config = json.loads((output / "input.json").read_text())
    expected_map = ["O", "H"] if strategy == "frozen_head" else ["H", "O"]
    assert config["model"]["type_map"] == expected_map
    descriptor = config["model"]["descriptor"]
    assert descriptor["repflow"]["n_dim"] == 16
    assert descriptor["activation_function"] == "silu"
    assert descriptor["trainable"] == (strategy == "finetune")
    fitting = config["model"]["fitting_net"]
    assert fitting["property_name"] == "gap"
    assert fitting["task_dim"] == 1
    assert fitting["intensive"] is True
    assert "dim_case_embd" not in fitting
    assert config["learning_rate"]["decay_steps"] == 1000
    assert config["training"]["gradient_max_norm"] == 5.0
    assert config["loss"] == {
        "type": "property",
        "loss_func": "mse",
        "metric": ["mae", "rmse"],
    }
    # Both like-species pairs are excluded, at different levels of the model.
    coords = np.zeros((1, 4, 3))
    coords[0, :, 0] = [0.0, 0.8, 1.5, 2.1]
    species = ["H", "H", "O", "O"]
    with (
        DeepEval(pretrained, head="selected") as source,
        DeepEval(checkpoint) as fitted,
    ):
        before = source.eval_descriptor(coords, None, [0, 0, 1, 1])
        after = fitted.eval_descriptor(
            coords, None, [expected_map.index(t) for t in species]
        )
    if strategy == "frozen_head":
        np.testing.assert_allclose(after, before, rtol=1e-10, atol=1e-12)
    else:
        assert not np.array_equal(after, before)

    result = tuner.evaluate(systems_npy)
    np.testing.assert_allclose(result.labels[:, 0], [3.0, 3.4, 3.6])
    assert result.predictions.shape == (3, 1)
    assert result.n_frames == 3
    assert result.n_systems == 2
    errors = result.predictions - result.labels
    assert result.mae == pytest.approx(np.mean(np.abs(errors)))
    assert result.rmse == pytest.approx(np.sqrt(np.mean(errors**2)))
    trainer = DPATrainer(
        train_systems=systems_npy,
        valid_systems=systems_npy,
        type_map=["H", "O"],
        output_dir=str(output),
    )
    assert trainer.evaluate(str(tmp_path / "system_*")) == {
        key: result[key] for key in ("mae", "rmse", "n_frames", "n_systems")
    }


@pytest.mark.parametrize(
    ("canonical", "descriptor"),
    [
        (
            False,
            {
                "type": "dpa4",
                "channels": 16,
                "sel": 20,
                "mmax": 1,
                "n_blocks": 2,
                "moe": {"n_experts": 0, "element": False, "mat_prob": 0.0},
            },
        ),
        (True, {"type": "dpa4c", "channels": 8}),
    ],
    ids=["dpa4-moe", "dpa4c-canonical"],
)
def test_frozen_contact_geometry(
    canonical: bool, descriptor: dict, systems_npy: list[str], tmp_path: Path
) -> None:
    """Frozen features retain task increments and both sides of the contact clamp."""
    import torch

    from deepmd.config.bridging import (
        expand_bridging_method,
    )
    from deepmd.pt_expt.model import (
        get_model,
    )
    from deepmd.pt_expt.model.state import (
        ModelState,
    )

    params = {
        "type_map": ["O", "H"],
        "descriptor": {
            **descriptor,
            "rcut": 4.0,
            "lmax": 2,
            "n_radial": 8,
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {"neuron": [16, 16], "seed": 1},
        "bridging_method": "nlh",
        "bridging_clamp": 0.6,
        "bridging_support": 1,
    }
    if canonical:
        params = expand_bridging_method(params)
    source_path = str(tmp_path / "source.pt")
    model = get_model(params)
    if "moe" in descriptor:
        increments = model.get_descriptor().branch_local_parameters()
        assert increments
        generator = torch.Generator(device=increments[0].device).manual_seed(1)
        with torch.no_grad():
            for parameter in increments:
                parameter.normal_(std=0.05, generator=generator)
    state = ModelState(model, params).state_dict()
    torch.save({"model": state}, source_path)
    tuner = DPAFineTuner(
        source_path,
        strategy="frozen_head",
        property_name="gap",
        max_steps=1,
        batch_size=1,
        output_dir=str(tmp_path / "out"),
    )
    # A single short O-H contact would move the data edge of a trainable descriptor.
    system = systems_npy[1]
    np.save(Path(system) / "set.000" / "coord.npy", [[0.0, 0.0, 0.0, 0.8, 0.0, 0.0]])
    checkpoint = tuner.fit(system, valid_data=system)
    coords = np.zeros((2, 3, 3))
    coords[:, 1:, 0] = [[0.23, 2.0], [1.3, 2.8]]
    with (
        DeepEval(source_path) as source,
        DeepEval(checkpoint) as fitted,
    ):
        before = source.eval_descriptor(coords, None, [0, 1, 1])
        after = fitted.eval_descriptor(coords, None, [0, 1, 1])
    np.testing.assert_allclose(after, before, rtol=1e-10, atol=1e-12)


def _mock_load_descriptor_model_cache_test(self):
    self._checkpoint_type_map = ["H", "O"]


class TestFitDescriptorCache:
    """_fit_sklearn() caches extracted descriptors via desc_cache."""

    def test_fit_uses_cache(self, tmp_path, monkeypatch):
        """Second fit() on same data hits the cache — extraction called once."""
        import numpy as np

        # Isolate cache to a temp directory.
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

        # Create pretrained checkpoint file (cache key uses its mtime).
        ckpt = tmp_path / "fake.pt"
        ckpt.write_text("mock")

        # Create a minimal deepmd/npy system.
        root = tmp_path / "sys"
        root.mkdir()
        (root / "type.raw").write_text("0\n1\n")
        (root / "type_map.raw").write_text("H\nO\n")
        sd = root / "set.000"
        sd.mkdir()
        np.save(sd / "coord.npy", np.zeros((3, 6)))
        np.save(sd / "box.npy", np.tile(np.eye(3).ravel(), (3, 1)))
        np.save(sd / "energy.npy", np.arange(3, dtype=float))

        call_count = 0

        def _fake_extract(self, systems):
            nonlocal call_count
            call_count += 1
            n_frames = sum(s.data["coords"].shape[0] for s in systems)
            return np.random.default_rng(42).random((n_frames, 32))

        with (
            patch.object(
                DPAFineTuner,
                "_load_descriptor_model",
                _mock_load_descriptor_model_cache_test,
            ),
            patch.object(DPAFineTuner, "_extract_features", _fake_extract),
        ):
            m = DPAFineTuner(pretrained=str(ckpt), predictor="ridge")
            m.fit(str(root), target_key="energy")

            m2 = DPAFineTuner(pretrained=str(ckpt), predictor="ridge")
            m2.fit(str(root), target_key="energy")

        assert call_count == 1, f"Expected 1 extraction call, got {call_count}"
