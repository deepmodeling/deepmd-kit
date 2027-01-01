# SPDX-License-Identifier: LGPL-3.0-or-later
"""Observed elements from PyTorch training through checkpoint and portable models."""

import json
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)


@pytest.mark.parametrize("preset", [None, ["O", "Au"]])
def test_observed_types(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preset: list[str] | None
) -> None:
    """Declared elements override model metadata but never bias validation."""
    torch = pytest.importorskip("torch")
    from deepmd.dpmodel.serialization import (
        save_dp_model,
    )
    from deepmd.execution.bindings.factory import (
        get_model,
    )
    from deepmd.execution.runtime.env import (
        DEVICE,
    )
    from deepmd.export.serialization import (
        serialize_from_file,
    )
    from deepmd.files.paths import (
        DPPath,
    )
    from deepmd.infer import (
        DeepPot,
    )
    from deepmd.train.loop import (
        Trainer,
    )
    from deepmd.train.workflow import (
        resolve_training,
    )

    from ....cases.training.config import (
        _make_config,
        se_a_water_model,
    )

    monkeypatch.chdir(tmp_path)
    config = _make_config(numb_steps=1, model=se_a_water_model())
    config["training"]["stat_file"] = "stats"
    config["model"]["type_map"] = ["O", "H", "Au"]
    config["model"]["descriptor"]["sel"] = [6, 12, 2]
    # Both hydrogen and gold have zero bias. Only hydrogen occurs in the data.
    config["model"]["preset_out_bias"] = {"energy": {"O": -1.0, "H": 0.0}}

    if preset is not None:
        config["model"]["info"] = {"observed_type": preset}
    config, bindings = resolve_training(config)
    if preset is not None:
        incomplete = deepcopy(config)
        incomplete["training"]["stat_file"] = None
        incomplete["model"]["info"]["observed_type"] = ["O"]
        incomplete["model"]["preset_out_bias"] = {"energy": {"O": -1.0}}
        with pytest.raises(ValueError, match=r"preset_out_bias.*elements \['H'\]"):
            Trainer(incomplete, bindings)
    trainer = Trainer(deepcopy(config), bindings)
    trainer.run()
    data_types = ["H", "O"]
    observed = data_types if preset is None else preset
    params = trainer.wrapper.state_dict()["_extra_state"]["model_params"]
    assert params["info"]["observed_type"] == observed
    trained_model = trainer.tasks["Default"].model
    script = trained_model.model_def_script
    assert isinstance(script, str)
    assert json.loads(script)["info"]["observed_type"] == observed

    assert trained_model.atomic_model.observed_type == observed
    assert np.load("stats/O H Au/observed_type").astype(str).tolist() == data_types
    cached = get_model(config["model"]).to(DEVICE)
    cached.compute_or_load_stat(
        lambda: pytest.fail("Reading the statistics cache must not sample data"),
        stat_file_path=DPPath("stats", mode="r"),
    )
    assert cached.atomic_model.observed_type == data_types

    # A separate statistics call can have a different set of elements.
    with pytest.raises(ValueError, match=r"preset_out_bias.*elements .*Au"):
        cached.atomic_model.compute_or_load_out_stat([{"atype": np.array([[0, 2]])}])

    save_dp_model("model.dp", serialize_from_file("model.ckpt.pt"))
    with DeepPot("model.ckpt.pt") as pt, DeepPot("model.dp") as dp:
        for model in (pt, dp):
            assert model.get_type_map() == ["O", "H", "Au"]
            definition = model.get_model_def_script()
            assert isinstance(definition, dict)
            assert definition["info"]["observed_type"] == observed
            assert model.get_observed_types() == {
                "type_num": len(observed),
                "observed_type": observed,
            }

        coords = np.array(
            [[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]],
            dtype=GLOBAL_NP_FLOAT_PRECISION,
        )
        pt_energy = pt.eval(coords, None, [0, 1, 1])[0]
        dp_energy = dp.eval(coords, None, [0, 1, 1])[0]
        assert np.isfinite(pt_energy).all()
        tol = 1e-12 if GLOBAL_NP_FLOAT_PRECISION == np.float64 else 1e-6
        np.testing.assert_allclose(dp_energy, pt_energy, rtol=tol, atol=tol)

    checkpoint = torch.load("model.ckpt.pt", map_location="cpu", weights_only=True)
    del checkpoint["model"]["_extra_state"]["model_params"]["info"]["observed_type"]
    torch.save(checkpoint, "without_observed_types.pt")
    with DeepPot("without_observed_types.pt") as model:
        assert model.get_observed_types() == {"type_num": 1, "observed_type": ["O"]}
