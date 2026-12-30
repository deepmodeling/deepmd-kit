# SPDX-License-Identifier: LGPL-3.0-or-later
"""Observed elements from PyTorch training through frozen and portable models."""

import json
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.env import (
    GLOBAL_NP_FLOAT_PRECISION,
)

from .common import (
    INSTALLED_PT,
)

if INSTALLED_PT:
    from deepmd.dpmodel.serialization import (
        save_dp_model,
    )
    from deepmd.infer import (
        DeepPot,
    )
    from deepmd.pt.entrypoints.main import (
        get_trainer,
    )
    from deepmd.pt.model.model import (
        get_model,
    )
    from deepmd.pt.utils.env import (
        DEVICE,
    )
    from deepmd.pt.utils.serialization import (
        serialize_from_file,
    )
    from deepmd.utils.path import (
        DPPath,
    )

    from ..pt.common import (
        run_dp,
    )
    from ..pt.model.test_permutation import (
        model_se_e2_a,
    )
    from ..pt.test_stat_file_mode import (
        _load_pt_training_example,
    )


@pytest.mark.skipif(not INSTALLED_PT, reason="PyTorch is not installed")
def test_observed_types(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    config = _load_pt_training_example()
    config["training"].update(numb_steps=1, save_freq=1, stat_file="stats")
    config["model"] = deepcopy(model_se_e2_a)
    config["model"]["type_map"] = ["O", "H", "Au"]
    # Hydrogen occurs in the water data but has zero bias. Only the metadata
    # can distinguish it from the unobserved gold type.
    config["model"]["preset_out_bias"] = {"energy": {"O": -1.0, "H": 0.0}}

    trainer = get_trainer(deepcopy(config))
    trainer.run()
    observed = ["H", "O"]
    params = trainer.wrapper.state_dict()["_extra_state"]["model_params"]
    assert params["info"]["observed_type"] == observed
    script = trainer.model.model_def_script
    assert isinstance(script, str)
    assert json.loads(script)["info"]["observed_type"] == observed

    assert np.load("stats/O H Au/observed_type").astype(str).tolist() == observed
    cached = get_model(config["model"]).to(DEVICE)
    cached.compute_or_load_stat(
        lambda: pytest.fail("Reading the statistics cache must not sample data"),
        stat_file_path=DPPath("stats", mode="r"),
    )
    assert cached.atomic_model.observed_type == observed

    run_dp("dp --pt freeze")
    save_dp_model("frozen_model.dp", serialize_from_file("frozen_model.pth"))
    with DeepPot("frozen_model.pth") as pt, DeepPot("frozen_model.dp") as dp:
        for model in (pt, dp):
            assert model.get_type_map() == ["O", "H", "Au"]
            definition = model.get_model_def_script()
            assert isinstance(definition, dict)
            assert definition["info"]["observed_type"] == observed
            assert model.get_observed_types() == {
                "type_num": 2,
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

        # Legacy models infer observed types from nonzero output biases.
        del pt.deep_eval.model_def_script["info"]["observed_type"]
        assert pt.get_observed_types() == {"type_num": 1, "observed_type": ["O"]}
