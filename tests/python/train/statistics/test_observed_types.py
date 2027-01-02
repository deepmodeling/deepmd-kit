# SPDX-License-Identifier: LGPL-3.0-or-later
"""Observed elements in training statistics, checkpoint definitions and reports."""

from contextlib import (
    closing,
)
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd import (
    checkpoint,
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.cli.inspection import (
    checkpoint_report,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.train.prepare.stat_cache import (
    DirectoryCache,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.model_inputs.se_a import (
    se_a_water_model,
)
from tests.cases.training.config import (
    _make_config,
)


@pytest.mark.parametrize("preset", [None, ["O", "Au"]], ids=["measured", "declared"])
def test_observed_types(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preset: list[str] | None
) -> None:
    """An explicit list affects the report but never which biases the data need."""
    monkeypatch.chdir(tmp_path)
    config = _make_config(numb_steps=1, model=se_a_water_model())
    config["training"]["stat_file"] = "stats"
    config["model"]["type_map"] = ["O", "H", "Au"]
    config["model"]["descriptor"]["sel"] = [6, 12, 2]
    # Hydrogen and gold both have zero bias. Only hydrogen occurs in the data.
    config["model"]["preset_out_bias"] = {"energy": {"O": -1.0, "H": 0.0}}
    if preset is not None:
        config["model"]["info"] = {"observed_type": preset}
    config, bindings = resolve_training(config)
    if preset is not None:
        incomplete = deepcopy(config)
        incomplete["training"]["stat_file"] = None
        incomplete["model"]["info"]["observed_type"] = ["O"]
        incomplete["model"]["preset_out_bias"] = {"energy": {"O": -1.0}}
        with (
            closing(Trainer(incomplete, bindings)) as trainer,
            pytest.raises(ValueError, match=r"preset_out_bias.*elements \['H'\]"),
        ):
            trainer.next_batch()

    data_types = ["H", "O"]
    observed = data_types if preset is None else preset
    frames = AtomicFrames(
        np.array([[0.0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]),
        np.array([0, 1, 1]),
        type_map=("O", "H"),
    )
    with closing(Trainer(deepcopy(config), bindings)) as trainer:
        result = trainer.run()
        trained = trainer.tasks["Default"].model
        assert trained.atomic_model.observed_type == observed
        standalone = tmp_path / "standalone.pt"
        checkpoint.write(standalone, trained)
        with infer.open_session(trained, device="cpu") as live:
            before = live.predict(frames, outputs=("energy",))

    (scope,) = Path("stats").iterdir()
    assert (
        np.load(scope / "O H Au" / "observed_type").astype(str).tolist() == data_types
    )
    cached = build(config["model"])
    cached.compute_or_load_stat(
        lambda: pytest.fail("Reading the statistics cache must not sample data"),
        stat_file_path=DirectoryCache(str(scope), mode="r"),
    )
    assert cached.atomic_model.observed_type == data_types
    with pytest.raises(ValueError, match=r"preset_out_bias.*elements .*Au"):
        cached.atomic_model.compute_or_load_out_stat([{"atype": np.array([[0, 2]])}])

    for path in (result.final_checkpoint.path, standalone):
        report = checkpoint_report(str(path), {"observed-type"}, None)
        assert report["tasks"]["Default"]["observed-type"] == observed
    with infer.open_session(standalone, device="cpu") as reopened:
        assert reopened.type_map == ("O", "H", "Au")
        after = reopened.predict(frames, outputs=("energy",))
    np.testing.assert_allclose(
        after["energy"], before["energy"], rtol=1e-12, atol=1e-12, equal_nan=False
    )

    # An older archive with no observation list cannot distinguish unused
    # elements from observed elements with a fitted zero offset.
    payload = torch.load(standalone, map_location="cpu", weights_only=True)
    del payload["model"]["_extra_state"]["model_params"]["info"]["observed_type"]
    missing = tmp_path / "without_observed_types.pt"
    torch.save(payload, missing)
    report = checkpoint_report(str(missing), {"observed-type"}, None)
    assert report["tasks"]["Default"]["observed-type"] is None
