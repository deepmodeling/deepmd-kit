# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training diagnostics under the default interpreter warning filters."""

import json
import os
import subprocess
import sys
from pathlib import (
    Path,
)

import pytest

from deepmd.cli.main import (
    main,
)
from tests.cases.model_inputs.dpa4 import (
    single_block_config,
)
from tests.cases.sources.npy import (
    _create_small_system,
)
from tests.cases.training.config import (
    minimal_input,
)


@pytest.mark.usefixtures("isolated_logging")
def test_training_requires_json(tmp_path: Path) -> None:
    for suffix in (".yaml", ".notjson"):
        path = tmp_path / f"input{suffix}"
        path.write_text("{}")
        with pytest.raises(ValueError, match=r"\.json input"):
            main(["train", str(path)])


def test_pair_warning_with_default_filters(tmp_path: Path) -> None:
    model = single_block_config(bridging_method="ZBL")
    model["descriptor"]["exclude_types"] = [[0, 1]]
    data = tmp_path / "water"
    _create_small_system(str(data), nframes=1)
    config = minimal_input(model)
    config["training"]["training_data"] = {"systems": [str(data)], "batch_size": 1}
    config_path = tmp_path / "input.json"
    config_path.write_text(json.dumps(config))
    env = os.environ.copy()
    for key in ("PYTHONWARNINGS", "LOCAL_RANK", "RANK", "WORLD_SIZE"):
        env.pop(key, None)
    result = subprocess.run(
        [sys.executable, "-m", "deepmd", "train", "input.json", "-l", "train.log"],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "FutureWarning: Using descriptor.exclude_types" in result.stderr
    log = (tmp_path / "train.log").read_text()
    assert log.count(f"Configuration path: {config_path.resolve()}") == 1
