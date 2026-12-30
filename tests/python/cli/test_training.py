# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training diagnostics under the default interpreter warning filters."""

import json
import os
import subprocess
import sys
from pathlib import (
    Path,
)

from ...cases.models.dpa4 import (
    single_block_config,
)
from ...cases.training.config import (
    _create_small_system,
    minimal_input,
)


def test_pair_warning_with_default_filters(tmp_path: Path) -> None:
    model = single_block_config(bridging_method="ZBL")
    model["descriptor"]["exclude_types"] = [[0, 1]]
    data = tmp_path / "water"
    _create_small_system(str(data), nframes=1)
    config = minimal_input(model)
    config["training"]["training_data"] = {"systems": [str(data)], "batch_size": 1}
    (tmp_path / "input.json").write_text(json.dumps(config))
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
    assert log.count("Configuration path: input.json") == 1
