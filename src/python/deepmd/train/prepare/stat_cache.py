# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training sample dependencies of reusable statistics."""

from __future__ import (
    annotations,
)

import hashlib
import json
from typing import (
    TYPE_CHECKING,
)

from deepmd.data.group import (
    iter_data_sources,
)
from deepmd.data.paths import (
    source_snapshot,
)
from deepmd.dpmodel.options.composition import (
    DEFAULT_STAT_NBATCH,
)

if TYPE_CHECKING:
    from deepmd.files.paths import (
        DPPath,
    )
    from deepmd.train.input import (
        TrainingTaskConfig,
    )
    from deepmd.train.tasks import (
        TrainingTask,
    )


def sample_cache(
    root: DPPath | None, task: TrainingTask, config: TrainingTaskConfig
) -> DPPath | None:
    """Scope all statistics to one ordered sample without reading frame values."""
    if root is None:
        return None
    sources = list(iter_data_sources(task.training_data))
    paths = [path for source in sources for path in source.iter_source_paths()]
    # The file snapshot is order independent. Retain the ordered occurrences
    # separately so repeating or moving a source changes the sample identity.
    identity = {
        "snapshot": source_snapshot(paths),
        "sources": [(path.path, path.format, path.pattern) for path in paths],
        "sampling": [source.stat_sampling_config() for source in sources],
        "budget": config.model_params.get("data_stat_nbatch", DEFAULT_STAT_NBATCH),
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = root / digest
    if root.mode == "r" and not path.is_dir():
        raise ValueError(
            f"Read-only statistics cache {root} has no matching sample for task "
            f"{task.key!r}. Set stat_file_mode='update' to compute it."
        )
    return path
