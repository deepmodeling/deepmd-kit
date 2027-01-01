# SPDX-License-Identifier: LGPL-3.0-or-later
"""Private training directories and fixed-width LMDB inputs."""

import os
import tempfile
import unittest
from contextlib import (
    chdir,
)

from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.tasks import (
    TrainingBindings,
)
from tests.cases.sources.lmdb import (
    write_training_lmdb,
)
from tests.cases.training.config import (
    _make_config,
)


class _TrainingDirectory(unittest.TestCase):
    """Keep model files private to each training and restart sequence."""

    def setUp(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(directory))

    def _trainer(
        self, config: dict, bindings: TrainingBindings = TrainingBindings()
    ) -> Trainer:
        trainer = Trainer(config, bindings)
        self.addCleanup(trainer.close)
        return trainer

    def _make_lmdb_config(
        self, numb_steps: int = 3, *, model: dict | None = None
    ) -> dict:
        self.lmdb_path = os.path.abspath("train.lmdb")
        self.val_lmdb_path = os.path.abspath("val.lmdb")
        write_training_lmdb(self.lmdb_path, nframes=8, natoms=6)
        write_training_lmdb(self.val_lmdb_path, nframes=4, natoms=6)
        config = _make_config(numb_steps=numb_steps, model=model)
        training = config["training"]
        training["training_data"]["systems"] = self.lmdb_path
        training["validation_data"]["systems"] = self.val_lmdb_path
        training["disp_freq"] = numb_steps
        return config
