# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
    DescrptDPA4,
)
from deepmd.execution.runtime import (
    env,
)
from tests.cases.data.neighbor_lists import (
    DPA4Frame,
)
from tests.cases.model_inputs.dpa4 import (
    dpa4_model_config,
    jitter_zero_arrays,
)


class RuntimeFrame(DPA4Frame):
    @pytest.fixture(autouse=True)
    def _setup(self, monkeypatch: pytest.MonkeyPatch, portable_baseline: None) -> None:
        self.device = torch.device("cpu")
        monkeypatch.setattr(env, "DEVICE", self.device)

    def _weights(self, mmax: int) -> dict:
        config = dpa4_model_config()["descriptor"]
        config.pop("type")
        config.update(
            ntypes=self.nt,
            sel=self.sel_mix,
            rcut=self.rcut,
            mmax=mmax,
            grid_branch=[1, 1, 1],
            s2_activation=[False, True],
            random_gamma=False,
            seed=7,
        )
        return jitter_zero_arrays(
            DescrptDPA4(**config).serialize(), np.random.default_rng(73)
        )
