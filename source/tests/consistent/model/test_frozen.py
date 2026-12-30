# SPDX-License-Identifier: LGPL-3.0-or-later
import glob
import json
import os
import tempfile
import unittest
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import numpy as np
import pytest

from deepmd.env import (
    GLOBAL_NP_FLOAT_PRECISION,
)

from ..common import (
    INSTALLED_PT,
    INSTALLED_PT_EXPT,
    INSTALLED_TF,
    CommonTest,
    parameterized_cases,
)
from .common import (
    ModelTest,
)

if INSTALLED_PT:
    from deepmd.pt.model.model import BaseModel as FrozenModelPT

else:
    FrozenModelPT = None
if INSTALLED_TF:
    from deepmd.tf.model.model import Model as FrozenModelTF
else:
    FrozenModelTF = None
if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.model.model import BaseModel as FrozenModelPTExpt
else:
    FrozenModelPTExpt = None

from deepmd.utils.argcheck import (
    model_args,
)

from ...infer.case import (
    get_cases,
)

pt_model = "deeppot_for_consistent_frozen.pth"
tf_model = "deeppot_for_consistent_frozen.pb"
dp_model = "deeppot_for_consistent_frozen.dp"

FROZEN_MODEL_CURATED_CASES = [(dp_model,)]
if INSTALLED_PT:
    FROZEN_MODEL_CURATED_CASES.append((pt_model,))
if INSTALLED_TF:
    FROZEN_MODEL_CURATED_CASES.append((tf_model,))


def setUpModule() -> None:
    case = get_cases()["se_e2_a"]
    case.get_model(".dp", dp_model)
    if INSTALLED_TF:
        case.get_model(".pb", tf_model)
    if INSTALLED_PT:
        case.get_model(".pth", pt_model)


def tearDownModule() -> None:
    for model_file in (dp_model, pt_model, tf_model):
        try:
            os.remove(model_file)
        except FileNotFoundError:
            pass
    # Clean up temporary .pb files created by TF FrozenModel
    # (tempfile.NamedTemporaryFile(suffix=".pb", dir=os.curdir, delete=False))
    for tmp_pb in glob.glob(tempfile.gettempprefix() + "*.pb"):
        os.remove(tmp_pb)


@parameterized_cases(*FROZEN_MODEL_CURATED_CASES)
class TestFrozen(CommonTest, ModelTest, unittest.TestCase):
    @property
    def data(self) -> dict:
        (model_file,) = self.param
        return {
            "type": "frozen",
            "model_file": model_file,
        }

    tf_class = FrozenModelTF
    dp_class = None
    pt_class = FrozenModelPT
    pt_expt_class = FrozenModelPTExpt
    args = model_args()

    skip_dp = True

    def setUp(self) -> None:
        CommonTest.setUp(self)

        self.ntypes = 2
        self.coords = np.array(
            [
                12.83,
                2.56,
                2.18,
                12.09,
                2.87,
                2.74,
                00.25,
                3.32,
                1.68,
                3.36,
                3.00,
                1.81,
                3.51,
                2.51,
                2.60,
                4.27,
                3.22,
                1.56,
            ],
            dtype=GLOBAL_NP_FLOAT_PRECISION,
        ).reshape(1, -1, 3)
        self.atype = np.array([0, 1, 1, 0, 1, 1], dtype=np.int32).reshape(1, -1)
        self.box = np.array(
            [13.0, 0.0, 0.0, 0.0, 13.0, 0.0, 0.0, 0.0, 13.0],
            dtype=GLOBAL_NP_FLOAT_PRECISION,
        ).reshape(1, 9)
        self.natoms = np.array([6, 6, 2, 4], dtype=np.int32)

        # TF requires the atype to be sort
        idx_map = np.argsort(self.atype.ravel())
        self.atype = self.atype[:, idx_map]
        self.coords = self.coords[:, idx_map]

    def build_tf(self, obj: Any, suffix: str) -> tuple[list, dict]:
        return self.build_tf_model(
            obj,
            self.natoms,
            self.coords,
            self.atype,
            self.box,
            suffix,
        )

    def eval_dp(self, dp_obj: Any) -> Any:
        return self.eval_dp_model(
            dp_obj,
            self.natoms,
            self.coords,
            self.atype,
            self.box,
        )

    def eval_pt(self, pt_obj: Any) -> Any:
        return self.eval_pt_model(
            pt_obj,
            self.natoms,
            self.coords,
            self.atype,
            self.box,
        )

    def eval_pt_expt(self, pt_expt_obj: Any) -> Any:
        return self.eval_pt_expt_model(
            pt_expt_obj,
            self.natoms,
            self.coords,
            self.atype,
            self.box,
        )

    def extract_ret(self, ret: Any, backend) -> tuple[np.ndarray, ...]:
        # shape not matched. ravel...
        if backend is self.RefBackend.TF:
            return (ret[0].ravel(), ret[1].ravel())
        elif backend in {self.RefBackend.PT, self.RefBackend.PT_EXPT}:
            return (ret["energy"].ravel(), ret["atom_energy"].ravel())
        raise ValueError(f"Unknown backend: {backend}")


@pytest.mark.skipif(not INSTALLED_PT_EXPT, reason="PyTorch Export is not installed")
@pytest.mark.parametrize(
    ("bounded", "kind"), [(False, "ener"), (True, "ener"), (True, "property")]
)
def test_frozen_neighborhood(tmp_path: Path, bounded: bool, kind: str) -> None:
    """Portable records and checkpoints preserve the source neighborhood and outputs."""
    import torch

    from deepmd.dpmodel.model.base_model import (
        model_output_kind,
    )
    from deepmd.dpmodel.model.frozen import FrozenModel as FrozenModelDP
    from deepmd.dpmodel.serialization import (
        model_constants,
        save_dp_model,
    )
    from deepmd.pt_expt.model import (
        get_model,
    )
    from deepmd.pt_expt.model.graph_lower import (
        model_exports_graph_lower,
        model_uses_bounded_neighbors,
        model_uses_graph_lower,
    )
    from deepmd.pt_expt.model.state import (
        ModelState,
    )
    from deepmd.pt_expt.runtime.env import (
        DEVICE,
    )

    from ...pt_expt.infer.test_graph_deepeval import (
        DPA1_CONFIG,
    )

    config = {**DPA1_CONFIG, "descriptor": {**DPA1_CONFIG["descriptor"], "sel": 1}}
    if kind == "property":
        config["fitting_net"] = {
            **config["fitting_net"],
            "type": kind,
            "property_name": "foo",
            "task_dim": 2,
            "intensive": True,
        }
    model = get_model(config).eval()
    model.min_nbor_dist = 0.5
    model.atomic_model.out_bias.fill_(1.25)
    portable = tmp_path / "model.dp"
    save_dp_model(
        str(portable),
        {
            "model": model.serialize(),
            "model_def_script": config,
            "lower_input_kind": "nlist" if bounded else "graph",
            "min_nbor_dist": model.get_min_nbor_dist(),
        },
    )
    if bounded:
        model.atomic_model.descriptor.disable_graph_lower()
    checkpoint = tmp_path / "model.pt"
    torch.save(ModelState(model, config).state_dict(), checkpoint)

    # Each site has two neighbors within the cutoff, exceeding the single slot.
    coord = torch.tensor(
        [[[0, 0, 0], [1, 0, 0], [0, 1.5, 0]]], dtype=torch.float64, device=DEVICE
    )
    atype = torch.tensor([[0, 1, 1]], device=DEVICE)
    expected = model(coord, atype, do_atomic_virial=True)
    numpy_model = FrozenModelDP(str(portable))
    assert numpy_model.get_min_nbor_dist() == model.get_min_nbor_dist()
    assert json.loads(numpy_model.get_model_def_script()) == config
    field = "energy" if kind == "ener" else "foo"
    numpy_result = numpy_model(coord.detach().cpu().numpy(), atype.cpu().numpy())
    np.testing.assert_allclose(
        numpy_result[field], expected[field].detach().cpu().numpy()
    )
    for path in (portable, checkpoint):
        frozen = get_model({"type": "frozen", "model_file": str(path)}).eval()
        assert frozen.get_min_nbor_dist() == model.get_min_nbor_dist()
        script = json.loads(frozen.get_model_def_script())
        assert script["descriptor"] == config["descriptor"]
        assert not model_uses_graph_lower(frozen)
        assert not model_exports_graph_lower(frozen)
        assert model_uses_bounded_neighbors(frozen) == bounded
        assert frozen.get_var_name() == model.get_var_name()
        assert model_output_kind(frozen) == kind
        assert model_constants(frozen) == model_constants(model)
        assert frozen.model_output_def().keys() == model.model_output_def().keys()
        assert (
            frozen.fitting_output_def().keys()
            == model.atomic_model.fitting_output_def().keys()
        )
        actual = frozen(coord, atype, do_atomic_virial=True)
        torch.testing.assert_close(actual, expected)
