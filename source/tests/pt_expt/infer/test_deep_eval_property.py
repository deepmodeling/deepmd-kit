# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check property-model dispatch, metadata and inference after export."""

import os
import tempfile
import unittest

import numpy as np
import torch

from deepmd.infer import (
    DeepEval,
)
from deepmd.infer.deep_property import (
    DeepProperty,
)
from deepmd.pt_expt.descriptor.se_e2_a import (
    DescrptSeA,
)
from deepmd.pt_expt.export.serialization import (
    deserialize_to_file,
)
from deepmd.pt_expt.fitting import (
    PropertyFittingNet,
)
from deepmd.pt_expt.model import (
    PropertyModel,
)

from ...seed import (
    GLOBAL_SEED,
)


class TestDeepEvalProperty(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rcut = 4.0
        cls.rcut_smth = 0.5
        cls.sel = [8, 6]
        cls.nt = 2
        cls.task_dim = 3
        cls.type_map = ["foo", "bar"]

        ds = DescrptSeA(cls.rcut, cls.rcut_smth, cls.sel)
        ft = PropertyFittingNet(
            cls.nt,
            ds.get_dim_out(),
            task_dim=cls.task_dim,
            mixed_types=ds.mixed_types(),
            seed=GLOBAL_SEED,
        )
        cls.model = PropertyModel(ds, ft, type_map=cls.type_map).to(torch.float64)
        cls.model.eval()

        cls.tmpfile = tempfile.NamedTemporaryFile(suffix=".pte", delete=False)
        cls.tmpfile.close()
        deserialize_to_file(cls.tmpfile.name, {"model": cls.model.serialize()})
        cls.dp = DeepEval(cls.tmpfile.name)

    @classmethod
    def tearDownClass(cls) -> None:
        os.unlink(cls.tmpfile.name)

    def test_property_metadata(self) -> None:
        self.assertIs(self.dp.deep_eval.model_type, DeepProperty)
        self.assertIsInstance(self.dp, DeepProperty)
        self.assertEqual(self.dp.deep_eval.get_var_name(), self.model.get_var_name())
        self.assertEqual(self.dp.deep_eval.get_task_dim(), self.task_dim)
        self.assertEqual(self.dp.deep_eval.get_intensive(), self.model.get_intensive())

    def test_eval_outputs(self) -> None:
        rng = np.random.default_rng(0)
        coords = rng.random([1, 4, 3]) * 3.0
        cells = (np.eye(3) * 10.0).reshape(1, 9)
        atypes = np.array([[0, 1, 0, 1]], dtype=np.int32)
        device = next(self.model.parameters()).device
        reference = self.model(
            torch.as_tensor(coords, device=device),
            torch.as_tensor(atypes, dtype=torch.long, device=device),
            torch.as_tensor(cells, device=device),
        )
        prop, atom_prop = self.dp.eval(coords, cells, atypes, atomic=True)
        self.assertEqual(prop.shape, (1, self.task_dim))
        self.assertEqual(atom_prop.shape, (1, 4, self.task_dim))
        np.testing.assert_allclose(self.dp.eval(coords, cells, atypes)[0], prop)
        name = self.dp.get_var_name()
        for key, value in ((name, prop), (f"atom_{name}", atom_prop)):
            np.testing.assert_allclose(
                value,
                reference[key].detach().cpu().numpy(),
                rtol=1e-10,
                atol=1e-10,
            )


if __name__ == "__main__":
    unittest.main()
