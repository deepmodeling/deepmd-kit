# SPDX-License-Identifier: LGPL-3.0-or-later
"""Verify DOS reduction, axis order and width across model formats."""

import os
import tempfile
import unittest
from pathlib import (
    Path,
)

import numpy as np
import torch

from deepmd.dpmodel.serialization import (
    save_dp_model,
)
from deepmd.execution.bindings.models import (
    DPModel,
)
from deepmd.execution.descriptors import (
    DescrptSeA,
)
from deepmd.execution.heads import (
    DOSFittingNet,
)
from deepmd.export.serialization import (
    deserialize_to_file,
)
from deepmd.infer import (
    DeepDOS,
    DeepEval,
)

from ...cases.seed import (
    GLOBAL_SEED,
)
from .metadata import (
    strip_extra,
)


class TestDeepEvalDOS(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.numb_dos = 2
        ds = DescrptSeA(4.0, 0.5, [8, 6])
        ft = DOSFittingNet(
            2,
            ds.get_dim_out(),
            numb_dos=cls.numb_dos,
            mixed_types=ds.mixed_types(),
            seed=GLOBAL_SEED,
        )
        cls.model = DPModel(ds, ft, type_map=["foo", "bar"]).to(torch.float64)
        cls.model.eval()
        cls.dps = {}
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmpdir.cleanup)
        portable = os.path.join(cls._tmpdir.name, "dos.dp")
        save_dp_model(portable, {"model": cls.model.serialize()})
        cls.dps[".dp"] = DeepEval(portable)
        cls.addClassCleanup(cls.dps[".dp"].close)
        for suffix in (".pte", ".pt2"):
            full = os.path.join(cls._tmpdir.name, "full" + suffix)
            meta_only = os.path.join(cls._tmpdir.name, "meta_only" + suffix)
            deserialize_to_file(full, {"model": cls.model.serialize()})
            strip_extra(Path(full), Path(meta_only))
            for key, path in ((suffix, full), ("meta_only" + suffix, meta_only)):
                cls.dps[key] = DeepEval(path)
                cls.addClassCleanup(cls.dps[key].close)

    def test_dos_outputs(self) -> None:
        """The model width survives export and metadata-only loading."""
        self.assertEqual(self.model.get_numb_dos(), self.numb_dos)
        coords = np.arange(12, dtype=np.float64).reshape(1, 4, 3) * 0.3
        cells = (np.eye(3) * 10.0).reshape(1, 9)
        atypes = np.array([[0, 1, 0, 1]], dtype=np.int32)
        device = next(self.model.parameters()).device
        reference = self.model(
            torch.as_tensor(coords, device=device),
            torch.as_tensor(atypes, dtype=torch.long, device=device),
            torch.as_tensor(cells, device=device),
        )
        for suffix, dp in self.dps.items():
            with self.subTest(suffix=suffix):
                if suffix.startswith("meta_only"):
                    with self.assertRaisesRegex(
                        NotImplementedError, "original model weights"
                    ):
                        dp.serialize()
                elif suffix != ".dp":
                    np.testing.assert_equal(dp.serialize(), self.model.serialize())
                self.assertIsInstance(dp, DeepDOS)
                self.assertEqual(dp.get_numb_dos(), self.numb_dos)
                dos, atom_dos = dp.eval(coords, cells, atypes, atomic=True)
                self.assertEqual(dos.shape, (1, self.numb_dos))
                self.assertEqual(atom_dos.shape, (1, 4, self.numb_dos))
                (global_dos,) = dp.eval(coords, cells, atypes)
                np.testing.assert_allclose(global_dos, atom_dos.sum(axis=1))
                for key, value in (("dos", dos), ("atom_dos", atom_dos)):
                    np.testing.assert_allclose(
                        value,
                        reference[key].detach().cpu().numpy(),
                        rtol=1e-10,
                        atol=1e-10,
                    )


if __name__ == "__main__":
    unittest.main()
