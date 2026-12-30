# SPDX-License-Identifier: LGPL-3.0-or-later
"""End-to-end model compression test for the pt_expt backend.

Tests the full pipeline: build → freeze (.pte) → compress → eval,
verifying consistency between frozen and compressed models.
"""

import os
import tempfile
import unittest

import numpy as np
import pytest
import torch

from deepmd.infer import (
    DeepPot,
)
from deepmd.pt_expt.descriptor import (
    DescrptDPA1,
    DescrptSeA,
)
from deepmd.pt_expt.export.compress import (
    compress_model,
)
from deepmd.pt_expt.export.serialization import (
    deserialize_to_file,
    serialize_from_file,
)
from deepmd.pt_expt.fitting import (
    EnergyFittingNet,
)
from deepmd.pt_expt.model import (
    EnergyModel,
    get_model,
)
from deepmd.pt_expt.runtime import (
    env,
)
from deepmd.pt_expt.runtime.cxx_op import (
    ENABLE_CUSTOMIZED_OP,
)

from ...seed import (
    GLOBAL_SEED,
)


class TestModelCompression(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._frozen_path = None

    def _frozen_model_path(self) -> str:
        """Freeze the identical seeded input once; compression outputs stay private."""
        cls = type(self)
        if cls._frozen_path is None:
            model = self._make_model().eval()
            model.min_nbor_dist = 0.5
            with tempfile.NamedTemporaryFile(suffix=".pte", delete=False) as f:
                frozen_path = f.name
            cls.addClassCleanup(os.unlink, frozen_path)
            deserialize_to_file(
                frozen_path, {"model": model.serialize(), "min_nbor_dist": 0.5}
            )
            cls._frozen_path = frozen_path
        return cls._frozen_path

    def setUp(self) -> None:
        if not ENABLE_CUSTOMIZED_OP:
            self.skipTest("Custom OP library not built")

        self.device = env.DEVICE
        self.natoms = 5
        self.rcut = 4.0
        self.rcut_smth = 0.5
        self.sel = [8, 6]
        self.nt = 2
        self.type_map = ["foo", "bar"]

        generator = torch.Generator(device=self.device).manual_seed(GLOBAL_SEED)
        cell = torch.rand(
            [3, 3], dtype=torch.float64, device=self.device, generator=generator
        )
        cell = (cell + cell.T) + 5.0 * torch.eye(3, device=self.device)
        self.cell = cell.unsqueeze(0)
        coord = torch.rand(
            [self.natoms, 3],
            dtype=torch.float64,
            device=self.device,
            generator=generator,
        )
        coord = torch.matmul(coord, cell)
        self.coord = coord.unsqueeze(0).to(self.device)
        self.atype = torch.tensor(
            [[0, 0, 0, 1, 1]], dtype=torch.int64, device=self.device
        )

    def _make_model(self) -> EnergyModel:
        ds = DescrptSeA(
            self.rcut,
            self.rcut_smth,
            self.sel,
            seed=GLOBAL_SEED,
        ).to(self.device)
        ft = EnergyFittingNet(
            self.nt,
            ds.get_dim_out(),
            mixed_types=ds.mixed_types(),
            seed=GLOBAL_SEED,
        ).to(self.device)
        return EnergyModel(ds, ft, type_map=self.type_map).to(self.device)

    def _eval_model(self, model):
        model.eval()
        coord = self.coord.clone().requires_grad_(True)
        ret = model(coord, self.atype, self.cell.reshape(1, 9))
        return {k: v.detach().cpu().numpy() for k, v in ret.items()}

    def test_model_enable_compression(self) -> None:
        """Test that model.enable_compression preserves energy/force/virial."""
        md = self._make_model()
        md.min_nbor_dist = 0.5
        ret_ref = self._eval_model(md)

        md.enable_compression(5, 0.01, 0.1, -1)
        ret_cmp = self._eval_model(md)

        for key in ("energy", "force", "virial"):
            np.testing.assert_allclose(
                ret_ref[key], ret_cmp[key], atol=1e-7, err_msg=key
            )

    def test_freeze_compress_eval(self) -> None:
        """Test full pipeline: build → freeze → compress → eval.

        The frozen (uncompressed) and compressed models must produce
        consistent energy, force, and virial.
        """
        from deepmd.main import (
            main,
        )

        md = self._make_model()
        md.min_nbor_dist = 0.5
        md.eval()
        ret_frozen = self._eval_model(md)

        frozen_path = self._frozen_model_path()
        self.assertAlmostEqual(serialize_from_file(frozen_path)["min_nbor_dist"], 0.5)
        with tempfile.NamedTemporaryFile(suffix=".pte", delete=False) as f:
            compressed_path = f.name
        try:
            main(["compress", "-i", frozen_path, "-o", compressed_path])

            compressed_data = serialize_from_file(compressed_path)
            descrpt_data = compressed_data["model"]["descriptor"]
            self.assertIn("compress", descrpt_data)
            self.assertGreaterEqual(descrpt_data["@version"], 3)
            self.assertAlmostEqual(compressed_data["min_nbor_dist"], 0.5)

            md_cmp = EnergyModel.deserialize(compressed_data["model"])
            md_cmp = md_cmp.to(self.device)
            desc = md_cmp.atomic_model.descriptor
            self.assertTrue(desc.compress)
            self.assertTrue(hasattr(desc, "compress_data"))

            ret_compressed = self._eval_model(md_cmp)
            for key in ("energy", "force", "virial"):
                np.testing.assert_allclose(
                    ret_frozen[key], ret_compressed[key], atol=1e-7, err_msg=key
                )
        finally:
            os.unlink(compressed_path)

    def test_compress_min_nbor_dist_from_variables(self) -> None:
        """Compress recovers min_nbor_dist from @variables without scanning data."""
        from deepmd.pt_expt.entrypoints.compress import (
            enable_compression,
        )

        md = self._make_model()
        md.eval()

        model_data = {"model": md.serialize(), "@variables": {"min_nbor_dist": 0.5}}
        with tempfile.NamedTemporaryFile(suffix=".pte", delete=False) as f:
            frozen_path = f.name
        with tempfile.NamedTemporaryFile(suffix=".pte", delete=False) as f:
            compressed_path = f.name
        try:
            deserialize_to_file(frozen_path, model_data)
            enable_compression(input_file=frozen_path, output=compressed_path)
            compressed_data = serialize_from_file(compressed_path)
            self.assertAlmostEqual(compressed_data["min_nbor_dist"], 0.5)
        finally:
            os.unlink(frozen_path)
            if os.path.exists(compressed_path):
                os.unlink(compressed_path)

    def test_compress_state_serialized(self) -> None:
        """Test that compression state persists through serialize/deserialize.

        After enable_compression, the descriptor's compress flag and tabulated
        data must survive serialize → deserialize round-trip.
        """
        md = self._make_model()
        md.min_nbor_dist = 0.5
        desc = md.atomic_model.descriptor
        desc.enable_compression(0.5)
        self.assertTrue(desc.compress)

        from deepmd.pt_expt.export.inputs import (
            nlist_sample,
        )

        desc2 = DescrptSeA.deserialize(desc.serialize()).to(self.device)
        assert desc2.compress
        sample = nlist_sample(md, device=self.device)
        ext_coord_t, ext_atype_t, nlist_t = sample.args[:3]
        rd1, _, _, _, _ = desc(ext_coord_t, ext_atype_t, nlist_t)
        rd2, _, _, _, _ = desc2(ext_coord_t, ext_atype_t, nlist_t)
        np.testing.assert_allclose(
            rd1.detach().cpu().numpy(),
            rd2.detach().cpu().numpy(),
            atol=1e-10,
        )

    def test_freeze_compress_eval_pt2(self) -> None:
        """Test pipeline: build → freeze (.pte) → compress → output (.pt2) → eval.

        Verifies that compressed models can be exported to .pt2 format and
        produce consistent results when loaded via DeepPot.
        """
        from deepmd.pt_expt.entrypoints.compress import (
            enable_compression as compress_entry,
        )

        # 1. Build and freeze to .pte
        md = self._make_model()
        md.min_nbor_dist = 0.5
        md.eval()
        ret_frozen = self._eval_model(md)

        frozen_path = self._frozen_model_path()
        with tempfile.NamedTemporaryFile(suffix=".pt2", delete=False) as f:
            compressed_pt2_path = f.name
        try:
            # 2. Compress with .pt2 output
            compress_entry(
                input_file=frozen_path,
                output=compressed_pt2_path,
                stride=0.01,
                extrapolate=5,
                check_frequency=-1,
            )
            self.assertTrue(os.path.exists(compressed_pt2_path))

            # 3. Load .pt2 and verify metadata has compression state
            compressed_data = serialize_from_file(compressed_pt2_path)
            descrpt_data = compressed_data["model"]["descriptor"]
            self.assertIn("compress", descrpt_data)

            # 4. Eval via DeepPot and verify consistency
            dp = DeepPot(compressed_pt2_path)
            coord = self.coord.detach().cpu().numpy().reshape(-1)
            box = self.cell.reshape(9).detach().cpu().numpy()
            atype = self.atype[0].detach().cpu().numpy().tolist()
            e_pt2, f_pt2, v_pt2 = dp.eval(coord, box, atype)
            np.testing.assert_allclose(
                ret_frozen["energy"], e_pt2, atol=1e-7, err_msg="energy"
            )
            np.testing.assert_allclose(
                ret_frozen["force"], f_pt2, atol=1e-7, err_msg="force"
            )
            np.testing.assert_allclose(
                ret_frozen["virial"], v_pt2, atol=1e-7, err_msg="virial"
            )
        finally:
            if os.path.exists(compressed_pt2_path):
                os.unlink(compressed_pt2_path)


@pytest.mark.skipif(not ENABLE_CUSTOMIZED_OP, reason="Custom OP library not built")
@pytest.mark.parametrize(
    ("kind", "options"),
    [
        ("se_e2_a", {"axis_neuron": 2, "type_one_side": True}),
        ("se_e2_a", {"axis_neuron": 2, "type_one_side": False}),
        ("se_e2_r", {}),
        ("dpa1", {"axis_neuron": 2, "attn_layer": 0, "tebd_input_mode": "strip"}),
    ],
)
def test_unsorted_skin_neighbors(kind: str, options: dict) -> None:
    """Compressed moments retain real neighbors after padding and skin entries."""
    model = get_model(
        {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": kind,
                "rcut": 2.0,
                "rcut_smth": 0.5,
                "sel": 4 if kind == "dpa1" else [2, 2],
                "neuron": [4, 8],
                "seed": GLOBAL_SEED,
                **options,
            },
            "fitting_net": {"neuron": [4], "seed": GLOBAL_SEED},
        }
    )
    model.to(env.DEVICE).eval()
    if kind == "dpa1":
        model.get_descriptor().disable_graph_lower()

    # Atoms 0 and 2 are outside the cutoff and inside the simulator's skin.
    coord = torch.tensor(
        [[[0, 0, 0], [1.1, 0, 0], [2.6, 0.1, 0]]],
        dtype=torch.float64,
        device=env.DEVICE,
        requires_grad=True,
    )
    atype = torch.tensor([[0, 1, 1]], device=env.DEVICE)
    mapping = atype.new_tensor([[0, 1, 2]])
    clean = atype.new_tensor([[[1, -1, -1, -1], [0, 2, -1, -1], [1, -1, -1, -1]]])
    skin = atype.new_tensor([[[-1, 2, 1, -1], [-1, 2, 0, -1], [-1, 0, 1, -1]]])
    reference = model.forward_lower(coord, atype, clean, mapping)
    model.min_nbor_dist = 0.9
    model.enable_compression()
    assert model.get_descriptor().compress
    actual = model.forward_lower(coord, atype, skin, mapping)
    for key in ("energy", "extended_force"):
        torch.testing.assert_close(actual[key], reference[key], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("bounded", [False, True])
def test_compressed_dpa1_features_match_atomic_energy(
    tmp_path: os.PathLike[str],
    bounded: bool,
) -> None:
    """Vacant attention slots must contribute identically to features and energy."""
    descriptor = DescrptDPA1(
        4.0,
        0.5,
        sel=6,
        ntypes=2,
        neuron=[4, 8],
        axis_neuron=2,
        tebd_input_mode="strip",
        smooth_type_embedding=False,
        attn=4,
        attn_layer=2,
        seed=GLOBAL_SEED,
    )
    fitting = EnergyFittingNet(
        2, descriptor.get_dim_out(), mixed_types=True, seed=GLOBAL_SEED
    )
    model = EnergyModel(descriptor, fitting, type_map=["foo", "bar"]).to(env.DEVICE)
    if bounded:
        descriptor.disable_graph_lower()
    model.eval()
    coords = np.array(
        [[0, 0, 0], [0.9, 0, 0], [0, 0.8, 0.1], [1, 0.9, 0], [1.8, 1.1, 0.2]]
    )
    atype = np.array([0, 0, 0, 1, 1])
    # The molecule has vacancies. Periodic images exceed the same quota.
    box = np.eye(3) * 3.5
    reference = model(
        torch.tensor(coords[None], device=env.DEVICE, requires_grad=True),
        torch.tensor(atype[None], device=env.DEVICE),
        torch.tensor(box[None], device=env.DEVICE),
    )
    path = os.path.join(tmp_path, "compressed.pte")
    compress_model(model, path, min_nbor_dist=0.5)
    record = serialize_from_file(path)
    assert record["bounded_neighbors"] is bounded
    assert record["lower_input_kind"] == ("nlist" if bounded else "graph")
    assert record["auxiliary_tables"]
    tables = record["model"]["descriptor"]["compress"]
    np.testing.assert_array_equal(
        tables["@variables"]["type_embd_data"], descriptor.type_embd_data.cpu().numpy()
    )

    dp = DeepPot(path)
    results = dp.eval(coords, box, atype)
    for name, value in zip(("energy", "force", "virial"), results, strict=True):
        np.testing.assert_allclose(
            value, reference[name].detach().cpu().numpy(), rtol=1e-10, atol=1e-10
        )
    args = (coords, None, atype)
    # The stored attention tables restrict the combined embedding interface.
    with pytest.raises(NotImplementedError, match="neighbor-graph"):
        dp.eval_embedding(*args)
    atomic = dp.eval_fitting_last_layer(*args)
    energy = dp.eval(*args, atomic=True)[3]
    layer = fitting.nets[()].layers[-1]
    weight = layer.w.detach().cpu().numpy()
    bias = layer.b.detach().cpu().numpy()
    np.testing.assert_allclose(atomic @ weight + bias, energy, rtol=1e-10, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
