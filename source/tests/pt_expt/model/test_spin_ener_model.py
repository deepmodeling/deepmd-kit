# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import unittest
from unittest.mock import (
    patch,
)

import numpy as np
import torch

from deepmd.dpmodel.model.model import get_model as get_model_dp
from deepmd.dpmodel.model.transform_output import (
    communicate_extended_output,
)
from deepmd.pt_expt.model.spin_ener_model import (
    SpinEnergyModel,
)
from deepmd.pt_expt.neighbor.virtual import (
    site_indices,
)
from deepmd.pt_expt.runtime import (
    env,
)

from ...seed import (
    GLOBAL_SEED,
)
from ..export_helpers import (
    check_nlist_export,
)

dtype = torch.float64

SPIN_DATA = {
    "type_map": ["O", "H", "B"],
    "descriptor": {
        "type": "se_e2_a",
        "sel": [20, 20, 20],
        "rcut_smth": 0.50,
        "rcut": 4.00,
        "neuron": [3, 6],
        "resnet_dt": False,
        "axis_neuron": 2,
        "precision": "float64",
        "type_one_side": True,
        "seed": 1,
    },
    "fitting_net": {
        "neuron": [5, 5],
        "resnet_dt": True,
        "precision": "float64",
        "seed": 1,
    },
    "spin": {
        "use_spin": [True, False, False],
        "virtual_scale": [0.3140],
    },
}


def finite_difference(f, x, delta=1e-6):
    in_shape = x.shape
    y0 = f(x)
    out_shape = y0.shape
    res = np.empty(out_shape + in_shape)
    for idx in np.ndindex(*in_shape):
        diff = np.zeros(in_shape)
        diff[idx] += delta
        y1p = f(x + diff)
        y1n = f(x - diff)
        res[(Ellipsis, *idx)] = (y1p - y1n) / (2 * delta)
    return res


def stretch_box(old_coord, old_box, new_box):
    ocoord = old_coord.reshape(-1, 3)
    obox = old_box.reshape(3, 3)
    nbox = new_box.reshape(3, 3)
    ncoord = ocoord @ np.linalg.inv(obox) @ nbox
    return ncoord.reshape(old_coord.shape)


def _make_model():
    dp_model = get_model_dp(SPIN_DATA)
    model = SpinEnergyModel.deserialize(dp_model.serialize()).to(env.DEVICE)
    model.eval()
    return model


def eval_model(model, coord, cell, atype, spin):
    """Evaluate the pt_expt SpinEnergyModel."""
    nframes = coord.shape[0]
    if len(atype.shape) == 1:
        atype = atype.unsqueeze(0).expand(nframes, -1)
    coord_input = coord.to(dtype=dtype, device=env.DEVICE)
    cell_input = cell.reshape(nframes, 9).to(dtype=dtype, device=env.DEVICE)
    atype_input = atype.to(dtype=torch.long, device=env.DEVICE)
    spin_input = spin.to(dtype=dtype, device=env.DEVICE)
    coord_input.requires_grad_(True)
    result = model(coord_input, atype_input, spin_input, cell_input)
    return result


class TestSpinEnerModelOutputKeys(unittest.TestCase):
    def test_output_shapes(self) -> None:
        """Test that output shapes are correct."""
        model = _make_model()
        natoms = 6
        generator = torch.Generator(device="cpu").manual_seed(GLOBAL_SEED)
        cell = torch.rand([3, 3], dtype=dtype, device="cpu", generator=generator)
        cell = (cell + cell.T) + 5.0 * torch.eye(3, device="cpu")
        coord = torch.rand([natoms, 3], dtype=dtype, device="cpu", generator=generator)
        coord = torch.matmul(coord, cell)
        atype = torch.tensor([0, 0, 1, 0, 1, 1], dtype=torch.int64)
        spin = (
            torch.rand([natoms, 3], dtype=dtype, device="cpu", generator=generator)
            * 0.5
        )

        result = eval_model(
            model,
            coord.unsqueeze(0),
            cell.unsqueeze(0),
            atype,
            spin.unsqueeze(0),
        )
        self.assertEqual(result["energy"].shape, (1, 1))
        self.assertEqual(result["atom_energy"].shape, (1, natoms, 1))
        self.assertEqual(result["force"].shape, (1, natoms, 3))
        self.assertEqual(result["force_mag"].shape, (1, natoms, 3))
        self.assertEqual(result["mask_mag"].shape, (1, natoms, 1))
        self.assertEqual(result["virial"].shape, (1, 9))

    def test_mixed_size_padding_mask_is_public(self) -> None:
        """Virtual-atom spin keeps rectangular padding out of every loss."""
        model = _make_model()
        generator = torch.Generator(device="cpu").manual_seed(GLOBAL_SEED)
        cell = 8.0 * torch.eye(3, dtype=dtype)
        coord = torch.rand((2, 6, 3), dtype=dtype, generator=generator)
        coord = torch.matmul(coord, cell)
        atype = torch.tensor(
            [[0, 0, 1, 0, 1, 1], [0, 0, 1, 0, -1, -1]], dtype=torch.int64
        )
        spin = torch.rand((2, 6, 3), dtype=dtype, generator=generator)
        coord[1, -2:] = 0.0
        spin[1, -2:] = 0.0

        result = eval_model(model, coord, cell.repeat(2, 1, 1), atype, spin)
        real_atom = atype.to(env.DEVICE) >= 0

        torch.testing.assert_close(result["mask"].bool(), real_atom)
        self.assertTrue(torch.all(~result["mask_mag"][~real_atom]))
        self.assertTrue(torch.all(result["atom_energy"][~real_atom] == 0.0))
        self.assertTrue(torch.all(result["force"][~real_atom] == 0.0))
        self.assertTrue(torch.all(result["force_mag"][~real_atom] == 0.0))

    def test_flat_site_layout(self) -> None:
        """Local, ghost and padding blocks keep separate pairs in a flat batch."""
        rows = torch.arange(7)
        index = site_indices(torch.tensor([3, 0, 2]), torch.tensor([1, 0, 2]), 7)
        packed = index.pack(rows, rows + 7)
        torch.testing.assert_close(
            packed, torch.tensor([0, 7, 1, 2, 8, 9, 3, 4, 10, 11, 5, 6, 12, 13])
        )
        torch.testing.assert_close(packed[index.real], rows)
        torch.testing.assert_close(packed[index.virtual], rows + 7)

    def test_signed_spin_image_derivatives(self) -> None:
        """Both sites of an image contribute to its owner's force and virial."""
        config = copy.deepcopy(SPIN_DATA)
        config["spin"]["virtual_scale"] = [-0.314]
        model = SpinEnergyModel.deserialize(get_model_dp(config).serialize()).cpu()
        coord = torch.tensor([[[1.0, 2.0, 3.0], [7.0, 2.0, 3.0]]], dtype=dtype)
        atype = torch.tensor([[0, 1]])
        spin = coord.new_tensor([[[1.0, 0.5, -0.3], [0.0, 0.0, 0.0]]]).requires_grad_()
        cell = 8.0 * torch.eye(3, dtype=dtype)[None]
        reference = model(coord, atype, spin, cell, do_atomic_virial=True)
        grad = torch.autograd.grad(reference["energy"].sum(), spin)[0]
        self.assertGreater(grad.abs().max().item(), 0.0)
        torch.testing.assert_close(reference["force_mag"], -grad)
        torch.testing.assert_close(reference["mask_mag"], (atype == 0)[..., None])

        # Only the nearest periodic image of the other atom is in range.
        mapping = torch.tensor([[0, 1, 1, 0]])
        images = coord[:, mapping[0]]
        images[0, 2:, 0] += coord.new_tensor([-8.0, 8.0])
        for atomic in (False, True):
            raw = model.call_common_lower(
                images,
                atype[:, mapping[0]],
                spin.detach()[:, mapping[0]],
                torch.tensor([[[2], [3]]]),
                mapping,
                do_atomic_virial=atomic,
            )
            self.assertEqual(raw["energy_derv_c"].shape, (1, 4, 1, 9))
            local = communicate_extended_output(
                raw, model.model_output_def(), mapping, do_atomic_virial=atomic
            )
            torch.testing.assert_close(
                local["energy_derv_c_redu"][:, 0], reference["virial"]
            )
            torch.testing.assert_close(local["mask_mag"], reference["mask_mag"])
            torch.testing.assert_close(
                local["energy_derv_r_mag"][:, :, 0], reference["force_mag"]
            )
            if atomic:
                torch.testing.assert_close(
                    local["energy_derv_c"][:, :, 0], reference["atom_virial"]
                )

    def test_compiled_virtual_neighbors(self) -> None:
        """Real-center distances cannot bound the displaced sites' selection."""
        from deepmd.pt_expt.execution.model import (
            ModelExecutor,
        )

        config = copy.deepcopy(SPIN_DATA)
        config["type_map"] = ["O"]
        config["spin"]["use_spin"] = [True]
        config["descriptor"]["sel"] = [1]
        model = SpinEnergyModel.deserialize(get_model_dp(config).serialize())
        model = model.to(env.DEVICE).train()
        # The opposing site crosses the cutoff in frame one. The farthest
        # owner carries a closer site in frame two. In frame three two real
        # atoms tie with the center's virtual site at the selection limit.
        coord = torch.zeros((3, 3, 3), dtype=dtype, device=env.DEVICE)
        coord[:, :, 0] = coord.new_tensor(
            [[0.0, 4.10, 7.0], [0.0, 3.7, 3.8], [0.0, 0.314, -0.314]]
        )
        spin = torch.zeros_like(coord)
        spin[:2, :, 0] = coord.new_tensor([[1.0, -1.0, 1.0], [1.0, 1.0, -1.0]])
        spin[2, :, 1] = 1.0
        atype = torch.zeros(coord.shape[:2], dtype=torch.int64, device=env.DEVICE)
        with patch.object(torch, "compile", side_effect=lambda module, **_: module):
            actual = ModelExecutor(model)(coord, atype, spin=spin)
        expected = model(coord.clone().requires_grad_(), atype, spin)
        for key in ("energy", "force", "force_mag", "virial"):
            torch.testing.assert_close(
                actual[key], expected[key], rtol=1e-10, atol=1e-10
            )

    def test_compiled_mixed_size_rectangular_matches_eager(self) -> None:
        """Dense compilation preserves the virtual-spin rectangular contract."""
        from deepmd.pt_expt.execution.model import (
            ModelExecutor,
        )

        model = _make_model().train()
        compiled = ModelExecutor(model)
        generator = torch.Generator(device="cpu").manual_seed(GLOBAL_SEED)
        coord = torch.rand((2, 6, 3), dtype=dtype, generator=generator).to(env.DEVICE)
        atype = torch.tensor(
            [[0, 0, 1, 0, 1, 1], [0, 0, 1, 0, -1, -1]],
            dtype=torch.int64,
            device=env.DEVICE,
        )
        spin = torch.rand((2, 6, 3), dtype=dtype, generator=generator).to(env.DEVICE)
        box = (8.0 * torch.eye(3, dtype=dtype, device=env.DEVICE)).repeat(2, 1, 1)
        coord[1, -2:] = 0.0
        spin[1, -2:] = 0.0

        eager = model(coord.clone().requires_grad_(True), atype, spin, box=box)
        with patch.object(torch, "compile", side_effect=lambda module, **_: module):
            actual = compiled(coord, atype, box=box, spin=spin)

        for key in (
            "atom_energy",
            "energy",
            "force",
            "force_mag",
            "virial",
            "mask",
            "mask_mag",
        ):
            torch.testing.assert_close(actual[key], eager[key], rtol=1e-10, atol=1e-10)
        self.assertGreater(float(actual["force_mag"].detach().abs().max()), 0.0)
        actual["force_mag"].square().sum().backward()
        self.assertTrue(
            any(
                parameter.grad is not None and torch.any(parameter.grad != 0)
                for parameter in model.parameters()
            )
        )


class TestSpinEnerModelSerialize(unittest.TestCase):
    def test_serialize_deserialize(self) -> None:
        """Test serialize/deserialize round-trip."""
        model = _make_model()
        serialized = model.serialize()
        model2 = SpinEnergyModel.deserialize(serialized).to(env.DEVICE)
        model2.eval()

        generator = torch.Generator(device="cpu").manual_seed(GLOBAL_SEED)
        cell = torch.rand([3, 3], dtype=dtype, device="cpu", generator=generator)
        cell = (cell + cell.T) + 5.0 * torch.eye(3, device="cpu")
        coord = torch.rand([6, 3], dtype=dtype, device="cpu", generator=generator)
        coord = torch.matmul(coord, cell)
        atype = torch.tensor([0, 0, 1, 0, 1, 1], dtype=torch.int64)
        spin = torch.rand([6, 3], dtype=dtype, device="cpu", generator=generator) * 0.5

        ret1 = eval_model(
            model, coord.unsqueeze(0), cell.unsqueeze(0), atype, spin.unsqueeze(0)
        )
        ret2 = eval_model(
            model2, coord.unsqueeze(0), cell.unsqueeze(0), atype, spin.unsqueeze(0)
        )

        for key in ["energy", "atom_energy", "force", "force_mag", "mask_mag"]:
            np.testing.assert_allclose(
                ret1[key].detach().cpu().numpy(),
                ret2[key].detach().cpu().numpy(),
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"Mismatch in {key} after round-trip",
            )


class ForceTest:
    def test(self) -> None:
        places = 5
        delta = 1e-5
        natoms = 6
        generator = torch.Generator(device="cpu").manual_seed(GLOBAL_SEED)
        cell = torch.rand([3, 3], dtype=dtype, device="cpu", generator=generator)
        cell = (cell + cell.T) + 5.0 * torch.eye(3, device="cpu")
        coord = torch.rand([natoms, 3], dtype=dtype, device="cpu", generator=generator)
        coord = torch.matmul(coord, cell)
        atype = torch.tensor([0, 0, 1, 0, 1, 1], dtype=torch.int64)
        spin = (
            torch.rand([natoms, 3], dtype=dtype, device="cpu", generator=generator)
            * 0.5
        )
        coord = coord.numpy()

        def np_infer_coord(coord):
            result = eval_model(
                self.model,
                torch.tensor(coord, device=env.DEVICE).unsqueeze(0),
                cell.unsqueeze(0),
                atype,
                spin.unsqueeze(0),
            )
            ret = {
                key: result[key].squeeze(0).detach().cpu().numpy()
                for key in ["energy", "force", "force_mag", "virial"]
            }
            return ret

        def ff_coord(_coord):
            return np_infer_coord(_coord)["energy"]

        fdf = -finite_difference(ff_coord, coord, delta=delta).squeeze()
        rff = np_infer_coord(coord)["force"]
        np.testing.assert_almost_equal(fdf, rff, decimal=places)


class VirialTest:
    def test(self) -> None:
        places = 5
        delta = 1e-4
        natoms = 6
        generator = torch.Generator(device="cpu").manual_seed(GLOBAL_SEED)
        cell = torch.rand([3, 3], dtype=dtype, device="cpu", generator=generator)
        cell = (cell) + 5.0 * torch.eye(3, device="cpu")
        coord = torch.rand([natoms, 3], dtype=dtype, device="cpu", generator=generator)
        coord = torch.matmul(coord, cell)
        atype = torch.tensor([0, 0, 1, 0, 1, 1], dtype=torch.int64)
        spin = (
            torch.rand([natoms, 3], dtype=dtype, device="cpu", generator=generator)
            * 0.5
        )
        coord = coord.numpy()
        cell = cell.numpy()

        def np_infer(new_cell):
            result = eval_model(
                self.model,
                torch.tensor(
                    stretch_box(coord, cell, new_cell), device="cpu"
                ).unsqueeze(0),
                torch.tensor(new_cell, device="cpu").unsqueeze(0),
                atype,
                spin.unsqueeze(0),
            )
            ret = {
                key: result[key].squeeze(0).detach().cpu().numpy()
                for key in ["energy", "force", "virial"]
            }
            return ret

        def ff(bb):
            return np_infer(bb)["energy"]

        fdv = (
            -(finite_difference(ff, cell, delta=delta).transpose(0, 2, 1) @ cell)
            .squeeze()
            .reshape(9)
        )
        rfv = np_infer(cell)["virial"]
        np.testing.assert_almost_equal(fdv, rfv, decimal=places)


class TestSpinEnerModelForce(unittest.TestCase, ForceTest):
    def setUp(self) -> None:
        self.model = _make_model()


class TestSpinEnerModelVirial(unittest.TestCase, VirialTest):
    def setUp(self) -> None:
        self.model = _make_model()


class TestSpinEnerModelExportable(unittest.TestCase):
    @staticmethod
    def _build_extended_inputs(model, natoms=6):
        """Build extended inputs for spin model export tests."""
        from deepmd.dpmodel.neighbor.nlist import (
            build_neighbor_list,
            extend_coord_with_ghosts,
        )
        from deepmd.dpmodel.neighbor.region import (
            normalize_coord,
        )

        generator = torch.Generator(device="cpu").manual_seed(GLOBAL_SEED)
        cell = torch.rand([3, 3], dtype=dtype, device="cpu", generator=generator)
        cell = (cell + cell.T) + 5.0 * torch.eye(3, device="cpu")
        coord = torch.rand([natoms, 3], dtype=dtype, device="cpu", generator=generator)
        coord = torch.matmul(coord, cell)
        atype = torch.tensor([0, 0, 1, 0, 1, 1], dtype=torch.int64)
        spin = (
            torch.rand([natoms, 3], dtype=dtype, device="cpu", generator=generator)
            * 0.5
        )

        rcut = model.get_rcut()
        sel = SPIN_DATA["descriptor"]["sel"]
        coord_np = coord.unsqueeze(0).numpy()
        atype_np = atype.unsqueeze(0).numpy()
        box_np = cell.reshape(1, 9).numpy()
        coord_normalized = normalize_coord(
            coord_np.reshape(1, natoms, 3),
            box_np.reshape(1, 3, 3),
        )
        ext_coord, ext_atype, mapping = extend_coord_with_ghosts(
            coord_normalized, atype_np, box_np, rcut
        )
        nlist = build_neighbor_list(
            ext_coord, ext_atype, natoms, rcut, sel, distinguish_types=True
        )
        ext_coord = ext_coord.reshape(1, -1, 3)
        spin_np = spin.unsqueeze(0).numpy()
        ext_spin = np.take_along_axis(
            spin_np,
            np.repeat(mapping[:, :, np.newaxis], 3, axis=2),
            axis=1,
        )

        ext_coord_t = torch.tensor(ext_coord, dtype=dtype, device=env.DEVICE)
        ext_atype_t = torch.tensor(ext_atype, dtype=torch.int64, device=env.DEVICE)
        nlist_t = torch.tensor(nlist, dtype=torch.int64, device=env.DEVICE)
        mapping_t = torch.tensor(mapping, dtype=torch.int64, device=env.DEVICE)
        ext_spin_t = torch.tensor(ext_spin, dtype=dtype, device=env.DEVICE)
        return ext_coord_t, ext_atype_t, ext_spin_t, nlist_t, mapping_t, sel

    def test_nlist_export(self) -> None:
        """Virtual-spin exports preserve forces on atoms and magnetic moments."""
        model = _make_model()
        coord, atype, spin, nlist, mapping, _ = self._build_extended_inputs(model)
        check_nlist_export(
            model,
            coord,
            atype,
            nlist,
            mapping,
            extended_spin=spin,
            output_keys=(
                "energy_redu",
                "energy_derv_r",
                "energy_derv_r_mag",
                "energy_derv_c_redu",
            ),
        )

    def test_oversized_nlist(self) -> None:
        """Test that the exported spin model handles nlist with more neighbors than nnei.

        Verifies two things:
        1. The exported model with an oversized, shuffled nlist produces the
           same results as the eager model.
        2. Naive truncation of the shuffled nlist gives different energy,
           proving distance sort is necessary.
        """
        model = _make_model()
        ext_coord_t, ext_atype_t, ext_spin_t, nlist_t, mapping_t, sel = (
            self._build_extended_inputs(model)
        )
        nnei = sum(sel)

        # Pad and shuffle nlist
        n_extra = nnei
        nlist_padded = torch.cat(
            [
                nlist_t,
                -torch.ones(
                    (*nlist_t.shape[:2], n_extra),
                    dtype=nlist_t.dtype,
                    device=nlist_t.device,
                ),
            ],
            dim=-1,
        )
        rng = np.random.default_rng(42)
        perm = rng.permutation(nlist_padded.shape[-1])
        nlist_shuffled = nlist_padded[:, :, perm]
        assert nlist_shuffled.shape[-1] > nnei

        inputs = (ext_coord_t.requires_grad_(), ext_atype_t, ext_spin_t)
        traced = model.forward_common_lower_exportable(
            *inputs, nlist_shuffled, mapping_t
        )
        actual = traced(*inputs, nlist_shuffled, mapping_t, None, None, None)
        eager = model.forward_common_lower(*inputs, nlist_shuffled, mapping_t)
        torch.testing.assert_close(actual, eager, rtol=1e-10, atol=1e-10)

        truncated = model.forward_common_lower(
            *inputs, nlist_shuffled[:, :, :nnei], mapping_t
        )
        e_ref = eager["energy_redu"].detach().cpu().numpy()
        e_trunc = truncated["energy_redu"].detach().cpu().numpy()
        assert not np.allclose(e_ref, e_trunc, rtol=1e-10, atol=1e-10), (
            "Naive truncation of shuffled nlist should give different energy."
        )


if __name__ == "__main__":
    unittest.main()
