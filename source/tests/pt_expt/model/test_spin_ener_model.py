# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import unittest
from unittest.mock import (
    patch,
)

import numpy as np
import torch

from deepmd.dpmodel.model.model import get_model as get_model_dp
from deepmd.dpmodel.model.spin_graph import (
    site_indices,
)
from deepmd.pt_expt.execution.graph import (
    GraphInputs,
)
from deepmd.pt_expt.model.spin_ener_model import (
    SpinEnergyModel,
)
from deepmd.pt_expt.model.spin_graph import (
    build_spin_graph,
)
from deepmd.pt_expt.runtime import (
    env,
)

from ...seed import (
    GLOBAL_SEED,
)
from ..export_helpers import (
    check_graph_export,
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

SPIN_DPA3_DATA = {
    "type_map": ["O", "H"],
    "descriptor": {
        "type": "dpa3",
        "repflow": {
            "n_dim": 8,
            "e_dim": 6,
            "a_dim": 4,
            "nlayers": 2,
            "e_rcut": 4.0,
            "e_rcut_smth": 0.5,
            "e_sel": 8,
            "a_rcut": 3.5,
            "a_rcut_smth": 0.5,
            "a_sel": 4,
            "axis_neuron": 4,
            "update_angle": False,
        },
        "use_loc_mapping": False,
        "seed": 7,
    },
    "fitting_net": {"neuron": [16, 16], "seed": 1},
    "spin": {"use_spin": [True, False], "virtual_scale": [0.314]},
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
        owners = torch.tensor([0, 1, 1, 0])
        images = coord[0, owners]
        images[2:, 0] += coord.new_tensor([-8.0, 8.0])
        moments = spin.detach()[0, owners]
        batch = build_spin_graph(
            model,
            images,
            atype[0, owners],
            moments,
            torch.tensor([4]),
            torch.tensor([2]),
            torch.tensor([[2, 3], [0, 1]]),
            torch.ones(2, dtype=torch.bool),
        )
        inputs = GraphInputs.from_graph(
            batch.graph, batch.atype, n_local=batch.graph.n_local, spin=moments
        )
        for atomic in (False, True):
            result = inputs.evaluate(model, {}, do_atomic_virial=atomic)
            torch.testing.assert_close(result["virial"], reference["virial"])
            torch.testing.assert_close(result["mask_mag"][:2], reference["mask_mag"][0])
            fields = ("force", "force_mag")
            if atomic:
                fields += ("atom_virial",)
            for key in fields:
                expected = reference[key][0]
                folded = torch.zeros_like(expected).index_add(0, owners, result[key])
                torch.testing.assert_close(folded, expected)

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
        expected = model(coord, atype, spin)
        reference = get_model_dp(config)(
            coord.cpu().numpy(), atype.cpu().numpy(), spin.cpu().numpy()
        )
        np.testing.assert_allclose(
            expected["atom_energy"].detach().cpu().numpy(),
            reference["atom_energy"],
            rtol=1e-10,
            atol=1e-10,
        )
        for key in ("energy", "force", "force_mag", "virial"):
            torch.testing.assert_close(
                actual[key], expected[key], rtol=1e-10, atol=1e-10
            )

    def test_mapped_site_ties(self) -> None:
        """A local neighbor wins a tie against an image of an earlier owner."""
        config = copy.deepcopy(SPIN_DPA3_DATA)
        config["descriptor"]["repflow"].update(e_sel=2, a_sel=2)
        config["spin"]["virtual_scale"] = [-0.25]
        model = (
            SpinEnergyModel.deserialize(get_model_dp(config).serialize()).cpu().eval()
        )
        coord = torch.zeros((4, 3), dtype=dtype)
        coord[:, 0] = torch.arange(4, dtype=coord.dtype)
        atype = torch.zeros(4, dtype=torch.long)
        spin = torch.zeros_like(coord)
        spin[:, 1] = -1.0
        cell = torch.diag(coord.new_tensor([4.0, 12.0, 12.0]))
        expected = model(coord[None], atype[None], spin[None], cell[None])

        # The last center sees both x=2 and x=4 at distance one. Its own
        # virtual site already occupies the first of the two mixed slots.
        images = torch.cat((coord, coord - cell[0], coord + cell[0]))
        mapping = torch.arange(4, dtype=torch.long).repeat(3)
        dst, src = torch.where(
            torch.cdist(coord, images).fill_diagonal_(torch.inf) <= 4.5
        )
        # Present images before local rows. Taking a prefix of the candidates
        # would discard the closer sites before the mixed selection.
        order = torch.argsort(src, descending=True)
        edges = torch.stack((src[order], dst[order]))

        def evaluate(mask: torch.Tensor) -> dict[str, torch.Tensor]:
            batch = build_spin_graph(
                model,
                images,
                atype[mapping],
                spin[mapping],
                torch.tensor([len(images)]),
                torch.tensor([len(coord)]),
                edges,
                mask,
                mapping=mapping,
            )
            return GraphInputs.from_graph(
                batch.graph, batch.atype, n_local=None, spin=spin
            ).evaluate(model, {})

        result = evaluate(torch.ones_like(src, dtype=torch.bool))
        self.assertTrue(result["mask_mag"].all())
        torch.testing.assert_close(result["energy"], expected["energy"])
        torch.testing.assert_close(result["force"], expected["force"][0])
        torch.testing.assert_close(result["force_mag"], expected["force_mag"][0])
        prefix = torch.zeros_like(src, dtype=torch.bool)
        for center in range(len(coord)):
            positions = torch.where(edges[1] == center)[0]
            prefix[positions[: model.get_nsel()]] = True
        truncated = evaluate(prefix)
        self.assertFalse(torch.allclose(result["energy"], truncated["energy"]))

    def test_periodic_site_derivatives(self) -> None:
        """A virtual center wraps independently of its physical energy center."""
        config = copy.deepcopy(SPIN_DPA3_DATA)
        config["spin"]["virtual_scale"] = [-0.314]
        model = SpinEnergyModel.deserialize(get_model_dp(config).serialize())
        model.cpu().train()
        coord = torch.tensor(
            [
                [
                    [0.06, 0.98, 0.02],
                    [4.2, 0.78, 0.1],
                    [1.3, 1.01, 2.12],
                    [1.4, 3.32, 2.11],
                ]
            ],
            dtype=dtype,
        )
        atype = torch.tensor([[0, 0, 1, 0]])
        spin = coord.new_tensor(
            [[[-2.0, 0.4, 0.3], [1.0, 0.2, 0.1], [0.15, -0.2, 0.2], [0.6, 0.6, 0.7]]]
        )
        box = coord.new_tensor(
            [[[4.8, 0.1, 0.3], [0.21, 3.12, 0.1], [0.12, 0.3, 3.27]]]
        )
        result = model(coord, atype, spin, box, do_atomic_virial=True)

        # Differentiate the backbone with respect to the two sites separately.
        # At fixed spin their physical virial omits the virtual-site offset.
        scale = (-0.314 * (atype == 0).to(dtype))[..., None]
        shift = spin * scale
        sites = model.backbone_model(
            torch.cat((coord, coord + shift), dim=1),
            torch.cat((atype, atype + 2), dim=1),
            box,
            do_atomic_virial=True,
        )
        real, virtual = sites["force"].chunk(2, dim=1)
        first, second = sites["atom_virial"].chunk(2, dim=1)
        correction = (virtual[..., :, None] * shift[..., None, :]).flatten(-2)
        reference = {
            "atom_energy": sites["atom_energy"][:, : atype.shape[1]],
            "energy": sites["energy"],
            "force": real + virtual,
            "force_mag": virtual * scale,
            "atom_virial": first + second - correction,
            "virial": sites["virial"] - correction.sum(dim=1),
            "mask": sites["mask"][:, : atype.shape[1]],
            "mask_mag": scale != 0,
        }
        torch.testing.assert_close(result, reference, atol=1e-12, rtol=1e-12)

        def gradients(
            out: dict[str, torch.Tensor],
        ) -> tuple[torch.Tensor | None, ...]:
            loss = (
                out["force_mag"].square().mean()
                + out["force"].square().mean()
                + out["atom_virial"][:, 0].square().mean()
            )
            params = [p for p in model.parameters() if p.requires_grad]
            return torch.autograd.grad(loss, params, allow_unused=True)

        torch.testing.assert_close(
            gradients(result), gradients(reference), atol=1e-12, rtol=1e-12
        )

        # The force of a coincident site pair cancels on its physical atom.
        # The two individual terms can dwarf all interatomic forces.
        zero = model(
            coord,
            atype,
            spin=torch.zeros_like(spin),
            box=box,
            do_atomic_virial=True,
        )
        torch.testing.assert_close(
            zero["force"].sum(1), torch.zeros_like(coord[:, 0]), atol=1e-9, rtol=0
        )
        torch.testing.assert_close(
            zero["atom_virial"].sum(1), zero["virial"], atol=1e-9, rtol=1e-12
        )

        # A finite offset on an isolated atom changes its magnetic energy
        # but contributes no physical strain, even away from the origin.
        isolated = model(coord[:, 1:2], atype[:, 1:2], 0.01 * spin[:, 1:2])
        self.assertTrue(isolated["force_mag"].abs().max() > 0)
        self.assertTrue(torch.all(isolated["virial"] == 0))

    def test_compiled_mixed_size_rectangular_matches_eager(self) -> None:
        """Graph compilation preserves rectangular padding on the physical axis."""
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
        from deepmd.pt_expt.model.model import (
            BaseModel,
        )

        model = _make_model()
        serialized = model.serialize()
        model2 = BaseModel.deserialize(serialized).to(env.DEVICE)
        self.assertIsInstance(model2, SpinEnergyModel)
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
    def test_graph_export(self) -> None:
        """A periodic site graph preserves Cartesian and magnetic derivatives."""
        model = _make_model()
        generator = torch.Generator(device="cpu").manual_seed(GLOBAL_SEED)
        box = torch.rand((3, 3), dtype=dtype, generator=generator)
        box = box + box.T + 5.0 * torch.eye(3)
        coord = torch.rand((1, 6, 3), dtype=dtype, generator=generator) @ box
        atype = torch.tensor([[0, 0, 1, 0, 1, 1]], device=env.DEVICE)
        spin = 0.5 * torch.rand(coord.shape, dtype=dtype, generator=generator)
        check_graph_export(
            model,
            coord.to(env.DEVICE),
            atype,
            box[None].to(env.DEVICE),
            spin=spin.to(env.DEVICE),
            output_keys=("energy", "force", "force_mag", "virial", "mask_mag"),
        )


if __name__ == "__main__":
    unittest.main()
