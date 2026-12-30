# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for pt_expt inference via the DeepPot / DeepEval interface.

Verifies the full pipeline:
    model.serialize() → deserialize_to_file(.pte) → DeepPot(.pte) → eval()
"""

import importlib
import os
import tempfile
import unittest
import zipfile
from pathlib import (
    Path,
)
from unittest import (
    mock,
)

import numpy as np
import pytest
import torch

from deepmd.infer import (
    DeepPot,
)
from deepmd.pt_expt.descriptor.se_e2_a import (
    DescrptSeA,
)
from deepmd.pt_expt.export.inputs import (
    nlist_sample,
)
from deepmd.pt_expt.export.serialization import (
    deserialize_to_file,
    serialize_from_file,
)
from deepmd.pt_expt.fitting import (
    EnergyFittingNet,
)
from deepmd.pt_expt.infer.auto_batch_size import (
    AutoBatchSize,
)
from deepmd.pt_expt.infer.charge_state import (
    charge_states,
    charge_states_per_frame,
    single_charge_state,
)
from deepmd.pt_expt.infer.deep_eval import (
    DeepEval,
)
from deepmd.pt_expt.kernels.dpa4c.graph_compress import (
    op_available as dpa4c_op_available,
)
from deepmd.pt_expt.model import (
    EnergyModel,
)
from deepmd.pt_expt.runtime.env import (
    DEVICE,
)

from ...seed import (
    GLOBAL_SEED,
)
from .test_deep_eval_metadata_only import (
    _strip_extra_model_json,
)

# Share immutable archives across classes while isolating each evaluator.
_INTROSPECTION_ARCHIVES: dict[str, tuple[str, int]] = {}


def _introspection_model(
    descriptor_type: str, *, numb_fparam: int = 0, numb_aparam: int = 0
) -> EnergyModel:
    if descriptor_type == "se_e2_a":
        descriptor = DescrptSeA(4.0, 0.5, [8, 6], seed=GLOBAL_SEED)
    else:
        from deepmd.pt_expt.descriptor.dpa1 import (
            DescrptDPA1,
        )

        descriptor = DescrptDPA1(4.0, 0.5, [8, 6], ntypes=2, seed=GLOBAL_SEED)
    fitting = EnergyFittingNet(
        2,
        descriptor.get_dim_out(),
        mixed_types=descriptor.mixed_types(),
        numb_fparam=numb_fparam,
        numb_aparam=numb_aparam,
        seed=GLOBAL_SEED,
    )
    return EnergyModel(descriptor, fitting, type_map=["foo", "bar"]).double().eval()


def _introspection_archive(descriptor_type: str) -> tuple[str, int]:
    if descriptor_type not in _INTROSPECTION_ARCHIVES:
        model = _introspection_model(descriptor_type)
        with tempfile.NamedTemporaryFile(suffix=".pte", delete=False) as archive:
            path = archive.name
        try:
            deserialize_to_file(
                path,
                {"model": model.serialize()},
                do_atomic_virial=descriptor_type == "se_e2_a",
                lower_kind="nlist",
            )
        except BaseException:
            os.unlink(path)
            raise
        _INTROSPECTION_ARCHIVES[descriptor_type] = (
            path,
            model.get_descriptor().get_dim_out(),
        )
    return _INTROSPECTION_ARCHIVES[descriptor_type]


def tearDownModule() -> None:
    for path, _ in _INTROSPECTION_ARCHIVES.values():
        os.unlink(path)
    _INTROSPECTION_ARCHIVES.clear()


def _set_up_introspection(cls: type[unittest.TestCase]) -> None:
    pte_sea, cls.dim_descrpt_sea = _introspection_archive("se_e2_a")
    pte_dpa1, cls.dim_descrpt_dpa1 = _introspection_archive("dpa1")
    cls.dp_sea = DeepPot(pte_sea)
    cls.dp_dpa1 = DeepPot(pte_dpa1)
    cls.nt = cls.dp_dpa1.get_ntypes()


def _conditioned_evaluator(*, numb_aparam: int) -> DeepEval:
    model = _introspection_model("se_e2_a", numb_fparam=1, numb_aparam=numb_aparam)
    return DeepEval(model, model.model_output_def())


def _introspection_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coords = np.random.default_rng(42).random((1, 6, 3))
    cells = 5.0 * np.eye(3).reshape(1, 3, 3)
    atom_types = np.array([0, 0, 0, 1, 1, 1], dtype=int)
    return coords, cells, atom_types


def _assert_repeatable(a, b) -> None:
    """Two evals of the same inputs must agree.

    CPU reductions are bit-exact. CUDA reductions may vary in the last
    few bits of their float64 results.
    """
    if DEVICE.type == "cpu":
        np.testing.assert_array_equal(a, b)
    else:
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)


class TestChargeStateBoundary(unittest.TestCase):
    """The host boundary must reject a state no embedding row answers.

    Every charge-conditioned descriptor gathers one charge row and one
    multiplicity row, and neither the gather nor the compiled kernel
    bounds-checks the index, so a fractional or out-of-range request has to
    fail here rather than be truncated onto a neighbouring row or read past
    the table.
    """

    WIDTH = 2

    #: Requests that address no table row, with the value each one violates.
    UNADDRESSABLE_STATES = (
        ([0.5, 1.0], "charge must be an integer"),
        ([1.0, 2.5], "multiplicity must be an integer"),
        ([float("nan"), 1.0], "charge must be an integer"),
        ([1.0, float("inf")], "multiplicity must be an integer"),
        ([-101.0, 1.0], r"charge must lie in \[-100, 100\)"),
        ([100.0, 1.0], r"charge must lie in \[-100, 100\)"),
        ([0.0, -1.0], r"multiplicity must lie in \[0, 100\)"),
        ([0.0, 100.0], r"multiplicity must lie in \[0, 100\)"),
    )

    def test_folded_path_rejects_unaddressable_states(self) -> None:
        for state, message in self.UNADDRESSABLE_STATES:
            with self.subTest(state=state):
                with self.assertRaisesRegex(ValueError, message):
                    single_charge_state(state, self.WIDTH)

    def test_input_tensor_path_rejects_unaddressable_states(self) -> None:
        for state, message in self.UNADDRESSABLE_STATES:
            with self.subTest(state=state):
                with self.assertRaisesRegex(ValueError, message):
                    charge_states_per_frame(state, 1, self.WIDTH)

    def test_an_unaddressable_state_is_rejected_in_any_frame(self) -> None:
        # The check covers every frame, not just the first.
        with self.assertRaisesRegex(ValueError, "charge must be an integer"):
            charge_states_per_frame([[1.0, 2.0], [0.5, 2.0]], 2, self.WIDTH)

    def test_addressable_states_pass_through_unchanged(self) -> None:
        np.testing.assert_array_equal(
            charge_states_per_frame([[-3, 4], [0, 1]], 2, self.WIDTH),
            [[-3.0, 4.0], [0.0, 1.0]],
        )
        self.assertEqual(single_charge_state([[2, 1], [2, 1]], self.WIDTH), (2.0, 1.0))

    def test_shape_contracts_are_kept(self) -> None:
        with self.assertRaisesRegex(ValueError, "whole number of 2-wide"):
            charge_states([1.0], self.WIDTH)
        with self.assertRaisesRegex(ValueError, "one charge state per frame"):
            charge_states_per_frame([[1, 2]], 2, self.WIDTH)
        with self.assertRaisesRegex(ValueError, "not all equal"):
            single_charge_state([[1, 2], [3, 4]], self.WIDTH)


def _check_dense_inference(
    model: EnergyModel, dp: DeepPot, other: DeepPot | None = None
) -> None:
    """Match the eager model for different box, frame and atom counts."""
    rng = np.random.default_rng(GLOBAL_SEED)
    for nframes, natoms, periodic in ((1, 5, True), (3, 4, True), (1, 3, False)):
        coords = rng.random((nframes, natoms, 3)) * (8.0 if periodic else 5.0)
        types = np.arange(natoms, dtype=np.int32) % 2
        cells = (
            np.tile(10 * np.eye(3).reshape(1, 9), (nframes, 1)) if periodic else None
        )
        ref = model(
            torch.as_tensor(coords, device=DEVICE).requires_grad_(),
            torch.as_tensor(
                np.tile(types, (nframes, 1)), dtype=torch.long, device=DEVICE
            ),
            None if cells is None else torch.as_tensor(cells, device=DEVICE),
            do_atomic_virial=periodic,
        )
        keys = ("energy", "force", "virial")
        if periodic:
            keys += ("atom_energy", "atom_virial")
        output = dp.eval(coords, cells, types, atomic=periodic)
        for key, actual in zip(keys, output, strict=True):
            np.testing.assert_allclose(
                actual,
                ref[key].detach().cpu().numpy(),
                rtol=1e-10,
                atol=1e-10,
                err_msg=key,
            )
        if other is not None:
            other_output = other.eval(coords, cells, types, atomic=periodic)
            for left, right in zip(output, other_output, strict=True):
                np.testing.assert_allclose(left, right, rtol=1e-10, atol=1e-10)


class TestDeepEvalEner(unittest.TestCase):
    """Dense exported-program inference and lower-level neighbor handling."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.model = _introspection_model("se_e2_a")
        cls.model_data = {"model": cls.model.serialize()}
        cls.path, _ = _introspection_archive("se_e2_a")
        cls.dp = DeepPot(cls.path)
        cls.sel = [8, 6]
        cls.nt = 2
        cls.rcut = 4.0

    def test_model_api(self) -> None:
        evaluator = self.dp.deep_eval
        self.assertIsInstance(evaluator.get_model(), torch.nn.Module)
        self.assertIs(evaluator.model_type, DeepPot)
        self.assertEqual(evaluator.get_model_def_script(), {})
        self.assertEqual(evaluator.get_rcut(), self.rcut)
        self.assertEqual(evaluator.get_ntypes(), self.nt)
        self.assertEqual(evaluator.get_type_map(), ["foo", "bar"])
        self.assertEqual(evaluator.get_dim_fparam(), 0)
        self.assertEqual(evaluator.get_dim_aparam(), 0)
        self.assertEqual(evaluator.get_sel_type(), self.model.get_sel_type())
        self.assertFalse(self.dp.has_spin)
        self.assertEqual(self.dp.use_spin, [])

    def test_serialize_returns_model_tree(self) -> None:
        """Inspection and removal of the archive leave its portable weights intact."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.pte")
            os.link(self.path, path)
            dp = DeepPot(path)
        expected = serialize_from_file(self.path)["model"]
        np.testing.assert_equal(expected, self.model_data["model"])
        np.testing.assert_equal(dp.serialize(), expected)
        dp.get_model_size()
        np.testing.assert_equal(dp.serialize(), expected)

    def test_pte_load_is_independent_of_default_device(self) -> None:
        """Archive loading and inference retain the recorded tensor devices."""
        rng = np.random.default_rng(GLOBAL_SEED)
        coords = rng.random((1, 5, 3)) * 8.0
        cells = np.eye(3).reshape(1, 9) * 10.0
        atom_types = np.array([0, 1, 0, 1, 0], dtype=np.int32)
        expected = self.dp.eval(coords, cells, atom_types, atomic=True)
        for default_device in ("meta", "cuda:9999999"):
            with self.subTest(default_device=default_device):
                with torch.device(default_device):
                    dp = DeepPot(self.path)
                    data = serialize_from_file(self.path)
                    actual = dp.eval(coords, cells, atom_types, atomic=True)
                np.testing.assert_equal(data["model"], self.model_data["model"])
                for value, reference in zip(actual, expected, strict=True):
                    np.testing.assert_allclose(value, reference, rtol=1e-10, atol=1e-10)

    def test_eval_consistency(self) -> None:
        _check_dense_inference(self.model, self.dp)

    def test_dynamic_shapes(self) -> None:
        """The program and portable weights reproduce the dense lower at runtime sizes."""
        exported = self.dp.deep_eval.get_model()
        restored = EnergyModel.deserialize(serialize_from_file(self.path)["model"])
        restored = restored.double().eval()
        width = sum(self.sel)
        for nloc, padding in ((2, 0), (5, width), (10, 0)):
            inputs = nlist_sample(
                self.model, nloc=nloc, device=DEVICE, neighbor_padding=padding
            ).named()
            if padding:
                # The closest neighbors can lie beyond the fixed-width prefix.
                permutation = np.random.default_rng(42).permutation(width + padding)
                inputs["nlist"] = inputs["nlist"][:, :, permutation]
            output = exported(*inputs.values())
            inputs["extended_coord"].requires_grad_()
            expected = self.model.forward_common_lower(**inputs, do_atomic_virial=True)
            portable = restored.forward_common_lower(**inputs, do_atomic_virial=True)
            for key in ("energy", "energy_redu", "energy_derv_r", "energy_derv_c"):
                for actual in (output[key], portable[key]):
                    torch.testing.assert_close(
                        actual, expected[key], rtol=1e-10, atol=1e-10, msg=key
                    )
            if padding:
                inputs["nlist"] = inputs["nlist"][:, :, :width]
                truncated = self.model.forward_common_lower(
                    **inputs, do_atomic_virial=True
                )
                assert not torch.allclose(
                    truncated["energy_redu"],
                    expected["energy_redu"],
                    rtol=1e-10,
                    atol=1e-10,
                )

    @unittest.skipUnless(
        importlib.util.find_spec("ase") is not None, "ase not installed"
    )
    def test_ase_neighbor_list_consistency(self) -> None:
        """ASE neighbor lists reproduce atomic and batched outputs."""
        import ase.neighborlist

        dp_ase = DeepPot(
            self.path,
            neighbor_list=ase.neighborlist.NewPrimitiveNeighborList(
                cutoffs=self.rcut, bothways=True
            ),
            auto_batch_size=False,
        )
        rng = np.random.default_rng(GLOBAL_SEED + 11)
        for nframes, atomic in ((1, True), (3, False)):
            coords = rng.random((nframes, 5, 3)) * 8.0
            cells = np.tile(np.eye(3).reshape(1, 9) * 10.0, (nframes, 1))
            types = np.arange(5, dtype=np.int32) % self.nt
            expected = self.dp.eval(coords, cells, types, atomic=atomic)
            actual = dp_ase.eval(coords, cells, types, atomic=atomic)
            for value, reference in zip(actual, expected, strict=True):
                np.testing.assert_allclose(value, reference, rtol=1e-10, atol=1e-10)

    @unittest.skipUnless(
        importlib.util.find_spec("ase") is not None, "ase not installed"
    )
    def test_build_nlist_ase(self) -> None:
        """The ASE and native builders produce the same neighbor sets."""
        import ase.neighborlist

        from deepmd.dpmodel.neighbor.nlist import (
            build_neighbor_list,
            extend_coord_with_ghosts,
        )
        from deepmd.dpmodel.neighbor.region import (
            normalize_coord,
        )

        rng = np.random.default_rng(GLOBAL_SEED + 13)
        natoms = 5
        coords = rng.random((1, natoms, 3)) * 8.0
        cells = np.eye(3).reshape(1, 9) * 10.0
        atom_types = np.array([i % self.nt for i in range(natoms)], dtype=np.int32)
        atom_types_2d = atom_types.reshape(1, -1)

        dp_ase = DeepPot(
            self.path,
            neighbor_list=ase.neighborlist.NewPrimitiveNeighborList(
                cutoffs=self.rcut,
                bothways=True,
            ),
        )
        deep_eval = dp_ase.deep_eval

        # ASE path
        ext_coord_ase, _ext_atype_ase, nlist_ase, _mapping_ase = (
            deep_eval._dense_neighbors.build_ase(
                deep_eval.neighbor_list, coords, cells, atom_types_2d
            )
        )

        # Native path
        box_input = cells.reshape(1, 3, 3)
        coord_normalized = normalize_coord(coords, box_input)
        ext_coord_nat, ext_atype_nat, _mapping_nat = extend_coord_with_ghosts(
            coord_normalized,
            atom_types_2d,
            cells,
            self.rcut,
        )
        sel = self.sel
        nlist_nat = build_neighbor_list(
            ext_coord_nat,
            ext_atype_nat,
            natoms,
            self.rcut,
            sel,
            distinguish_types=not self.model.mixed_types(),
        )
        ext_coord_nat = ext_coord_nat.reshape(1, -1, 3)

        # Compare: for each local atom, the set of neighbor relative
        # coordinates should match (ghost ordering may differ).
        for ii in range(natoms):
            # ASE neighbors
            nn_ase = nlist_ase[0, ii]
            mask_ase = nn_ase >= 0
            rel_ase = ext_coord_ase[0, nn_ase[mask_ase]] - coords[0, ii]

            # Native neighbors
            nn_nat = nlist_nat[0, ii]
            mask_nat = nn_nat >= 0
            rel_nat = ext_coord_nat[0, nn_nat[mask_nat]] - coords[0, ii]

            # Sort by distance then by coordinates for deterministic order
            def _sort_key(rel: np.ndarray) -> np.ndarray:
                dist = np.linalg.norm(rel, axis=-1, keepdims=True)
                return np.concatenate([dist, rel], axis=-1)

            order_ase = np.lexsort(_sort_key(rel_ase).T)
            order_nat = np.lexsort(_sort_key(rel_nat).T)

            np.testing.assert_allclose(
                rel_ase[order_ase],
                rel_nat[order_nat],
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"atom {ii}: neighbor relative coords differ",
            )


class TestDeepEvalEnerPt2(unittest.TestCase):
    """Compare the compiled model with the portable record and its exported program."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.model = _introspection_model("se_e2_a")
        cls.nt = 2
        cls.model_data = {"model": cls.model.serialize()}
        cls.tmpfile = tempfile.NamedTemporaryFile(suffix=".pt2", delete=False)
        cls.tmpfile.close()
        cls.addClassCleanup(os.unlink, cls.tmpfile.name)
        deserialize_to_file(cls.tmpfile.name, cls.model_data, do_atomic_virial=True)

        cls.meta_tmpfile = tempfile.NamedTemporaryFile(suffix=".pt2", delete=False)
        cls.meta_tmpfile.close()
        cls.addClassCleanup(os.unlink, cls.meta_tmpfile.name)
        _strip_extra_model_json(Path(cls.tmpfile.name), Path(cls.meta_tmpfile.name))
        cls.dp = DeepPot(cls.tmpfile.name)
        cls.dp_meta = DeepPot(cls.meta_tmpfile.name)
        path, _ = _introspection_archive("se_e2_a")
        cls.dp_pte = DeepPot(path)

    def test_pt2_has_metadata(self) -> None:
        """The .pt2 ZIP should contain metadata entries under ``model/extra/``."""
        with zipfile.ZipFile(self.tmpfile.name, "r") as zf:
            names = zf.namelist()
            self.assertIn("model/extra/metadata.json", names)
            self.assertIn("model/extra/model_def_script.json", names)
            self.assertIn("model/extra/model.json", names)
            self.assertNotIn("model/extra/output_keys.json", names)
            self.assertNotIn("model/extra/model_params.json", names)

        with zipfile.ZipFile(self.meta_tmpfile.name, "r") as zf:
            names = zf.namelist()
            self.assertIn("model/extra/metadata.json", names)
            self.assertNotIn("model/extra/model.json", names)

    def test_metadata_only_pt2_accessors_match(self) -> None:
        """Metadata-only .pt2 archives expose the same metadata API."""
        full = self.dp.deep_eval
        meta = self.dp_meta.deep_eval
        self.assertIsNotNone(full._dpmodel)
        self.assertIsNone(meta._dpmodel)
        np.testing.assert_equal(full.serialize(), self.model_data["model"])
        with self.assertRaisesRegex(NotImplementedError, "metadata-only"):
            meta.serialize()
        self.assertEqual(full.get_rcut(), meta.get_rcut())
        self.assertEqual(full.get_ntypes(), meta.get_ntypes())
        self.assertEqual(full.get_type_map(), meta.get_type_map())
        self.assertEqual(full.get_dim_fparam(), meta.get_dim_fparam())
        self.assertEqual(full.get_dim_aparam(), meta.get_dim_aparam())
        self.assertEqual(full.get_sel_type(), meta.get_sel_type())
        self.assertEqual(full.get_has_spin(), meta.get_has_spin())
        self.assertEqual(full.get_use_spin(), meta.get_use_spin())
        self.assertIs(full.model_type, meta.model_type)

    def test_metadata_only_pt2_eval_parity(self) -> None:
        """Metadata-only .pt2 inference matches the full archive exactly."""
        rng = np.random.default_rng(GLOBAL_SEED + 29)
        natoms = 5
        coords = rng.random((1, natoms, 3)) * 8.0
        cells = np.eye(3).reshape(1, 9) * 10.0
        atom_types = np.array([i % self.nt for i in range(natoms)], dtype=np.int32)

        full_out = self.dp.eval(coords, cells, atom_types, atomic=True)
        meta_out = self.dp_meta.eval(coords, cells, atom_types, atomic=True)

        self.assertEqual(len(full_out), len(meta_out))
        for ref, test in zip(full_out, meta_out, strict=True):
            np.testing.assert_array_equal(test, ref)

    def test_pt2_vs_pte_consistency(self) -> None:
        _check_dense_inference(self.model, self.dp, self.dp_pte)


@unittest.skipUnless(torch.cuda.is_available(), "requires a visible CUDA device")
class TestDeepEvalCpuPackageOnCuda(unittest.TestCase):
    """A ``.pt2`` compiled for the CPU runs on the CPU beside a CUDA device."""

    @classmethod
    def setUpClass(cls) -> None:
        ds = DescrptSeA(4.0, 0.5, [8, 6])
        ft = EnergyFittingNet(
            2, ds.get_dim_out(), mixed_types=ds.mixed_types(), seed=GLOBAL_SEED
        )
        cls.model = EnergyModel(ds, ft, type_map=["foo", "bar"]).to(torch.float64)
        cls.model.eval()
        model_data = {"model": cls.model.serialize()}
        cls.pt2 = tempfile.NamedTemporaryFile(suffix=".pt2", delete=False)
        cls.pt2.close()
        cls.pte = tempfile.NamedTemporaryFile(suffix=".pte", delete=False)
        cls.pte.close()
        with mock.patch("deepmd.pt_expt.runtime.env.DEVICE", torch.device("cpu")):
            deserialize_to_file(cls.pt2.name, model_data, do_atomic_virial=True)
        deserialize_to_file(cls.pte.name, model_data, do_atomic_virial=True)

    @classmethod
    def tearDownClass(cls) -> None:
        os.unlink(cls.pt2.name)
        os.unlink(cls.pte.name)

    def test_eval_matches_reference(self) -> None:
        """The CPU package evaluates as the exported program on the CUDA device."""
        dp = DeepPot(self.pt2.name)
        self.assertEqual(dp.deep_eval._device.type, "cpu")
        rng = np.random.default_rng(GLOBAL_SEED)
        coords = rng.random((1, 5, 3)) * 8.0
        cells = np.eye(3).reshape(1, 9) * 10.0
        atom_types = np.array([0, 1, 0, 1, 0], dtype=np.int32)
        reference = DeepPot(self.pte.name)
        actual = dp.eval(coords, cells, atom_types, atomic=True)
        expected = reference.eval(coords, cells, atom_types, atomic=True)
        for value, ref in zip(actual, expected, strict=True):
            np.testing.assert_allclose(value, ref, rtol=1e-10, atol=1e-10)
        # The deserialized model, which the introspection routes evaluate,
        # follows the package to the CPU.
        np.testing.assert_allclose(
            dp.eval_descriptor(coords, cells, atom_types),
            reference.eval_descriptor(coords, cells, atom_types),
            rtol=1e-10,
            atol=1e-10,
        )


def test_dense_conditioned_inference(tmp_path: Path) -> None:
    """Both formats use a default frame parameter and required atom parameters."""
    ds = DescrptSeA(4.0, 0.5, [8, 6], seed=GLOBAL_SEED)
    fitting = EnergyFittingNet(
        2,
        ds.get_dim_out(),
        mixed_types=ds.mixed_types(),
        numb_fparam=1,
        default_fparam=[0.5],
        numb_aparam=2,
        seed=GLOBAL_SEED,
    )
    model = EnergyModel(ds, fitting, type_map=["foo", "bar"]).double().eval()
    rng = np.random.default_rng(GLOBAL_SEED)
    coords = rng.random((1, 5, 3)) * 8.0
    cells = np.eye(3).reshape(1, 9) * 10.0
    types = np.arange(5, dtype=np.int32) % 2
    ap = rng.random(10)
    ref = model(
        torch.as_tensor(coords, device=DEVICE).requires_grad_(),
        torch.as_tensor(types[None], dtype=torch.long, device=DEVICE),
        torch.as_tensor(cells, device=DEVICE),
        fparam=torch.tensor([[0.5]], dtype=torch.float64, device=DEVICE),
        aparam=torch.as_tensor(ap.reshape(1, 5, 2), device=DEVICE),
        do_atomic_virial=True,
    )
    keys = ("energy", "force", "virial", "atom_energy", "atom_virial")
    expected = tuple(ref[key].detach().cpu().numpy() for key in keys)
    for suffix in (".pte", ".pt2"):
        path = str(tmp_path / f"conditioned{suffix}")
        deserialize_to_file(path, {"model": model.serialize()}, do_atomic_virial=True)
        with DeepPot(path) as dp:
            assert dp.get_dim_fparam() == 1
            assert dp.get_dim_aparam() == 2
            assert dp.has_default_fparam()
            with pytest.raises(ValueError, match="aparam"):
                dp.eval(coords, cells, types)
            actual = dp.eval(coords, cells, types, aparam=ap, atomic=True)
            explicit = dp.eval(coords, cells, types, aparam=ap, fparam=[0.5])
            for value, reference in zip(actual, expected, strict=True):
                np.testing.assert_allclose(value, reference, rtol=1e-10, atol=1e-10)
            for value, default in zip(explicit, actual[:3], strict=True):
                np.testing.assert_allclose(value, default, rtol=1e-10, atol=1e-10)
            for kwargs in ({"aparam": ap + 0.5}, {"aparam": ap, "fparam": [1.0]}):
                changed = dp.eval(coords, cells, types, **kwargs)
                assert not np.allclose(changed[0], actual[0])
            expected = actual


class TestEvalTypeEbd(unittest.TestCase):
    """Test eval_typeebd for pt_expt models."""

    @classmethod
    def setUpClass(cls) -> None:
        _set_up_introspection(cls)

    def test_typeebd_dpa1(self) -> None:
        """DPA1 model has type embedding, should return valid array."""
        typeebd = self.dp_dpa1.deep_eval.eval_typeebd()
        self.assertEqual(typeebd.ndim, 2)
        # DPA1 TypeEmbedNet outputs (ntypes+1) rows (padding type included)
        self.assertIn(typeebd.shape[0], (self.nt, self.nt + 1))
        self.assertGreater(typeebd.shape[1], 0)

    def test_typeebd_sea_raises(self) -> None:
        """se_e2_a model has no type embedding, should raise KeyError."""
        with self.assertRaises(KeyError):
            self.dp_sea.deep_eval.eval_typeebd()


class TestEvalDescriptor(unittest.TestCase):
    """Test eval_descriptor for pt_expt models."""

    @classmethod
    def setUpClass(cls) -> None:
        _set_up_introspection(cls)
        cls.conditioned = _conditioned_evaluator(numb_aparam=0)

    def test_features_match_exported_atomic_energy(self) -> None:
        """A cell with more neighbors than slots tests the exported selection."""
        coords, cells, atom_types = _introspection_inputs()
        args = (coords, cells * 0.5, atom_types)
        for name, dp, width in (
            ("se_e2_a", self.dp_sea, self.dim_descrpt_sea),
            ("dpa1", self.dp_dpa1, self.dim_descrpt_dpa1),
        ):
            with self.subTest(descriptor=name):
                descriptor = dp.eval_descriptor(*args)
                atomic = dp.eval_fitting_last_layer(*args)
                self.assertEqual(descriptor.shape, (1, 6, width))
                if name == "dpa1":
                    features = dp.eval_embedding(*args, dtype="native")
                    np.testing.assert_allclose(features[0], descriptor)
                    np.testing.assert_allclose(features[1], atomic)
                    np.testing.assert_allclose(
                        features[2], atomic.sum(axis=1), atol=1e-12
                    )
                # SE-A fits each type separately. DPA1 shares a single network.
                fitting = dp.deep_eval._dpmodel.atomic_model.fitting_net
                energy = dp.eval(*args, atomic=True)[3]
                for itype in range(dp.get_ntypes()):
                    key = () if fitting.mixed_types else (itype,)
                    layer = fitting.nets[key].layers[-1]
                    weight = layer.w.detach().cpu().numpy()
                    bias = layer.b.detach().cpu().numpy()
                    mask = atom_types == itype
                    projected = atomic[:, mask] @ weight + bias
                    np.testing.assert_allclose(
                        projected, energy[:, mask], rtol=1e-10, atol=1e-10
                    )

    def test_descriptor_deterministic_sea(self) -> None:
        """Calling eval_descriptor twice gives same result for se_e2_a."""
        coords, cells, atom_types = _introspection_inputs()
        d1 = self.dp_sea.deep_eval.eval_descriptor(coords, cells, atom_types)
        d2 = self.dp_sea.deep_eval.eval_descriptor(coords, cells, atom_types)
        np.testing.assert_array_equal(d1, d2)

    def test_descriptor_deterministic_dpa1(self) -> None:
        """Repeated DPA1 descriptor requests agree."""
        coords, cells, atom_types = _introspection_inputs()
        d1 = self.dp_dpa1.deep_eval.eval_descriptor(coords, cells, atom_types)
        d2 = self.dp_dpa1.deep_eval.eval_descriptor(coords, cells, atom_types)
        _assert_repeatable(d1, d2)

    def test_descriptor_with_fparam(self) -> None:
        """eval_descriptor works with fparam."""
        coords, cells, atom_types = _introspection_inputs()
        fparam = np.array([0.5], dtype=np.float64)
        descpt = self.conditioned.eval_descriptor(
            coords, cells, atom_types, fparam=fparam
        )
        self.assertEqual(descpt.shape, (1, 6, self.dim_descrpt_sea))

    def test_descriptor_without_fparam_raises(self) -> None:
        """eval_descriptor raises when fparam is required but not provided."""
        coords, cells, atom_types = _introspection_inputs()
        with self.assertRaisesRegex(ValueError, "fparam is required"):
            self.conditioned.eval_descriptor(coords, cells, atom_types)

    def test_descriptor_accepts_list_inputs(self) -> None:
        """eval_descriptor accepts Python lists (not just np.ndarray)."""
        coords, cells, atom_types = _introspection_inputs()
        descpt_arr = self.dp_sea.deep_eval.eval_descriptor(coords, cells, atom_types)
        descpt_list = self.dp_sea.deep_eval.eval_descriptor(
            coords.tolist(), cells.tolist(), atom_types.tolist()
        )
        np.testing.assert_allclose(descpt_arr, descpt_list)

    def test_fitting_last_layer_accepts_list_inputs(self) -> None:
        """eval_fitting_last_layer accepts Python lists (not just np.ndarray)."""
        coords, cells, atom_types = _introspection_inputs()
        mid_arr = self.dp_sea.deep_eval.eval_fitting_last_layer(
            coords, cells, atom_types
        )
        mid_list = self.dp_sea.deep_eval.eval_fitting_last_layer(
            coords.tolist(), cells.tolist(), atom_types.tolist()
        )
        np.testing.assert_allclose(mid_arr, mid_list)


class TestEvalFittingLastLayer(unittest.TestCase):
    """Test eval_fitting_last_layer for pt_expt models."""

    @classmethod
    def setUpClass(cls) -> None:
        _set_up_introspection(cls)
        cls.conditioned = _conditioned_evaluator(numb_aparam=2)
        cls.neuron = [120, 120, 120]  # default fitting net neurons

    def test_fitting_ll_shape_sea(self) -> None:
        """se_e2_a fitting last layer has correct shape."""
        coords, cells, atom_types = _introspection_inputs()
        fit_ll = self.dp_sea.deep_eval.eval_fitting_last_layer(
            coords, cells, atom_types
        )
        self.assertEqual(fit_ll.shape, (1, 6, self.neuron[-1]))

    def test_fitting_ll_shape_dpa1(self) -> None:
        """DPA1 fitting last layer has correct shape."""
        coords, cells, atom_types = _introspection_inputs()
        fit_ll = self.dp_dpa1.deep_eval.eval_fitting_last_layer(
            coords, cells, atom_types
        )
        self.assertEqual(fit_ll.shape, (1, 6, self.neuron[-1]))

    def test_fitting_ll_deterministic_sea(self) -> None:
        """Verify calling twice gives the same result for se_e2_a."""
        coords, cells, atom_types = _introspection_inputs()
        fit_ll1 = self.dp_sea.deep_eval.eval_fitting_last_layer(
            coords, cells, atom_types
        )
        fit_ll2 = self.dp_sea.deep_eval.eval_fitting_last_layer(
            coords, cells, atom_types
        )
        np.testing.assert_array_equal(fit_ll1, fit_ll2)

    def test_fitting_ll_deterministic_dpa1(self) -> None:
        """Repeated DPA1 fitting requests agree."""
        coords, cells, atom_types = _introspection_inputs()
        fit_ll1 = self.dp_dpa1.deep_eval.eval_fitting_last_layer(
            coords, cells, atom_types
        )
        fit_ll2 = self.dp_dpa1.deep_eval.eval_fitting_last_layer(
            coords, cells, atom_types
        )
        _assert_repeatable(fit_ll1, fit_ll2)

    def test_fitting_ll_with_fparam_aparam(self) -> None:
        """eval_fitting_last_layer works with fparam and aparam."""
        coords, cells, atom_types = _introspection_inputs()
        fparam = np.array([0.5], dtype=np.float64)
        aparam = np.zeros((1, 6, 2), dtype=np.float64)
        fit_ll = self.conditioned.eval_fitting_last_layer(
            coords, cells, atom_types, fparam=fparam, aparam=aparam
        )
        self.assertEqual(fit_ll.shape, (1, 6, self.neuron[-1]))

    def test_fitting_ll_without_fparam_raises(self) -> None:
        """eval_fitting_last_layer raises when fparam is required but not provided."""
        coords, cells, atom_types = _introspection_inputs()
        aparam = np.zeros((1, 6, 2), dtype=np.float64)
        with self.assertRaisesRegex(ValueError, "fparam is required"):
            self.conditioned.eval_fitting_last_layer(
                coords, cells, atom_types, aparam=aparam
            )


class TestGetDpAtomicModel(unittest.TestCase):
    """Test get_dp_atomic_model() API on various model types."""

    def test_energy_model(self) -> None:
        """Standard energy model returns a DPAtomicModel."""
        from deepmd.dpmodel.atomic_model.dp_atomic_model import (
            DPAtomicModel as DPAtomicModelDP,
        )

        ds = DescrptSeA(4.0, 0.5, [8, 6])
        ft = EnergyFittingNet(2, ds.get_dim_out(), mixed_types=False, seed=GLOBAL_SEED)
        model = EnergyModel(ds, ft, type_map=["foo", "bar"])
        dp_am = model.get_dp_atomic_model()
        self.assertIsNotNone(dp_am)
        self.assertIsInstance(dp_am, DPAtomicModelDP)
        self.assertTrue(hasattr(dp_am, "descriptor"))
        self.assertTrue(hasattr(dp_am, "fitting_net"))

    def test_zbl_model_returns_none(self) -> None:
        """DPZBLModel wraps a LinearEnergyAtomicModel, so get_dp_atomic_model returns None."""
        from deepmd.dpmodel.atomic_model.dp_atomic_model import (
            DPAtomicModel as DPAtomicModelDP,
        )
        from deepmd.dpmodel.atomic_model.linear_atomic_model import (
            DPZBLLinearEnergyAtomicModel,
        )
        from deepmd.dpmodel.atomic_model.pairtab_atomic_model import (
            PairTabAtomicModel,
        )
        from deepmd.dpmodel.descriptor.dpa1 import DescrptDPA1 as DescrptDPA1DP

        ds = DescrptDPA1DP(4.0, 0.5, [14], ntypes=2)
        ft = EnergyFittingNet(2, ds.get_dim_out(), mixed_types=True, seed=GLOBAL_SEED)
        dp_am = DPAtomicModelDP(ds, ft, type_map=["foo", "bar"])
        pair_tab = PairTabAtomicModel(
            tab_file=None, rcut=4.0, sel=14, type_map=["foo", "bar"]
        )
        zbl_am = DPZBLLinearEnergyAtomicModel(
            dp_am, pair_tab, sw_rmin=1.0, sw_rmax=2.0, type_map=["foo", "bar"]
        )
        # LinearEnergyAtomicModel is not a DPAtomicModel
        self.assertFalse(isinstance(zbl_am, DPAtomicModelDP))

    def test_spin_model_delegates(self) -> None:
        """SpinModel.get_dp_atomic_model() delegates to backbone."""
        from deepmd.dpmodel.atomic_model.dp_atomic_model import (
            DPAtomicModel as DPAtomicModelDP,
        )
        from deepmd.dpmodel.model.spin_model import (
            SpinModel,
        )
        from deepmd.dpmodel.spin import (
            Spin,
        )

        ds = DescrptSeA(4.0, 0.5, [8, 6])
        ft = EnergyFittingNet(2, ds.get_dim_out(), mixed_types=False, seed=GLOBAL_SEED)
        model = EnergyModel(ds, ft, type_map=["foo", "bar"])
        spin = Spin(
            use_spin=[False, False],
            virtual_scale=[0.0, 0.0],
        )
        spin_model = SpinModel(backbone_model=model, spin=spin)
        dp_am = spin_model.get_dp_atomic_model()
        self.assertIsNotNone(dp_am)
        self.assertIsInstance(dp_am, DPAtomicModelDP)

    def test_deserialized_model_delegates(self) -> None:
        """Model deserialized from .pte exposes get_dp_atomic_model()."""
        from deepmd.dpmodel.atomic_model.dp_atomic_model import (
            DPAtomicModel as DPAtomicModelDP,
        )

        path, _ = _introspection_archive("se_e2_a")
        dp = DeepPot(path)
        self.assertIsInstance(
            dp.deep_eval._dpmodel.get_dp_atomic_model(), DPAtomicModelDP
        )


class TestEvalDiagSpinModel(unittest.TestCase):
    """Test eval diagnostic methods on spin models."""

    @classmethod
    def setUpClass(cls) -> None:
        from deepmd.pt_expt.model.get_model import (
            get_model,
        )

        model = get_model(
            {
                "type_map": ["foo", "bar"],
                "descriptor": {
                    "type": "dpa1",
                    "rcut": 4.0,
                    "rcut_smth": 0.5,
                    "sel": 14,
                    "seed": GLOBAL_SEED,
                },
                "fitting_net": {"seed": GLOBAL_SEED},
                "spin": {"use_spin": [True, False], "virtual_scale": [0.5, 0.0]},
            }
        )
        cls.backend = DeepEval(model, model.model_output_def())
        cls.nt = model.backbone_model.get_ntypes()

    def test_eval_typeebd_spin(self) -> None:
        """eval_typeebd traverses backbone_model for spin models."""
        typeebd = self.backend.eval_typeebd()
        self.assertEqual(typeebd.ndim, 2)
        # The backbone includes virtual types and an optional padding row.
        self.assertIn(typeebd.shape[0], (self.nt, self.nt + 1))
        self.assertGreater(typeebd.shape[1], 0)

    def test_eval_descriptor_spin_raises(self) -> None:
        """eval_descriptor raises NotImplementedError for spin models."""
        coords, cells, atom_types = _introspection_inputs()
        with self.assertRaisesRegex(NotImplementedError, "spin models"):
            self.backend.eval_descriptor(coords, cells, atom_types)

    def test_eval_fitting_last_layer_spin_raises(self) -> None:
        """eval_fitting_last_layer raises NotImplementedError for spin models."""
        coords, cells, atom_types = _introspection_inputs()
        with self.assertRaisesRegex(NotImplementedError, "spin models"):
            self.backend.eval_fitting_last_layer(coords, cells, atom_types)


class TestEvalDescriptorASE(unittest.TestCase):
    """Test eval_descriptor with ASE neighbor list."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.rcut = 4.0
        cls.rcut_smth = 0.5
        cls.sel = [8, 6]
        cls.nt = 2
        cls.type_map = ["foo", "bar"]

        cls.pte_path, cls.dim_descrpt = _introspection_archive("se_e2_a")
        cls.dp_native = DeepPot(cls.pte_path)

    @unittest.skipUnless(
        importlib.util.find_spec("ase") is not None, "ase not installed"
    )
    def test_eval_descriptor_ase_vs_native(self) -> None:
        """eval_descriptor with ASE nlist matches native nlist."""
        import ase.neighborlist

        dp_ase = DeepPot(
            self.pte_path,
            neighbor_list=ase.neighborlist.NewPrimitiveNeighborList(
                cutoffs=self.rcut, bothways=True
            ),
        )

        rng = np.random.default_rng(GLOBAL_SEED + 99)
        natoms = 5
        coords = rng.random((1, natoms, 3)) * 8.0
        cells = np.eye(3).reshape(1, 9) * 10.0
        atom_types = np.array([i % self.nt for i in range(natoms)], dtype=np.int32)

        d_native = self.dp_native.deep_eval.eval_descriptor(coords, cells, atom_types)
        d_ase = dp_ase.deep_eval.eval_descriptor(coords, cells, atom_types)

        self.assertEqual(d_native.shape, d_ase.shape)
        np.testing.assert_allclose(d_native, d_ase, rtol=1e-10, atol=1e-10)

    @unittest.skipUnless(
        importlib.util.find_spec("ase") is not None, "ase not installed"
    )
    def test_eval_fitting_last_layer_ase_vs_native(self) -> None:
        """eval_fitting_last_layer with ASE nlist matches native nlist."""
        import ase.neighborlist

        dp_ase = DeepPot(
            self.pte_path,
            neighbor_list=ase.neighborlist.NewPrimitiveNeighborList(
                cutoffs=self.rcut, bothways=True
            ),
        )

        rng = np.random.default_rng(GLOBAL_SEED + 99)
        natoms = 5
        coords = rng.random((1, natoms, 3)) * 8.0
        cells = np.eye(3).reshape(1, 9) * 10.0
        atom_types = np.array([i % self.nt for i in range(natoms)], dtype=np.int32)

        f_native = self.dp_native.deep_eval.eval_fitting_last_layer(
            coords, cells, atom_types
        )
        f_ase = dp_ase.deep_eval.eval_fitting_last_layer(coords, cells, atom_types)

        self.assertEqual(f_native.shape, f_ase.shape)
        np.testing.assert_allclose(f_native, f_ase, rtol=1e-10, atol=1e-10)


class TestDeepEvalNlistBackend(unittest.TestCase):
    """Dispatch + equivalence of the ``nlist_backend`` selection (.pte path).

    The vesin O(N) neighbor-list strategy must, through the compiled
    ``forward_common_lower``, give identical results to the dense native
    builder; the dispatch must validate the choice and fall back / raise
    according to ``auto`` / ``native`` / ``vesin``.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.nt = 2
        cls.path, _ = _introspection_archive("se_e2_a")

    def _vesin_available(self) -> bool:
        from deepmd.pt_expt.neighbor.vesin_neighbor_list import (
            is_vesin_torch_available,
        )

        return is_vesin_torch_available()

    def test_default_is_auto(self) -> None:
        from deepmd.pt_expt.neighbor import (
            auto_neighbor_list,
        )

        for vesin_available, nv_available, expected in (
            (False, False, False),
            (True, False, True),
            (False, True, True),
            (True, True, True),
        ):
            with (
                self.subTest(vesin=vesin_available, nv=nv_available),
                mock.patch.object(
                    auto_neighbor_list,
                    "is_vesin_torch_available",
                    return_value=vesin_available,
                ),
                mock.patch.object(
                    auto_neighbor_list, "is_nv_available", return_value=nv_available
                ),
            ):
                dp = DeepPot(self.path)
                self.assertEqual(dp.deep_eval._nlist_builder is not None, expected)

    def test_native_disables_vesin(self) -> None:
        dp = DeepPot(self.path, nlist_backend="native")
        self.assertIsNone(dp.deep_eval._nlist_builder)

    def test_invalid_raises(self) -> None:
        with self.assertRaises(ValueError):
            DeepPot(self.path, nlist_backend="bogus")

    def test_requested_backend_unavailable_raises(self) -> None:
        from deepmd.pt_expt.neighbor import (
            auto_neighbor_list,
        )

        with (
            self.subTest(method="vesin"),
            mock.patch.object(
                auto_neighbor_list, "is_vesin_torch_available", return_value=False
            ),
            self.assertRaisesRegex(ImportError, r"vesin\[torch\]"),
        ):
            DeepPot(self.path, nlist_backend="vesin")
        with (
            self.subTest(method="nv"),
            mock.patch.object(
                auto_neighbor_list,
                "require_nv_available",
                side_effect=ImportError("nvalchemi-toolkit-ops is not installed."),
            ),
            self.assertRaisesRegex(ImportError, "nvalchemi-toolkit-ops"),
        ):
            DeepPot(self.path, nlist_backend="nv")

    def test_vesin_matches_native(self) -> None:
        if not self._vesin_available():
            self.skipTest("vesin.torch is not installed")
        rng = np.random.default_rng(GLOBAL_SEED + 21)
        natoms = 6
        coords = rng.random((1, natoms, 3)) * 8.0
        atom_types = np.array([i % self.nt for i in range(natoms)], dtype=np.int32)
        dp_native = DeepPot(self.path, nlist_backend="native")
        dp_vesin = DeepPot(self.path, nlist_backend="vesin")
        for cells in (np.eye(3).reshape(1, 9) * 10.0, None):  # PBC and non-PBC
            ref = dp_native.eval(coords, cells, atom_types, atomic=True)
            out = dp_vesin.eval(coords, cells, atom_types, atomic=True)
            for a, b, name in zip(ref, out, ["e", "f", "v", "ae", "av"], strict=True):
                np.testing.assert_allclose(
                    a, b, rtol=1e-10, atol=1e-10, err_msg=f"vesin vs native: {name}"
                )

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
    def test_nv_matches_native_multiframe(self) -> None:
        from deepmd.pt_expt.neighbor.nv_nlist import (
            is_nv_available,
        )

        if not is_nv_available():
            self.skipTest("nvalchemi-toolkit-ops is required")
        rng = np.random.default_rng(GLOBAL_SEED + 21)
        coords = rng.random((3, 6, 3)) * 8.0
        atom_types = np.arange(6, dtype=np.int32) % self.nt
        cells = np.tile(np.eye(3).reshape(1, 9) * 10.0, (3, 1))
        native = DeepPot(self.path, nlist_backend="native")
        accelerated = DeepPot(self.path, nlist_backend="nv")
        expected = native.eval(coords, cells, atom_types, atomic=True)
        actual = accelerated.eval(coords, cells, atom_types, atomic=True)
        for value, reference in zip(actual, expected, strict=True):
            np.testing.assert_allclose(value, reference, rtol=1e-9, atol=1e-9)

    def test_eval_descriptor_vesin_matches_native(self) -> None:
        """The native and vesin builders agree for a type-specific selection."""
        if not self._vesin_available():
            self.skipTest("vesin.torch is not installed")
        rng = np.random.default_rng(GLOBAL_SEED + 31)
        natoms = 6
        coords = rng.random((1, natoms, 3)) * 8.0
        atom_types = np.array([i % self.nt for i in range(natoms)], dtype=np.int32)
        dp_native = DeepPot(self.path, nlist_backend="native")
        dp_vesin = DeepPot(self.path, nlist_backend="vesin")
        for cells in (np.eye(3).reshape(1, 9) * 10.0, None):  # PBC and non-PBC
            d_native = dp_native.deep_eval.eval_descriptor(coords, cells, atom_types)
            d_vesin = dp_vesin.deep_eval.eval_descriptor(coords, cells, atom_types)
            np.testing.assert_allclose(d_native, d_vesin, rtol=1e-10, atol=1e-10)


class TestDeepEvalEnerChgSpinPt2(unittest.TestCase):
    """Test .pt2 inference with charge_spin (DPA3 with add_chg_spin_ebd=True)."""

    @classmethod
    def setUpClass(cls) -> None:
        import copy

        from deepmd.dpmodel.model.model import get_model as dp_get_model

        cls.nt = 2
        cls.default_chg_spin = [-1.0, 2.0]

        config = {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "dpa3",
                "repflow": {
                    "n_dim": 8,
                    "e_dim": 5,
                    "a_dim": 4,
                    "nlayers": 2,
                    "e_rcut": 6.0,
                    "e_rcut_smth": 2.0,
                    "e_sel": 30,
                    "a_rcut": 4.0,
                    "a_rcut_smth": 2.0,
                    "a_sel": 20,
                    "axis_neuron": 4,
                    "update_angle": True,
                    "update_style": "res_residual",
                    "update_residual_init": "const",
                    "smooth_edge_update": True,
                },
                "concat_output_tebd": True,
                "precision": "float64",
                "add_chg_spin_ebd": True,
                "default_chg_spin": cls.default_chg_spin,
                "seed": GLOBAL_SEED,
            },
            "fitting_net": {
                "neuron": [5, 5, 5],
                "resnet_dt": True,
                "seed": GLOBAL_SEED,
            },
        }

        model = dp_get_model(copy.deepcopy(config))
        cls.model_data = {
            "model": model.serialize(),
            "model_def_script": config,
            "backend": "dpmodel",
            "software": "deepmd-kit",
            "version": "3.0.0",
        }

        cls.tmpfile = tempfile.NamedTemporaryFile(suffix=".pt2", delete=False)
        cls.tmpfile.close()
        deserialize_to_file(cls.tmpfile.name, cls.model_data, do_atomic_virial=True)
        cls.dp = DeepPot(cls.tmpfile.name)

    @classmethod
    def tearDownClass(cls) -> None:
        import os

        os.unlink(cls.tmpfile.name)

    def test_dim_chg_spin(self) -> None:
        self.assertEqual(self.dp.deep_eval.get_dim_chg_spin(), 2)

    def test_charge_spin_takes_effect(self) -> None:
        """Different charge_spin values must produce different outputs."""
        rng = np.random.default_rng(GLOBAL_SEED)
        natoms = 5
        coords = rng.random((1, natoms, 3)) * 8.0
        cells = np.eye(3).reshape(1, 9) * 10.0
        atom_types = np.array([i % self.nt for i in range(natoms)], dtype=np.int32)

        e0, f0, v0 = self.dp.eval(
            coords, cells, atom_types, charge_spin=np.array([[0.0, 0.0]])
        )
        e1, f1, v1 = self.dp.eval(
            coords, cells, atom_types, charge_spin=np.array([[1.0, 2.0]])
        )

        assert not np.allclose(e0, e1), (
            "Changing charge_spin did not change output — charge_spin may be ignored"
        )

        for states in (np.array([0, 0, 1, 2]), [[0, 0], [1, 2]]):
            with (
                self.subTest(states=states),
                mock.patch.object(
                    self.dp.deep_eval, "auto_batch_size", AutoBatchSize(natoms)
                ),
            ):
                actual = self.dp.eval(
                    coords.repeat(2, axis=0),
                    cells.repeat(2, axis=0),
                    atom_types,
                    charge_spin=states,
                )
                for result, first, second in zip(
                    actual, (e0, f0, v0), (e1, f1, v1), strict=True
                ):
                    np.testing.assert_allclose(result, np.concatenate([first, second]))

    def test_unaddressable_states_are_rejected(self) -> None:
        """DPA3 gathers table rows, so it serves integers in range only."""
        rng = np.random.default_rng(GLOBAL_SEED)
        natoms = 5
        coords = rng.random((1, natoms, 3)) * 8.0
        cells = np.eye(3).reshape(1, 9) * 10.0
        atom_types = np.array([i % self.nt for i in range(natoms)], dtype=np.int32)

        for state, message in (
            ([[0.5, 1.0]], "charge must be an integer"),
            ([[0.0, 1.5]], "multiplicity must be an integer"),
            ([[100.0, 1.0]], r"charge must lie in \[-100, 100\)"),
            ([[0.0, 100.0]], r"multiplicity must lie in \[0, 100\)"),
        ):
            with self.subTest(charge_spin=state):
                with self.assertRaisesRegex(ValueError, message):
                    self.dp.eval(coords, cells, atom_types, charge_spin=np.array(state))

    def test_default_matches_explicit_default(self) -> None:
        """Eval without charge_spin should use stored default and match explicit."""
        rng = np.random.default_rng(GLOBAL_SEED)
        natoms = 5
        coords = rng.random((1, natoms, 3)) * 8.0
        cells = np.eye(3).reshape(1, 9) * 10.0
        atom_types = np.array([i % self.nt for i in range(natoms)], dtype=np.int32)

        e_no, f_no, v_no = self.dp.eval(coords, cells, atom_types)
        e_ex, f_ex, v_ex = self.dp.eval(
            coords,
            cells,
            atom_types,
            charge_spin=np.array([self.default_chg_spin]),
        )

        np.testing.assert_allclose(e_no, e_ex, atol=1e-10)
        np.testing.assert_allclose(f_no, f_ex, atol=1e-10)
        np.testing.assert_allclose(v_no, v_ex, atol=1e-10)


def _charge_state_model(resnet_dt: bool) -> torch.nn.Module:
    """Build a small charge-conditioned DPA4C energy model on the backend device.

    The conditioning projection is zero initialized so that an untrained
    descriptor is unconditioned; it is given weight here to make the state
    observable at all.

    Parameters
    ----------
    resnet_dt
        Whether the hidden layers of the fitting network carry a timestep. A
        compressed model with one is frozen to the graph lower, and one
        without it to the compact canonical lower on CUDA.
    """
    from deepmd.pt_expt.model import get_model as pt_expt_get_model

    model = pt_expt_get_model(
        {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "dpa4c",
                "rcut": 4.0,
                "channels": 8,
                "lmax": 2,
                "n_radial": 4,
                "precision": "float32",
                "add_chg_spin_ebd": True,
                "default_chg_spin": [0.0, 1.0],
                "seed": GLOBAL_SEED,
            },
            "fitting_net": {
                "neuron": [8, 8],
                "precision": "float32",
                "resnet_dt": resnet_dt,
                "seed": 1,
            },
        }
    ).to(DEVICE)
    generator = torch.Generator(device=DEVICE).manual_seed(GLOBAL_SEED)
    for (
        _,
        param,
    ) in model.atomic_model.descriptor.charge_spin_embedding.named_parameters():
        with torch.no_grad():
            param.copy_(
                torch.randn(
                    param.shape,
                    generator=generator,
                    device=DEVICE,
                    dtype=param.dtype,
                )
                * 0.3
            )
    return model


class TestGraphInputLayout(unittest.TestCase):
    """A graph archive answers for broadcast inputs as for contiguous ones."""

    def test_broadcast_frames_match_their_copies(self) -> None:
        """Frames given as zero-stride views evaluate like their copies.

        A batch of identical cells is naturally a broadcast view, whose zero
        frame stride survives the conversion to a tensor.
        """
        model = _charge_state_model(resnet_dt=True)
        rng = np.random.default_rng(GLOBAL_SEED)
        nframes = 3
        coords = np.broadcast_to(rng.random((1, 5, 3)) * 6.0, (nframes, 5, 3))
        cells = np.broadcast_to(np.eye(3).reshape(1, 9) * 12.0, (nframes, 9))
        atom_types = np.array([0, 1, 0, 1, 0], dtype=np.int32)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.pt2")
            deserialize_to_file(
                path, {"model": model.serialize()}, lower_kind="graph", with_comm=False
            )
            dp = DeepPot(path)
            actual = dp.eval(coords, cells, atom_types)
            expected = dp.eval(coords.copy(), cells.copy(), atom_types)
        for value, reference in zip(actual, expected, strict=True):
            np.testing.assert_allclose(value, reference, rtol=1e-6, atol=1e-6)


@unittest.skipUnless(
    dpa4c_op_available(),
    "the compiled DPA4C operator of the backend device is required",
)
class TestCompressedChargeStateRoutes(unittest.TestCase):
    """A compressed archive must serve one charge state to all of its routes.

    Compression folds the condition into frozen tables. The compiled lower
    and the model deserialized beside it must both receive the requested
    state, including descriptor and fitting-layer introspection.
    """

    lower_kind = "graph"

    @classmethod
    def setUpClass(cls) -> None:
        import copy

        cls.nt = 2
        model = _charge_state_model(resnet_dt=cls.lower_kind == "graph")
        cls.reference = copy.deepcopy(model).eval()
        model.atomic_model.descriptor.enable_compression(0.5)

        cls.tmpfile = tempfile.NamedTemporaryFile(suffix=".pt2", delete=False)
        cls.tmpfile.close()
        deserialize_to_file(
            cls.tmpfile.name,
            {"model": model.serialize()},
            lower_kind="auto",
            with_comm=False,
        )
        cls.dp = DeepPot(cls.tmpfile.name)
        assert cls.dp.deep_eval.metadata["lower_input_kind"] == cls.lower_kind

        rng = np.random.default_rng(GLOBAL_SEED)
        natoms = 5
        cls.coords = rng.random((1, natoms, 3)) * 6.0
        cls.cells = np.eye(3).reshape(1, 9) * 12.0
        cls.atom_types = np.array([i % cls.nt for i in range(natoms)], dtype=np.int32)

    @classmethod
    def tearDownClass(cls) -> None:
        os.unlink(cls.tmpfile.name)

    def _routes(self, charge_spin: list[float]) -> tuple[float, float, float]:
        state = np.array([charge_spin])
        energy = self.dp.eval(
            self.coords, self.cells, self.atom_types, charge_spin=state
        )[0]
        descriptor = self.dp.deep_eval.eval_descriptor(
            self.coords, self.cells, self.atom_types, charge_spin=state
        )
        fitting = self.dp.deep_eval.eval_fitting_last_layer(
            self.coords, self.cells, self.atom_types, charge_spin=state
        )
        return float(energy.sum()), float(descriptor.sum()), float(fitting.sum())

    def test_state_switch_matches_fresh_archive(self) -> None:
        """Replacing folded tables must also invalidate cached kernel weights."""
        inputs = self.coords, self.cells, self.atom_types
        default = self.dp.eval(*inputs, charge_spin=[0.0, 1.0])
        actual = self.dp.eval(*inputs, charge_spin=[2.0, 3.0])
        with DeepPot(self.tmpfile.name) as fresh:
            expected = fresh.eval(*inputs, charge_spin=[2.0, 3.0])
        self.assertGreater(float(np.abs(default[0] - expected[0]).max()), 1e-4)
        for value, reference in zip(actual, expected, strict=True):
            np.testing.assert_allclose(value, reference, rtol=1e-6, atol=1e-6)

    def test_the_archive_carries_a_rebuild(self) -> None:
        """Without the fold no route could serve a state other than the default."""
        self.assertIsNotNone(self.dp.deep_eval._charge_state_fold)

    def test_every_route_follows_the_requested_state(self) -> None:
        default_state = self._routes([0.0, 1.0])
        other_state = self._routes([2.0, 3.0])
        for name, before, after in zip(
            ("energy", "descriptor", "fitting last layer"),
            default_state,
            other_state,
            strict=True,
        ):
            with self.subTest(route=name):
                self.assertNotAlmostEqual(
                    before,
                    after,
                    places=6,
                    msg=f"the {name} route ignored the requested charge state",
                )

    def test_one_state_per_request(self) -> None:
        """A folded state is shared across batches of the same request."""
        args = (
            self.coords.repeat(2, axis=0),
            self.cells.repeat(2, axis=0),
            self.atom_types,
        )
        state = np.array([[1.0, 2.0]])
        # Fix the batch shape and neighbor order so only the request boundary
        # changes between the two evaluations, not the float32 reductions.
        with (
            mock.patch.dict(os.environ, DP_INFER_BATCH_SIZE=str(len(self.atom_types))),
            DeepPot(self.tmpfile.name, neighbor_graph_method="dense") as dp,
        ):
            for evaluate in (dp.eval, dp.deep_eval.eval_embedding):
                with self.subTest(route=evaluate.__name__):
                    with self.assertRaisesRegex(ValueError, "single state"):
                        evaluate(*args, charge_spin=np.array([[0, 1], [1, 2]]))
                    actual = evaluate(*args, charge_spin=state)
                    expected = evaluate(
                        self.coords, self.cells, self.atom_types, charge_spin=state
                    )
                    for value, reference in zip(actual, expected, strict=True):
                        np.testing.assert_allclose(value, reference.repeat(2, axis=0))

    def test_a_state_is_not_left_behind(self) -> None:
        """Serving one state must not shift what a later call answers for.

        Returning to a state rebuilds the tables rather than restoring them,
        so the tolerance admits float32 rounding while staying far below the
        separation between the two states.
        """
        first = self._routes([0.0, 1.0])
        self._routes([2.0, 3.0])
        np.testing.assert_allclose(self._routes([0.0, 1.0]), first, rtol=1e-6)


@unittest.skipUnless(
    DEVICE.type == "cuda" and dpa4c_op_available(),
    "CUDA and the compiled DPA4C operator are required",
)
class TestCanonicalChargeStateRoutes(TestCompressedChargeStateRoutes):
    """Canonical archives retain charge folding and both graph input paths."""

    lower_kind = "dpa_canonical"

    def test_canonical_inputs_match_eager(self) -> None:
        from deepmd.pt_expt.neighbor import (
            canonical_graph,
        )
        from deepmd.pt_expt.neighbor.nv_nlist import (
            is_nv_available,
        )
        from deepmd.pt_expt.neighbor.vesin_neighbor_list import (
            is_vesin_torch_available,
        )

        state = np.array([[2.0, 3.0]])
        reference = self.reference(
            torch.as_tensor(self.coords, dtype=torch.float64, device=DEVICE),
            torch.as_tensor(self.atom_types[None], dtype=torch.int64, device=DEVICE),
            torch.as_tensor(self.cells, dtype=torch.float64, device=DEVICE),
            charge_spin=torch.as_tensor(state, dtype=torch.float64, device=DEVICE),
        )
        self.assertGreater(float(reference["force"].abs().max()), 1e-8)
        for method, available in (
            ("dense", True),
            ("nv", is_nv_available()),
            ("vesin", is_vesin_torch_available()),
        ):
            with self.subTest(method=method):
                if not available:
                    self.skipTest(f"{method} is not installed")
                dp = DeepPot(
                    self.tmpfile.name,
                    auto_batch_size=False,
                    neighbor_graph_method=method,
                )
                with mock.patch.object(
                    canonical_graph,
                    "canonical_graph_from_neighbor_graph",
                    wraps=canonical_graph.canonical_graph_from_neighbor_graph,
                ) as convert:
                    actual = dp.eval(
                        self.coords, self.cells, self.atom_types, charge_spin=state
                    )
                self.assertEqual(convert.call_count, 1 if method == "dense" else 0)
                for value, key in zip(
                    actual[:3], ("energy", "force", "virial"), strict=True
                ):
                    np.testing.assert_allclose(
                        value,
                        reference[key].detach().cpu().numpy(),
                        rtol=1e-4,
                        atol=1e-5,
                    )


if __name__ == "__main__":
    unittest.main()
